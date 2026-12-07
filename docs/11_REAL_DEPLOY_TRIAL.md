# 11. 학습한 VLA를 실물 로봇에 배포하기 (시험 기록)

**이 문서는 성공 가이드가 아니라 시험 기록입니다.** 2026-12-07 기준으로 이 모델이 실물에서 펜을 든다는 증거는 없습니다. 실행하고 결과를 아래 표에 계속 채웁니다. **실패한 기록도 교육 자료입니다.** 어느 단계에서 왜 막혔는지를 남깁니다.

- 데이터: `isaaclab/datasets/pen_class_001` (성공 시연 46개, 학습 36 + 검증 10)
- 모델: `vla/checkpoints/pen_class_001/best` (20,000스텝 중 4,000스텝, 검증 손실 0.0582)
- 실물 실행은 [10.7~10.10](10_REAL_WORKFLOW.md)의 `./vla/run.sh real`을 사용합니다.

## 11.1. 지금까지 확인한 결과 (로봇 미사용)

| 확인 | 결과 | 의미 |
|---|---|---|
| 학습 | 20,000스텝 완료 | 학습 흐름은 동작 |
| 검증 손실 | 4,000스텝 `0.0582`가 최저. 마지막은 `0.068` | 이후로는 시연을 외우는 쪽. 그래서 `best/`를 사용 |
| 오프라인 비교 | 팔 오차가 "가만히 있기"보다 큼. 예측이 떨림 | 아래 그래프 |
| 그리퍼 | 닫는 시점은 맞음. 끝에서 10개 중 5개가 `-0.03` 이상으로 풀림 | 펜을 놓칠 위험 |
| Isaac 가상 시험 | `simulated_lift_success: false`, 450스텝 모두 속도 제한 적용 | 아래 11.3 참고 |

![VLA 학습 손실](assets/omx_ai_20261207/pen_class_001_loss.png)

*빨간 선은 학습에 쓰지 않은 시연 10개로 잰 검증 손실, 회색 선은 학습 손실입니다. 검증 손실은 4,000스텝에서 가장 낮고(0.0582) 그 뒤로 조금씩 올라갑니다. 시연을 외우기 시작했다는 신호입니다.*

![오프라인 비교](assets/omx_ai_20261207/pen_class_001_eval.png)

*검증 시연 3개에서 사람의 시연(검은 선)과 모델 예측(빨간 선)을 관절별로 겹쳐 그렸습니다. 로봇은 움직이지 않았습니다. 큰 흐름은 따라가지만 예측이 떨리고, 그리퍼는 시연이 끝까지 쥐고 있는 구간에서 0 근처로 풀립니다.*

### 가상 시험이 알려준 두 가지

1. **시작 자세가 가상 로봇 관절 범위를 벗어납니다.** 실물 시연 46개 중 45개의 `joint3` 시작값이 `1.57~1.69`인데 가상 로봇의 상한은 `1.5708`입니다. `--training_start`만 쓰면 `Training start is outside simulated joint limits`로 멈춥니다. `joint3`이 범위 안에 있는 `demo_11`로 시작해야 통과합니다. 이 시연은 `joint2`가 `-1.57`이라 다른 시연(`-1.87` 안팎)과 다릅니다.
2. **속도 제한이 시연 속도보다 느립니다.** 가상 시험은 `0.3 rad/s`로 제한되어 450스텝 모두 제한에 걸렸고 펜 높이는 `0`이었습니다. 실제 시연에서 팔은 최대 1~1.6 rad/s로 움직였습니다. 가상 영상은 실물 영상으로 학습한 모델에는 낯설다는 영향도 섞여 있어 원인을 하나로 단정할 수 없습니다.

## 11.2. 실행 순서

모든 명령은 호스트(컨테이너 밖)의 `~/open_manipulator`에서 실행합니다. **0~1단계와 3단계는 로봇을 움직이지 않습니다. 2단계는 Leader로 시작 자세를 맞출 때만 움직입니다.**

### 0. 가상 시험 보고서 만들기 (필수)

`--execute`는 같은 체크포인트·같은 시작 시연의 가상 보고서가 있어야 합니다.

```bash
./vla/run.sh sim \
  --bundle vla/datasets/pen_class_001 \
  --checkpoint vla/checkpoints/pen_class_001/best \
  --start_episode demo_11 \
  --max_steps 450 --replan_steps 5 \
  --report vla/reports/pen_class_001_sim.json
```

이미 만들어 둔 보고서가 있으면 이 단계는 생략합니다. 성공 여부(`simulated_lift_success`)와 상관없이, 보고서가 있으면 실물 단계의 검사는 통과합니다. 이 검사는 "가상으로 한 번 돌렸는가"만 봅니다.

### 1. 카메라와 Follower 켜기

Follower와 카메라를 켭니다. Leader는 시작 자세를 맞출 때만 쓰고 이후에는 종료합니다.

```bash
./isaaclab/run.sh deploy-view --kit --camera /dev/video0
```

### 2. 시작 자세 확인

```bash
./vla/run.sh real \
  --bundle vla/datasets/pen_class_001 \
  --checkpoint vla/checkpoints/pen_class_001/best \
  --start_episode demo_11 --show_start
```

출력된 `Training start [rad]`에 로봇을 맞춥니다. 허용 오차는 모든 관절 `0.10 rad`입니다. 맞추는 동안 다른 터미널에서 현재 자세와의 차이를 실시간으로 볼 수 있습니다(명령은 보내지 않습니다).

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=39 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
/usr/bin/python3 vla/check_start.py
```

모든 관절이 맞으면 줄 끝에 `| OK`가, 아니면 `| move:`와 맞춰야 할 관절이 나옵니다. Ctrl+C로 끝냅니다. Leader로 맞춘 뒤 **Leader 터미널을 Ctrl+C로 종료**합니다. 펜은 수집 때와 같은 자리에 둡니다.

### 3. 미리보기 (로봇 안 움직임)

```bash
./vla/run.sh real \
  --bundle vla/datasets/pen_class_001 \
  --checkpoint vla/checkpoints/pen_class_001/best \
  --start_episode demo_11 \
  --max_steps 30 --seconds 15 \
  --output vla/reports/pen_class_001_real_preview_001

python3 -m json.tool vla/reports/pen_class_001_real_preview_001/report.json
```

`mode: observe_only`, `commands_sent: 0`, 그리고 각 `cycles[].blockers`가 비어 있는지 봅니다. 막힘 표시가 있으면 [10.10](10_REAL_WORKFLOW.md)에서 원인을 먼저 해결합니다. 다시 실행할 때는 `--output` 이름을 바꿉니다.

### 4. 짧은 실행 (로봇이 움직입니다)

팔 주변을 비우고, 손으로 로봇 전원을 끌 수 있는 위치에 있습니다. 전원 차단은 이 프로그램과 별개로 준비합니다.

```bash
./vla/run.sh real \
  --bundle vla/datasets/pen_class_001 \
  --checkpoint vla/checkpoints/pen_class_001/best \
  --start_episode demo_11 \
  --sim_report vla/reports/pen_class_001_sim.json \
  --max_steps 30 --seconds 10 \
  --speed 0.30 --gripper_speed 0.20 \
  --output vla/reports/pen_class_001_real_short_001 --execute
```

`--speed 0.30 --gripper_speed 0.20`은 이 프로그램이 허용하는 최댓값입니다. 처음 접근 방향과 추종을 확인하는 단계이므로 펜을 들 것으로 기대하지 않습니다.

### 5. 전체 동작 시험

로봇과 펜을 시작 상태로 되돌린 뒤 실행합니다. 되돌릴 때 Leader를 썼으면 다시 종료합니다.

```bash
./vla/run.sh real \
  --bundle vla/datasets/pen_class_001 \
  --checkpoint vla/checkpoints/pen_class_001/best \
  --start_episode demo_11 \
  --sim_report vla/reports/pen_class_001_sim.json \
  --max_steps 450 --seconds 30 \
  --speed 0.30 --gripper_speed 0.20 \
  --output vla/reports/pen_class_001_real_trial_001 \
  --execute
```

실행마다 `--output`의 `_001`을 `_002`, `_003`으로 바꿉니다. 중간에 멈추려면 Ctrl+C입니다. 홈 이동과 그리퍼 열기는 자동으로 하지 않습니다.

## 11.3. 알려진 한계 (실행 전에 읽기)

- **속도 제한 때문에 시연만큼 빠르게 움직이지 못합니다.** 프로그램이 허용하는 최대는 팔 `0.30`, 그리퍼 `0.20 rad/s`입니다. 목표가 현재 자세보다 앞서가면 제한에 걸려 느리게 따라갑니다. 최대 실행 시간은 30초입니다. 이 제한을 바꾸는 코드 수정은 아직 하지 않았습니다.
- 모델이 마지막에 그리퍼를 `-0.09`까지 닫지 못하고 풀 수 있습니다. 풀리면 펜을 놓칩니다.
- 시작 자세가 `demo_11` 기준이라 수집 때 자주 쓴 자세(`joint2` 약 `-1.87`)와 다릅니다. 이 차이가 결과에 미치는 영향은 확인하지 않았습니다.
- 충돌 회피와 접촉 힘 제어는 없습니다.
- 한 대의 로봇에서만 학습·확인했습니다.

## 11.4. 시험 기록 (여기에 계속 추가)

성공 판정은 사람이 합니다. 프로그램의 `completed: true`는 성공이 아닙니다.

| 번호 | 날짜 | 명령 단계 | 접근·정렬 | 닫기·접촉 | 작업면에서 분리 | 1초 유지 | 결과 폴더 | 메모 |
|---|---|---|---|---|---|---|---|---|
| preview_001 |  | 3 | - | - | - | - | `vla/reports/pen_class_001_real_preview_001` |  |
| short_001 |  | 4 |  |  |  |  | `vla/reports/pen_class_001_real_short_001` |  |
| trial_001 |  | 5 |  |  |  |  | `vla/reports/pen_class_001_real_trial_001` |  |

## 11.5. 실패 기록 (원인별로 정리)

| 날짜 | 어느 단계에서 | 증상 | 확인한 원인 | 다음에 할 일 |
|---|---|---|---|---|
| 2026-12-07 | 가상 시험 | `Training start is outside simulated joint limits` | 시작 `joint3`(1.57~1.69)가 가상 상한 1.5708 초과 | `--start_episode demo_11` 사용 |
| 2026-12-07 | 가상 시험 | 펜 높이 0, 450스텝 모두 속도 제한 | 속도 제한 0.3 rad/s와 가상·실물 영상 차이 | 실물 미리보기로 확인 |
| 2026-12-07 | 실물 3~5단계 | `Execution blocked: Current pose differs from selected training start by >0.10 rad` | 현재 자세가 `demo_11` 시작과 달랐음(joint2 -0.29, joint4 0.28, 그리퍼 닫힘 -0.62) | `vla/check_start.py`로 `OK`가 될 때까지 Leader로 맞춘 뒤 Leader 종료 |
| 2026-12-07 | 실물 4단계 | `FileExistsError: ... pen_class_001_real_short_001` | `--output` 폴더가 이미 있음. 덮어쓰지 않음 | `--output` 이름의 번호를 올림(`_002`) |
| 2026-12-07 | 실물 3단계(미리보기 `trial_004`, 90회) | 12회에서 `Position outside training envelope` | 모델이 그리퍼를 `0.73`까지 열라고 예측. 허용 상한은 `0.70`(시연 최대 0.65 + 0.05). 다른 관절은 모두 범위 안 | 그리퍼 **열림 쪽 상한만** `+0.15` 완화(`vla/real_common.py`). 닫힘(조임) 쪽은 그대로 |

## 11.6. 다음에 시도할 것

1. 미리보기 결과의 `raw_targets_rad`와 `bounded_targets_rad`를 비교해 속도 제한이 얼마나 걸리는지 확인합니다.
2. 접근이 너무 느리면 속도 제한 상한을 올리는 코드 수정을 검토합니다. 안전 검사이므로 올린 값과 이유를 이 문서에 기록합니다.
3. 그리퍼가 풀리면 닫힘 구간의 시연을 보강하거나, 모델 출력에 닫힘 하한을 두는 보정을 검토합니다.
4. 시연을 더 모으고 같은 평가(그래프, 가상 시험, 실물 10회)를 반복합니다. 모두 같은 표에 남깁니다.
