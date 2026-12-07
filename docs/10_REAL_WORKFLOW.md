# 10. 데이터 수집 → VLA 모방학습 → 가상 평가·데이터 증강 → 실물 시연

**목표는 실제 시연을 모아 VLA를 모방학습하고, Isaac에서 평가·데이터 증강·추가 학습을 거쳐 실물에서 확인하는 것입니다.** 단순히 가상 화면을 보고 곧바로 실물로 옮기는 것보다 한 단계가 더 있습니다. 기본 모델과 증강 후 모델의 결과를 비교하고 실물 시험에 사용할 모델을 선택합니다.

현재 실행 명령은 실물 수집 → VLA 모방학습 → Isaac 평가 → 실물 시험까지 제공합니다. **증강 데이터를 적용한 VLA 추가 학습은 아직 연결하지 않았습니다.** 10.6.1~10.6.3에서 이 추가 단계의 데이터와 구현 범위를 구분합니다. `lesson`은 설치·변환·2-step 학습·Isaac 연결 시험입니다. 기존 CNN용 `isaaclab/run.sh deploy`는 이 VLA 경로에 사용하지 않습니다.

실물 제어는 기존 ROS Follower를 재사용합니다. LeRobot은 데이터와 모델을 담당하고, 이 저장소의 ROS 어댑터가 관절 명령을 전달합니다. LeIsaac OMX 포팅이나 GR00T 설치가 필요한 절차는 아닙니다. uv·별도 가상환경도 사용하지 않습니다.

| 순서 | 직접 하는 일 | 다음으로 넘어갈 때 확인할 것 |
|---|---|---|
| 1. 수집 | Leader로 펜 접근 → 닫기 → 들기 → 유지 | 영상·관절·실제 목표각이 저장되고, 사람이 성공을 확인 |
| 2. VLA 모방학습 | 성공 에피소드의 80%로 미세조정, 20%로 검증 | 증강 전 기준 모델과 학습·검증 기록 생성 |
| 3. 가상 평가 | 기준 모델을 Isaac의 영상·관절로 실행 | 시작 자세, 동작, 리프트 결과, 제한 적용량 확인 |
| 4. 증강·추가 학습 | 학습 영상 변화 또는 새 가상 성공 시연으로 학습 보강 | 추가 구현 단계. 증강 후 모델을 동일한 미사용 조건에서 비교 |
| 5. 실물 시연 | 선택한 모델을 실제 영상으로 관측 시험 후, 짧게 실행 | 다른 제어기 없음, 예측 검사 통과, 사람이 실물 성공 판정 |

**현재 상태:** 2026-12-03에 추가한 실물 VLA 어댑터는 격리된 ROS 도메인의 합성 영상·관절·Follower로 시험했습니다. 실제 로봇으로 VLA 리프트를 검증한 상태는 아닙니다. 기존 3개 성공 시연과 2-step 모델은 실물 파지 성능을 평가할 자료로 사용하지 않습니다.

## 10.1. 호스트 준비

호스트는 일반 Ubuntu 터미널입니다. Docker 터미널과 구분합니다.

```bash
cd ~/open_manipulator
export ROS_DOMAIN_ID=39
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
./vla/setup.sh
```

이하 `pen_class_001`은 이번에 새로 만들 데이터·모델 이름입니다. 이미 있으면 모든 명령에서 `pen_class_002`처럼 같은 새 이름으로 바꿉니다. 기존 파일을 덮어쓰지 않습니다.

## 10.2. 수집용 Leader·Follower·카메라 켜기

**Docker 터미널 A — Follower:** 이미 실행 중이면 유지하고 중복 실행하지 않습니다.

```bash
cd ~/open_manipulator
./docker/container.sh enter
ros2 launch open_manipulator_bringup omx_f_follower_ai.launch.py
```

**Docker 터미널 B — Leader:** 나중에 Leader만 종료할 수 있도록 별도 터미널에서 실행합니다.

```bash
cd ~/open_manipulator
./docker/container.sh enter
ros2 launch open_manipulator_bringup omx_l_leader_ai.launch.py
```

통합 `omx_ai.launch.py`가 이미 실행 중이라면 두 launch를 추가로 실행하지 않습니다. 실물 정책 시험으로 전환할 때는 통합 launch를 종료하고 Follower만 다시 켭니다.

**호스트 터미널 C — 실제 손목 카메라와 Isaac 표시:**

```bash
cd ~/open_manipulator
./isaaclab/run.sh deploy-view --kit --camera /dev/video0
```

위·앞·전경의 로봇은 **실제 `/joint_states`를 따라 표시**합니다. 손목 칸은 실제 USB 카메라 영상입니다. 이것은 학습 정책이 가상 펜을 집는 시험 화면과 다릅니다. GPU 메모리가 부족하면 `--kit`을 빼 RViz를 사용하거나, `--no_rviz`로 카메라 토픽만 켭니다.

**새 호스트 터미널 D — 연결 확인:**

```bash
cd ~/open_manipulator
./isaaclab/run.sh record-real --check_seconds 3
```

`ready: true`, 영상·관절·명령 나이 0.2초 이하를 확인합니다. 아직 수집 단계이므로 **Leader 명령 송신기가 하나 있어야** 합니다. 카메라는 터미널 C가 열고, 수집기는 `/wrist_camera/image_raw`를 구독합니다. 다른 프로그램으로 `/dev/video0`을 동시에 열지 않습니다.

## 10.3. 실제 시연 저장하기

터미널 D에서 실행합니다.

```bash
./isaaclab/run.sh record-real \
  --output isaaclab/datasets/pen_class_001 \
  --camera_id omx_wrist_video0 \
  --task_instruction "Pick up the pen and hold it above the table."
```

카메라 창에 포커스를 두고 다음 동작을 반복합니다.

1. 펜을 작업면에 놓고 로봇을 매번 같은 시작 자세로 맞춥니다. 시작 자세·펜 위치를 사진으로 남겨 두면 재현하기 쉽습니다.
2. `r`을 누릅니다.
3. Leader로 접근 → 손가락 닫기 → 들어 올리기를 시연합니다.
4. 펜이 작업면에서 분리된 채 약 1초 유지되는지 눈으로 확인합니다.
5. 성공이면 `s`, 떨어지거나 못 잡았으면 `f`로 저장합니다. 잘못 시작했으면 `d`로 버립니다.
6. 녹화가 끝난 뒤 로봇과 펜을 시작 상태로 되돌립니다. 복귀 구간은 시연에 포함하지 않습니다.

종료는 `q`입니다. `INVALID`로 표시된 에피소드는 성공으로 쓰지 않습니다. 처음부터 펜을 든 상태, 손가락만 닫는 장면, 들다가 떨어진 장면도 성공 시연으로 쓰지 않습니다.

처음 5~10회로 저장 방식을 익힌 뒤 성공 시연 약 50개를 시작 목표로 잡습니다. 먼저 조건을 고정하고, 익숙해진 뒤 펜의 몇 가지 위치·방향마다 여러 번 성공 시연을 모읍니다. 약 50회는 [사용 중인 LeRobot 0.4.4의 SmolVLA 가이드](https://huggingface.co/docs/lerobot/v0.4.4/smolvla)가 제시하는 출발점이며 성공 보장 수량은 아닙니다.

저장 경로는 다음 형태입니다.

```text
isaaclab/datasets/pen_class_001/episode_날짜시각.npz
```

## 10.4. 영상 검토 → 학습 데이터 만들기

파일 목록을 봅니다.

```bash
ls isaaclab/datasets/pen_class_001/episode_*.npz
```

목록에서 실제 파일명을 골라 아래 경로를 바꿉니다.

```bash
./isaaclab/run.sh record-real --review \
  isaaclab/datasets/pen_class_001/episode_실제파일명.npz
```

Space는 일시정지, `r`은 처음부터, `q`는 종료입니다. 이 재생은 저장 영상 확인이며 로봇을 움직이지 않습니다. 성공으로 잘못 저장한 파일은 입력 폴더 밖에 보관하고 다시 시연합니다.

```bash
./isaaclab/run.sh pack-real \
  --input isaaclab/datasets/pen_class_001 \
  --output isaaclab/datasets/pen_class_001.hdf5

./isaaclab/run.sh inspect --dataset isaaclab/datasets/pen_class_001.hdf5

./vla/run.sh convert \
  --dataset isaaclab/datasets/pen_class_001.hdf5 \
  --validation_fraction 0.20 --seed 42 \
  --output vla/datasets/pen_class_001
```

유효한 성공 시연만 학습·검증으로 선택합니다. 실패 시연은 원본에 보존하되 현재 지도학습의 정답 동작으로 넣지 않습니다. 같은 시연의 프레임을 두 분리에 섞지 않으며, 정규화 통계는 학습 분리로만 만듭니다.

```bash
python3 -m json.tool vla/datasets/pen_class_001/omx_manifest.json
```

`observation_domain: real`, `action_units: rad`, `splits.train`, `splits.validation`을 확인합니다. 성공 50회라면 학습 40회·검증 10회입니다. 실제 개수는 manifest에 표시됩니다.

## 10.5. SmolVLA 미세조정하기

수집을 마쳤다면 Leader와 카메라/Isaac 표시 창을 종료해도 됩니다. 학습에는 저장 데이터만 필요합니다. Kit와 학습이 같은 GPU를 사용하므로 학습 중에는 표시 창을 닫아 두는 편이 좋습니다.

```bash
./vla/run.sh train \
  --bundle vla/datasets/pen_class_001 \
  --output vla/checkpoints/pen_class_001 \
  --steps 20000 --batch_size 4 \
  --validate_every 1000 --seed 42
```

**여기에는 `--pipeline_test`를 넣지 않습니다.** 전체 검증 분리로 평가하며, 검증 손실이 가장 낮은 모델을 `best/`에 저장합니다. 실행 시간은 데이터 수와 GPU에 따라 달라지며 앞 장의 약 2분 연결 시험과 다릅니다. 메모리가 부족하면 새 출력 폴더로 다시 시작하며 `--batch_size 2`를 사용합니다.

```bash
tail -n 5 vla/checkpoints/pen_class_001/metrics.jsonl
python3 -m json.tool vla/checkpoints/pen_class_001/best/omx_policy.json
```

`test_only: false`, `step`, 학습·검증 에피소드 목록을 확인합니다. 이 표시는 연결 시험 모델인지 구분하는 정보입니다. 학습 손실이 내려가거나 일정 스텝을 넘겼다고 파지 성능이 인증되는 것은 아닙니다.

## 10.6. 같은 모델로 Isaac 가상 시연하기

```bash
./vla/run.sh sim \
  --bundle vla/datasets/pen_class_001 \
  --checkpoint vla/checkpoints/pen_class_001/best \
  --training_start \
  --max_steps 450 --replan_steps 5 --viz kit \
  --report vla/reports/pen_class_001_sim.json
```

처음 학습 시연의 관절 자세로 가상 로봇을 초기화합니다. 이후 가상 손목 RGB·현재 관절·작업 지시를 입력하고, 5스텝마다 새 행동을 예측합니다. 450스텝은 30Hz 자료에서 물리 시간 약 15초이며 실제 대기 시간에는 추론 시간이 추가됩니다. 끝나면 Kit가 닫힙니다.

```bash
python3 -m json.tool vla/reports/pen_class_001_sim.json
```

확인할 항목은 다음과 같습니다.

| 항목 | 읽는 방법 |
|---|---|
| `checkpoint` | 방금 학습한 `pen_class_001/best`인지 확인 |
| `start_episode`, `reference_start` | 실제로 학습한 시작 자세인지 확인 |
| `simulated_lift_success` | 가상 환경에서 측정한 들기·유지 결과 |
| `bounded_action_steps` | 속도·관절 제한이 적용된 스텝 수. 계속 제한되면 원본 출력 검토 필요 |
| `domain_shift` | 실물 영상으로 학습했지만 가상 영상으로 시험했으므로 `true` |
| `robot_commands_sent` | `false`. 이 명령은 실물에 보내지 않음 |

**실물 학습 모델의 가상 시연은 동작과 연결 확인입니다.** 가상과 실물은 영상·접촉·카메라 보정이 다릅니다. 가상 성공으로 실물 성공을 대신하지 않고, 가상 실패만으로 실물 실패를 확정하지도 않습니다. 제한 때문에 거의 움직이지 않거나 팔이 급히 꺾이는 등 이상이 보이면 학습·데이터를 먼저 점검합니다. 실제 환경 성능은 아래의 실제 영상 기반 시험으로 확인합니다.

### 10.6.1. 증강을 어디에 적용하나요?

목표 흐름은 다음과 같습니다.

```text
실제 시연 수집 → 성공 시연 검토 → 학습/검증/최종 평가용 조건 분리
    → VLA 모방학습으로 기준 모델 생성
    → Isaac에서 조건을 바꾸며 평가
    → 학습 영상 증강 / 새로운 가상 성공 시연 생성
    → 추가 학습 → 기준 모델과 같은 미사용 조건으로 재평가
    → 실제 영상 추론 시험 → 짧은 실물 실행 → 실물 반복 평가
```

증강은 데이터의 종류에 따라 다르게 처리합니다.

| 종류 | 바꾸는 것 | 정답 행동 처리 | 현재 VLA 경로 |
|---|---|---|---|
| 영상 증강 | 밝기·대비·색감·가벼운 센서 잡음 | 장면의 위치 관계를 유지하면 기존 행동을 사용 | 아직 학습 옵션으로 연결하지 않음 |
| 가상 영상 생성 | 조명·배경·재질 등을 바꿔 새 RGB 렌더링 | 같은 궤적이 여전히 유효하고 성공하는지 확인 | 자동 생성·VLA 학습 연결 없음 |
| 가상 동작 시연 생성 | 펜 위치·방향·접촉 조건 변화 | 새 조건에 맞는 행동을 만들고 파지·리프트 성공 검증 | 시연 생성기를 증강 VLA 학습과 연결하고 출처·혼합 비율을 관리하는 작업 필요 |

LeRobot은 학습 데이터 로딩 시 영상 변환을 지원합니다. 이 저장소의 기존 CNN 학습에는 영상 증강이 있지만, `vla/train_smolvla.py`에는 아직 연결하지 않았습니다. [LeRobot 0.4.4 영상 증강 문서](https://huggingface.co/docs/lerobot/v0.4.4/lerobot-dataset-v3)

펜 위치를 바꾼 뒤 원래 관절 궤적을 그대로 복사하는 것만으로는 올바른 새 시연을 만들 수 없습니다. 새 펜 위치를 향하도록 동작을 재생성하고 성공을 확인해야 합니다. Isaac의 시연 생성 기능도 물체를 기준으로 동작을 변환하고, 성공한 후보를 저장하는 과정을 사용합니다. 이 저장소의 OMX에 해당 기능을 포팅한 것은 아닙니다. [Isaac 시연 생성 설명](https://isaac-sim.github.io/IsaacLab/main/source/features/imitation-learning/teleop_imitation.html)

### 10.6.2. 어떤 데이터를 추가 학습에 넣나요?

학습 분리의 원본 시연에서만 증강본을 만듭니다. 같은 시연의 원본이 검증에 있고 그 증강본이 학습에 들어가면 안 됩니다. 검증 영상에는 학습용 무작위 변환을 적용하지 않습니다. 마지막 실물 평가는 학습·모델 선택에 쓰지 않은 반복 실행으로 수행합니다.

가상에서 현재 정책이 움직인 기록을 저장했다고 모두 올바른 모방학습 정답이 되는 것은 아닙니다. 실패한 궤적을 그대로 정답으로 재학습하지 않습니다. 성공 판정, 물체 위치·카메라·관절 설정, 생성 방식과 원본 시연 출처를 남기고 선별합니다. 실패 상황에서 전문가가 교정해 성공한 시연은 별도로 수집할 수 있습니다.

실물·가상 자료를 함께 쓰려면 영상 해상도, 카메라 좌표계·보정, 관절 순서·단위, 그리퍼 매핑과 샘플 주기를 맞춰야 합니다. 자료 비율과 정규화 통계도 명시해야 합니다. 현재 변환기는 실물·가상 자료를 분리하고, 체크포인트는 특정 bundle의 정규화에 묶여 있으므로 두 폴더를 합치는 것만으로 혼합 학습할 수 없습니다.

### 10.6.3. 이번 문서에서 바로 실행할 수 있는 범위

10.5는 증강 전 기준 모델을 만드는 명령이고, 10.6은 그 모델의 가상 평가입니다. 이후 10.7~10.8은 이 기준 모델의 실물 연결·동작 시험입니다. **이 순서를 실행했다고 증강 후 모델을 배포했다고 기록하지 않습니다.**

전체 목표를 완성하려면 VLA 학습에 영상 증강을 연결하고, 같은 정규화를 유지한 추가 학습을 지원해야 합니다. 가상 동작까지 늘릴 경우에는 성공 시연 생성·선별과 출처를 보존하는 혼합 학습도 필요합니다. 증강 전후 모델을 같은 평가 조건으로 비교한 뒤, 선택한 모델로 10.6의 가상 보고서를 새로 만들고 10.7~10.8을 진행합니다. 실물에 넣는 체크포인트와 가상 보고서는 반드시 같은 모델의 것이어야 합니다.

## 10.7. 실물 시작 자세와 실제 영상으로 추론 확인하기

**Follower는 켜 두고, 호스트에서 카메라/표시 창을 다시 실행합니다.**

```bash
./isaaclab/run.sh deploy-view --kit --camera /dev/video0
```

별도 호스트 터미널에서 시작 자세를 출력합니다. 이 명령은 모델을 읽어 추론하거나 ROS에 연결하지 않습니다.

```bash
./vla/run.sh real \
  --bundle vla/datasets/pen_class_001 \
  --checkpoint vla/checkpoints/pen_class_001/best \
  --show_start
```

`Start episode`와 `Training start [rad]`가 나옵니다. 관절 순서는 `joint1, joint2, joint3, joint4, joint5, gripper_joint_1`입니다. 수집 때의 시작 자세와 펜 위치로 맞춥니다. Leader를 쓰려면 잠시 켜서 맞춘 뒤 **Leader 터미널만 Ctrl+C로 종료**합니다. 이후 Follower·카메라는 유지합니다. 이번 VLA 실행기는 초기 자세로 자동 이동하지 않습니다.

```bash
./vla/run.sh real \
  --bundle vla/datasets/pen_class_001 \
  --checkpoint vla/checkpoints/pen_class_001/best \
  --max_steps 30 --seconds 15 \
  --output vla/reports/pen_class_001_real_preview
```

실제 영상·관절로 5개씩 최대 6회 재추론합니다. `execute=False`이며 명령 송신기를 만들지 않습니다. **미리보기에서는 로봇이 움직이지 않는 것이 정상입니다.** 화면은 터미널 C에서 계속 볼 수 있습니다.

```bash
python3 -m json.tool vla/reports/pen_class_001_real_preview/report.json
```

`mode: observe_only`, `commands_sent: 0`, `robot_commands_sent: false`와 각 `cycles[].blockers`를 확인합니다. 목표각은 `raw_targets_rad`, 속도를 제한한 목표각은 `bounded_targets_rad`입니다. 시작 자세 차이, 다른 명령 송신기, 학습 범위를 벗어난 출력이 표시되면 원인을 먼저 해결합니다. 범위를 넓혀 출력을 강제로 통과시키지 않습니다.

한 번 더 시험할 때는 `--output`을 `..._preview_002`처럼 새 이름으로 바꿉니다. 단순히 반복할 때마다 같은 폴더를 덮어쓰지 않습니다.

## 10.8. 짧은 실물 실행 → 전체 동작 시험

먼저 팔 주변을 비우고, 즉시 멈출 수 있는 상태에서 짧게 실행합니다. 아래 명령은 **실제 로봇을 움직입니다.** Leader는 종료하고 Follower와 카메라만 유지합니다.

```bash
./vla/run.sh real \
  --bundle vla/datasets/pen_class_001 \
  --checkpoint vla/checkpoints/pen_class_001/best \
  --sim_report vla/reports/pen_class_001_sim.json \
  --max_steps 30 --seconds 10 \
  --speed 0.15 --gripper_speed 0.10 \
  --output vla/reports/pen_class_001_real_short --execute
```

최대 30개 목표를 짧게 보냅니다. 연결·추종과 초기 접근을 확인하는 단계이므로 이 실행만으로 펜을 끝까지 들 것으로 기대하지 않습니다. 같은 체크포인트와 같은 시작 시연을 사용한 Isaac 보고서가 있어야 실행할 수 있습니다. 보고서 확인은 가상 실행을 거쳤는지 보는 검사이며 성공 인증은 아닙니다.

문제가 없으면 로봇과 펜을 시작 상태로 되돌린 뒤 동작 길이를 늘립니다. 복귀를 Leader로 했다면 다시 Leader를 종료합니다.

```bash
./vla/run.sh real \
  --bundle vla/datasets/pen_class_001 \
  --checkpoint vla/checkpoints/pen_class_001/best \
  --sim_report vla/reports/pen_class_001_sim.json \
  --max_steps 450 --seconds 30 \
  --speed 0.15 --gripper_speed 0.10 \
  --output vla/reports/pen_class_001_real_trial_001 --execute
```

새 실제 RGB·관절로 예측한 구간 중 최대 5개만 실행하고 다시 관측합니다. 추론 중에는 마지막 짧은 목표에서 기다립니다. 현재는 동기식이므로 450개 목표 전부를 일정한 실시간 30Hz로 보내는 구현은 아니며, `--seconds`에 먼저 도달하면 목표 수가 더 적을 수 있습니다.

Ctrl+C, 오래된 영상·관절, 추종 오차, 다른 명령 송신기 출현 시 추가 목표를 중단합니다. 홈 이동이나 그리퍼 열기는 자동으로 보내지 않습니다. 장치 전원·토크를 끄는 비상정지는 이 프로그램과 별도로 준비합니다. 현재 어댑터는 관절 속도·시연 범위 검사를 수행하며 장애물 충돌 계획이나 접촉 힘 제어를 수행하지 않습니다.

## 10.9. 실물 성공을 어떻게 확인하나요?

`completed: true`는 정해진 관측·명령 처리가 끝났다는 뜻입니다. **실물 펜을 들었는지는 사람이 확인합니다.** 실행 파일은 `physical_success_verified: false`를 유지합니다. 물체 검출 박스나 펜 이름 라벨이 저절로 생기지도 않습니다.

카메라 화면과 직접 관찰을 함께 보며 다음 결과를 기록합니다.

| 시험 | 접근·정렬 | 닫기·접촉 | 작업면에서 분리 | 약 1초 유지 | 실패 메모 |
|---|---|---|---|---|---|
| trial_001 |  |  |  |  |  |
| trial_002 |  |  |  |  |  |

교육 시연 전에는 학습 때 쓰지 않은 반복 실행을 여러 번 평가하고, 성공 횟수/전체 횟수와 조건을 함께 적습니다. 닫힘이 부족하거나 미끄러지는 경우 해당 구간이 분명히 담긴 **새 성공 시연**을 보강합니다. 중간 실패·복구도 배우게 하려면 복구 후 성공한 시연을 별도 수집하고 데이터 구성부터 다시 검토합니다. 지금 코드가 실패 시연을 자동으로 강화학습하는 것은 아닙니다.

## 10.10. 멈췄을 때 확인할 것

| 메시지/상태 | 조치 |
|---|---|
| `Physical execution refuses ... connection-test` | `lesson`의 2-step 모델입니다. 10.3~10.5에서 새 데이터로 학습합니다. |
| `Expected a matching real-data ... checkpoint` | 학습 bundle과 `best/`를 한 쌍으로 지정합니다. 가상 데이터 모델은 이 실물 경로에서 거절합니다. |
| `Choose --start_episode ...` | 검증 시연을 시작 참조로 골랐습니다. 생략하면 첫 학습 시연을 고릅니다. |
| `Match ... start` / 시작 차이 `>0.10 rad` | 수집 당시 자세로 맞추고 정지한 뒤 Leader를 종료합니다. |
| `Another publisher` | Leader·다른 정책 노드를 종료합니다. Follower는 유지합니다. |
| `Expected exactly one ... subscriber` | Follower 실행과 토픽을 확인하고 수집기 등 추가 구독기를 종료합니다. |
| `feedback stale` | 카메라·관절 토픽, 주기, ROS 도메인·RMW를 확인합니다. |
| `outside training envelope` | `prediction_*.json`의 실제 상태와 원본 예측을 봅니다. 시작 조건·학습·데이터를 점검합니다. |
| `observation older than 0.75 s` / 추론 시간 초과 | GPU 부하를 줄이거나 RViz/카메라 전용 표시를 사용합니다. |
| 가상에서는 움직이고 실물 미리보기에서는 안 움직임 | 미리보기는 명령 0건이 정상입니다. 10.8의 명시적 `--execute`가 동작 단계입니다. |
| 실물은 움직이지만 펜을 못 듦 | `completed`와 파지 성공을 구분하고 위치·닫기·미끄러짐 중 실패 구간을 찾아 새 시연을 수집합니다. |

실물 실행 중 오류가 나면 같은 상태에서 재실행하지 말고 로봇·펜을 확인하고 시작 상태로 되돌립니다. 새 보고서 폴더를 사용합니다.

## 10.11. 이 PC에서 확인한 범위

2026-12-03 검증에서는 실제 로봇 명령을 보내지 않았습니다.

- 원본 학습 parquet에서 시작 자세·관절 범위를 읽는 기능을 실제 bundle로 확인했습니다.
- 기존 2-step 모델에 `--execute`를 요청하면 ROS 연결 전에 거절되는 것을 확인했습니다.
- 격리된 ROS 도메인 190의 합성 카메라·관절 입력으로 실제 SmolVLA를 2회 추론했고 명령은 0건이었습니다. 이것을 실제 USB 영상 시험이라고 표시하지 않습니다.
- 합성 Follower로 짧은 목표 실행·속도 제한, 중복 제어기 차단, 오래된 원본 타임스탬프 거절, 관측 재사용·기간 만료 거절, 추론 대기 중 피드백 중단 시 종료를 시험했습니다.

2026-12-07에 성공 시연 46개 수집과 20,000-step 학습(`pen_class_001`)을 마쳤습니다. 실제 VLA 파지는 아직 확인하지 못했습니다([11장](11_REAL_DEPLOY_TRIAL.md)). 증강 데이터 기반 VLA 추가 학습과 실물·가상 혼합 학습도 구현·검증하지 않았습니다. 이 문서의 실행 절차와 10.6.1~10.6.3의 추가 구현 단계를 구분합니다.
