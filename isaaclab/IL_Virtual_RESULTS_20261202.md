# IL_Virtual 실행 결과 — 2026-12-02

**새로 생성한 자동 시연 16/16 성공, 새 BC 모델의 가상 실행 평가 4/4 성공입니다.** 실물에서는 손목 카메라·관절 관측 → 새 모델 추론 → dry-run까지 확인했습니다. 실제 팔의 시작 자세 차이로 이동 명령은 보내지 않았습니다.

## 데이터와 학습

| 항목 | 실제 실행 결과 |
|---|---|
| 데이터셋 | `isaaclab/datasets/IL_Virtual_20261202.hdf5` |
| 입력 시연 | 새로 생성한 룰 기반 시연 16개, 전부 성공, 3,536프레임 |
| 생성 조건 | seed 43, 파지 TCP 높이 9.5mm, XY ±4mm / yaw ±0.04rad |
| 물리 | precision 그리퍼, robust 접촉, 물리 480Hz / 제어 30Hz |
| 분리 | 시연 12개 학습 / 4개 검증 |
| 검증 시연 | demo_15, demo_3, demo_13, demo_14 |
| 모델 | 초기 손목 RGB·관절 위치·속도 → 256프레임 절대 목표각 |
| 학습 | 1,500 epoch, seed 42, 최적 epoch 1,386 |
| 최적 검증 loss | 0.023020884 |
| 체크포인트 | `isaaclab/checkpoints/IL_Virtual_20261202/best.pt` |
| test_only | false |

기구학 시연 생성기는 정답 펜 위치를 사용합니다. 학습된 정책의 평가·실물 추론에서는 정답 펜 위치, IK, 저장된 액션을 입력으로 사용하지 않았습니다. 각 가상 평가의 `action_source=policy`, `plan_predictions=1`을 확인했습니다. 실행 중 시각 재계획은 하지 않습니다.

성공은 펜 전체 최저점이 작업면보다 3cm 이상 높고, 양쪽 손가락 접촉과 수직 속도 조건을 만족한 상태를 0.5초 유지한 경우입니다. 펜을 고정하는 가짜 파지나 무중력 설정을 사용하지 않았습니다.

## 학습된 정책의 물리 실행 평가

| 조건 | 성공 | 최대 펜 최저점 높이 | 접촉 유지 | 최대 측정 충돌체 겹침 |
|---|---|---:|---:|---:|
| 새 home reset, seed 2000, 0회차 | 성공 | 61.538mm | 0.5초 | 0.00630mm |
| 새 home reset, seed 2000, 1회차 | 성공 | 61.027mm | 0.5초 | 0.00437mm |
| 새 home reset, seed 2000, 2회차 | 성공 | 64.100mm | 0.5초 | 0.01397mm |
| 검증 시연 demo_15의 시작 상태 | 성공 | 63.046mm | 0.5초 | 0.00760mm |

PhysX 접촉 separation을 물리 substep마다 읽은 결과입니다. 충돌체 겹침과 시각 메시 교차는 같지 않으며, 접촉이 보고되지 않은 구간을 무관통의 증거로 삼지는 않습니다.

평가 범위는 고정 로봇 시작 자세와 펜 위치의 작은 변화입니다. 4회 성공을 임의 위치·임의 시작 자세·실물에서의 성공률로 해석하지 않습니다. 사람 데이터 실험과는 데이터·시작 자세 등이 달라, 기존 실패의 원인이 데이터 품질 하나였다고 단정할 수는 없습니다.

재현 명령은 [IL_Virtual.md](IL_Virtual.md)에 있습니다. 검증 시작 조건 시험은 아래와 같습니다. 이미 존재하는 report 경로는 새 이름으로 바꿉니다.

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/IL_Virtual_20261202/best.pt \
  --reset_mode demo \
  --demo_dataset isaaclab/datasets/IL_Virtual_20261202.hdf5 \
  --demo_episode demo_15 --episodes 1 --episode_seconds 15 \
  --audit_contacts --viz kit \
  --report isaaclab/reports/IL_Virtual_validation_repeat.json
```

## 실물 배포 점검

실행 중인 `omx_f_follower_ai.launch.py`는 유지했습니다. 도메인 39에서 `/joint_states`의 6개 관절과 속도를 수신했고, `/leader/joint_trajectory`에 Follower의 arm_controller 구독자 1개, 명령 publisher 0개를 확인했습니다.

손목 USB 카메라 `/dev/video0`의 320×240 RGB와 실제 관절 상태로 새 모델을 추론했습니다. 목표각 계획 파일을 생성했지만, 실물 자세와 학습 시연 시작 자세의 최대 차이가 **1.070rad**로 허용값 0.10rad를 넘었습니다. dry-run에서 이 조건을 보고했으며 **실제 로봇 명령 송신은 0회**입니다. 실물 리프트 성공은 아직 검증하지 않았습니다.

실제 캡처 시 command 관절 순서의 자세:

```text
joint1  joint2    joint3   joint4   joint5   gripper_joint_1
0.1657  -1.8638   1.6874   1.2487   0.0046   0.6888 rad
```

학습 시작 자세는 대략 `[0, -0.8, 0.8, 0.7, 0, 0.4]`rad입니다. 모델은 이 차이를 자동으로 해결하지 않습니다. 다음 단계는 작업면·펜 위치·카메라 정렬을 확인하고 기존 TeleOp로 시작 자세를 맞춘 뒤, 송신기를 중지하고 새 관측으로 다시 추론·dry-run하는 것입니다. 실물 영상의 배경과 펜 외형도 가상 학습 영상과 달라, 자세 정렬 후에도 성공은 별도로 확인해야 합니다.

구체적인 실행 명령과 선택적 `--execute` 절차는 [PEN_LIFT_Deploy.md](PEN_LIFT_Deploy.md)에 정리했습니다.

후속 변경으로 `deploy --align_start` 자동 정렬 기능을 추가했습니다. 실제 관절 상태로 정렬 미리보기까지 확인했으며, 위 결과는 실물 이동 전의 기록입니다. 새 기능의 실물 실행 성공을 뜻하지 않습니다.

## 검증과 생성 파일

일반 단위 테스트 40개와 ROS I/O 모의 테스트 4개가 통과했습니다. ROS 테스트는 실제 로봇에 연결하지 않고, dry-run 및 실행 차단 시 publisher를 만들지 않는지 확인합니다. Python 문법, shell 문법, diff 공백 검사도 통과했습니다. 실물 실행 루프의 물리 검증은 포함하지 않습니다.

| 파일 | 내용 |
|---|---|
| `reports/IL_Virtual_20261202_dataset.json` | 시연별 성공·높이·접촉 겹침 |
| `reports/IL_Virtual_20261202_home.json` | 새 초기 위치 3회 평가와 접촉 감사 |
| `reports/IL_Virtual_20261202_validation.json` | 검증 시작 조건 1회 평가 |
| `reports/IL_Virtual_20261202_deploy_dry_run.json` | 실물 이동 미전송 점검 결과 |
| `reports/IL_Virtual_20261202_summary.json` | 학습 지표·체크포인트 지문·평가 요약 |
| `deployments/wrist_model_20261202.npz` | 실제 손목 RGB와 관절 관측 |
| `deployments/plan_model_20261202.json` | 실제 관측으로 추론한 실행 전 계획 |

위 표의 경로는 `isaaclab/` 기준입니다. 데이터셋·체크포인트·reports·deployments는 Git에서 제외됩니다. 캡처 파일과 계획은 점검 시점 자료이며, 실물 실행에는 120초 이내의 새 관측·새 계획이 필요합니다.
