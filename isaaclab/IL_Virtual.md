# IL_Virtual — 룰 기반 가상 시연으로 펜 리프트 학습

이 실험은 사람 TeleOp 데이터 `pen_teleop_001`과 분리합니다. 기구학 생성기가 펜의 실제 위치를 읽어 접근 → 하강 → 닫기 → 들어 올리기를 수행하고, 물리 접촉과 리프트 성공이 확인된 시연만 BC 학습에 사용합니다. 펜을 로봇에 붙이거나 중력을 끄지 않습니다.

2026-12-02 실제 실행 결과: **새 자동 시연 16/16 성공, 새 모델 가상 평가 4/4 성공**입니다. 자세한 측정값과 실물 dry-run 결과는 [IL_Virtual_RESULTS_20261202.md](IL_Virtual_RESULTS_20261202.md)에 있습니다.

생성기에는 정답 펜 위치가 필요하지만, 학습된 모델의 입력은 **초기 손목 RGB와 관절 위치·속도**입니다. 이번 기준 모델은 초기 관측에서 전체 동작을 한 번에 예측합니다. 실행 중 영상으로 재계획하거나 미끄러진 펜을 다시 잡는 기능은 없습니다.

모든 명령은 호스트 `~/open_manipulator`에서 실행합니다. 설치된 `~/isaacsim`과 `~/IsaacLab`을 사용하며 uv나 별도 가상환경은 사용하지 않습니다. 아래 출력 경로가 이미 있으면 새 이름으로 변경합니다.

## 1. 시연 생성

```bash
cd ~/open_manipulator
./isaaclab/run.sh expert \
  --dataset isaaclab/datasets/IL_Virtual_20261202.hdf5 \
  --episodes 16 --grasp_z 0.0095 \
  --gripper_profile precision --contact_profile robust \
  --position_jitter 0.004 --yaw_jitter 0.04 --seed 43 \
  --audit_contacts --viz none
```

제어 30Hz, 물리 480Hz, 손목 RGB 320×240입니다. 펜 중심은 로봇 베이스 기준 `(0.24, 0)m` 주변 XY ±4mm, yaw ±0.04rad로 바뀝니다. 로봇은 매번 같은 시작 자세를 사용합니다. 바닥에 약간 닿는 것을 허용하되, 성공하려면 펜 **전체의 최저점**이 작업면보다 3cm 이상 높고 양쪽 손가락에 접촉력이 있으며, 수직 속도 조건을 만족한 상태를 0.5초 유지해야 합니다.

## 2. 모방학습

```bash
./isaaclab/run.sh train \
  --dataset isaaclab/datasets/IL_Virtual_20261202.hdf5 \
  --allow_scripted_data \
  --policy chunk --chunk_size 256 --execute_steps 256 \
  --episode_start_only --history 3 --image_size 128 \
  --epochs 1500 --batch_size 16 --validation_fraction 0.25 --seed 42 \
  --joint_noise_std 0.003 --velocity_noise_std 0.01 --cache_images \
  --output isaaclab/checkpoints/IL_Virtual_20261202
```

`--allow_scripted_data`는 성공 판정이 확인된 자동 시연을 허용합니다. `--allow_test_data`는 사용하지 않습니다. 시연 전체를 기준으로 학습/검증을 나누므로 같은 시연의 프레임이 양쪽에 섞이지 않습니다. 256프레임보다 긴 시연이 선택되면 chunk_size와 execute_steps를 함께 늘려야 합니다.

## 3. 새 위치에서 정책 실행

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/IL_Virtual_20261202/best.pt \
  --episodes 3 --episode_seconds 15 --seed 2000 \
  --audit_contacts --viz kit \
  --report isaaclab/reports/IL_Virtual_20261202_home.json
```

보고서가 이미 있으면 경로를 바꿉니다. 자동 시연의 성공률과 학습된 정책의 성공률을 각각 확인해야 합니다. 작은 위치 변화와 고정 시작 자세에서의 성공을 임의 위치의 펜 탐지 성능으로 해석하지 않습니다.

실제 실행 결과는 [IL_Virtual_RESULTS_20261202.md](IL_Virtual_RESULTS_20261202.md)에 기록합니다. 실물 카메라·Follower 연결은 [PEN_LIFT_Deploy.md](PEN_LIFT_Deploy.md), 후속 강화학습은 [PEN_LIFT_RL.md](PEN_LIFT_RL.md)를 참고하세요.
