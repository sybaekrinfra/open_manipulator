# PEN LIFT — 모방학습에서 시각 보정 강화학습으로

작성 기준: 2026-12-02. 실제 사람이 수집한 `pen_teleop_001.hdf5`와 `pen_teleop_001/best.pt`에서 이어갑니다. TeleOp 수집·BC 학습은 [PEN_LIFT_IL.md](PEN_LIFT_IL.md)를 참고합니다.

## 1. 현재 결과와 이번 구현의 범위

현재 파일에는 성공 시연이 4개이며 학습 3개 / 검증 1개로 나뉩니다. 시연 길이는 79·131·209·232프레임이고 시작 관절 자세도 서로 다릅니다. BC의 best는 epoch 79, 검증 loss 약 0.40549입니다. 이 수치로 리프트 성공률을 판단할 수는 없습니다. 적은 시연에서 시작 자세와 동작 시간이 달라 전체 경로를 평균 내는 것이 실패 원인 중 하나일 수 있습니다.

이번에는 **기존 BC는 고정하고 실행 중 보정 목표각을 PPO로 학습**합니다. BC의 CNN 인코더도 고정합니다. BC 신경망 자체의 가중치를 PPO로 미세조정하는 구성과는 다릅니다.

```text
초기 손목 RGB + 초기 관절 상태 → 기존 BC → 기본 목표각 시퀀스
현재 손목 RGB 이력 + 관절 상태 + 기본 목표각 + 이전 보정 + 진행률
    → PPO actor → 제한된 보정각
기본 목표각 + 보정각 → 관절 범위·목표 변화율 제한 → 가상 Follower
    → 접근·접촉·리프트 보상 → PPO 업데이트
```

Actor는 카메라와 로봇 상태만 사용합니다. Critic에는 학습을 돕기 위해 시뮬레이터의 펜 위치·속도·접촉 힘도 제공합니다. 평가 시 Actor가 명령을 결정하는 경로에는 펜 정답 상태가 들어가지 않습니다. 보상과 성공 판정에는 물리 상태를 사용합니다.

방법의 배경은 [Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201)과 [PPO](https://arxiv.org/abs/1707.06347)입니다. 이 저장소의 구현은 PyTorch 기반 단일 장면 PPO이며, 논문의 실험 결과를 재현했다는 의미는 아닙니다. RSL-RL / LeRobot 설치 없이 기존 `~/isaacsim`, `~/IsaacLab` 환경에서 실행합니다. uv·conda를 사용하지 않습니다.

**RL을 연결했다고 파지가 해결된 것은 아닙니다.** 보정 범위 안에서 탐색할 기회를 주는 단계입니다. BC가 펜에서 멀리 벗어난 경로를 내면 시작 자세 통일과 시연 추가가 여전히 필요합니다. 자동 시연 모델의 과거 4/4 성공을 이 사람 시연 모델이나 새 RL 모델의 성능으로 사용하지 않습니다.

## 2. 실행 전 준비

모든 명령은 호스트에서 실행합니다. Docker bringup·Leader·ROS relay는 RL 학습과 평가에 필요하지 않습니다. record / 다른 Isaac Sim 프로세스를 종료하고 GPU 메모리를 확보합니다.

```bash
cd ~/open_manipulator
ls -lh isaaclab/checkpoints/pen_teleop_001/best.pt
ls -lh isaaclab/datasets/pen_teleop_001.hdf5
./isaaclab/run.sh rl --help
```

BC 옆의 `config.json`에서 학습·검증 시연 목록을 읽습니다. 학습 초기화에는 **학습 시연의 initial_state만** 사용하며 저장 정답 액션을 제어 입력으로 쓰지 않습니다. 검증 시연의 시작 상태는 학습 초기화에 사용하지 않습니다.

로봇·펜 자산 지문과 BC 당시의 480Hz 물리, 30Hz 제어, precision 그리퍼 설정을 복원합니다. 자산을 바꿨다면 수집·BC와의 호환성을 먼저 확인합니다.

## 3. 고정 물리 조건에서 첫 학습

먼저 위치 범위와 물리는 BC 조건 그대로 두고 보정 학습이 진행되는지 확인합니다. 출력 폴더가 이미 있으면 새 이름으로 바꿉니다.

```bash
cd ~/open_manipulator
./isaaclab/run.sh rl \
  --bc_checkpoint isaaclab/checkpoints/pen_teleop_001/best.pt \
  --output isaaclab/checkpoints/pen_rl_001 \
  --iterations 200 --rollout_steps 256 --ppo_epochs 4 --batch_size 64 \
  --reset_mode mixed --episode_seconds 15 \
  --eval_interval 20 --eval_episodes 3 --eval_seed 1000 \
  --no-randomize_physics --seed 44 --viz none
```

`--viz none`은 창만 숨기며 학습용 RGB 렌더링은 유지합니다. 화면을 보려면 `--viz kit`로 바꿉니다. 단일 장면에서 51200 제어 스텝을 수집하는 설정이며 추가로 초기·주기 평가가 실행됩니다. 200회가 성공을 보장하는 횟수는 아닙니다.

`mixed`는 매 에피소드에서 home 또는 학습 시연 시작 상태를 각각 50% 확률로 선택합니다. 시작 자세 차이가 큰 현재 데이터에 대한 연결 단계입니다. 시연 시작에서만 성공해도 실물의 임의 시작 자세에서 성공하는 것은 아닙니다. home만 학습하려면 `--reset_mode home`을 선택합니다.

처음 Actor의 결정적 평균 보정은 0이므로 BC 목표를 유지합니다. 학습 중에는 확률적 탐색을 하며, PPO로 보정 정책을 갱신합니다. 기본 보정 한계는 아래와 같습니다.

| 관절 | 최대 절대 보정 [rad] |
|---|---:|
| joint1 | 0.25 |
| joint2 / joint3 / joint4 | 0.35 |
| joint5 | 0.25 |
| gripper_joint_1 | 0.35 |

필요하면 `--residual_scale 0.25 0.35 0.35 0.35 0.25 0.35`로 명시합니다. 이 값은 **BC 목표에 더하는 각도 범위**이며 매 스텝 누적하는 각도가 아닙니다. 팔 목표 변화율은 4.8rad/s, 그리퍼는 기록된 프로파일의 속도(precision은 0.8rad/s)로 제한하고 물리 토크·속도 한계도 적용합니다. 이 비교 경로의 BC 단독에도 같은 제한을 적용합니다. 실물의 허용 범위를 설정하는 옵션으로 취급하지 않습니다.

## 4. 흔들림·미끄러짐 조건으로 이어서 학습

첫 학습의 `last.pt`에서 PPO·optimizer 상태를 불러와 물리 변동을 추가합니다. 새 출력 폴더를 사용합니다.

```bash
cd ~/open_manipulator
./isaaclab/run.sh rl \
  --checkpoint isaaclab/checkpoints/pen_rl_001/last.pt \
  --output isaaclab/checkpoints/pen_rl_002_robust \
  --iterations 200 --rollout_steps 256 \
  --randomize_physics --seed 45 \
  --eval_interval 20 --eval_episodes 3 --eval_seed 1100 --viz none
```

재개 시 BC·보정 모델·optimizer를 복원합니다. 물리 장면과 난수 스트림을 중단 직전 프레임 그대로 복원하는 기능은 아니며 새 에피소드에서 이어갑니다. `--iterations`는 추가 업데이트 횟수입니다. 학습률은 명시한 값 또는 기본 0.0003을 적용합니다.

`--randomize_physics`는 에피소드마다 다음을 바꿉니다. 값은 실물 측정치가 아닌 초기 시험 범위입니다.

| 항목 | 변화 범위 |
|---|---|
| 펜 질량·관성 | 원래 값의 0.8~1.2배, 질량과 관성을 함께 변경 |
| 로봇 stiffness / damping | 각 관절의 원래 값 × 0.75~1.25; 종동축 0 gain은 유지 |
| 로봇·펜 정지 / 동마찰 | 16개 유한 조합에서 0.35~0.90 / 0.20~0.70; 동마찰 ≤ 정지마찰 |
| 명령 지연 | 0~2 제어 틱, 30Hz에서 최대 약 67ms |
| 명령 응답 | 이전 목표에서 새 목표로 가는 비율 0.35~1.0 |
| 관절 위치 / 속도 잡음 | 표준편차 0.002rad / 0.01rad/s |
| 목표각 잡음 | 표준편차 0.001rad |
| RGB 밝기 | × 0.8~1.2 |

마찰은 현재 장면의 USD 재질 속성을 변경한 뒤 PhysX에서 읽어 일치 여부를 확인합니다. 질량·관성·구동 이득은 시뮬레이션 API로 변경합니다. 원본 USD와 BC 체크포인트는 수정하지 않습니다. 마찰 변화는 로봇 충돌체 전체에 적용되므로 바닥을 긁을 때의 마찰도 달라질 수 있습니다.

이 변동은 지연·응답 차이와 미끄러짐을 시험하는 근사입니다. 모터 백래시, 유연한 손가락 재질, 실제 접촉 표면 형상, 카메라 외부 파라미터 오차까지 재현하지는 않습니다. 실제 흔들림을 그대로 재현했다고 해석하지 않습니다.

### 위치 범위 넓히기

좁은 범위에서 성능이 확인되면 예를 들어 `--position_jitter 0.010 --yaw_jitter 0.08`을 추가해 ±10mm 위치 변화와 ±0.08rad 방향 변화를 줄 수 있습니다. home reset에 적용되며 시연의 고정 시작 상태 복원에는 적용하지 않습니다. 중앙을 벗어난 파지의 모멘트·미끄러짐은 물리 엔진에서 계산됩니다. 파지 중심 허용 오차를 실측한 검증과는 구분합니다.

## 5. 보상·성공·실패 판정

가까이 접근할수록 접근 보상을 받고 접촉 보상을 더합니다. 리프트 보상은 양손가락이 각각 0.002N 초과로 접촉하고 수직 속도 절댓값이 0.15m/s 미만일 때만 줍니다. 큰 보정과 급격한 보정 변화에는 작은 비용을 줍니다.

성공은 기존 `LiftTracker`를 그대로 사용합니다. **펜 전체 최저점 3cm 상승 + 양쪽 접촉 + 낮은 수직 속도를 0.5초 유지**해야 성공 보너스를 받고 종료합니다. 펜이 지면 아래로 떨어지거나 작업 영역을 벗어나면 실패 종료하며, 제한 시간까지 성공하지 못하면 시간 초과입니다. 가벼운 바닥 접촉은 그 자체로 실패 조건이 아닙니다.

이미 들어 올린 펜을 유지하는 상태로 학습을 초기화하지 않습니다. 시작은 home 또는 BC 학습 시연의 초기 상태입니다. 시간 초과에서는 가치 bootstrap을 하되 다음 에피소드의 보상이 이전 에피소드로 섞이지 않도록 GAE를 끊습니다.

**보상 증가와 성공률 증가는 다릅니다.** 펜에 접근만 잘해도 보상이 오를 수 있습니다. 물리적인 리프트 성공률과 함께 판단합니다.

## 6. BC와 RL을 같은 조건으로 비교

학습 모델 선택에 쓰지 않은 seed를 사용합니다. 아래 명령은 각 seed의 home 시작 조건에서 BC 단독과 BC+PPO를 각각 실행하고 한 JSON으로 저장합니다.

```bash
cd ~/open_manipulator
./isaaclab/run.sh rl --mode evaluate \
  --checkpoint isaaclab/checkpoints/pen_rl_002_robust/best.pt \
  --eval_reset home --eval_episodes 10 --eval_seed 2000 \
  --audit_contacts --viz kit \
  --output isaaclab/reports/pen_rl_002_compare_2000.json
```

초기화 seed는 BC와 RL에 똑같이 적용하고, 먼저 평가한 정책의 안정화된 초기 장면 상태를 보관해 두 번째 정책에도 복원합니다. 각 에피소드의 마찰·질량·지연 등 조건도 기록합니다. Actor는 결정적 평균 액션을 사용하고 탐색 잡음을 끕니다. 물리 변동 옵션은 체크포인트에서 복원하므로, 변동 없이 따로 비교하려면 `--no-randomize_physics`와 새 출력 경로를 지정합니다.

검증 시연의 초기 상태에서 확인하려면 `--eval_reset validation`을 사용합니다. 검증 시연이 1개뿐인 현재 데이터에서 10회 반복은 10개의 독립된 시연 시작 조건이 아닙니다. home 평가와 구분합니다.

| 리포트 항목 | 의미 |
|---|---|
| bc_only.success_rate | 보정 0인 BC 기준 성공률 |
| bc_plus_residual.success_rate | 학습한 보정을 더했을 때의 성공률 |
| episodes[].max_clearance_m | 펜 전체 최저점의 최대 상승 높이 |
| episodes[].max_supported_hold_s | 양쪽 접촉·속도·높이를 만족한 최대 유지 시간 |
| episodes[].domain | 마찰·질량·구동·지연 등의 실제 샘플 값 |
| episodes[].contact_audit | 손가락–펜 접촉과 측정 가능한 충돌체 겹침 |

위 `episodes[]`는 각각 `bc_only` 또는 `bc_plus_residual` 아래에 있습니다. 접촉 separation이 측정되지 않으면 겹침은 null이며 무관통을 증명하지 않습니다. 바닥 접촉 감사는 포함하지 않습니다.

RL 파일은 기존 BC와 형식이 다르므로 **`run.sh policy`가 아니라 `run.sh rl --mode evaluate`**로 실행합니다.

## 7. 저장 파일과 모델 선택

```text
isaaclab/checkpoints/pen_rl_001/
  config.json              실행 설정
  initial_evaluation.json  학습 전 BC / 초기 보정 모델 비교
  metrics.jsonl            PPO loss·수집 에피소드·주기 평가
  best.pt                  선택용 평가에서 가장 높은 성공률, 동률이면 평균 보상
  last.pt                  마지막 완료 업데이트: 재개용
```

체크포인트에는 고정 BC 가중치와 보정 Actor/Critic, optimizer, 초기화 참조, 원본 입력 파일 지문을 함께 저장합니다. 참조한 시연 초기 상태로 재학습하거나 평가하려면 해당 HDF5 파일도 유지합니다. home 평가만 할 때는 해당 초기 상태를 읽지 않습니다.

기본값은 학습 전에 BC와 초기 보정 모델을 모두 평가합니다. 연결 시험 시간을 줄이기 위한 `--no-initial_eval` 옵션도 있지만, 이 경우 초기 비교 결과는 null입니다. 학습 후 별도의 비교 평가를 실행해야 합니다.

성공률이 모두 0이어도 보상 순으로 best가 선택될 수 있고, 초기 모델이 계속 best로 남을 수도 있습니다. `best.pt`라는 이름이 성공한 모델을 의미하지 않습니다. `last.pt`를 평가하면 실제 갱신된 최종 모델과 비교할 수 있습니다. 학습 중 평가 seed는 모델 선택에 사용했으므로 최종 검증에는 새 seed를 씁니다.

## 8. 실행 확인 결과와 다음 판단

이번 변경의 짧은 실행 확인 결과는 [RL 연결 시험 기록](RL_RESULTS_20261202.md)에 정리합니다. 단위 테스트, 시뮬레이터 실행과 물리 변동 적용, 실제 리프트 성공률을 구분해 기록합니다. 장시간 학습에서 성공률이 향상됐다는 결과는 평가 없이 주장하지 않습니다.

현재 컴퓨터에 생성한 시험 체크포인트에서 더 학습하려면 다음처럼 새 출력 폴더로 이어갈 수 있습니다. 이 시험 모델은 아직 리프트에 성공한 모델이 아닙니다.

```bash
cd ~/open_manipulator
./isaaclab/run.sh rl \
  --checkpoint isaaclab/checkpoints/pen_rl_robust_pilot_20261202/last.pt \
  --output isaaclab/checkpoints/pen_rl_continue_001 \
  --iterations 200 --rollout_steps 256 \
  --eval_interval 20 --eval_episodes 3 --eval_seed 3000 \
  --seed 46 --viz none
```

실패하면 먼저 `bc_only`와 RL을 비교합니다. BC 경로가 펜 근처에도 가지 못하거나 모든 새 시작 자세에서 실패하면 시연 시작 자세를 통일하고 데이터를 추가하는 편이 우선일 수 있습니다. 접근은 되지만 접촉·리프트가 실패하면 보정 범위·접근 높이·마찰 조건과 실제 접촉을 확인합니다. 보상이 높아도 리프트 성공이 0이면 성공으로 취급하지 않습니다.

## 9. 이후 실물 카메라와 실제 로봇으로 옮기기

이번 구현은 시뮬레이션 학습·평가용이고 ROS 하드웨어 명령을 발행하지 않습니다. 실행 Actor가 펜 정답 상태를 요구하지 않으므로 실물 추론 경로로 옮길 수 있는 구조입니다. 카메라가 있다는 것만으로 바로 같은 성능을 내는 단계는 아닙니다.

다음 실물 단계에서는 손목 카메라 장착 위치·각도·화각·왜곡, RGB 채널과 이미지 크기, `joint1`~`joint5`와 그리퍼의 방향·영점·범위, 상태/영상 timestamp와 지연, 컨트롤러 명령 주기를 확인해야 합니다. 특히 현 정책은 BC 초기 관측으로 기본 경로를 한 번 예측하므로 실물 시작 자세를 학습 조건에 맞춰야 합니다.

먼저 실물 영상·관절 상태로 **명령을 보내지 않는 추론 기록**을 만들고 목표각을 확인합니다. 이후 실측한 토크·속도·관절 범위와 중단 조건을 갖춘 ROS 명령 브리지를 붙여 제한된 동작부터 검증합니다. sim의 4.8rad/s 목표 변화 제한을 그대로 실물의 허용 속도로 사용하지 않습니다. 실물에서의 파지·미끄러짐과 카메라 차이를 확인한 뒤 필요하면 실제 카메라 시연으로 BC를 보강하거나 시각 적응을 진행합니다.
