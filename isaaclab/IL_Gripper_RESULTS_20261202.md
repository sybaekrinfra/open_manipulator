# 그리퍼 닫힘 재학습 결과 — 2026-12-02

새 체크포인트는 `checkpoints/IL_Gripper_20261202_refined/best.pt`입니다. **추론 결과에 닫힘 임계값, 각도 재매핑 또는 고정 목표를 덧붙이지 않습니다.** 기존 CNN의 회귀 출력을 학습으로 바꿨습니다. VLA 모델은 아닙니다. 실물 리프트 성공은 아직 검증하지 않았습니다.

## 원인과 변경

시연의 닫기·리프트 명령에는 이미 `0.0 rad`가 있습니다. 그러나 기존 모델은 저장된 실제 초기 영상·관절 관측에서 마지막 명령을 약 `0.12 rad`로 예측했습니다. 깨끗한 가상 검증 시연에서는 닫힘 오차가 작았으므로, 단순히 시연에 닫힘 데이터가 없어서 생긴 문제로 해석하지 않습니다. 실제 영상과 관절 관측이 가상 학습 조건과 다른 상황에서 출력이 달라진 것을 확인했습니다.

기존 체크포인트에서 시작해 학습 때만 다음을 적용했습니다.

- 그리퍼 손실 가중치 4배, 정답이 `0.01 rad` 이하인 구간은 추가로 8배 / 후속 학습 32배. 이는 **정답 레이블에 따른 학습 가중치**이며 추론 중 닫힘 규칙이 아닙니다.
- 밝기·대비·채도 변화와 영상 노이즈, 영상 dropout 25% / 후속 학습 35%.
- 관절 관측 노이즈 표준편차 `0.035 rad`, 속도 관측 노이즈 `0.03 rad/s`. 절대 액션 레이블은 유지합니다.
- 초기 관측에서 전체 경로를 예측하는 기존 구조와 동일한 12개 학습 / 4개 검증 시연 분리.

데이터는 기존 `datasets/IL_Virtual_20261202.hdf5`의 성공한 가상 시연 16개입니다. 실제 카메라 관측을 성공 시연으로 추가하거나 임의의 실물 정답 액션을 만들지 않았습니다. 영상 dropout은 고정 시작 자세의 경로를 영상 없이도 예측하는 방향으로 작용할 수 있으므로, 이번 결과를 임의 위치의 펜 탐지 능력으로 해석하지 않습니다.

학습 1단계는 기존 모델에서 800 epoch, 학습률 `1e-4`, 최적 epoch 754입니다. 후속 단계는 그 체크포인트에서 1,000 epoch, 학습률 `5e-5`, 최적 epoch 963입니다. 최적 체크포인트는 가상 검증의 가중 손실로 선택했습니다. 기존 모델과 손실 함수가 다르므로 loss 숫자를 직접 비교하지 않습니다.

## 규칙 보정 없는 예측 비교

| 저장된 실물 초기 관측 | 기존 마지막 그리퍼 명령 | 새 학습 모델 마지막 명령 |
|---|---:|---:|
| 05:49:03 | 0.11599 rad | 0.00673 rad |
| 05:55:32 | 0.12686 rad | 0.00982 rad |
| 06:01:44 | 0.11681 rad | 0.01166 rad |
| 06:03:13 | 0.11490 rad | 0.00611 rad |

4개 모두 **실행 전 모델 예측**이며, 실제 그리퍼 각도 또는 파지 성공률이 아닙니다. 이 관측들은 반복 진단에 사용했으므로 독립적인 실물 검증 자료로 간주하지 않습니다. 모든 추론에서 실제 펜의 정답 위치, 접촉 상태, 저장된 액션을 입력하지 않았습니다.

새 모델도 정확한 0을 항상 출력하지는 않습니다. 네 관측 전체의 예측 최솟값 중 가장 작은 값은 약 `-0.00232 rad`였습니다. 무제약 회귀의 작은 음수 출력이며, 별도 닫힘 보정으로 넣은 값은 아닙니다. 기존 실행 시 관절 범위·속도·추종 오차 검사는 그대로 적용합니다.

깨끗한 가상 검증 시연 4개의 오차는 다음과 같습니다. 입력 변화에 대한 학습을 추가하면서 원래 가상 검증의 정밀도는 조금 나빠졌습니다.

| 원래 검증 데이터의 평균 오차 | 기존 모델 | 새 학습 모델 |
|---|---:|---:|
| 팔 5축 MAE | 0.00358 rad | 0.00600 rad |
| 닫힘 정답 구간의 그리퍼 MAE | 0.00263 rad | 0.00397 rad |

따라서 모든 조건에서 정확도가 좋아졌다고 주장하지 않습니다. 저장된 실제 관측에서 닫힘 명령이 0에 가까워졌고, 가상 리프트가 유지되는지를 확인하는 실험입니다.

## 가상 물리 리프트 평가

새 최종 모델의 **새 home reset 3회와 검증 시연 demo_15 시작 상태 1회가 모두 성공했습니다.** 매 실행에서 모델을 한 번 추론하고 원본 예측 경로를 사용했으며, 그리퍼 규칙 보정을 적용하지 않았습니다.

| 조건 | 성공 | 최대 펜 최저점 높이 |
|---|---|---:|
| home reset, seed 2000, 0회차 | 성공 | 61.343 mm |
| home reset, seed 2000, 1회차 | 성공 | 60.079 mm |
| home reset, seed 2000, 2회차 | 성공 | 61.552 mm |
| 검증 시연 demo_15의 시작 상태 | 성공 | 62.055 mm |

성공 판정은 펜 전체의 최저점이 작업면보다 3cm 이상 높고, 양쪽 손가락 접촉과 수직 속도 조건을 만족한 상태가 0.5초 유지된 경우입니다. 가상 접촉에서 실제 그리퍼 각도는 약 `0.076~0.080 rad`로 남았습니다. 접촉한 펜 때문에 실측각이 0에 도달하지 않는 현상과 0보다 큰 목표를 명령하는 현상은 구분합니다.

데이터와 같은 좁은 위치 범위·고정 시작 자세에서의 4회 성공입니다. 넓은 위치 변화나 실물 성공률을 나타내지 않습니다. 물리 보고서는 `reports/IL_Gripper_refined_20261202_home.json`, `reports/IL_Gripper_refined_20261202_validation.json`이며 예측 비교는 `reports/IL_Gripper_refined_20261202_predictions.json`입니다. 이 작업에서는 실물 로봇에 이동 명령을 보내지 않았습니다.

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/IL_Gripper_20261202_refined/best.pt \
  --episodes 3 --episode_seconds 15 --seed 2000 --audit_contacts --viz kit \
  --report isaaclab/reports/IL_Gripper_home_repeat.json
```

## 실물에서 시험하기

**두 `--gripper_close_*` 옵션을 사용하지 않습니다.** 다음 명령은 시작 자세 정렬과 실물 정책 실행을 수행합니다. 현재 실행 중인 Follower를 유지합니다.

```bash
cd ~/open_manipulator
export ROS_DOMAIN_ID=39
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
./isaaclab/run.sh deploy \
  --checkpoint isaaclab/checkpoints/IL_Gripper_20261202_refined/best.pt \
  --reference_dataset isaaclab/datasets/IL_Virtual_20261202.hdf5 \
  --camera /dev/video0 --viz kit \
  --align_start --align_speed 0.15 --align_gripper_speed 0.10 \
  --speed 0.30 --gripper_speed 0.20 --execute
```

새 실행의 `plan.json`과 로그에서 `gripper_calibration: null`과 예측 각도를 확인합니다.

펜이 접촉하면 실제 관절각이 목표 0에 도달하지 않아도 됩니다. 실제로 펜이 유지되는지, 목표를 줄였는데도 빈 그리퍼가 열린 채 멈추는지 구분해 봅니다. 이번 학습은 관절 영점·마찰·구동 전류를 보정하지 않으며, 실행 중 미끄러짐 감지나 시각 재계획 기능도 추가하지 않았습니다.

## 학습과 오프라인 비교 재현

아래 출력 폴더가 존재하면 새 이름을 사용하고, 후속 단계의 `--init_checkpoint`도 그 경로로 바꿉니다. uv 또는 별도 가상환경을 사용하지 않습니다.

```bash
./isaaclab/run.sh train \
  --dataset isaaclab/datasets/IL_Virtual_20261202.hdf5 --allow_scripted_data \
  --policy chunk --chunk_size 256 --execute_steps 256 --episode_start_only \
  --history 3 --image_size 128 --batch_size 16 --validation_fraction 0.25 --seed 42 \
  --joint_noise_std 0.035 --velocity_noise_std 0.03 \
  --image_augmentation --image_dropout 0.25 \
  --gripper_loss_weight 4 --closed_gripper_loss_weight 8 \
  --epochs 800 --learning_rate 0.0001 --cache_images --save_every 25 \
  --init_checkpoint isaaclab/checkpoints/IL_Virtual_20261202/best.pt \
  --output isaaclab/checkpoints/IL_Gripper_20261202

./isaaclab/run.sh train \
  --dataset isaaclab/datasets/IL_Virtual_20261202.hdf5 --allow_scripted_data \
  --policy chunk --chunk_size 256 --execute_steps 256 --episode_start_only \
  --history 3 --image_size 128 --batch_size 16 --validation_fraction 0.25 --seed 42 \
  --joint_noise_std 0.035 --velocity_noise_std 0.03 \
  --image_augmentation --image_dropout 0.35 \
  --gripper_loss_weight 4 --closed_gripper_loss_weight 32 \
  --epochs 1000 --learning_rate 0.00005 --cache_images --save_every 25 \
  --init_checkpoint isaaclab/checkpoints/IL_Gripper_20261202/best.pt \
  --output isaaclab/checkpoints/IL_Gripper_20261202_refined
```

저장 관측 비교는 다음 명령으로 재현할 수 있습니다. 로봇에 명령하지 않습니다.

```bash
./isaaclab/run.sh audit-predictions \
  --checkpoints isaaclab/checkpoints/IL_Virtual_20261202/best.pt \
                isaaclab/checkpoints/IL_Gripper_20261202_refined/best.pt \
  --observations isaaclab/deployments/run_20261202T060313_537491/wrist.npz \
  --output isaaclab/reports/gripper_prediction_comparison_repeat.json
```

일반 테스트 72개와 ROS 모의 테스트 12개가 통과했습니다. 테스트는 실제 로봇에 이동 명령을 보내지 않습니다. 가상 물리 실행 결과와 실물 실행 전 예측은 별도 결과로 기록합니다.

## 실제 펜 영상과 라벨 점검

후속 사용자 실행 `run_20261202T073658_872728`에서는 사용자가 펜이 반쯤 들리는 것을 관찰했습니다. 이를 완전한 실물 리프트 성공으로 기록하지 않습니다. 실행 완료 로그는 마지막 명령 `-0.01503 rad`, 마지막 실측 `0.00767 rad`였으며, 실제 펜 위치나 접촉 힘을 측정한 결과는 아닙니다.

시작 영상 `deployments/run_20261202T073658_872728/wrist.jpg`에서 모나미 펜 몸통·검은 끝부분은 사람이 구분할 만큼 선명합니다. 가상 시연의 시작 영상에는 펜 전체가 들어오지만, 해당 실제 시작 영상에서는 펜이 더 크게 보이고 양 끝이 화면 경계에 걸립니다. 화각·촬영 거리·카메라 자세 차이가 모델에 영향을 줄 수 있으나, 이 영상 두 장으로 원인을 하나로 확정하지 않습니다.

| 라벨·출력 | 현재 상태 |
|---|---|
| 모방학습 액션 정답 | 있음: 시연의 6개 절대 관절 목표각 |
| 가상 시연 성공 라벨 | 있음: 시뮬레이션 리프트 판정과 시연 성공 속성 |
| 펜 종류·이름, 박스, 마스크, 중심·장축 위치 정답 | 현재 BC 학습에는 사용하지 않음 |
| 실행 화면의 펜 이름·박스·검출 신뢰도 | 구현하지 않음 |
| 실행 중 실제 펜 위치 추적과 재계획 | 구현하지 않음 |

같은 관절 관측을 고정하고 입력 영상만 바꾸는 오프라인 시험을 했습니다. 수동으로 고른 펜 영역을 주변 배경으로 치환했을 때 팔 5축 예측의 평균 절대 변화는 `0.00830 rad`, 비슷한 크기의 배경 영역을 치환했을 때는 `0.00299 rad`였습니다. 영상 전체를 회색으로 바꾼 경우 `0.01153 rad`였습니다. **영상에 따른 출력 변화는 있지만, 이것은 펜 검출 정확도나 파지 위치 정확도 측정이 아닙니다.** 영역은 검출기가 찾은 정답이 아니며 단일 장면의 수동 가림 진단입니다. 로봇에는 명령하지 않았습니다. 원본 수치는 `reports/pen_visual_sensitivity_20261202.json`에 있습니다.

화면에 펜 이름과 위치 박스를 표시하려면 별도 검출기와 표시 경로가 필요합니다. 검출 결과를 표시하는 것과 기존 BC가 그 위치를 보고 잡도록 학습·제어하는 것은 별도 작업입니다. BC 자체에는 박스 라벨이 필수는 아니지만, 현재 모델이 실제 펜 위치 변화에 대응하는지는 별도 실물 시연과 위치 변화 평가로 확인해야 합니다. 실제 손목 영상으로 성공 시연을 모으고, 반복 관측으로 짧은 동작 구간을 재계획하는 학습·배포가 다음 과제입니다.
