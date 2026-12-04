# 실물 시연 수집 → 영상 검토 → 모방학습 → 실물 시험

이 가이드는 **실제 OMX Follower, 실제 손목 USB 카메라 `/dev/video0`, 실제 Leader 명령**을 기록합니다. 기존 `run.sh record`는 Isaac의 가상 로봇 데이터를 저장하므로 여기서는 `record-real`을 사용합니다. Cyclone DDS / ROS_DOMAIN_ID 39를 유지하고 uv나 별도 가상환경을 사용하지 않습니다.

수집기는 로봇 명령을 발행하지 않습니다. 실제 제어는 기존 Leader/Follower launch가 담당합니다. 수집은 호스트 ROS Python, HDF5 변환·학습은 설치된 Isaac Python을 사용합니다. ROS Python에 PyTorch나 h5py를 설치할 필요가 없습니다.

## 1. 교육용 첫 시나리오

처음에는 같은 펜·작업면·조명·시작 자세를 유지합니다. 펜을 내려놓은 상태에서 시작해 접근 → 닫기 → 들어 올리기 → 약 1초 유지까지 시연합니다. 손가락을 닫기만 했거나 반쯤 들다 떨어졌다면 성공으로 표시하지 않습니다.

첫 연결 실험은 성공 시연 10개 정도로 수집·학습 경로를 확인하는 용도입니다. 한 번의 교육 실습으로 일반화 성능이 검증되지는 않습니다. 이후 펜 위치와 방향을 조금씩 바꾸며 데이터를 늘립니다. 초기 관측 하나로 전체 경로를 예측하는 현재 모델에서는 시연 시작 자세와 접근·닫기 시점, 총 소요 시간도 비슷하게 맞추는 것이 좋습니다.

## 2. Leader와 Follower 준비 — Docker 터미널

호스트에서 컨테이너에 들어갑니다.

```bash
cd ~/open_manipulator
./docker/container.sh enter
```

Leader와 Follower가 모두 꺼져 있다면 컨테이너에서 실행합니다.

```bash
ros2 launch open_manipulator_bringup omx_ai.launch.py
```

Follower launch가 이미 실행 중이라면 중복 실행하지 않고 새 컨테이너 터미널에서 Leader만 실행합니다.

```bash
ros2 launch open_manipulator_bringup omx_l_leader_ai.launch.py
```

Leader를 움직여 실물이 따라오는지 확인합니다. 데이터 수집 중에는 `deploy --execute`를 함께 실행하지 않습니다. 현재 Follower 명령 토픽은 `/leader/joint_trajectory`입니다.

## 3. 실제 카메라와 Isaac 화면 — 호스트 터미널

```bash
cd ~/open_manipulator
export ROS_DOMAIN_ID=39
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
./isaaclab/run.sh deploy-view --kit --camera /dev/video0
```

이 창은 실물 관절을 따라 표시하며 실제 USB 영상을 `/wrist_camera/image_raw`로 공유합니다. 기존 카메라 노드가 같은 토픽으로 320×240 RGB/BGR 영상을 게시 중이면 재사용합니다. Isaac 화면이 필요 없다면 `deploy-view --no_rviz --camera /dev/video0`으로 카메라 토픽만 실행할 수 있습니다.

수집기는 이 영상 토픽을 구독하므로 USB 장치를 중복으로 열지 않습니다. 펜과 손가락의 접촉 부위가 영상에서 보이는지 확인합니다. 화면에 펜 이름·검출 박스는 표시하지 않습니다.

## 4. 연결 점검과 시연 수집 — 새 호스트 터미널

```bash
cd ~/open_manipulator
./isaaclab/run.sh record-real --check_seconds 3
```

`ready: true`일 때 수집할 수 있습니다. `image`, `joints`, `command`의 나이가 0.2초 이하이고 명령 송신기가 하나여야 합니다. `null`은 해당 메시지를 받지 못했다는 뜻입니다. 송신기가 0이면 Leader launch, 영상이 없으면 3절, 관절 상태가 없으면 Follower launch를 확인합니다. 점검은 로봇에 명령하지 않습니다.

```bash
./isaaclab/run.sh record-real \
  --output isaaclab/datasets/real_pen_001 \
  --camera_id omx_wrist_video0 \
  --task_instruction "Pick up the pen and hold it above the table."
```

작은 실제 카메라 창에 포커스를 둔 상태에서 키를 누릅니다.

| 키 | 동작 |
|---|---|
| `r` | 시연 시작. 시작 자세와 펜 위치를 맞춘 뒤 누릅니다. |
| `s` | 사람이 성공을 확인한 뒤 저장합니다. 자동 성공 판정은 아닙니다. |
| `f` | 실패 시연으로 저장합니다. 기본 학습에는 사용하지 않습니다. |
| `u` | 성공 미판정으로 저장합니다. 기본 학습에는 사용하지 않습니다. |
| `d` | 현재 시연을 버립니다. |
| `q` / Esc / 창 닫기 | 종료. 진행 중 시연은 성공 미판정으로 저장합니다. |

터미널 키보드를 쓰려면 `--no_display`를 추가하고 `r`, `s` 등을 입력한 뒤 Enter를 누릅니다. Isaac 뷰어는 다른 터미널에서 실행되므로 수집기 종료 후에도 열려 있습니다. 뷰어도 마치려면 그 창을 닫습니다.

매 시연에서 `r` → Leader로 접근·파지·리프트 → 유지 확인 → `s`를 수행합니다. 저장한 뒤 펜과 로봇을 시작 상태로 되돌립니다. 되돌리는 구간은 녹화하지 않습니다. 다음 에피소드도 같은 시작 자세에서 `r`로 시작합니다. 처음부터 펜을 들고 있는 시연을 성공으로 넣지 않습니다.

저장 파일은 `real_pen_001/episode_날짜시각.npz`입니다. RGB, 실제 위치·속도, 관측한 6개 목표각, 호스트 단조 시각과 관측 나이를 저장합니다. 라벨의 목표각은 `/joint_states`를 복사한 값이 아니라 명령 토픽에서 읽은 값입니다. 명령의 하드웨어 수락 여부를 독립적으로 증명하는 기록은 아닙니다.

명령은 6개 관절의 **한 점, time_from_start=0인 즉시 TeleOp 명령**을 지원합니다. 기존 정책 배포의 시간 지정 궤적은 시연으로 받지 않습니다. 전송 주기에서 위상을 유지하며 약 30Hz로 샘플링합니다. 관측은 명령 콜백 전에 받은 최신 영상·상태를 쓰며, ROS 수신 기반 정렬이지 카메라와 제어기의 하드웨어 동기화는 아닙니다.

영상·상태가 0.2초 이상 오래됐거나 명령/샘플 간격이 0.25초 이상 벌어지면 `INVALID`로 표시합니다. 이런 에피소드는 성공 키를 눌러도 학습 변환에서 제외됩니다. 잘못된 시연은 `d`로 버리고 원인을 해결한 뒤 다시 시작합니다. 기본 최대 1,800샘플이며, 첫 실습에서는 10~20초 내외로 비슷한 길이를 목표로 합니다.

## 5. 저장 영상 검토 — 로봇 이동 없음

실제 저장된 파일명을 넣습니다.

```bash
./isaaclab/run.sh record-real --review \
  isaaclab/datasets/real_pen_001/episode_실제파일명.npz
```

영상에 프레임 번호와 그리퍼 목표가 표시됩니다. Space는 일시정지, `r`은 처음으로, `q`는 종료입니다. 메타데이터의 `valid`, `success`, `label_source`와 접근·파지·리프트 과정을 확인합니다. 검토는 카메라나 로봇을 제어하지 않습니다. 잘못 성공으로 저장한 파일은 변환 입력 폴더 밖으로 옮기고 다시 수집합니다.

`run.sh replay`는 시뮬레이션 상태 재생기이므로 실물 NPZ에 사용하지 않습니다. 수집 액션을 실물에 그대로 다시 보내는 기능은 이번에 추가하지 않았습니다.

## 6. 학습용 HDF5로 변환

수집을 마친 뒤 실행합니다. 이미 있는 출력 HDF5는 덮어쓰지 않습니다.

```bash
./isaaclab/run.sh pack-real \
  --input isaaclab/datasets/real_pen_001 \
  --output isaaclab/datasets/real_pen_001.hdf5

./isaaclab/run.sh inspect --dataset isaaclab/datasets/real_pen_001.hdf5
```

실물은 `observation_domain=real`, `input_source=ros_real_teleop`, `success_label_source=human`으로 구분합니다. 시뮬레이션의 높이·접촉 힘·자동 성공 라벨을 만들어 넣지 않습니다. 실제로 기록한 성공·실패·미판정 시연은 출처를 남기고, 학습은 유효한 인간 성공 라벨만 선택합니다. 카메라 ID, 작업 지시, 해상도, 제어 주기가 다른 시연은 같은 변환에 섞지 않습니다.

## 7. 첫 실물 모방학습

최소 2개, 첫 실습에서는 성공 시연 10개 이상을 준비합니다. 아래는 첫 연결 실험용 설정이며 검증된 실물 성능 설정은 아닙니다.

```bash
./isaaclab/run.sh train \
  --dataset isaaclab/datasets/real_pen_001.hdf5 \
  --policy chunk --chunk_size 1024 --execute_steps 1024 --episode_start_only \
  --history 3 --image_size 128 --batch_size 8 \
  --epochs 800 --validation_fraction 0.2 --seed 42 \
  --joint_noise_std 0.01 --velocity_noise_std 0.02 \
  --image_augmentation --image_dropout 0.10 \
  --gripper_loss_weight 4 --closed_gripper_loss_weight 8 \
  --cache_images --save_every 25 \
  --output isaaclab/checkpoints/pen_real_bc_001
```

이번 예시는 실물 데이터로 새 모델을 학습합니다. 기존 가상 모델을 `--init_checkpoint`로 넣는 경로는 데이터 정규화가 같아야 하므로 그대로 사용하지 않습니다. 실물·가상 데이터도 자동으로 혼합하지 않습니다. `--allow_test_data`를 사용하지 않습니다. 같은 에피소드의 프레임이 학습·검증에 나뉘지 않고 에피소드 단위로 분리합니다.

1024는 약 34초의 제어 프레임을 담는 최대 예측 길이입니다. 시연이 더 길면 학습이 거절되므로 시연 길이를 줄이거나 두 chunk 옵션을 함께 늘려야 합니다. 짧은 시연 뒤에는 마지막 목표를 반복합니다. 시연마다 동작 시점이 크게 다르면 초기 영상만으로 전체 경로를 평균내는 한계가 있으므로, 이후에는 짧은 구간 재계획 정책을 따로 구현·비교해야 합니다.

## 8. 교육용 정책 시험

학습 후 실제 초기 관측으로 예측을 확인합니다. `deploy --align_start`에서 `--execute`를 빼면 **정렬 미리보기만** 하며 실제 카메라 추론까지 수행하지 않습니다. 로봇을 이미 학습 시작 자세에 맞췄다면 `--align_start`와 `--execute`를 모두 빼서 새 촬영·추론·실행 전 검사까지 확인할 수 있습니다.

```bash
# Leader TeleOp를 먼저 종료합니다. Follower는 유지합니다.
./isaaclab/run.sh deploy \
  --checkpoint isaaclab/checkpoints/pen_real_bc_001/best.pt \
  --reference_dataset isaaclab/datasets/real_pen_001.hdf5 \
  --start_episode demo_0 \
  --camera /dev/video0 --viz kit
```

시작 자세·경로 검사가 통과하고 동작 구간을 확인한 뒤 다음 명령으로 실물 시험을 할 수 있습니다. 이 명령은 팔을 움직입니다.

```bash
./isaaclab/run.sh deploy \
  --checkpoint isaaclab/checkpoints/pen_real_bc_001/best.pt \
  --reference_dataset isaaclab/datasets/real_pen_001.hdf5 \
  --start_episode demo_0 \
  --camera /dev/video0 --viz kit --align_start \
  --speed 0.30 --gripper_speed 0.20 --execute
```

기본 참조는 학습 시연 시작 자세의 평균입니다. 어느 시연이든 평균과의 최대 관절 편차가 0.1rad를 넘으면 참조 생성이 거절됩니다. 학습에 넣지 않은 새 반복 실행에서 들기·유지 성공을 직접 판정합니다. 실물 모델에는 가상 USD·펜 상태가 없으므로 `run.sh policy`의 시뮬레이션 성공률로 대신 평가하지 않습니다.

### 8.1. `Training episodes have inconsistent start poses`가 나오는 경우

2026-12-03의 `pen_real_bc_001`은 `demo_0`, `demo_8`로 학습하고 `demo_3`으로 검증했습니다. 두 학습 시연의 시작 자세가 다음처럼 다릅니다.

| 시연 | joint2 시작각 [rad] | 시연 길이 |
|---|---:|---:|
| `demo_0` | -0.4433 | 19.8초 |
| `demo_8` | -0.8667 | 9.9초 |

joint2 차이는 0.4234rad, 평균으로부터의 편차는 0.2117rad여서 기본 0.1rad 검사를 통과하지 못합니다. `--start_episode demo_0`을 넣으면 평균 대신 **실제로 학습한 그 시연의 첫 관절 자세**를 참조로 선택합니다. 관절 순서·속도 제한·측정한 시작 자세 검사는 유지됩니다. 학습에 사용하지 않은 `demo_3`이나 실패 시연은 선택할 수 없습니다. 정렬과 정렬 후 추론에 같은 선택이 적용되고 `start.json`, `plan.json`에 선택 출처를 기록합니다.

다음은 로봇을 움직이지 않는 **정렬 미리보기**입니다. Leader TeleOp는 종료하고 Follower와 관절 상태는 유지합니다.

```bash
./isaaclab/run.sh deploy \
  --checkpoint isaaclab/checkpoints/pen_real_bc_001/best.pt \
  --reference_dataset isaaclab/datasets/real_pen_001.hdf5 \
  --start_episode demo_0 \
  --camera /dev/video0 --viz kit --align_start
```

이미 로봇이 `demo_0`의 시작 자세에 있다면 위 명령에서 `--align_start`를 빼면 새 관측으로 추론과 실행 전 검사까지 진행합니다. `--execute`가 없으므로 이 경우도 명령을 발행하지 않습니다.

시작 자세 선택은 모델을 고치거나 재학습하는 기능은 아닙니다. **현재 체크포인트는 추가 확인이 필요합니다.** 저장된 `demo_0`의 첫 관측으로 오프라인 추론하면 시작 자세·관절 범위 검사는 통과하지만, 프레임 사이 예측각 변화 때문에 기본 속도 제한을 적용한 예상 실행 시간이 약 1,462초(24.4분)로 늘어납니다. `demo_8`은 약 1,658초입니다. 이 결과를 정상적인 10~20초 리프트 경로로 해석하지 않습니다. 로봇을 움직여 이 시간을 검증한 것은 아닙니다.

현재 자료는 총 9개 중 사람 성공 라벨 3개이며 실제 학습에는 2개만 사용됐습니다. 먼저 시작 자세와 접근·닫기·리프트 시점을 비슷하게 맞춘 성공 시연을 늘려 다시 학습하고, 예측각의 연속성과 예상 실행 시간을 확인한 뒤 실물 시험으로 진행합니다. 시간 제한을 풀거나 속도를 올려 모델의 요동을 덮지 않습니다.

### 8.2. 관절 초기값으로 먼저 이동한 뒤 시작하기

`--start_episode demo_0 --align_start --execute`를 함께 사용하면 다음 순서로 동작합니다.

1. `demo_0`에 기록된 초기 관절값을 읽습니다.
2. 현재 관절 상태에서 초기값까지 제한 속도로 이동합니다.
3. 관절 오차와 속도가 정지 조건을 만족하는지 확인합니다. 만족하지 않으면 중단합니다.
4. 이동을 마친 뒤 새 손목 영상을 촬영하고, 그 자세와 영상으로 정책을 추론합니다.
5. 예측 경로와 현재 상태 검사를 통과하면 학습한 동작을 실행합니다.

현재 `demo_0`의 초기값은 아래와 같습니다. 직접 입력하지 않아도 HDF5에서 자동으로 읽습니다.

```text
순서: joint1, joint2, joint3, joint4, joint5, gripper_joint_1
단위: rad
[-0.064427, -0.443320, 0.128854, 1.182699, -0.036816, 0.670350]
```

8절의 두 번째 명령이 이 순서를 실행합니다. `--execute`를 빼면 초기 자세 이동도 하지 않는 미리보기입니다. Leader TeleOp는 종료하고 Follower는 유지해야 합니다. 기준 자세 선택으로 8.1절의 시작 자세 오류는 해결하지만, 현재 체크포인트에서 확인된 예측각 요동과 긴 실행 시간은 초기화만으로 해결되지 않습니다.

## 9. 교육 진행과 현재 검증 범위

진행 순서는 실물 TeleOp 관찰 → 성공/실패 시연 1개씩 저장 → 영상 검토와 사람 라벨 설명 → 데이터 10개 이상 준비 → 학습 → 미리보기 → 별도 실물 평가입니다. 수업 시간에 50개를 모두 모을 필요 없이 사전 수집 데이터를 준비하고 현장에서 몇 개를 추가하는 구성이 가능합니다. 성공 데이터만 보고 좋은 결과라고 단정하지 않고 미리 남겨 둔 평가 시연과 새 실행을 사용합니다.

수집기·변환기·학습 선택 경로를 구현했습니다. 2026-12-02에 일반 테스트 78개와 ROS 테스트 21개를 통과했습니다. ROS 도메인 190에서 테스트용 영상·관절·명령을 발행해 수집 → NPZ 저장 → HDF5 변환 → CPU 2 epoch 학습까지 검사했습니다. 테스트 자료와 모델에는 `test_only=true`를 보존하며 일반 학습·배포에 사용하지 않습니다.

실제 `/dev/video0` 영상이 수집기에 들어오는 것도 확인했습니다. 2026-12-03에는 사용자가 수집·학습한 `real_pen_001.hdf5`, `pen_real_bc_001`을 확인했습니다. HDF5에는 성공 3개·실패 6개가 있고, 모델은 학습 2개·검증 1개를 사용합니다. 시작 자세 선택 기능을 포함한 일반 테스트 81개가 통과했고, 저장된 학습 시연의 첫 관측을 이용한 참조 생성·추론·관절 범위 검사도 확인했습니다. **이 실물 데이터로 학습한 정책의 실제 리프트 성능은 아직 검증하지 않았습니다.** 현재 예측 경로의 실행 시간 문제는 8.1절을 확인합니다.

수집기는 프레임을 에피소드 단위로 메모리에 보관하므로 30Hz의 20초 시연은 RGB만 약 132MiB입니다. 저장 중 잠시 UI 처리가 멈출 수 있으므로 저장 완료 메시지를 본 뒤 다음 시연을 시작합니다. 원본 NPZ와 학습용 HDF5·체크포인트는 Git에서 제외되므로 교육 장소로 이동할 때 따로 복사합니다.

VLA용 LeRobot 변환·미세조정은 별도 후속 단계이며, 이번 수집 형식을 LeRobot 데이터셋이라고 부르지는 않습니다. 작업 지시와 실제 영상·상태·목표각을 보관해 그 변환에 사용할 수 있도록 했습니다.
