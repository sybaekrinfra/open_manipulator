# 펜 집기 2단계: 단일 시연 재현부터 검증하기

이 문서는 [PEN_LIFT.md](PEN_LIFT.md)의 후속 점검 가이드입니다.
목표는 **성공 시연 하나를 모델이 예측하고, 같은 초기 조건에서 실제로 재현하는지 확인**하는 것입니다.
이 단계에서 성공한 뒤 펜 위치 변화와 기본 자세에서의 접근으로 확장합니다.

**최신 재시도 모델의 실행은 [14번: 초기 영상에서 전체 동작 예측](#14-초기-영상에서-전체-동작-예측)을 참고하세요.**
아래 1~12번의 실패 결과는 이전 모델의 점검 기록이며, 새 모델의 방식과 결과는 13~14번에 구분했습니다.

모든 명령은 **호스트 터미널**에서 실행합니다. `~/isaacsim`의 Python을 사용하며,
uv나 별도 가상환경을 만들지 않습니다. 정책 평가에는 Docker·ROS relay·실제 로봇 연결이 필요하지 않습니다.

```bash
cd ~/open_manipulator
```

## 1. 초기 실험에서 확인한 상태

| 점검 | 확인된 결과 |
| --- | --- |
| 원본 `demo_0` 명령 재생 | 같은 초기 상태에서 집기·0.5초 유지 성공 |
| 기존 모델의 동일 초기 상태 평가 | 집기 실패 |
| 300 epochs 재학습 모델 | 학습 시연·검증 시연 시작 상태 모두 실패 |
| 학습 곡선 | 학습 손실은 감소했지만 검증 손실은 증가 |

당시 CNN+MLP 정책이 성공한 집기를 재현했다고 확인한 상태는 아니었습니다.
원본 명령 재생의 성공은 물리·시연 점검 결과이며, 학습 모델의 성공과 구분합니다.
위 결과만으로 실패 원인을 데이터 개수 하나로 확정할 수는 없습니다.

이 문서의 2~5번은 현재 코드로 실행할 수 있습니다.
6번의 **RGB·원시 예측을 포함한 전체 실행 로그**는 추가 구현 항목입니다.
여러 단계 명령 예측 모델은 현재 13~14번의 `--policy chunk`로 구현되어 있습니다.
관절 목표·실제 관절각·접촉 깊이 로그는 아래 `--audit_contacts`로 수집할 수 있습니다.
아래 명령을 실행하면 해당 기능까지 자동 구현되는 것은 아닙니다.

## 2. 원본 시연의 물리적 재현 확인

원본 데이터와 해당 데이터로 학습한 모델을 사용합니다.
데이터셋을 새 수집 파일로 덮어썼다면, 원래 모델과의 비교가 달라질 수 있습니다.

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/pen_retrain_20261126_300/best.pt \
  --reset_mode demo --demo_dataset isaaclab/datasets/pen_001.hdf5 \
  --demo_episode demo_0 --action_source recorded \
  --episodes 1 --episode_seconds 15 --viz kit
```

`REPLAY CHECK`가 출력되며, 저장된 관절 목표를 직접 적용합니다.
이 실행이 실패하면 학습보다 먼저 USD 변경, 충돌 설정, 데이터와 모델의 일치 여부를 확인합니다.
같은 초기 상태에서도 접촉 물리의 재현에는 차이가 생길 수 있습니다.
이전의 성공 결과가 모든 조건에서의 관통 해결을 보장하지는 않습니다.

## 3. 성공 시연 하나만 담은 진단용 파일 만들기

현재 `train`에는 특정 에피소드만 고르는 인자가 없습니다.
따라서 원본을 보존한 채 `demo_0`만 복사한 별도 파일을 만듭니다.
아래 코드는 새 파일이 이미 있으면 중단합니다. 재실행하려면 출력 이름을 변경하세요.

```bash
~/isaacsim/python.sh - <<'PY'
from pathlib import Path
import h5py

source = Path('isaaclab/datasets/pen_001.hdf5')
target = Path('isaaclab/datasets/pen_debug_demo0.hdf5')
if source.resolve() == target.resolve() or target.exists():
    raise FileExistsError('원본과 다른 새 출력 파일명을 사용하세요.')
with h5py.File(source, 'r') as src:
    demo = src['data/demo_0']
    if not demo.attrs.get('complete') or str(demo.attrs.get('success')).lower() != 'true':
        raise ValueError('완료된 성공 시연이 필요합니다.')
    if not bool(demo['task/lift_success'][:].any()):
        raise ValueError('리프트 성공 판정이 없는 시연입니다.')
    with h5py.File(target, 'x') as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        dst.attrs['diagnostic_source'] = str(source.resolve()) + ':demo_0'
        dst.create_group('data')
        src.copy(demo, dst['data'], name='demo_0')
print('Created:', target)
PY

./isaaclab/run.sh inspect --dataset isaaclab/datasets/pen_debug_demo0.hdf5
```

원본의 메타데이터, 초기 상태, 영상, 관절 상태, 명령과 성공 판정을 복사합니다.
성공 라벨을 새로 만들거나 실패 데이터를 성공으로 바꾸지 않습니다.

## 4. 단일 시연에 맞춰 학습하기

```bash
./isaaclab/run.sh train \
  --dataset isaaclab/datasets/pen_debug_demo0.hdf5 \
  --validation_fraction 0 --epochs 300 --batch_size 32 \
  --output isaaclab/checkpoints/pen_debug_demo0_300
```

이 실험은 **학습 경로가 성공 시연 하나를 학습할 수 있는지 확인하는 진단**입니다.
검증 데이터를 분리하지 않으므로, 여기서 낮은 손실이나 집기 성공이 나와도
새 위치에서의 성공률을 뜻하지 않습니다. 이 실험은 아직 성공이 확인된 절차가 아닙니다.

출력 폴더가 이미 있으면 다른 이름을 사용합니다.
`best.pt`는 이번 설정에서는 **학습 손실이 가장 낮은 모델**이며,
검증 성능이 가장 좋은 모델을 의미하지 않습니다.
`last.pt`는 마지막 epoch 모델입니다.

`--allow_test_data`는 추가하지 않습니다. 실제 성공 시연의 검증 조건은 유지합니다.
기본 자세와의 차이 경고가 나와도, 이번 비교는 5번에서 시연 초기 상태를 복원합니다.
기본 자세에서 접근하는 능력은 별도 단계에서 확인합니다.

## 5. 저장된 입력에서 관절 명령 예측 오차 확인

다음 코드는 Isaac Sim을 실행하지 않고, 시연의 RGB·관절 상태를 모델에 입력합니다.
`예측 목표각 = 현재 관절각 + 모델이 예측한 변화량`을 기록된 목표각과 비교합니다.
체크포인트에 맞는 실행기를 사용하므로 영상 전처리·정규화·이력 처리는 정책 실행과 같습니다.
모델에는 기록된 정답 목표각을 입력하지 않습니다.

```bash
~/isaacsim/python.sh - <<'PY'
from pathlib import Path
import csv
import sys
import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path('isaaclab').resolve()))
from vision import make_policy_runner

checkpoint_path = Path('isaaclab/checkpoints/pen_debug_demo0_300/best.pt')
dataset_path = Path('isaaclab/datasets/pen_debug_demo0.hdf5')
output = Path('isaaclab/reports/pen_debug_demo0_prediction.csv')
if output.exists():
    raise FileExistsError('새 CSV 출력 파일명으로 변경하세요.')
checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
metadata = checkpoint['scene_metadata']
names = metadata['action_joint_names']
ids = [metadata['joint_names'].index(name) for name in names]
runner = make_policy_runner(checkpoint, 'cpu')
runner.reset()
errors = []
output.parent.mkdir(parents=True, exist_ok=True)
with h5py.File(dataset_path, 'r') as file, output.open('x', newline='') as stream:
    episode = file['data/demo_0']
    writer = csv.writer(stream)
    writer.writerow(['frame', 'time_s', 'joint', 'current_rad', 'target_rad',
                     'predicted_rad', 'error_rad'])
    for tick in range(len(episode['actions'])):
        q = episode['obs/joint_pos'][tick]
        velocity = episode['obs/joint_vel'][tick]
        delta = runner.predict(episode['obs/wrist_rgb'][tick], q, velocity)
        prediction = q[ids] + delta
        target_frame = min(tick + checkpoint.get('target_offset', 0), len(episode['actions']) - 1)
        target = episode['actions'][target_frame]
        if not np.isfinite(prediction).all():
            raise ValueError('Non-finite predicted targets')
        error = prediction - target
        errors.append(error)
        for joint, name in enumerate(names):
            writer.writerow([tick, tick / metadata['control_hz'], name, q[ids[joint]],
                             target[joint], prediction[joint], error[joint]])
errors = np.asarray(errors)
for joint, name in enumerate(names):
    print(f'{name}: MAE={np.abs(errors[:, joint]).mean():.6f} rad, '
          f'max={np.abs(errors[:, joint]).max():.6f} rad')
print('Saved:', output)
PY
```

CSV의 `error_rad`는 예측값 − 정답값입니다.
특히 그리퍼가 닫히기 시작하는 구간과 팔을 들어 올리는 구간을 확인합니다.
전체 평균뿐 아니라 관절별 큰 오차와 동작 시점의 차이를 살펴봅니다.

이 결과는 **기록된 입력에서의 예측 정확도**입니다. 시뮬레이터를 움직이면 모델이 낸 명령에
따라 관절 상태와 영상도 변하므로, 이 정확도만으로 집기 성공을 판단할 수는 없습니다.

## 6. 같은 초기 상태에서 모델 실행

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/pen_debug_demo0_300/best.pt \
  --reset_mode demo --demo_dataset isaaclab/datasets/pen_debug_demo0.hdf5 \
  --demo_episode demo_0 --episodes 1 --episode_seconds 15 --viz kit
```

`--action_source recorded`는 붙이지 않습니다. 여기서는 학습 모델이 제어합니다.
레포트에서 `action_source`가 `policy`, `reset_mode`가 `demo`,
`fixed_demo_pen`이 `true`인지 확인합니다.

| 비교 결과 | 다음에 점검할 부분 |
| --- | --- |
| 원본 재생에서도 실패 | 초기 상태, 물리 설정, 충돌체, 데이터·USD의 일치 여부 |
| 원본 재생은 성공, 기록 입력에서의 예측 오차가 큼 | 관절 순서, 변화량 라벨, 정규화, 모델 학습 |
| 기록 입력에서의 예측은 가깝지만 실행하면 실패 | 영상 갱신 시점, 목표각 적용, 속도 제한, 상태 변화와 오차 누적 |
| 같은 조건에서는 성공하지만 위치를 바꾸면 실패 | 새로운 위치·방향의 시연 범위와 대응 능력 |

### 실행 중 상세 로그는 추가 구현이 필요

현재 평가 JSON에는 초기 자세, 최대 접촉력, 최대 높이, 성공 판정 등이 기록됩니다.
**기본 실행은 매 프레임 로그를 저장하지 않습니다.** 아래 `--audit_contacts`를 추가하면
적용 목표·실제 관절각·접촉력·충돌체 겹침을 저장합니다. RGB와 제한 전 원시 예측은 아직 저장하지 않습니다.
5번의 CSV도 실행 중 로그가 아닙니다.

다음 구현에서는 원본 재생과 모델 실행 모두에서 아래 항목을 같은 형식으로 기록합니다.

- 제어 프레임 번호, 시뮬레이션 시각, RGB 취득 시점
- 현재 관절각·속도, 모델 예측 목표, 제한 적용 후 목표
- 다음 스텝의 실제 관절각, 양쪽 손가락 접촉력, 펜의 최하점 높이
- 해당 시점의 손목 RGB 프레임

최초로 동작이 어긋나는 프레임을 찾아 예측 오차인지, 적용·관측 시점 문제인지 구분합니다.
단일 시연을 재현하지 못하는 원인이 미확인인 상태에서 epoch만 계속 늘리지 않습니다.

## 7. 고정 조건의 성공부터 범위 확장

1. 같은 초기 상태·같은 펜 위치에서 모델의 집기를 여러 번 확인합니다.
2. `--randomize_demo_pen`을 추가해 로봇 시작 자세는 유지하고 펜 위치·방향을 바꿉니다.
3. 별도 에피소드를 검증용으로 남겨 학습하고, 다른 시연의 시작 상태에서도 평가합니다.
4. 기본 초기 자세에서 접근하는 시연까지 학습한 뒤 `--reset_mode home`으로 평가합니다.

각 단계의 성공은 해당 조건에서의 결과입니다. 단일 시연 재현을 새로운 위치에서의
자율 집기 성공으로 해석하지 않습니다.

### 모델 개선을 검토할 조건

입력·라벨·제어 경로를 확인한 뒤에도 한 단계 예측의 오차가 누적된다면,
여러 시점의 관절 목표를 묶어서 예측하는 방식을 검토합니다.
이 구현에는 학습 라벨의 시간 범위, 시계열 모델, 실행 중 목표 갱신,
에피소드 경계 처리와 같은 조건에서의 비교 평가가 필요합니다.
`--history 3` 자체는 과거 영상 3장을 쓰는 설정입니다.
새로 추가한 `--policy chunk`는 별도로 미래 여러 동작을 묶어서 학습합니다. 사용법은 13번에 있습니다.

## 8. 다음 작업 순서

**원본 재생 → 단일 시연 파일 생성 → 단일 시연 학습 → 기록 입력에서 오차 확인 → 같은 초기 상태에서 실행**
순서로 진행합니다. 실패가 남으면 6번의 실행 로그를 추가해 원인을 구분하고,
고정 조건에서 성공을 확인한 뒤 위치 변화와 기본 자세에서의 접근으로 확장합니다.

## 9. 텔레오퍼레이션 없이 자동 시연 만들기

`expert`는 로봇의 기구학으로 관절 경로를 계산하는 시뮬레이션용 생성기입니다.
기본 초기 자세에서 접근 → 하강 → 그리퍼 닫기 → 리프트 순서로 제어합니다.
펜 위치는 시뮬레이터에서 읽어 경로를 계산하며, 이 정보를 사용한다는 사실을
데이터의 `scripted_expert.uses_privileged_pen_pose`에 기록합니다.
펜의 이동은 손가락 접촉과 물리 시뮬레이션으로 발생합니다.

```bash
cd ~/open_manipulator
./isaaclab/run.sh expert \
  --dataset isaaclab/datasets/scripted_pen_next.hdf5 \
  --gripper_profile legacy \
  --episodes 4 --position_jitter 0.005 --yaw_jitter 0.05 --viz kit
```

위치는 기준점 주변 ±5 mm, yaw는 ±0.05 rad로 바뀝니다.
위 명령은 기존 실험을 재현하는 `legacy` 설정입니다. 이 설정의
`--grasp_z`(0.012 m), `--tcp_x`(0.09 m), `--pitch`(1.3 rad)로
접근 경로를 조정할 수 있습니다. 큰 위치·각도 변화와 다른 그리퍼 형상에 대한 성공은 검증하지 않았습니다.
새로운 수집은 아래 12번의 `precision` 설정을 사용하세요.

데이터의 `input_source`는 `scripted`이며, 실제 ROS 입력으로 표시하지 않습니다.
실패 시연도 실패 라벨로 보존합니다. 학습은 성공 라벨과 실제 리프트 성공 판정이 모두 있는
시연만 선택합니다. 생성 중 중단된 시연은 성공 시연으로 처리하지 않습니다.
모든 출력 파일·체크포인트는 새 이름을 사용하세요.

### 자동 시연으로 학습

```bash
./isaaclab/run.sh train \
  --dataset isaaclab/datasets/scripted_pen_20261126.hdf5 \
  --allow_scripted_data --cache_images \
  --epochs 200 --batch_size 64 \
  --output isaaclab/checkpoints/scripted_pen_next
```

`--allow_scripted_data`는 성공이 검증된 기구학 생성 시연을 허용합니다.
`--allow_test_data` 없이도 이 데이터를 학습할 수 있으며, 실패·미지정 시연은 계속 제외합니다.
`--cache_images`는 크기를 조정한 영상을 CPU 메모리에 보관해 반복 학습의 읽기 비용을 줄입니다.
영상 전처리와 학습 라벨은 그대로 유지합니다.

### 학습 모델 평가

이미 생성·학습한 파일을 사용하는 명령입니다.

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/scripted_pen_bc_20261126/best.pt \
  --reset_mode demo --demo_dataset isaaclab/datasets/scripted_pen_20261126.hdf5 \
  --demo_episode demo_0 --episodes 1 --episode_seconds 15 --viz kit
```

검증용으로 남긴 시작 조건은 `--demo_episode demo_2`로 확인합니다.
`--action_source recorded`를 붙이지 않은 실행이 학습 모델 평가입니다.
자동 시연 생성기는 정답 펜 위치를 사용하지만, 학습된 정책의 입력은
손목 RGB와 관절 상태이며 생성기나 정답 펜 위치를 전달하지 않습니다.

자동 생성 성공과 학습 정책 성공은 별도 결과입니다. 자동 생성기는 로봇에 장착된 카메라만으로
펜을 찾는 정책이 아니므로, 생성 성공률을 카메라 정책의 성공률로 해석하지 않습니다.

### 자동 시연 영상·동작 확인

```bash
./isaaclab/run.sh replay \
  --dataset isaaclab/datasets/scripted_pen_20261126.hdf5 \
  --episode demo_0 --rgb --viz kit
```

기본 상태 재생은 저장된 성공 시연을 보여줍니다.
`--mode actions`를 추가하면 저장된 목표각으로 물리를 다시 실행합니다.

### 미래 목표각 예측 실험

`--target_offset 6`은 현재·과거 입력에서 6제어 프레임 뒤의 목표각을 학습합니다.
30 Hz에서는 0.2초 뒤의 목표이며, 미래 영상이나 펜 정답 위치를 정책 입력에 넣지 않습니다.
여러 동작을 묶어 출력하는 모델은 아니며, 목표 라벨의 시점만 바꾼 실험입니다.
기본값 0은 기존 목표각 학습을 유지합니다.

```bash
./isaaclab/run.sh train \
  --dataset isaaclab/datasets/scripted_pen_20261126.hdf5 \
  --allow_scripted_data --cache_images --target_offset 6 \
  --epochs 150 --batch_size 64 \
  --output isaaclab/checkpoints/scripted_pen_lookahead_next
```

이번 실험의 체크포인트는 `isaaclab/checkpoints/scripted_pen_lookahead_20261126/`에 있습니다.
5번의 CSV 코드도 체크포인트의 `target_offset`에 맞는 정답 시점을 비교하도록 되어 있습니다.

## 10. 자동 생성 및 관통 검사 결과 (2026-11-26)

자동 시연은 4개 모두 성공했고 저장한 명령의 물리 재실행도 성공했습니다.
기본 목표각 모델과 6프레임 미래 목표각 모델은 각각 고정 시작 조건 2회 평가에서 실패했습니다.
자동 생성 성공은 학습 모델의 성공을 의미하지 않습니다.
결과는 `isaaclab/reports/scripted_pen_summary_20261126.md`와 JSON에 기록했습니다.

기존 단일 시연 모델과 원본 명령을 같은 초기 상태에서 비교했습니다.
GPU 접촉 데이터의 최대 충돌체 겹침은 원본 명령 약 **0.41 mm**,
학습 모델 실행 약 **3.13 mm**였습니다. 과도한 겹침이 실제로 관측됐지만,
이 값만으로 완전한 통과 여부나 실패의 단일 원인을 확정할 수는 없습니다.

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/pen_debug_demo0_300/best.pt \
  --reset_mode demo --demo_dataset isaaclab/datasets/pen_debug_demo0.hdf5 \
  --demo_episode demo_0 --audit_contacts \
  --episodes 1 --episode_seconds 8 --viz kit
```

원본과 비교하려면 `--action_source recorded`를 추가합니다.
리포트의 `contact_audit.frames`에는 제어 프레임별 목표·실제 관절각과,
각 물리 스텝에서 수집한 접촉 분리 거리의 최솟값을 기록합니다.
음수 분리 거리는 충돌체 겹침을 뜻합니다. `max_detected_overlap_m`의 단위는 m입니다.
`contact_separations_available=false`는 깊이 미측정이며, 관통이 없다는 의미가 아닙니다.

현재 펜은 닫힌 Convex Hull 충돌체 4개를 사용하며 충돌 계산상 내부가 채워진 형상입니다.
시각 메시 내부를 채우는 작업만으로 솔버의 관통 문제가 해결되지는 않습니다.
그리퍼 구동 힘·닫힘 속도, 접촉 설정과 실제 집는 면의 충돌 형상을 점검하고,
물리 보강 후 바뀐 조건에서 시연을 다시 수집·평가해야 합니다.

## 11. 그리퍼 자체 검토

[그리퍼 검토 결과](reports/gripper_review_20261126.md)에 단면 그림과 실제 실행 속성을 기록했습니다.
손가락 전체를 각각 하나의 Convex Hull로 근사해 중간 홈이 막혀 있고,
현재의 두 손가락 독립 위치 구동은 실제 기어의 각도 결합을 완전히 재현하지 않습니다.
원본 USD와 Isaac Lab 실행 시 적용되는 토크·구동 설정도 구분해 확인했습니다.
펜의 근사만 바꿔서 실패가 해결된다고 판단할 수는 없습니다.

## 12. 구동·충돌 설정 조정 후 다시 수집하기

새 수집의 기본 구동 설정은 `precision`입니다. 원본 USD 대신 `scene.py`에서 생성하는
Isaac Lab 장면에 적용합니다. 기존 데이터와 체크포인트는 저장 당시 설정을 복원하므로
새 설정을 학습시키려면 데이터를 다시 수집해야 합니다.

| 부위 | Stiffness [N·m/rad] | Damping [N·m·s/rad] | 토크 제한 [N·m] | 속도 제한 [rad/s] |
|---|---:|---:|---:|---:|
| 팔 joint1–3 | 40 | 1.0 | 1.5 | 4.8 |
| 손목 joint4–5 | 20 | 0.5 | 0.52 | 4.8 |
| 그리퍼 주동축 | 2.0 | 0.08 | 0.08 | 0.8 |

그리퍼 종동축은 별도 모터 힘 없이 PhysX mimic으로 반대 방향 결합합니다.
펜 작업의 손가락 충돌체는 단일 Convex Hull에서 Convex Decomposition으로 변경했습니다.
물리는 480 Hz, Speculative CCD, 접촉 솔버 32/8 설정을 유지합니다.

기존 낮은 경로에서는 완전히 닫힌 손가락이 작업면 아래로 내려가므로 정상적인 접촉에서
닫힘이 막혔습니다. 팔·손목 gain을 높여 처짐을 줄이고, 파지 시 pitch를 `1.57 rad`,
TCP 높이를 `0.010 m`로 조정했습니다. 리프트 시 pitch는 `1.3 rad`로 바꿉니다.
이 세 값은 `precision` 자동 생성기의 기본값이며 명시적으로 변경할 수 있습니다.

```bash
cd ~/open_manipulator
./isaaclab/run.sh expert \
  --dataset isaaclab/datasets/pen_precision_next.hdf5 \
  --gripper_profile precision \
  --grasp_z 0.010 --pitch 1.57 --lift_pitch 1.3 \
  --episodes 8 --position_jitter 0.003 --yaw_jitter 0.03 \
  --audit_contacts --viz kit
```

`--audit_contacts`는 생성 데이터에 물리 스텝별 최댓값을 모은
`task/finger_overlap_m`과 측정 여부 `task/contact_separation_available`을 저장합니다.
충돌 깊이 미측정 프레임을 관통이 없는 프레임으로 해석하지 마세요.

`--gripper_stiffness`, `--gripper_damping`, `--gripper_effort`, `--gripper_velocity`로
그리퍼만 추가 조정할 수 있습니다. 서로 다른 설정으로 수집한 파일을 한 학습에 혼합하면
중단합니다. `legacy`는 종전 설정, `soft`는 그리퍼만 바꾼 비교용 설정입니다.

이번에 수집한 `pen_precision_20261126.hdf5`를 다시 학습하려면 새 출력 폴더를 지정합니다.
아래 설정은 총 8개 중 6개를 학습, 2개를 검증에 사용합니다.

```bash
./isaaclab/run.sh train \
  --dataset isaaclab/datasets/pen_precision_20261126.hdf5 \
  --allow_scripted_data --cache_images \
  --epochs 300 --batch_size 64 --validation_fraction 0.25 \
  --output isaaclab/checkpoints/pen_precision_next
```

이번 실행의 학습 폴더는 `isaaclab/checkpoints/pen_precision_bc_20261126/`입니다.
`demo_3`, `demo_4`는 검증 시연으로 분리했습니다.
**이 모델의 자율 리프트는 아직 실패합니다.** 아래는 실패 동작과 접촉 로그를 확인하는 명령입니다.

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/pen_precision_bc_20261126/best.pt \
  --reset_mode demo --demo_dataset isaaclab/datasets/pen_precision_20261126.hdf5 \
  --demo_episode demo_3 --episodes 1 --episode_seconds 15 \
  --audit_contacts --viz kit
```

저장 초기 상태를 쓰지 않고 새로운 home reset에서 실행하려면 다음을 사용합니다.
이 명령은 추가로 학습한 관절 관측 오차 보강 모델을 사용하며, 이 모델도 리프트에는 실패했습니다.

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/pen_precision_robust_bc_20261126/best.pt \
  --episodes 1 --episode_seconds 20 --seed 100 --audit_contacts --viz kit
```

위 두 명령은 손목 RGB와 관절 상태만으로 제어합니다.
`--action_source recorded`를 추가한 결과는 원본 명령 재생 검사로 구분합니다.

### 이번 재학습·시험 결과

| 시험 | 조건 | 결과 |
|---|---|---|
| 새 자동 물리 시연 | 위치 ±3 mm, yaw ±0.03 rad, 8개 | 8/8 성공, 최저점 약 6.1 cm 리프트 |
| 저장 명령 물리 재실행 | demo_3 초기 상태, 기록 목표각 | 1/1 성공 |
| 기본 BC 재학습 | 300 epoch, 학습 시작 조건 demo_0 및 검증 시작 조건 demo_3, 각 15초 | 0/2 성공 |
| 관측 오차 보강 BC | 300 epoch, demo_0 및 새 home reset(seed 100), 각 20초 | 0/2 성공 |

기본 BC의 검증 최적 모델은 epoch 283, 검증 loss 약 `0.00013245`였습니다.
관측 오차 보강 모델은 epoch 76, 검증 loss 약 `0.00603044`였습니다.
보강 모델의 학습 입력에는 관절각 표준편차 `0.01 rad`, 각속도 `0.03 rad/s`의 잡음을
추가했고, 절대 목표각이 유지되도록 델타 라벨도 함께 보정했습니다.
검증·정책 실행에는 잡음을 넣지 않습니다. 미래 상태나 펜 정답 위치를 정책 입력에 추가하지 않았습니다.

```bash
./isaaclab/run.sh train \
  --dataset isaaclab/datasets/pen_precision_20261126.hdf5 \
  --allow_scripted_data --cache_images \
  --epochs 300 --batch_size 64 --validation_fraction 0.25 \
  --joint_noise_std 0.01 --velocity_noise_std 0.03 \
  --output isaaclab/checkpoints/pen_precision_robust_next
```

보강 후 큰 관절 이탈은 줄었지만 펜 위에서 하강이 정체되고 공중에서 손가락을 닫았습니다.
두 모델의 평가에서 양손가락–펜 접촉 힘은 0이었습니다. 이번 실행에서는 학습 정책이
펜을 잡는 위치에 도달하지 못한 것이 먼저 확인됐으므로, 실패를 관통만으로 설명할 수 없습니다.
이 절의 비교 당시에는 구동값 조정으로 물리적인 파지는 확인했지만 학습 정책의 성공 모델은 없었습니다.
이후 재시도에서 확인한 초기 영상 기반 모델의 성공 결과는 14번에 기록했습니다.

성공한 물리 동작만 확인하려면 다음 명령을 사용합니다. **학습 정책 평가가 아니라 저장 명령 재실행**입니다.

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/pen_precision_bc_20261126/best.pt \
  --reset_mode demo --demo_dataset isaaclab/datasets/pen_precision_20261126.hdf5 \
  --demo_episode demo_3 --action_source recorded \
  --episodes 1 --episode_seconds 15 --audit_contacts --viz kit
```

세부 결과와 관절 궤적 비교 그림은 [구동 튜닝·재학습 보고서](reports/gripper_tuning_20261126.md)에 있습니다.
다음 학습 개선은 단순 gain 증가나 epoch 추가보다, 접근·하강·닫힘·리프트의 시간 흐름과
경로 이탈 복구를 배우도록 시계열 정책 및 복구 시연을 보강하는 방향이 필요합니다.

## 13. 낮은 접근 시연과 여러 프레임 목표를 이용한 재학습

그리퍼가 바닥에 약간 닿는 것은 실패 조건으로 삼지 않습니다. 작업면의 충돌·마찰은 유지하고,
펜 전체를 3 cm 이상 들어 양손가락 접촉과 낮은 수직 속도를 0.5초 유지하는 성공 판정도 유지합니다.
파지 TCP 목표를 기존 10 mm에서 **9.5 mm**로 낮춘 시험에서 실제 접촉 리프트에 성공했습니다.
이 설정은 Isaac Lab 생성 장면에서 사용합니다.

새 모델은 `--policy chunk`로 선택합니다. 현재·과거 손목 RGB와 현재 관절 상태에서
앞으로 48프레임의 **절대 목표각**을 예측합니다. 예비 실험에서는 12프레임마다 다시 관측했으나
하강이 정체돼, 본 비교에서는 48프레임을 실행한 뒤 다시 관측합니다.
30 Hz 기준 예측 범위와 재계획 간격은 각각 1.6초입니다. 학습 때 미래 명령은 정답 라벨로만
사용하며 미래 영상·정답 펜 위치는 입력하지 않습니다. CNN 기반 action-chunk BC이며
ACT Transformer를 설치하거나 학습한 것은 아닙니다.

낮은 접근 시연을 추가 생성하려면 새 파일명을 지정합니다.

```bash
./isaaclab/run.sh expert \
  --dataset isaaclab/datasets/pen_contact_chunk_next.hdf5 \
  --gripper_profile precision --grasp_z 0.0095 \
  --episodes 8 --position_jitter 0.004 --yaw_jitter 0.04 --seed 43 \
  --audit_contacts --viz kit
```

이번에 수집한 파일은 `pen_contact_chunk_20261126.hdf5`입니다.
동일한 물리 설정으로 생성했던 10 mm 접근 시연과 함께 학습합니다.
성공 판정이 검증된 시연만 선택하며 에피소드 전체를 검증용으로 분리합니다.
새 출력 폴더로 재학습하는 명령입니다.

```bash
./isaaclab/run.sh train \
  --dataset isaaclab/datasets/pen_contact_chunk_20261126.hdf5 \
            isaaclab/datasets/pen_precision_20261126.hdf5 \
  --policy chunk --chunk_size 48 --execute_steps 48 \
  --allow_scripted_data --cache_images \
  --epochs 300 --batch_size 64 --validation_fraction 0.25 \
  --joint_noise_std 0.003 --velocity_noise_std 0.01 \
  --output isaaclab/checkpoints/pen_chunk_contact_next
```

기존 `--policy step`과 과거 체크포인트는 그대로 실행할 수 있습니다.
새 체크포인트는 `omx-vision-chunk-bc-v1`이며, 실행기가 저장된 모델 종류와 구간 길이를 자동으로 복원합니다.
에피소드 끝의 목표는 마지막 성공 목표로 채우며 다른 시연으로 넘어가지 않습니다.
학습 중 관절 관측 잡음은 절대 목표각 라벨을 바꾸지 않습니다.

자동 생성 시연의 고정된 동작 순서에 맞춘 비교 모델은 위 학습 명령에 `--time_conditioned`를
추가하고 출력 폴더를 새 이름으로 지정합니다. 입력에 에피소드 시작 후 경과시간을 추가합니다.
시간은 제어 프레임 수에서 계산하며, 데이터의 최대 학습 시점에서 멈춰 마지막 자세를 유지하도록
조건을 제한합니다. 고정된 시작 자세와 비슷한 실행 시간에 맞춘 실험이며, 넓은 작업 공간에서
자유롭게 펜을 탐색하는 정책으로 검증한 것은 아닙니다.

재계획 chunk 모델은 평가 시 `--execute_steps 12`처럼 실행 구간 길이를 바꿀 수 있으며,
실제 사용 길이는 JSON에 기록합니다. 14번의 전체 동작 예측 모델은 항상 구간 전체를 실행합니다.
경과시간 입력 여부와 전체 동작 예측 여부는 체크포인트에 저장합니다.

본 비교의 재계획 모델은 검증 시작 조건에서 실패했습니다. 경과시간 모델은 같은 조건에서
최저점 약 1.26 cm까지 들어 올렸지만 3 cm 이상 유지하는 성공 판정에는 실패했습니다.
최종적으로 성공한 제한된 전체 동작 예측 모델은 아래 14번입니다.

## 14. 초기 영상에서 전체 동작 예측

이 방식은 시작할 때의 손목 RGB와 관절 상태에서 **256프레임의 절대 관절 목표를 한 번에 예측**합니다.
30 Hz 기준 약 8.53초의 동작이며, 실행이 끝나면 마지막 목표를 유지합니다.
그리퍼가 내려가거나 닫히는 중간에 다시 예측하지 않아 단계 전환이 정체되는 문제를 피합니다.

모델 입력은 초기 관측뿐입니다. `policy` 실행은 저장 목표각이나 IK 생성기를 읽어 제어하지 않습니다.
ROS·Docker·Leader 없이 다음 명령으로 실행합니다.

```bash
cd ~/open_manipulator
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/pen_trajectory_contact_20261126/best.pt \
  --episodes 3 --episode_seconds 15 --seed 100 --audit_contacts --viz kit
```

학습에 넣지 않은 `pen_contact_chunk_20261126.hdf5:demo_7` 초기 상태에서 확인하려면:

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/pen_trajectory_contact_20261126/best.pt \
  --reset_mode demo --demo_dataset isaaclab/datasets/pen_contact_chunk_20261126.hdf5 \
  --demo_episode demo_7 --episodes 1 --episode_seconds 15 --audit_contacts --viz kit
```

재학습 명령입니다. 새 출력 폴더를 사용합니다.

```bash
./isaaclab/run.sh train \
  --dataset isaaclab/datasets/pen_contact_chunk_20261126.hdf5 \
            isaaclab/datasets/pen_precision_20261126.hdf5 \
  --policy chunk --chunk_size 256 --execute_steps 256 --episode_start_only \
  --allow_scripted_data --cache_images \
  --epochs 1500 --batch_size 16 --validation_fraction 0.25 \
  --joint_noise_std 0.003 --velocity_noise_std 0.01 \
  --output isaaclab/checkpoints/pen_trajectory_contact_next
```

원본 시연 16개(총 3536프레임) 중 12개를 학습, 4개를 검증에 사용했습니다.
이 모델은 각 시연의 **첫 관측만 입력**하므로 epoch당 학습 샘플은 12개입니다.
각 입력의 정답은 시연 전체의 관절 목표이며, 256프레임까지 부족한 부분은 마지막 성공 목표로 채웁니다.
최적 체크포인트는 epoch 1499, 검증 loss 약 `0.00381111`입니다.
이 모델은 경과시간을 입력으로 받지 않으며, 예측한 구간을 프레임 순서대로 실행합니다.

| 물리 실행 평가 | 결과 |
|---|---|
| 학습 미사용 demo_7 초기 상태 | 1/1 성공 |
| 새 home reset, seed 100, 3개 위치·방향 | 3/3 성공 |
| 실제 펜 전체 최저점 최대 높이 | 약 6.19~6.26 cm |
| 성공 유지 시간 | 각 0.5초 |
| 최대 측정 손가락–펜 충돌체 겹침 | 약 0.01195 mm |

합계 **4/4 성공**이며, 보고서의 `action_source=policy`, `plan_predictions=1`을 확인했습니다.
결과는 [재학습 보고서](reports/pen_contact_retrain_20261126.md)에, 프레임별 관절·접촉 로그는
`reports/pen_trajectory_contact_holdout_20261126.json`과
`reports/pen_trajectory_contact_home_20261126.json`에 있습니다.

**적용 범위:** 고정된 로봇 초기 자세, 펜 중심 `(0.24, 0) m` 주변 XY ±4 mm와 yaw ±0.04 rad입니다.
실행 중 펜이 움직이거나 집기에 실패하면 다시 찾아 보정하는 기능은 없습니다.
넓은 위치·방향에서의 탐색과 실제 로봇의 자율 파지는 별도 검증이 필요합니다.
