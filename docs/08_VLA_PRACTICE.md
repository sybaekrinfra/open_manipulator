# 8. 데이터 변환부터 Isaac 실행까지 따라 하기

실물 시연까지 이어가려면 [10장 전체 실습](10_REAL_WORKFLOW.md)을 사용합니다. 이 장의 2-step 체크포인트는 연결 시험용이며 실물 실행에 사용하지 않습니다.

## 먼저: 전체 과정을 한 명령으로 실행

처음이라면 아래 명령부터 실행합니다. 이 장 아래의 개별 단계를 자동으로 수행하고 결과 페이지를 만듭니다.

```bash
cd ~/open_manipulator
./vla/run.sh lesson --viz kit
```

끝나면 터미널의 `결과 페이지: .../index.html`을 엽니다. 경로 변수 없이 새 폴더에 결과를 저장하므로 반복 실행할 수 있습니다. 단계가 실패하면 그 단계에서 멈추고 로그를 남깁니다. 준비 파일이 없다면 [7장](07_LESSON_PLAN.md)을 확인합니다.

### 실제로 끝까지 실행한 결과 보기

2026-12-03에 위 경로를 `--max_steps 60`으로 끝까지 수행했습니다. [실제 실행 결과 페이지](assets/manual_verified_20261203/index.html)를 열면 단계별 시간과 원본 로그를 확인할 수 있습니다. 아래의 개별 단계는 이 자동 실행이 내부에서 하는 일을 직접 수행하는 방법입니다.

| 실제 실행 단계 | 소요 시간 | 실제 결과 |
|---|---:|---|
| setup | 3.7초 | LeRobot·torch·transformers import 통과 |
| convert | 24.1초 | 학습 892프레임, 검증 396프레임 생성 |
| base_infer | 15.8초 | 50×6 출력, 실제 모델 추론 구간 약 0.261초 |
| train | 16.0초 | 2-step 학습·검증·체크포인트 저장 |
| reload | 14.1초 | 저장 모델 재로드, 추론 구간 약 0.328초 |
| sim | 41.4초 | Kit 실행, 60스텝·12회 재추론, 리프트 실패 |

모델 캐시가 준비된 이 PC에서 전체는 약 115초였습니다. 단계 소요 시간에는 Python·모델·Isaac 시작 시간이 포함되므로 모델 추론 시간과 다릅니다. 처음 다운로드하거나 다른 PC에서 실행하면 시간이 달라집니다.

![전체 6단계를 실행한 뒤 생성된 실제 결과 페이지](assets/manual_verified_20261203/result_page.png)

*실제 실행 결과 페이지입니다. 각 단계의 로그 링크를 눌러 원본 출력을 확인할 수 있습니다.*

실행 종료 후 결과는 아래와 같았습니다.

```text
전체 연결 완료: True
steps: 60
replans: 12
mean_inference_seconds: 약 0.141
bounded_action_steps: 60
simulated_lift_success: False
test_only: True
domain_shift: True
robot_commands_sent: False
```

`전체 연결 완료: True`는 6단계가 모두 실행됐다는 뜻입니다. `simulated_lift_success: False`는 펜을 못 들었다는 뜻입니다. **지금 이 명령을 끝까지 실행하면 데이터·모델·가상 제어 연결은 확인할 수 있지만, 성공한 VLA 펜 리프트가 만들어지는 것은 아닙니다.** 가상 리프트를 실제로 확인한 기존 CNN 실행은 [9장](09_MONAMI_CASE.md)에 있습니다.

이 장에서는 **저장된 시연을 LeRobot으로 변환하고, SmolVLA를 추론·짧게 학습한 뒤 Isaac의 가상 로봇에 연결**합니다. 실물 로봇에 명령하지 않습니다. 실물 OMX, Leader, USB 카메라, Docker의 ROS launch를 켜지 않아도 이 장을 진행할 수 있습니다.

이번 실습의 완료 기준은 데이터·모델·시뮬레이션 연결입니다. **펜을 들어 올리는 성공 시연을 재현하는 수업은 아닙니다.** 현재 준비된 모델은 연결 시험용이며, 리프트 성공을 검증하지 않았습니다. 학습용 성공 시연을 추가하는 본학습은 마지막 절에서 구분합니다.

![SmolVLA 시험 모델을 실행한 Isaac 장면](assets/monami_20261203/vla/04_result.png)

*현재 구현의 실제 가상 화면입니다. LeIsaac 포팅이나 펜 리프트 성공을 보여주는 사진은 아닙니다. 기존 가상 CNN 정책의 리프트 장면 및 실물·가상 카메라 비교는 [9장](09_MONAMI_CASE.md)에서 확인합니다.*

## 8.1. 개별 실행에 필요한 파일

모든 명령은 **호스트의 같은 터미널**에서 저장소 루트를 기준으로 실행합니다. uv나 별도 가상환경을 만들지 않습니다.

| 준비 항목 | 확인할 내용 |
|---|---|
| 저장소 | `~/open_manipulator`에 이 코드가 있어야 합니다. |
| Isaac | `~/isaacsim/python.sh`, `~/IsaacLab`이 설치돼 있어야 합니다. |
| GPU·화면 | 확인한 장비는 RTX 6000 Ada 약 48GiB입니다. Kit 화면은 로컬 데스크톱이 필요합니다. 다른 GPU의 최소 사양을 검증한 문서는 아닙니다. |
| 모델 | 최초 모델 다운로드에는 인터넷과 캐시 공간이 필요합니다. 모델 revision은 코드에 고정돼 있습니다. |
| 실습 데이터 | 아래 자료는 Git에 없으므로 별도 복사하거나 이 실습 PC의 자료를 사용해야 합니다. |

개별 실행에서 사용하는 파일은 다음과 같습니다. 6장의 자동 실행은 원본 HDF5로 새 bundle과 시험 모델을 만들기 때문에 빠른 실행용 기존 모델이 없어도 됩니다.

```text
isaaclab/datasets/real_pen_001.hdf5           # 직접 변환 실습의 원본
vla/datasets/real_pen_001/omx_manifest.json   # 빠른 실행용 변환 자료
vla/datasets/real_pen_001/train/             # 빠른 실행용 학습 분리
vla/datasets/real_pen_001/validation/        # 빠른 실행용 검증 분리
vla/checkpoints/smolvla_pipeline_v3_20261203/best/  # 빠른 실행용 시험 모델 전체 폴더
```

체크포인트는 `model.safetensors` 하나만 복사하지 않습니다. 같은 폴더의 `config.json`, 전후처리 설정·정규화 통계, `omx_policy.json`도 필요합니다. 모델이 만들어진 데이터와 에피소드 분리가 일치해야 합니다. 새 PC는 `requirements.txt`만으로 Isaac 전체가 설치되지 않으므로 7장의 설치 경로부터 확인합니다.

## 8.2. 환경 확인과 이번 실습 경로 만들기

먼저 실행합니다.

```bash
cd ~/open_manipulator
./vla/setup.sh
```

마지막에 `Imports OK. No model download or robot connection.`이 나오면 추가 패키지 import 검사를 통과한 것입니다. 사용 버전은 LeRobot 0.4.4, torch 2.10.0+cu128, transformers 4.57.6, numpy 2.5.3입니다. 기존 추가 패키지가 없으면 별도 패키지 경로에 설치하며, 기존 Isaac의 torch·numpy는 교체하지 않습니다.

이어서 같은 터미널에서 아래 변수를 설정합니다. 날짜와 프로세스 번호로 실습 이름을 구분해 이전 결과를 덮어쓰지 않습니다.

```bash
VLA_LESSON_RUN="class_$(date -u +%Y%m%dT%H%M%S)_$$"
VLA_LESSON_BUNDLE="vla/datasets/$VLA_LESSON_RUN"
VLA_LESSON_CHECKPOINT="vla/checkpoints/$VLA_LESSON_RUN"
printf '이번 실습 이름: %s\n' "$VLA_LESSON_RUN"
```

새 터미널로 바꾸면 변수가 유지되지 않습니다. 아래 직접 변환부터 다시 시작할 때는 이 절의 변수 설정도 다시 실행합니다.

## 8.3. 준비된 모델로 먼저 화면 보기 — 선택 실습

8.1절의 빠른 실행용 데이터·모델이 준비돼 있다면 바로 실행할 수 있습니다. 원본 HDF5만 배포받았다면 이 절은 건너뛰고 8.4절부터 진행합니다.

```bash
./vla/run.sh sim \
  --bundle vla/datasets/real_pen_001 \
  --checkpoint vla/checkpoints/smolvla_pipeline_v3_20261203/best \
  --allow_test_policy --max_steps 60 --replan_steps 5 --viz kit \
  --report "vla/reports/${VLA_LESSON_RUN}_ready_sim.json"
```

Isaac이 시작되고 가상 로봇과 펜이 보입니다. 60 제어 스텝 뒤 자동 종료됩니다. 시뮬레이션 시간으로는 30Hz에서 약 2초지만, 환경 시작과 추론 시간이 추가되므로 실제 대기 시간은 더 깁니다. 짧거나 제한된 동작만 보일 수 있으며, 펜을 못 들어도 연결 시험 자체가 실패한 것은 아닙니다.

화면 없는 환경에서는 `--viz kit`을 `--viz none`으로 바꿉니다. `--allow_test_policy`는 시험 모델을 **시뮬레이션에서** 허용하는 옵션입니다. 실물 실행 옵션이 아닙니다. 같은 명령을 다시 실행하려면 보고서 파일 이름을 바꿉니다.

## 8.4. 실물 시연 HDF5를 LeRobot으로 변환

지금부터는 각자 새 결과를 만드는 전체 실습입니다. 원본이 준비됐는지 확인합니다.

```bash
ls -lh isaaclab/datasets/real_pen_001.hdf5
```

파일이 없다면 준비된 실습 데이터를 복사하거나 직접 수집한 자료를 준비합니다. 없는 파일을 다운로드하는 명령은 제공하지 않습니다. 직접 수집할 때는 [실물 시연과 데이터](03_REAL_DATA.md)의 수집 절차가 선행됩니다.

```bash
./vla/run.sh convert \
  --dataset isaaclab/datasets/real_pen_001.hdf5 \
  --validation_episode demo_3 \
  --output "$VLA_LESSON_BUNDLE"
```

완료 시 아래와 같은 메시지를 확인합니다. 경로는 이번 실습 이름에 따라 달라집니다.

```text
train: demo_0, 594 frames
train: demo_8, 298 frames
validation: demo_3, 396 frames
LeRobot bundle saved: ... No upload or robot commands.
```

원본의 실패 시연 6개는 이 성공 시연 학습용 변환에서 제외합니다. 학습과 검증을 에피소드 단위로 나누며, 정규화 통계에도 검증 에피소드를 넣지 않습니다. 원본 시간의 작은 흔들림은 과거 샘플을 유지하는 방식으로 일정 주기에 맞추고, 원본 시각도 저장합니다.

| 필드 | 학습자가 확인할 의미 |
|---|---|
| `observation.state` | 현재 6개 관절각, rad |
| `observation.images.camera1` | 기록된 손목 RGB 영상 |
| `action` | 기록된 6개 절대 목표각, rad |
| `task` | 작업 지시문 |
| `source_time` | 원본 시각과 에피소드 경과 시각 |

관절 순서는 `joint1`~`joint5`, `gripper_joint_1`입니다. mimic 손가락은 독립 액션이 아닙니다. 다음 명령으로 manifest의 분리를 확인합니다.

```bash
python3 - "$VLA_LESSON_BUNDLE/omx_manifest.json" <<'PY'
import json, sys
info = json.load(open(sys.argv[1]))
print('관측 출처:', info['observation_domain'])
print('액션 단위:', info['action_units'])
print('관절 순서:', info['joint_names'])
for split, episodes in info['splits'].items():
    print(split, [(item['source_episode'], item['frames']) for item in episodes])
PY
```

확인 질문: 관절 상태와 목표각을 서로 다른 필드로 저장하는 이유는 무엇인가요? 같은 에피소드의 프레임을 무작위로 학습·검증에 나누면 무엇을 잘못 평가하게 될까요?

## 8.5. 사전학습 SmolVLA 추론

```bash
./vla/run.sh infer \
  --bundle "$VLA_LESSON_BUNDLE" \
  --report "vla/reports/${VLA_LESSON_RUN}_base.json"
```

검증 첫 관측의 영상·상태·지시문을 모델에 넣습니다. `action_shape: [50, 6]`, `finite: true`, `robot_commands_sent: false`를 확인합니다. 50은 한 번에 예측한 행동 구간 길이, 6은 제어 관절 수입니다. `inference_seconds`는 이번 실행에서 측정한 시간입니다.

이 명령은 저장 관측을 사용하므로 실제 USB 카메라를 열지 않습니다. 학습용 통계로 역정규화한 출력이라도 사전학습 모델이 OMX의 실제 파지 동작에 맞춰진 것은 아닙니다. 첫 목표와 현재 관절의 차이는 `max_first_jump_rad`로 확인합니다.

## 8.6. 2-step 미세조정 연결 시험

```bash
./vla/run.sh train \
  --bundle "$VLA_LESSON_BUNDLE" \
  --output "$VLA_LESSON_CHECKPOINT" \
  --steps 2 --batch_size 2 --validate_every 2 \
  --validation_batches 1 --pipeline_test
```

학습·역전파·검증·저장이 실행됩니다. 마지막의 `Saved .../best; test_only=True`를 확인합니다. 2-step 학습에서는 손실이 증가할 수도 있습니다. 이 실습은 개선된 집기 정책을 만드는 과정이 아니라 모델 학습 경로를 확인하는 과정입니다.

`--validation_batches 1`은 검증 첫 배치만 확인하는 시험 설정입니다. 전체 검증 점수라고 소개하지 않습니다. 체크포인트의 `omx_policy.json`에서 `test_only`와 출처를 확인합니다.

```bash
python3 - "$VLA_LESSON_CHECKPOINT/best/omx_policy.json" <<'PY'
import json, sys
info = json.load(open(sys.argv[1]))
print('test_only:', info['test_only'])
print('학습 스텝:', info['steps'])
print('실물 성공 검증:', info['physical_success_verified'])
PY
```

## 8.7. 저장한 모델 재로드

```bash
./vla/run.sh infer \
  --bundle "$VLA_LESSON_BUNDLE" \
  --checkpoint "$VLA_LESSON_CHECKPOINT/best" \
  --report "vla/reports/${VLA_LESSON_RUN}_reloaded.json"
```

`pretrained_only: false`, `test_only: true`와 50×6 출력을 확인합니다. 모델 파일뿐 아니라 학습 때의 정규화 통계와 전후처리도 함께 읽습니다. 다른 원본 데이터나 다른 에피소드 분리의 bundle을 섞으면 거절됩니다.

확인 질문: 출력이 유한하고 차원이 맞는다는 사실과 실제로 펜을 잡는다는 사실은 어떻게 다른가요?

## 8.8. 새 Isaac 관측으로 반복 추론

```bash
./vla/run.sh sim \
  --bundle "$VLA_LESSON_BUNDLE" \
  --checkpoint "$VLA_LESSON_CHECKPOINT/best" \
  --allow_test_policy --max_steps 60 --replan_steps 5 --viz kit \
  --report "vla/reports/${VLA_LESSON_RUN}_sim.json"
```

가상 손목 카메라의 새 RGB와 현재 관절을 사용합니다. 5스텝마다 남은 예측을 버리고 새 관측으로 다시 추론합니다. 60스텝을 정상 완료하면 재추론은 12회입니다. 화면을 닫아 일찍 종료했다면 실제 실행 횟수는 줄어들 수 있습니다.

예측각에는 가상 관절 범위와 스텝당 속도 제한을 적용합니다. 현재 구현은 동기식이므로 모델 추론 중에는 가상 시간이 진행되지 않습니다. 실제 로봇에서 같은 주기로 동작할 수 있다는 검증은 아닙니다. 원본이 실물 영상이므로 가상 영상으로 바뀌는 이 시험에는 `domain_shift: true`가 기록됩니다.

완료 후 결과를 읽습니다.

```bash
python3 - "vla/reports/${VLA_LESSON_RUN}_sim.json" <<'PY'
import json, sys
info = json.load(open(sys.argv[1]))
for key in ('steps', 'replans', 'mean_inference_seconds', 'bounded_action_steps',
            'simulated_lift_success', 'test_only', 'domain_shift', 'robot_commands_sent'):
    print(f'{key}: {info[key]}')
PY
```

| 항목 | 결과를 읽는 방법 |
|---|---|
| `steps`, `replans` | 가상 제어와 새 관측 재추론이 수행됐는지 확인합니다. |
| `bounded_action_steps` | 출력이 제한된 스텝 수입니다. 많다고 좋은 정책인 것은 아닙니다. |
| `simulated_lift_success` | 가상 리프트의 실제 측정 결과입니다. 연결 성공과 구분합니다. |
| `test_only` | 짧은 학습 시험 모델임을 표시합니다. |
| `domain_shift` | 학습 영상과 평가 영상의 출처가 달라졌음을 표시합니다. |
| `robot_commands_sent` | 이 실습에서는 `false`입니다. |

2026-12-03에 확인한 10스텝 시험은 재추론 2회, 평균 약 0.20초, 제한 적용 10/10스텝, 리프트 실패였습니다. 학습자가 실행한 60스텝의 결과는 각자 생성한 보고서를 기준으로 적습니다. 이전 측정값을 자기 결과로 복사하지 않습니다.

## 8.9. 자주 막히는 지점

| 증상 | 확인할 것 |
|---|---|
| 원본·bundle·체크포인트가 없음 | Git에 포함되지 않는 실습 자료를 받았는지 확인합니다. 빠른 실행과 직접 학습 경로의 준비물이 다릅니다. |
| 출력 파일이나 폴더가 이미 있음 | 이전 결과를 덮어쓰지 않습니다. 새 실습이면 8.2절 변수부터 다시 설정합니다. 한 단계만 재실행할 때는 출력/보고서 이름을 새로 지정합니다. |
| 새 터미널에서 경로가 비어 있음 | 실습 변수가 초기화됐습니다. 같은 터미널을 사용하거나 자신이 만든 경로를 다시 지정합니다. |
| 모델 다운로드가 안 됨 | 인터넷·디스크 공간·고정 revision의 캐시 준비 여부를 확인합니다. |
| CUDA 메모리 부족 | 다른 GPU 작업을 확인하고 강사와 배치 크기를 조정합니다. 확인하지 않은 시스템 패키지 업그레이드로 해결하지 않습니다. |
| Kit 화면이 안 열림 | 로컬 데스크톱에서 실행하거나 화면 없는 시험은 `--viz none`을 사용합니다. |
| test-only 정책이 거절됨 | 연결 시험을 Isaac에서 할 때 `--allow_test_policy`를 넣습니다. |
| 로봇은 보이지만 못 집음 | 이 장의 준비된 모델은 집기 성공 모델이 아닙니다. 보고서의 제한 횟수·성공 여부를 구분합니다. |

## 8.10. 본학습으로 넘어가는 조건

연결 시험 이후에는 성공 시연을 더 모으고, 시작 조건·접근·파지·유지와 카메라 가림을 검토합니다. 새 원본 HDF5와 독립 평가 조건을 준비한 뒤 같은 변환기로 새 bundle을 만듭니다. 가상에서 정책 성능을 평가하려면 가상 영상 시연으로 학습한 모델을 별도로 준비합니다.

본학습에서는 예를 들어 `--steps 20000 --batch_size 4 --validate_every 1000`을 사용하며 `--pipeline_test`, `--validation_batches`는 뺍니다. 전체 검증 분리를 사용하지만 이 설정만으로 리프트 성공이 보장되지는 않습니다. 현재 3개 성공 시연으로 긴 본학습을 완료했다고 설명하지 않습니다.

이 장에서 LeIsaac OMX 포팅, GR00T 학습, 실제 로봇의 VLA 배포는 수행하지 않습니다. 현재 `isaaclab/run.sh deploy`는 이전 CNN용이며 이 VLA 체크포인트와 호환되지 않습니다. 다음 수업은 ACT 기준 모델과 SmolVLA의 독립 평가, 그리고 검증한 실물 반복 관측 제어로 확장합니다.

구현 세부사항은 [VLA 개발 안내](../vla/README.md), 실험 원본 기록은 [첫 적용 결과](../vla/RESULTS_20261203.md), 교육 설계는 [수업 구성](07_LESSON_PLAN.md)을 참고합니다.
