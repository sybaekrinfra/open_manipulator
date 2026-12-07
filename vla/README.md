# LeRobot + SmolVLA + Isaac

이 폴더는 기존 ROS·Isaac 환경을 유지하면서 **LeRobotDataset → 공식 SmolVLA → Isaac의 반복 관측/제어**를 연결합니다. 2026-12-03에 데이터 변환, 실제 사전학습 가중치 추론, 짧은 미세조정, 저장/재로드, Isaac 실행을 확인했습니다. **펜 리프트 성능이나 실물 VLA 배포를 검증한 상태는 아닙니다.**

그대로 실행하는 절차는 [실행 매뉴얼](../docs/README.md), 브라우저용 자료는 [HTML 목차](../docs/html/index.html)에 있습니다. 이전 CNN 체크포인트와 새 VLA 체크포인트는 형식이 다릅니다.

처음에는 `./vla/run.sh lesson --viz kit` 한 명령으로 환경 확인·변환·추론·짧은 학습·재로드·Isaac 실행을 진행합니다. 매번 새 결과 폴더를 만들고 마지막에 단계별 로그가 연결된 `index.html` 경로를 출력합니다. 이 명령은 2-step 연결 시험이며 실물 로봇을 움직이지 않습니다.

**실제 데이터 수집 → 미세조정 → 가상 시연 → 실물 시연**은 [10장 따라하기](../docs/10_REAL_WORKFLOW.md), [브라우저 문서](../docs/html/10_REAL_WORKFLOW.html)를 사용합니다. `run.sh real`은 기본적으로 실제 카메라·관절의 읽기/추론만 수행합니다. `--execute`는 학습한 실물 데이터 모델과 같은 시작 자세의 Isaac 보고서가 있어야 사용할 수 있으며, 2-step 시험 모델은 거절합니다. 새 ROS 어댑터의 합성 환경 시험은 완료했지만 실제 VLA 파지는 아직 검증하지 않았습니다.

목표 흐름에는 **VLA 모방학습 → 가상 평가 → 데이터 증강·추가 학습 → 재평가 → 실물 시연**이 포함됩니다. 현재 실행기는 증강 전 기준 모델 경로입니다. VLA 영상 증강, 기존 모델의 추가 학습, 가상 성공 시연 생성과 실물·가상 혼합 학습은 아직 연결하지 않았습니다. 기존 CNN의 `--image_augmentation`을 VLA에도 지원한다고 해석하지 않습니다. 10장의 10.6.1~9.6.3에 증강 단계의 데이터 조건과 미구현 범위를 정리했습니다.

교육생은 [따라 하는 VLA 실습 Markdown](../docs/08_VLA_PRACTICE.md) 또는 [실습 HTML](../docs/html/08_VLA_PRACTICE.html)을 사용합니다. 준비된 모델로 바로 보기, 각자 새 결과 만들기, 단계별 기대 출력과 문제 해결을 순서대로 정리했습니다.

실제 Isaac 캡처와 실물 손목 영상은 [Monami 실행과 화면 확인](../docs/html/09_MONAMI_CASE.html)에 있습니다. 가상 CNN 리프트 성공과 VLA 연결 시험을 구분합니다.

## 1. 환경 — uv·가상환경 사용 없음

설치된 `~/isaacsim/python.sh`를 사용합니다. LeRobot 추가 패키지는 `isaaclab/.deps/smolvla`에서만 노출하며 기존 torch·numpy를 교체하지 않습니다.

```bash
cd ~/open_manipulator
./vla/setup.sh
```

기존 추가 패키지가 있으면 import와 LeRobot 버전을 확인합니다. 없는 PC에서는 `requirements.txt`의 추가 패키지를 `pip --target --no-deps`로 설치합니다. 이 파일은 Isaac의 기본 패키지까지 설치하는 전체 환경 명세가 아닙니다. 확인한 기본 환경은 Python 3.12, torch `2.10.0+cu128`, transformers `4.57.6`, numpy `2.5.3`, LeRobot `0.4.4`입니다. 다른 조합은 별도 검증이 필요합니다.

SmolVLA는 `lerobot/smolvla_base` revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`, VLM 설정·토크나이저는 revision `4cde9d208e19519c36917aa170fffc7e381aa0ad`로 고정합니다. 최초 실행은 Hugging Face 모델을 로컬 캐시에 다운로드할 수 있습니다. 업로드·로그인은 이 경로에 필요하지 않습니다.

## 2. 기존 시연을 LeRobot으로 변환

현재 수집·기록 절차는 [실물 가이드](../isaaclab/PEN_LIFT_Real.md)를 재사용합니다. 기존 HDF5를 LeRobot에 직접 넣지 않고 변환합니다. 아래 출력이 이미 있으면 새 경로를 선택합니다.

```bash
./vla/run.sh convert \
  --dataset isaaclab/datasets/real_pen_001.hdf5 \
  --validation_episode demo_3 \
  --output vla/datasets/real_pen_001
```

유효한 성공 시연만 선택합니다. 실제 자료는 사람 성공 라벨, 가상 자료는 검증된 리프트 기준을 사용합니다. 같은 변환 입력에 실물·가상 자료를 섞지 않습니다. 에피소드 단위로 `train/`, `validation/`을 따로 생성하므로 정규화 통계에도 검증 에피소드를 섞지 않습니다.

| LeRobot 필드 | 내용 |
|---|---|
| `observation.state` | 6개 실제 또는 가상 관절각, rad |
| `observation.images.camera1` | 실제 기록 RGB 또는 가상 wrist RGB |
| `action` | 해당 관측에서 기록한 6개 절대 목표각, rad |
| `task` | 작업 지시문 |
| `source_time` | 원본 시각·에피소드 경과 시각 |

단위와 관절 순서는 manifest에 보존합니다. mimic 관절은 액션에서 제외합니다. 수신 시각에 작은 흔들림이 있으므로 과거 샘플을 유지하는 방식으로 일정 주기에 재표본화하고 원본 시각을 남깁니다. RGB는 손실 없는 이미지 기반 LeRobotDataset으로 저장합니다. 비디오 인코더나 TorchCodec 설치는 필요하지 않습니다.

현재 변환 결과는 학습 `demo_0` 594프레임 + `demo_8` 298프레임, 검증 `demo_3` 396프레임입니다. `omx_manifest.json`에 원본 파일 SHA256, 출처, 성공 판정 방식, 분리를 남깁니다. 이 데이터 수는 연결 시험용이며 교육용 성능 자료로 충분하다고 판단하지 않습니다.

## 3. 사전학습 모델 추론 — 로봇 이동 없음

```bash
./vla/run.sh infer --bundle vla/datasets/real_pen_001 \
  --report vla/reports/base_probe_새이름.json
```

검증 에피소드의 저장 관측으로 실제 SmolVLA 가중치를 추론합니다. 모델은 50×6 행동 구간을 출력합니다. 새 작업의 학습용 통계로 정규화/역정규화하지만, 그 사실만으로 사전학습 행동이 OMX에 보정된 것은 아닙니다. 출력값을 그대로 실물에 보내지 않습니다.

## 4. 미세조정 연결 시험

```bash
./vla/run.sh train --bundle vla/datasets/real_pen_001 \
  --output vla/checkpoints/smolvla_connection_001 \
  --steps 2 --batch_size 2 --validate_every 2 --validation_batches 1 --pipeline_test

./vla/run.sh infer --bundle vla/datasets/real_pen_001 \
  --checkpoint vla/checkpoints/smolvla_connection_001/best \
  --report vla/reports/connection_probe_001.json
```

정책·손실·전후처리는 공식 LeRobot을 사용하며, 학습 루프와 OMX 데이터 연결은 이 저장소의 어댑터입니다. 2-step 시험은 학습·검증 손실과 체크포인트 저장 경로를 확인하는 용도이며 `test_only=true`입니다. 짧은 시험에서 손실이 내려간다는 보장은 없습니다. `best/`에는 가중치와 함께 정규화 통계·토크나이저 설정·출처를 저장합니다. 에피소드 경계를 넘는 행동 구간의 패딩 마스크도 전달합니다.

성공 시연을 충분히 확보한 뒤 실제 미세조정은 새 데이터 bundle과 새 출력 경로로 수행합니다. 예를 들어 `--steps 20000 --batch_size 4 --validate_every 1000`을 사용하고 `--pipeline_test`와 `--validation_batches`는 뺍니다. 기본 검증은 전체 검증 분리를 사용합니다. 현재 3개 시연만으로 이 긴 학습을 수행했다고 기록하지 않습니다. [사용 버전 공식 가이드](https://huggingface.co/docs/lerobot/v0.4.4/smolvla)는 작업 데이터 약 50개 시연을 시작점으로 권장합니다.

## 5. Isaac에서 반복 관측으로 실행

위에서 만든 연결 시험 체크포인트를 사용합니다. **가상 로봇만 움직이며 ROS 명령을 발행하지 않습니다.**

```bash
./vla/run.sh sim --bundle vla/datasets/real_pen_001 \
  --checkpoint vla/checkpoints/smolvla_connection_001/best \
  --allow_test_policy --max_steps 60 --replan_steps 5 --viz kit \
  --report vla/reports/isaac_connection_001.json
```

화면 없이 확인하려면 `--viz none`을 사용합니다. `--max_steps`만큼 실행하고 Isaac을 종료합니다. 모델은 새 wrist RGB와 현재 관절을 받고, 5스텝마다 이전 구간을 버리고 다시 예측합니다. 현재 구현은 동기식 추론입니다. 추론 중에는 시뮬레이션 시간을 진행하지 않으므로 실제 시간 제어가 검증된 것은 아닙니다.

예측각은 가상 관절 제한·스텝당 속도 제한을 적용합니다. 제한이 적용된 스텝 수와 실제 시뮬레이션 리프트 성공 여부를 보고서에 남깁니다. 큰 출력을 계속 제한했다고 좋은 정책으로 평가하지 않습니다. 펜의 정답 상태는 성공 측정에만 쓰며 정책 입력에 넣지 않습니다.

실물 자료로 학습한 모델을 가상 영상에 적용하는 것은 관측 도메인이 바뀌는 시험입니다. `domain_shift=true`로 기록합니다. 가상 환경의 정책 성능을 평가하려면 별도 가상 시연을 같은 방식으로 변환·학습하고, 새 가상 조건에서 반복 평가해야 합니다.

## 6. 완료 범위와 다음 단계

실측 결과는 [RESULTS_20261203.md](RESULTS_20261203.md)를 참고합니다. LeIsaac 설치·OMX 포팅이나 GR00T 학습을 완료한 것으로 표시하지 않습니다. 먼저 같은 데이터 계약으로 가상/실물 성공 시연을 늘리고, ACT 기준 모델과 SmolVLA의 독립 평가를 진행합니다.

`isaaclab/run.sh deploy`는 기존 CNN용입니다. SmolVLA는 `vla/run.sh real`을 사용합니다. 실물 카메라는 기존 `deploy-view`가 ROS Image로 공유하고, 호스트 ROS Python의 `real_ros.py`와 Isaac Python의 `real_policy.py`가 로컬 파이프로 통신합니다. GPU 추론 중에도 ROS 콜백과 피드백 검사를 계속 수행합니다. 매 관측에서 최대 5개 목표만 실행하고 재추론하는 동기식 경로입니다. 피드백 나이 0.20초, 행동 관측 나이 0.75초, 추종 오차 0.15rad, 제어기 소유권, 학습 범위를 검사합니다. 기본 팔/그리퍼 속도는 0.15/0.10rad/s입니다. 충돌 계획·힘 제어·물체 성공 인식은 제공하지 않습니다. 시작 자세는 `--show_start`로 출력하며 수동으로 맞춥니다. 기존 CNN의 `--align_start`는 이 명령의 옵션이 아닙니다.

`convert --validation_fraction 0.20 --seed 42`는 성공 에피소드 전체의 20%를 고정 검증 분리로 만듭니다. 가상 시험에는 `sim --training_start`를 사용하면 첫 학습 시연의 실제 관절 자세로 초기화할 수 있습니다. 영상과 물리 조건까지 실물과 같아지는 기능은 아닙니다.

```bash
./vla/run.sh test
```

ROS 어댑터의 실제 메시지 시험은 별도 도메인 190에서 합성 메시지로만 수행합니다.

```bash
source /opt/ros/jazzy/setup.bash
ROS_DOMAIN_ID=190 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  /usr/bin/python3 -m unittest discover -s vla/tests_ros -v
```

`datasets/`, `checkpoints/`, `reports/`는 Git에서 제외됩니다. 다른 교육용 PC로 옮길 때 따로 보관하고, 책에는 테스트 체크포인트를 성공 모델로 소개하지 않습니다.
