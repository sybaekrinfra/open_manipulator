# 7. 실행 전 준비와 문제 해결

이 장은 6장의 명령을 실행하기 전에 필요한 파일과 환경을 확인하는 절차입니다. 이 PC에서 이미 준비된 항목은 다시 설치하지 않습니다.

## 7.1. 실행 위치 확인

호스트 터미널에서 실행합니다.

```bash
cd ~/open_manipulator
pwd
ls vla/run.sh vla/setup.sh
```

`pwd`가 저장소 경로를 출력하고 두 스크립트가 보이면 다음으로 진행합니다. Docker 내부나 다른 폴더에서는 이 절차를 시작하지 않습니다.

## 7.2. Isaac 설치 확인

```bash
ls -l ~/isaacsim/python.sh
ls -d ~/IsaacLab/source/isaaclab
```

두 경로가 존재해야 합니다. 실행에 사용하는 Python은 Isaac Sim 내장 Python입니다. uv나 별도 가상환경을 만들지 않습니다. 확인한 환경은 Python 3.12, torch 2.10.0+cu128, transformers 4.57.6, numpy 2.5.3, RTX 6000 Ada 약 48GiB입니다. 다른 장비의 최소 GPU 사양을 확인한 절차는 아닙니다.

## 7.3. 원본 데이터 확인

```bash
ls -lh isaaclab/datasets/real_pen_001.hdf5
```

이 파일은 전체 VLA 실습의 입력입니다. 없으면 진행할 수 없으므로 이 PC의 자료를 복사하거나 별도 수집한 데이터를 준비합니다. 데이터는 Git에 들어 있지 않습니다. `vla/requirements.txt`도 이 파일을 내려받지 않습니다.

6장의 자동 실행은 이 HDF5에서 LeRobot bundle과 2-step 체크포인트를 새로 만듭니다. 이전에 생성한 bundle·VLA 체크포인트가 없어도 원본 HDF5가 있으면 시작할 수 있습니다.

## 7.4. 추가 패키지 확인

```bash
./vla/setup.sh
```

마지막에 다음 문구가 나오면 import 검사를 통과한 것입니다.

```text
Imports OK. No model download or robot connection.
```

추가 패키지는 `isaaclab/.deps/smolvla`에 둡니다. 이미 있으면 확인만 하고, 없으면 고정된 추가 패키지를 설치합니다. 기존 Isaac의 torch·numpy를 교체하는 명령이 아닙니다. 첫 모델 추론에서는 고정 revision의 공개 모델 다운로드가 필요할 수 있습니다.

## 7.5. 실행

```bash
./vla/run.sh lesson --viz kit
```

화면 없는 서버에서는 다음 명령을 사용합니다.

```bash
./vla/run.sh lesson --viz none
```

각 명령은 별도 결과 폴더를 만듭니다. 둘 중 자신의 환경에 맞는 명령 하나를 실행합니다. 결과를 여는 방법은 [6장](06_LEROBOT_VLA_ISAAC.md), 단계별 실행 내용은 [8장](08_VLA_PRACTICE.md)을 사용합니다.

## 7.6. 멈췄을 때 확인 순서

1. 터미널의 마지막 `[번호/6]`으로 멈춘 단계를 확인합니다.
2. 출력된 결과 폴더의 `index.html`을 엽니다.
3. 실패한 단계의 로그 링크를 열어 마지막 오류를 확인합니다.
4. 원인을 해결한 뒤 새 명령으로 전체 과정을 다시 시작합니다. 기존 폴더를 지울 필요는 없습니다.

| 메시지·증상 | 다음 행동 |
|---|---|
| `Original dataset is missing` | 7.3절의 원본 HDF5가 있는지 확인합니다. |
| `Isaac Sim Python` 또는 `No such file` | 설치 경로와 저장소 위치를 확인합니다. |
| 모델 다운로드 오류 | 인터넷과 Hugging Face 캐시·디스크 공간을 확인합니다. |
| `CUDA out of memory` | 다른 GPU 작업을 확인합니다. 시스템 패키지를 무작정 업그레이드하지 않습니다. |
| Kit 창을 열 수 없음 | 로컬 데스크톱에서 실행하거나 `--viz none`을 사용합니다. |
| `Choose a new run_dir` | `--run_dir`를 직접 지정했다면 새 경로로 바꾸거나 옵션을 빼서 자동 생성합니다. |
| 모든 단계가 끝났는데 펜을 못 듦 | 연결 시험과 리프트 성공이 다릅니다. `simulated_lift_success`와 제한 횟수를 확인합니다. |

## 7.7. 다른 PC로 옮길 때

저장소 코드 외에 원본 HDF5, 설치된 Isaac 환경, 모델 캐시 또는 다운로드 연결을 준비해야 합니다. 완료한 결과를 그대로 보려면 해당 `vla/lessons/` 결과 폴더도 복사합니다. 모델 파일 하나만 복사하면 전후처리·정규화 설정이 빠질 수 있으므로 `checkpoint/best/` 폴더 전체를 유지합니다.

9장의 CNN 리프트 실행에는 별도로 `isaaclab/checkpoints/IL_Gripper_20261202_refined/best.pt`가 필요합니다. 이 모델은 새 VLA 체크포인트와 형식이 다릅니다.
