# 9. Monami Pen Lift 실행과 화면 확인

새 실물 데이터를 모으고 같은 VLA 모델로 가상·실물 시연을 진행하는 순서는 [10장](10_REAL_WORKFLOW.md)에 있습니다. 이 장에서는 보관한 모델의 가상 실행 화면을 확인합니다.

이 장에서는 실제로 창을 열어 가상 로봇을 실행합니다. **먼저 기존 CNN의 가상 펜 리프트를 보고, 다음으로 VLA 시험 모델의 움직임을 확인합니다.** 둘은 다른 모델입니다. 실물 로봇을 움직이는 명령은 없습니다.

## 9.1. 파일과 환경 확인

호스트 터미널에서 실행합니다.

```bash
cd ~/open_manipulator
./vla/setup.sh
ls -lh isaaclab/checkpoints/IL_Gripper_20261202_refined/best.pt
```

`Imports OK`와 CNN 체크포인트 파일이 보이면 진행합니다. 이 파일은 Git에 포함되지 않으므로 다른 PC에서는 별도로 준비해야 합니다. Kit 화면은 로컬 데스크톱에서 실행합니다.

## 9.2. CNN으로 가상 펜 리프트 실행

아래 명령은 모델을 추론하고 물리를 계산하며 전체 장면·근접·접촉·결과 사진을 저장합니다. 저장 상태를 리프트 위치로 옮기는 재생이 아닙니다.

```bash
MONAMI_BC_OUT="vla/reports/monami_bc_$(date -u +%Y%m%dT%H%M%S)_$$"
./vla/run.sh capture --source bc \
  --checkpoint isaaclab/checkpoints/IL_Gripper_20261202_refined/best.pt \
  --seed 43 --max_steps 450 --viz kit \
  --output "$MONAMI_BC_OUT"
```

실행하면 Isaac 창이 열립니다. 시작 장면과 펜 근접 사진을 저장한 뒤 정책이 접근·파지·리프트를 수행합니다. 양쪽 손가락 접촉이 측정되면 접촉 사진을 저장합니다. 성공 조건을 만족하거나 최대 450스텝에 도달하면 결과 사진과 `capture_manifest.json`을 저장하고 종료합니다. 사진 저장 중에는 렌더링을 위해 물리 진행이 잠시 멈춥니다.

터미널에서 `[CAPTURE]` 메시지와 최종 `simulated_lift_success`를 확인합니다. 저장 결과를 엽니다.

```bash
xdg-open "$MONAMI_BC_OUT/04_result.png"
python3 - "$MONAMI_BC_OUT/capture_manifest.json" <<'PY'
import json, sys
info = json.load(open(sys.argv[1]))
print('모델:', info['source'])
print('실행 스텝:', info['steps'])
print('가상 리프트 성공:', info['simulated_lift_success'])
print('최종 펜 최저점 높이 [mm]:', 1000 * info['captures'][-1]['clearance_m'])
print('실물 명령 발행:', info['robot_commands_sent'])
PY
```

처음 확인한 seed 43 실행은 221스텝에 성공 조건을 만족했고 펜 최저점 높이는 약 63.0mm였습니다. 성공 판정은 펜 최저점 높이, 양쪽 접촉, 수직 속도와 유지 조건을 함께 사용합니다. 자신의 실행 결과는 새로 저장한 manifest로 확인합니다.

이 매뉴얼을 정리하면서 같은 seed 43으로 다시 실행했습니다. **221스텝에서 가상 리프트 성공, 최종 높이 약 63.25mm**를 확인했습니다. [이번 재실행의 결과 사진](assets/manual_verified_20261203/bc/04_result.png)과 [측정한 원본 JSON](assets/manual_verified_20261203/bc/capture_manifest.json)을 직접 열어 확인할 수 있습니다. 실물 로봇에는 명령하지 않았습니다.

## 9.3. 화면에서 확인할 순서

![Isaac에서 실행한 OMX-AI와 모나미 펜의 시작 장면](assets/monami_20261203/bc/01_overview.png)

*① 시작 장면. 가상 로봇과 작업면의 펜을 확인합니다. 직접 캡처한 1600×1000 Isaac 뷰포트입니다.*

![접근 전 모나미 펜과 그리퍼의 근접 장면](assets/monami_20261203/bc/02_pen_start.png)

*② 접근 전. 펜이 작업면에 놓여 있고 손가락은 열려 있습니다. 이 근접 카메라는 결과를 보기 위한 화면이며 정책 입력으로 추가한 영상은 아닙니다.*

![실제 정책 입력인 가상 손목 카메라 영상](assets/monami_20261203/bc/01_overview_wrist.png)

*③ 정책 입력. 같은 시점의 손목 RGB 원본은 320×240입니다. 전체 장면을 보는 화면과 정책이 입력받는 화면은 다릅니다.*

![그리퍼가 펜에 접촉한 가상 실행 장면](assets/monami_20261203/bc/03_contact.png)

*④ 접촉. 저장된 예제의 171스텝에서 양쪽 손가락 접촉이 측정됐습니다. 접촉이 생겼다는 사실과 들어 유지했다는 사실을 구분합니다.*

![CNN 정책이 모나미 펜을 들어 올린 가상 결과](assets/monami_20261203/bc/04_result.png)

*⑤ 리프트 결과. 저장된 예제는 221스텝에서 가상 성공 조건을 만족했습니다. 이 사진은 CNN 결과이며 VLA나 실물의 성공 사진이 아닙니다.*

## 9.4. VLA의 가상 실행도 직접 보기

VLA 준비가 안 됐다면 먼저 [6장](06_LEROBOT_VLA_ISAAC.md)의 `lesson` 명령을 끝까지 실행합니다. 아래 명령은 이 PC에 준비된 시험용 bundle과 체크포인트를 사용합니다.

```bash
ls vla/datasets/real_pen_001/omx_manifest.json
ls vla/checkpoints/smolvla_pipeline_v3_20261203/best/omx_policy.json
MONAMI_VLA_OUT="vla/reports/monami_vla_$(date -u +%Y%m%dT%H%M%S)_$$"
./vla/run.sh capture --source vla \
  --bundle vla/datasets/real_pen_001 \
  --checkpoint vla/checkpoints/smolvla_pipeline_v3_20261203/best \
  --max_steps 30 --viz kit \
  --output "$MONAMI_VLA_OUT"
```

두 `ls` 경로가 없다면 `lesson` 결과 폴더의 `bundle/`, `checkpoint/best/`로 바꿉니다. 모델을 만든 bundle과 같은 것을 사용해야 합니다.

창이 열리고 현재 관절과 새 손목 영상으로 5스텝마다 재추론합니다. 30스텝 후 결과 사진을 저장하고 종료합니다. 다음 명령으로 사진과 결과를 확인합니다.

```bash
xdg-open "$MONAMI_VLA_OUT/04_result.png"
python3 - "$MONAMI_VLA_OUT/capture_manifest.json" <<'PY'
import json, sys
info = json.load(open(sys.argv[1]))
for key in ('source', 'steps', 'replans', 'simulated_lift_success', 'robot_commands_sent'):
    print(f'{key}: {info[key]}')
PY
```

![SmolVLA 시험 모델을 실행한 Isaac 결과](assets/monami_20261203/vla/04_result.png)

*실제 확인한 VLA 예제는 30스텝·6회 재추론을 완료했지만 리프트는 실패했습니다. 모델은 2-step 학습 시험용입니다. 동작이 작거나 펜을 잡지 못해도 기록을 성공으로 바꾸지 않습니다.*

CNN과 VLA는 데이터·학습량·조건이 다릅니다. 이 두 실행은 모델 우열 비교 시험이 아닙니다. CNN의 가상 리프트와 VLA의 연결 완료를 각각 확인하는 절차입니다.

## 9.5. 실물 영상과 비교하기

![실물 시연에 기록된 손목 카메라 영상](assets/monami_20261203/real/wrist_demo3_start.png)

*실제 `real_pen_001.hdf5`의 `demo_3` 첫 RGB 원본입니다. 실물의 배경·조명·그림자·가림이 가상 손목 영상과 다릅니다. 실물 정책 리프트 성공을 촬영한 자료는 아닙니다.*

실물과 가상 영상이 다르므로 가상에서 성공한 모델을 실제 로봇에 넣으면 바로 같은 결과가 나온다고 가정하지 않습니다. 실제 제어를 하려면 별도의 관절·카메라 보정, 지연·명령 처리와 반복 평가가 필요합니다.

## 9.6. 결과 확인을 마쳤다면

- CNN 실행의 `source`가 `bc`인지, 새 manifest의 가상 성공 여부가 무엇인지 확인합니다.
- VLA 실행의 스텝·재추론 횟수와 리프트 여부를 확인합니다.
- 실제 이미지·결과 JSON은 이번에 지정한 출력 폴더에 보관합니다. 실패 결과도 그대로 남깁니다.

현재 제공하는 경로는 기존 Isaac Lab 장면과 LeRobot SmolVLA 연결입니다. LeIsaac의 OMX 포팅·Monami 작업 등록·GR00T 학습은 제공된 실행 절차에 포함되지 않습니다. 이 기능을 실행한 것처럼 이름을 바꿔 설명하지 않습니다.
