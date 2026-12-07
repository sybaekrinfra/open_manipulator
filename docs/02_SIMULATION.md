# 2. 시뮬레이션에서 배우는 데이터 수집과 모방학습

시뮬레이션의 목적은 로봇의 구조, 관측과 액션의 관계, 에피소드 기록·재생, 정책 평가 과정을 반복해서 실험하는 데 있습니다. 가상 장면에서의 성공을 실제 로봇의 성공으로 옮겨 적지 않습니다.

![Isaac Lab의 OMX-AI와 모나미 펜 작업 장면](assets/monami_20261203/bc/01_overview.png)

*실제 Isaac 실행에서 캡처한 작업 장면입니다. 접촉과 가상 리프트의 단계별 사진·측정 결과는 [9장](09_MONAMI_CASE.md)에 있습니다.*

## 실습 흐름

1. 로봇 USD와 펜·작업면을 불러옵니다.
2. Leader의 궤적을 가상 Follower에 전달합니다.
3. 접근 → 파지 → 리프트 → 유지를 기록합니다.
4. 저장 상태 재생과 액션으로 물리를 다시 계산하는 재생을 비교합니다.
5. 성공 시연으로 모방학습하고, 학습에 쓰지 않은 조건에서 평가합니다.

실행 옵션은 [Isaac 실습 README](../isaaclab/README.md), 펜 작업의 상세 절차는 [PEN_LIFT_IL.md](../isaaclab/PEN_LIFT_IL.md)를 참고합니다.

```bash
./isaaclab/run.sh record --task pen_lift --auto_save_success --viz kit \
  --dataset isaaclab/datasets/pen_class_001.hdf5
./isaaclab/run.sh replay --dataset isaaclab/datasets/pen_class_001.hdf5 --viz kit
./isaaclab/run.sh inspect --dataset isaaclab/datasets/pen_class_001.hdf5
```

## Isaac Sim에 실물 OMX 연결하기

Follower 모델을 Isaac Sim에 올리는 방법은 두 가지입니다. URDF(`open_manipulator_description/urdf/omx_f/omx_f.urdf`)를 File > Import로 변환하거나, 저장소의 USD(`open_manipulator_description/urdf/omx_f/omx_f/omx_f.usda`)를 엽니다.

![URDF Import 창](assets/omx_ai_20261207/OMX-10.jpg)

*URDF Import 창. ROS Package List에 `open_manipulator_description` 패키지와 로컬 폴더를 연결합니다. 변환 결과는 원본을 덮어쓰지 않도록 새 폴더에 저장합니다.*

![URDF 원본](assets/omx_ai_20261207/OMX-11-crop.jpg)

*URDF 원본의 링크·관절 정의. 메시는 `package://open_manipulator_description/...` 경로로 참조하므로 Import할 때 패키지 연결이 필요합니다.*

![기존 USD의 링크·관절 트리](assets/omx_ai_20261207/OMX-12.jpg)

*기존 USD `urdf/omx_f/omx_f/omx_f.usda`를 열고 Robot Inspector로 본 링크·관절 트리.*

일반 Isaac Sim 장면에서는 `Leader → /leader/joint_trajectory → trajectory_to_isaac.py → /isaac/joint_command → ROS 2 OmniGraph → 가상 Articulation` 경로를 씁니다. 실행 명령은 [LAUNCH.md](../LAUNCH.md)의 "Isaac Sim으로 Teleoperation 명령 전달"에 있습니다.

![관절 상태 발행 OmniGraph](assets/omx_ai_20261207/OMX-13-Pub.jpg)

![명령 구독 OmniGraph](assets/omx_ai_20261207/OMX-13-Sub.jpg)

*OMX ROS 2 OmniGraph. 위는 관절 상태 발행(Publish Joint State), 아래는 명령 구독(Subscribe Joint State → Articulation Controller)입니다.*

![Leader와 가상 OMX](assets/omx_ai_20261207/OMX-14.jpg)

*Leader를 움직이면 화면의 가상 OMX가 같은 자세를 취합니다. 이 사진은 아래 Isaac Lab 녹화 장면에서 찍었습니다.*

## Isaac Lab 기록·재생 화면

저장소 실행기(`./isaaclab/run.sh`)는 Isaac Sim GUI 장면과 별도로 자기 장면을 만듭니다. 원래 USD의 OmniGraph는 불러오지 않으므로 `trajectory_to_isaac.py` 대신 `relay`를 씁니다.

```bash
./isaaclab/run.sh relay                                   # 호스트 터미널 C
./isaaclab/run.sh record --viz kit --rgb \
  --dataset isaaclab/datasets/omx_class_001.hdf5          # 호스트 터미널 D
```

![Isaac Lab 녹화 장면의 4분할 화면](assets/omx_ai_20261207/OMX-14-Isaac.jpg)

![relay·record 터미널과 Leader](assets/omx_ai_20261207/OMX-16-2.jpg)

*Isaac Lab 녹화 장면의 4분할 화면(Top·Front·Overview·Robot Camera)과, relay·record 터미널을 띄운 채 Leader를 움직이는 모습. 기본 예제는 큐브 장면입니다. `--rgb`를 주고 실행해도 오른쪽 아래 Robot Camera 칸이 비어 있습니다(2026-12-07, 원인 미확인).*

![펜 장면으로 실행한 Isaac Lab](assets/omx_ai_20261207/OMX-17-Start.jpg)

*펜 장면(`--task pen_lift`)으로 실행한 Isaac Lab과 실행 터미널. 터미널에 관절 stiffness·damping과 펜 접촉 설정이 출력됩니다.*

![inspect 출력](assets/omx_ai_20261207/OMX-17-Inspect.jpg)

*`inspect` 출력. 실물 시연 데이터 `pen_class_001.hdf5`의 메타데이터(관측 도메인 `real`, 관절 이름, 영상 크기, 작업 지시문)와 에피소드별 배열 크기가 나옵니다.*

![가상 시연 replay](assets/omx_ai_20261207/OMX-17-Replay.jpg)

*가상 시연 `pen_teleop_001.hdf5`를 `replay --viz kit`로 재생하는 화면. 이 재생은 실물 로봇에 명령을 보내지 않습니다.*

## 물리 모델을 먼저 확인하는 이유

펜을 관통하는 현상은 충돌체 누락, 충돌 근사, 빠른 목표 변화, 시간 간격, 접촉·구동 설정을 함께 점검해야 합니다. 외형 메시가 속이 빈 모양이라는 사실만으로 원인을 단정하지 않습니다. 충돌체를 시각화하고 손가락과 펜에 실제 접촉이 생기는지 확인합니다.

stiffness는 목표각 오차에 대한 복원 강도, damping은 움직임을 감쇠하는 항으로 이해합니다. 값을 올리는 것만으로 잡기가 좋아지는 것은 아닙니다. 토크·속도 제한, 마찰, 물체 질량, 접촉 계산과 함께 결과가 달라집니다. 조정값은 데이터·모델에 남기고 다른 설정의 시연을 무심코 섞지 않습니다.

## 평가에서 구분할 것

상태 재생은 저장한 위치를 복원하므로 물리적 파지의 재현 시험과 다릅니다. 액션 재생은 접촉을 다시 계산하므로 오차가 생길 수 있습니다. 시뮬레이션 성공 판정에는 물체 높이와 유지 조건을 쓰지만, 실제 카메라 시연에는 존재하지 않는 물체의 정답 상태를 만들어 넣지 않습니다.

가상 자동 시연 학습과 그리퍼 재학습 결과는 [가상 IL 기록](../isaaclab/IL_Virtual_RESULTS_20261202.md), [그리퍼 실험 기록](../isaaclab/IL_Gripper_RESULTS_20261202.md)에 있습니다. 이전 가이드의 모든 중간 명령을 책의 권장 절차로 복제하지 않고, 사용한 환경과 결과를 함께 제시합니다.
