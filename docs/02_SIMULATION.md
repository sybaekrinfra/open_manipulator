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

## 물리 모델을 먼저 확인하는 이유

펜을 관통하는 현상은 충돌체 누락, 충돌 근사, 빠른 목표 변화, 시간 간격, 접촉·구동 설정을 함께 점검해야 합니다. 외형 메시가 속이 빈 모양이라는 사실만으로 원인을 단정하지 않습니다. 충돌체를 시각화하고 손가락과 펜에 실제 접촉이 생기는지 확인합니다.

stiffness는 목표각 오차에 대한 복원 강도, damping은 움직임을 감쇠하는 항으로 이해합니다. 값을 올리는 것만으로 잡기가 좋아지는 것은 아닙니다. 토크·속도 제한, 마찰, 물체 질량, 접촉 계산과 함께 결과가 달라집니다. 조정값은 데이터·모델에 남기고 다른 설정의 시연을 무심코 섞지 않습니다.

## 평가에서 구분할 것

상태 재생은 저장한 위치를 복원하므로 물리적 파지의 재현 시험과 다릅니다. 액션 재생은 접촉을 다시 계산하므로 오차가 생길 수 있습니다. 시뮬레이션 성공 판정에는 물체 높이와 유지 조건을 쓰지만, 실제 카메라 시연에는 존재하지 않는 물체의 정답 상태를 만들어 넣지 않습니다.

가상 자동 시연 학습과 그리퍼 재학습 결과는 [가상 IL 기록](../isaaclab/IL_Virtual_RESULTS_20261202.md), [그리퍼 실험 기록](../isaaclab/IL_Gripper_RESULTS_20261202.md)에 있습니다. 이전 가이드의 모든 중간 명령을 책의 권장 절차로 복제하지 않고, 사용한 환경과 결과를 함께 제시합니다.
