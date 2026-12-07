# Reference: 이전 작업 기록 (읽기 전용)

2026-11-26 ~ 12-03에 Codex로 진행한 실험 기록입니다. **수업의 실습 명령은 [11장](11_REAL_DEPLOY_TRIAL.md)과 [10장](10_REAL_WORKFLOW.md)을 따르고, 이 문서의 기록은 배경 지식과 비교용으로만 읽습니다.** 수업 때 새로 실행하지 않습니다.

## 먼저 알아 둘 것

- 아래 기록의 **큰 데이터(hdf5)는 정리하며 삭제했습니다.** 해당 문서의 명령을 그대로 실행하면 "파일 없음" 오류가 납니다. 명령은 읽기 전용입니다.
- 남겨 둔 데이터는 수업과 연결된 세 개입니다: `real_pen_001.hdf5`(6장 `lesson`의 원본), `pen_class_001.hdf5`(이번 수집 46개), `pen_teleop_001.hdf5`(2장 예시).
- 가상(Isaac) 결과는 **가상에서만의 결과**입니다. 실물 성공을 뜻하지 않습니다.

## 읽어도 되는 기록

| 문서 | 내용 | 읽는 목적 |
|---|---|---|
| [PEN_LIFT_Real.md](../isaaclab/PEN_LIFT_Real.md) | 실물 시연 수집 → 영상 검토 → 학습 | 수집 절차의 배경. 이번 수집도 이 절차를 따랐습니다. |
| [IL_Virtual.md](../isaaclab/IL_Virtual.md), [결과](../isaaclab/IL_Virtual_RESULTS_20261202.md) | 룰 기반 가상 시연 16개로 학습, 가상 평가 4/4 성공 | 가상 데이터를 자동으로 만드는 방식. 데이터는 삭제됨 |
| [IL_Gripper_RESULTS_20261202.md](../isaaclab/IL_Gripper_RESULTS_20261202.md) | 그리퍼가 덜 닫히는 문제를 학습 가중치로 보정 | 그리퍼 닫힘 문제를 어떻게 다뤘는지. 실물 파지력은 미확인 |
| [PEN_LIFT_Deploy.md](../isaaclab/PEN_LIFT_Deploy.md) | 가상 학습 모델을 손목 카메라·실제 Follower에 연결 | 배포 구조 이해. 이번 VLA 배포는 [11장](11_REAL_DEPLOY_TRIAL.md) |
| [PEN_LIFT_IL.md](../isaaclab/PEN_LIFT_IL.md) | Leader 시연 → 가상 로봇 모방학습 (최종 정리본) | 모방학습 전체 흐름 |

## 실패·미완으로 읽어야 하는 기록

| 문서 | 상태 |
|---|---|
| [5장 강화학습](05_RL_REFERENCE.md) 요약, [RL_RESULTS_20261202.md](../isaaclab/RL_RESULTS_20261202.md), [PEN_LIFT_RL.md](../isaaclab/PEN_LIFT_RL.md) | 학습 연결만 확인했고 **리프트 성능 향상은 확인하지 못했습니다.** 강화학습 설명용 |
| [PEN_LIFT_2.md](../isaaclab/PEN_LIFT_2.md) | 1~12번은 이전 모델의 **실패** 점검 기록입니다. 실패 분석 사례로 읽습니다. |

## 옛 버전 (최신 문서로 대체됨)

[PEN_LIFT.md](../isaaclab/PEN_LIFT.md), [PEN_LIFT_3.md](../isaaclab/PEN_LIFT_3.md), [PEN_LIFT_VLA.md](../isaaclab/PEN_LIFT_VLA.md)는 초기 버전입니다. 특히 `PEN_LIFT_VLA.md`는 VLA 학습 전의 설계 문서로, 현재 상태는 [11장](11_REAL_DEPLOY_TRIAL.md)이 최신입니다.

## 장별 문서의 상태

| 장 | 유효 여부 |
|---|---|
| [1~4장](01_SYSTEM.md) | 구성·원리·결과 설명. 유효하며 실행 명령이 거의 없습니다. |
| [5~9장](06_LEROBOT_VLA_ISAAC.md) | 저장된 `real_pen_001`로 변환·추론·학습 연결을 확인하는 **연결 시험** 실습. 유효하지만 이 모델은 펜을 들지 못합니다. |
| [10장](10_REAL_WORKFLOW.md) | 수집부터 실물까지의 절차. 증강·추가 학습은 구현되지 않았습니다. 시작 자세 `demo_11` 등의 최신 내용은 [11장](11_REAL_DEPLOY_TRIAL.md) |
| [11장](11_REAL_DEPLOY_TRIAL.md) | 현재 시험 기록 (진행 중) |
| [5장](05_RL_REFERENCE.md) | 강화학습 개념·결과. 성능 향상은 확인하지 못했습니다. |
