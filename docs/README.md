# OMX-AI 실행 매뉴얼

교재 「NVIDIA Omniverse & Physical AI」 7.8절(실물로 확장하기: OMX-AI)과 함께 보는 저장소 문서입니다. 기준일은 2026-12-07입니다.

## 교재 7.8절과 함께 볼 때

| 교재 | 저장소 문서 | 상태 (2026-12-07) |
|---|---|---|
| 7.8.1 Clone과 실행 환경 | [LAUNCH.md](../LAUNCH.md) Docker·도메인, [1장 시스템 구성](01_SYSTEM.md) | 이 PC에서 확인 |
| 7.8.2 USB 인식 | [LAUNCH.md](../LAUNCH.md) USB 포트 식별 | 장비마다 ID가 다름 |
| 7.8.3 원격조작과 펜 들기 | [LAUNCH.md](../LAUNCH.md) Teleoperation | 10회 중 10회 성공 (로봇 1대) |
| 7.8.4 카메라 | [1장](01_SYSTEM.md) 마지막 문단 | 이 PC에서 확인 |
| 7.8.5~7.8.6 Isaac Sim·OmniGraph | [LAUNCH.md](../LAUNCH.md) Isaac Sim 명령 전달 | 이 PC에서 확인 |
| 7.8.7 Isaac Lab 기록·재생 | [2장](02_SIMULATION.md), [Isaac Lab 가이드](../isaaclab/README.md) | 강사 시연 |
| 7.8.8 실물 녹화와 재생으로 펜 들기 | [3장 실물 시연](03_REAL_DATA.md) | **수업 목표**. 재생 성공 (로봇 1대) |
| 7.8.9 VLA 모방학습 | [11장 실물 배포 시험 기록](11_REAL_DEPLOY_TRIAL.md), [4장 결과](04_RESULTS.md) | 학습 완료, 실물 자율 파지 **미확인** |

수업 실습은 녹화 재생까지입니다. 5장 이후는 강사용·참고용입니다.

## 전체 문서

VLA 연결 시험(실물 로봇 없이 저장된 시연으로 변환·추론·학습·Isaac 실행)은 아래 명령 하나로 실행합니다.

```bash
cd ~/open_manipulator
./vla/run.sh lesson --viz kit
```

이 명령은 저장된 실물 시연으로 데이터 변환·추론·2-step 학습·Isaac 가상 실행을 순서대로 수행합니다. 실물 로봇을 움직이지 않습니다. 이미 완료한 [실제 실행 결과](assets/manual_verified_20261203/index.html)를 먼저 열어 볼 수 있습니다.

| 읽을 순서 | 실행 문서 | 확인할 결과 |
|---|---|---|
| 먼저 | [6. 전체 과정 한 번에 실행](06_LEROBOT_VLA_ISAAC.md) | 6단계 완료와 자동 생성된 결과 페이지 |
| 준비가 안 됐을 때 | [7. 실행 전 준비와 문제 해결](07_LESSON_PLAN.md) | 설치 경로·원본 HDF5·패키지 확인 |
| 각 단계를 알고 싶을 때 | [8. 변환·추론·학습·Isaac 실행](08_VLA_PRACTICE.md) | 생성 파일과 실제 출력 해석 |
| 가상 펜 리프트를 보고 싶을 때 | [9. Monami Pen Lift 실행과 화면](09_MONAMI_CASE.md) | 기존 CNN의 가상 리프트와 VLA 시험 화면 |
| 직접 모으고 실물까지 실행할 때 | [10. 수집 → VLA 모방학습 → 가상 평가·증강 → 실물](10_REAL_WORKFLOW.md) | 기준 모델의 실행 절차와 증강·추가 학습의 구현 필요 범위 |
| 학습한 모델을 실물에 시험할 때 | [11. 실물 배포 시험 기록](11_REAL_DEPLOY_TRIAL.md) | 실행 순서, 알려진 한계, 시험·실패 기록표 |
| 이전 실험 기록을 볼 때 | [12. Reference](12_REFERENCE.md) | Codex 작업 중 읽어도 되는 기록, 실패 기록, 옛 버전 구분 |

## 앞 단계가 필요하면

- [1. 시스템 구성](01_SYSTEM.md): OMX, ROS, 카메라, Isaac의 연결.
- [2. 가상 시연 수집·재생](02_SIMULATION.md): 시뮬레이션에서 기록하고 재생하기.
- [3. 실물 시연 수집](03_REAL_DATA.md): 실제 영상·관절·목표각 저장.
- [4. 기존 결과와 한계](04_RESULTS.md): 이전 실험 결과 확인.
- [5. 강화학습으로 보정하기](05_RL_REFERENCE.md): PPO 보정 구조와 시험 결과. 성능 향상은 확인하지 못했습니다(읽는 용도).

브라우저에서는 [HTML 목차](html/index.html), 인쇄할 때는 [전체 실행 매뉴얼](html/book.html)을 사용합니다. Markdown을 수정한 뒤 `python3 docs/build_html.py`로 HTML을 다시 생성합니다.

원본 데이터·모델과 `vla/lessons/`의 새 실행 결과는 Git에 포함되지 않습니다. 다른 PC에서는 7장의 준비 파일을 먼저 확인합니다. 문서에 보관한 실행 예제에는 단계별 로그와 JSON이 있으며 모델·데이터 전체를 포함하지 않습니다.

6장의 VLA는 연결 시험 모델입니다. 성공 시연 46개로 학습한 `pen_class_001`의 결과와 실물 시험 절차는 [11장](11_REAL_DEPLOY_TRIAL.md)에 있으며, 실제 VLA 파지 성공은 아직 확인하지 못했습니다. LeIsaac OMX 포팅·GR00T 학습은 포함하지 않습니다. 상세 개발 정보는 [vla/README.md](../vla/README.md)를 참고합니다.

최종 목표는 **실제 시연 → VLA 모방학습 → 가상 평가·데이터 증강·추가 학습 → 실물 평가**입니다. 현재 명령은 기준 모델의 학습·가상/실물 시험까지 연결하며, VLA 증강 학습과 가상 성공 시연의 혼합 학습은 추가 구현이 필요합니다. 10.6.1~10.6.3에서 두 범위를 구분합니다.

## 원본 프로젝트

이 저장소는 [ROBOTIS open_manipulator](https://github.com/ROBOTIS-GIT/open_manipulator)를 기반으로 합니다. 원본 코드의 라이선스는 [LICENSE](../LICENSE)를 확인합니다.
