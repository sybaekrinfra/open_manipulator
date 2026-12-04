# BC → 시각 보정 PPO 연결 시험 — 2026-12-02

**학습·재개 경로를 검증했지만 리프트 성능 향상은 확인하지 못했습니다.** 1024스텝, PPO 4회 업데이트의 짧은 연결 시험이며 수렴 학습 결과가 아닙니다. 실제 로봇에는 명령을 보내지 않았습니다.

## 입력과 구현

- 사람 시연: `isaaclab/datasets/pen_teleop_001.hdf5`, 성공 시연 4개, BC 학습 3개 / 검증 1개.
- 시작 BC: `isaaclab/checkpoints/pen_teleop_001/best.pt`, 초기 영상에서 전체 경로 예측, H=256, best epoch 79.
- 고정 BC 위에 현재 손목 RGB 이력·관절 상태·BC 목표각·이전 보정·진행률을 사용하는 PPO Actor를 추가했습니다.
- 펜 정답 위치·속도·접촉 힘은 보상과 Critic에만 사용합니다. 평가 Actor에는 넣지 않습니다.
- 물리는 480Hz, 제어 30Hz, precision 프로파일, 에피소드 제한 시간 15초입니다.

## 실제 수행한 학습

| 단계 | PPO 업데이트 | 새 수집 스텝 | 완료된 학습 에피소드 | 리프트 성공 |
|---|---:|---:|---:|---:|
| 고정 물리 조건 | 2회 | 512 | 2 | 0 |
| 저장 모델·optimizer 재개 + 물리 변동 | 추가 2회 | 추가 512 | 1 | 0 |

에피소드가 끝나기 전에 업데이트가 종료되거나 평가를 위해 초기화된 구간도 학습 스텝에는 포함됩니다. 따라서 완료 에피소드 수 × 제한 스텝 수가 총 학습 스텝 수와 같지는 않습니다.

고정 물리 단계에서 완료된 두 에피소드는 펜 이탈 1회 / 시간 초과 1회였습니다. 물리 변동 단계에서는 펜 최저점이 **약 7.86cm**까지 올라갔지만 펜이 이탈해 실패했습니다. 양손가락 지지와 0.5초 유지가 충족된 성공으로 세지 않았습니다.

각 256스텝 수집·업데이트는 이 컴퓨터에서 약 23.5~24.5초였습니다. 별도의 시뮬레이터 시작·초기화·평가 시간은 제외한 값입니다. 카메라가 있는 단일 장면 구현이라 대규모 병렬 Isaac Lab 학습과 속도가 다릅니다.

생성한 파일:

```text
isaaclab/checkpoints/pen_rl_nominal_pilot_20261202/
  best.pt / last.pt / config.json / metrics.jsonl
isaaclab/checkpoints/pen_rl_robust_pilot_20261202/
  best.pt / last.pt / config.json / metrics.jsonl
```

두 파일의 누적 iteration / total_steps는 각각 `2 / 512`, `4 / 1024`입니다. BC 가중치가 원본과 동일하고, 보정 모델의 가중치는 재개 학습 후 변경되었으며 모든 값이 유한함을 확인했습니다. 원본 BC 파일과 재개 입력 체크포인트의 SHA-256도 대조했습니다.

## 학습에 사용하지 않은 seed의 비교 평가

최종 `pen_rl_robust_pilot_20261202/last.pt`를 seed 2000, home 초기화, 15초로 비교했습니다. 먼저 평가한 BC의 안정화된 초기 상태를 RL에도 복원했으며, 기록된 펜 초기 pose와 물리 변동 값이 두 실행에서 일치함을 확인했습니다.

| 정책 | 리프트 성공 | 최대 펜 최저점 상승 | 지지 유지 | 누적 보상 |
|---|---:|---:|---:|---:|
| BC 단독 | 0/1 | 0cm | 0초 | 2.32254 |
| BC + PPO 보정 | 0/1 | 0cm | 0초 | 2.31210 |

**성능 향상은 확인하지 못했습니다.** 각 1회 시험이므로 일반적인 성공률을 추정하는 평가도 아닙니다. 높이가 잠깐 올라간 학습 에피소드를 성공 실적으로 대신하지 않았습니다.

접촉 감사가 포함된 원본 JSON은 `isaaclab/reports/pen_rl_pilot_paired_compare_20261202.json`입니다. 모델 가중치·HDF5·평가 JSON은 Git에서 제외되는 생성 파일이므로 다른 컴퓨터로 옮길 때 따로 보관합니다.

```bash
cd ~/open_manipulator
./isaaclab/run.sh rl --mode evaluate \
  --checkpoint isaaclab/checkpoints/pen_rl_robust_pilot_20261202/last.pt \
  --eval_reset home --eval_episodes 1 --eval_seed 2000 --episode_seconds 15 \
  --audit_contacts --viz kit \
  --output isaaclab/reports/pen_rl_pilot_paired_compare_repeat.json
```

## 물리와 반복 실행 확인

짧은 에피소드 21회를 반복하는 별도 시험으로 초기화·저장·PPO 업데이트를 확인했습니다. 마찰은 현재 장면의 재질 속성을 변경하고 PhysX에서 다시 읽어 확인합니다. 직접 tensor material setter를 사용했을 때 이 설치 환경에서 반복 초기화의 읽기 값이 요청값과 달라지는 문제가 있어 이 경로를 바꿨습니다. 원본 자산 파일은 저장하지 않습니다.

확률적 탐색을 넣은 긴 시험에서는 관절 물리 상태가 비정상 값이 되는 경우도 발견했습니다. 최종 경로는 그리퍼 목표 변화율을 precision의 0.8rad/s에 맞춰 제한하고, Torch/Warp로 전달하는 물리 파라미터 버퍼의 수명과 동기화를 보완했습니다. 이후 고정·변동 조건의 1024 학습 스텝과 15초 평가를 완료했습니다. 비정상 물리 상태는 성공으로 숨기지 않고 오류로 중단합니다. 이 시험이 모든 장시간 조건의 안정성을 보장하지는 않습니다.

## 검증한 항목

- 단위 테스트 36개 통과: BC 경계, PPO 업데이트, 시간 초과 bootstrap / 에피소드 간 GAE 분리, 보정·목표 변화율 제한, Actor의 입력 경계 등.
- Python 문법, 실행 셸과 문서 명령의 Bash 문법 확인.
- BC 고정 가중치 보존, optimizer / 모델 재개, 실제 보정 가중치 변경 확인.
- 마찰·질량·관성·stiffness·damping의 PhysX 읽기 값 대조.

실행 방법은 [PEN_LIFT_RL.md](PEN_LIFT_RL.md), 사람 시연 수집과 모방학습은 [PEN_LIFT_IL.md](PEN_LIFT_IL.md)에 있습니다.
