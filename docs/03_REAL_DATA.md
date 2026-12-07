# 3. 실물 시연 데이터의 품질

실물 학습에는 실제 카메라 영상, 관절 상태, 로봇에 보낸 목표각이 필요합니다. 관절 상태를 목표각으로 복사하면 관측과 행동의 차이를 잃습니다. 현재 수집기는 ROS 토픽을 구독하며 로봇 명령을 발행하지 않습니다.

전체 실행 가이드는 [PEN_LIFT_Real.md](../isaaclab/PEN_LIFT_Real.md)입니다.

녹화 전에 Follower·Leader 원격조작과 카메라 뷰어(`./isaaclab/run.sh deploy-view --kit --camera /dev/video0`)를 켭니다. 출력 폴더는 매번 새 이름을 씁니다.

```bash
./isaaclab/run.sh record-real --check_seconds 3
./isaaclab/run.sh record-real \
  --output isaaclab/datasets/omx_real_class_001 \
  --camera_id omx_wrist_video0 \
  --task_instruction "Pick up the pen and hold it above the table."
```

`ready: true`를 확인합니다. 녹화 창에서 `r`로 시작하고, Leader로 접근·닫기·들기·유지를 수행한 뒤 `s`로 성공을 저장합니다. 실패는 `f`, 미판정은 `u`, 폐기는 `d`, 종료는 `q`입니다. 성공은 사람이 확인한 라벨이며 자동 물체 인식 결과가 아닙니다.

## 녹화 재생으로 펜 들기 (수업의 핵심 실습)

2026-12-07 기준으로 이 로봇 1대에서 확인한 경로입니다. 원격조작 10회 중 10회 파지, 녹화한 시연의 실물 재생 성공(사용자 보고). 재생 전에 **Leader와 녹화기를 종료**하고 Follower만 남깁니다. 펜은 녹화 때와 같은 자리에 둡니다.

```bash
# 미리보기: 로봇을 움직이지 않습니다
./isaaclab/run.sh replay-real isaaclab/datasets/omx_real_class_001/episode_실제파일명.npz
# 미리보기를 확인한 뒤 실제로 움직입니다
./isaaclab/run.sh replay-real isaaclab/datasets/omx_real_class_001/episode_실제파일명.npz --execute
```

![재생 시작 전](assets/omx_ai_20261207/OMX-18-1.jpg)

![펜을 잡은 순간](assets/omx_ai_20261207/OMX-18-2.jpg)

![펜을 들어 올린 상태](assets/omx_ai_20261207/OMX-18-3.jpg)

*녹화한 시연을 `replay-real --execute`로 재생해 Follower가 혼자 펜을 드는 순서: 시작 자세 → 잡기 → 들어 올리기. Leader는 꺼져 있습니다(2026-12-07).*

`--execute`는 시작 자세로 이동한 뒤 Enter를 기다립니다. 기본 속도는 녹화의 절반(`--time_scale 2.0`)이고, 끝난 뒤에도 그리퍼는 닫혀 있습니다. 같은 명령 토픽에 다른 발행자(Leader 등)가 있으면 실행을 거부합니다. 녹화 재생은 기록한 동작을 그대로 반복하는 것이며, 학습한 정책이 스스로 판단해 펜을 든 것이 아닙니다.

## 성공 시연의 조건

펜을 작업면에 둔 상태에서 시작하고, 잡은 뒤 들어 올려 약 1초 유지합니다. 손가락만 닫았거나 들다 떨어진 장면을 성공으로 넣지 않습니다. 초기 실습에서는 배경·조명·펜·카메라·시작 자세를 고정하고, 시연마다 접근·파지 시점과 길이를 비슷하게 맞춥니다. 이후 위치와 방향의 변화를 늘립니다.

기록은 명령 콜백 전에 받은 최신 영상·상태를 사용합니다. 이는 ROS 수신 기반 정렬이며 하드웨어 동기화가 아닙니다. 오래된 관측, 끊긴 명령, 잘못된 시간 순서의 에피소드는 유효하지 않은 것으로 남깁니다. 관측한 명령이 하드웨어에서 수락됐다는 사실을 독립적으로 증명하지는 않습니다.

```bash
./isaaclab/run.sh record-real --review isaaclab/datasets/omx_real_class_001/episode_실제파일명.npz
./isaaclab/run.sh pack-real --input isaaclab/datasets/omx_real_class_001 \
  --output isaaclab/datasets/omx_real_class_001.hdf5
```

영상 검토는 저장 데이터만 재생합니다. 로봇에 액션을 보내는 재생과 구분합니다. 성공·실패·미판정·유효성 정보를 보존하고, 현재 기본 학습은 유효한 성공 시연만 선택합니다. 에피소드 전체를 기준으로 학습·검증을 나눕니다.

## 시작 자세와 배포

현재 배포기는 학습 시연의 평균 시작 자세를 쓰거나 `--start_episode demo_0`으로 학습에 사용된 시연을 선택합니다. `--align_start --execute`는 그 관절 자세로 이동하고 정지를 확인한 뒤 새 영상을 촬영합니다. `--execute`가 없으면 정렬도 미리보기입니다.

초기화는 관측 조건을 맞추는 단계입니다. 불충분한 데이터, 시점 불일치, 거친 예측 경로가 함께 해결되는 것은 아닙니다. 현재 사용자 정의 CNN 모델은 교육용 성공 사례로 채택하지 않았습니다. 구체적인 실패와 데이터 수는 [결과와 한계](04_RESULTS.md)에 정리합니다.
