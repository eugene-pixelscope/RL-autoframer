# px-bcamdetector / learned autoframer

이 저장소는 다음 세 기능을 제공한다.

1. b-cam 영상/SDI에서 공의 2D bbox 생성
2. t-cam 공 누락을 보정하는 C++/TorchScript 공 보정 모델
3. 3D 공·사람, 2D bbox, 실제 카메라 상태와 측정된 카메라 동특성을 사용해
   camera-server용 target point와 coverage를 발행하는 learned autoframer

운영 출력은 camera-server의 기존 autoframer MQ 계약과 같다. 좌표는 mm이고
JSON의 `hfov` 값은 각도가 아니라 target plane의 수평 coverage 지름(m)이다.

## 설치

```bash
uv sync
MAX_JOBS=1 uv run python tools/build/build_ball_interpolator_binding.py
```

공 보정 Python facade는 C++ binding을 호출하므로 `_ball_interpolator.so`가 반드시
필요하다. 운영 C++ 통합 방법은 [ML integration contract](docs/autoframer_ml_integration.md)를
참고한다.

## 1. 경기 전 카메라 측정

측정기는 camera-server에서 현재 PTZ와 기존 operation mode를 읽는다. 기본 실행은
카메라를 움직이지 않는 dry-run이다.

```bash
uv run python tools/active_camera_probe.py \
  --base-url http://<camera-server>:21112 \
  --camera Main \
  --output output/camera_characterization/Main.json
```

출력된 계획과 현재 위치를 확인한 다음에만 `--execute`를 추가한다.

```bash
uv run python tools/active_camera_probe.py \
  --base-url http://<camera-server>:21112 \
  --camera Main \
  --pan-step 1.0 --tilt-step 0.5 --hold-seconds 2.5 \
  --execute \
  --output output/camera_characterization/Main.json
```

실행 순서:

- 현재 controller-space `ptzf_now`, zoom, operation mode 저장
- 해당 카메라만 manual로 점유
- 현재 위치를 중심으로 작은 pan/tilt step 수행
- 원래 위치로 복귀
- 이전 operation mode를 명시적으로 복원
- `camera_profile.dynamics` 생성

프로세스 예외 시에도 `finally`에서 위치와 mode 복구를 시도한다. 카메라 주변의 사람과
장애물을 확인하고, 처음에는 반드시 작은 step으로 실행한다. 현재 측정기는 pan/tilt
소진폭 폐루프 응답을 측정한다. zoom 응답과 SDI 영상 지연은 아직 기본값으로 표시되므로
MRMC 현장 적용 전 별도 측정을 추가해야 한다.

카메라를 움직이지 않는 상태 모니터링만 필요하면 다음을 사용한다.

```bash
uv run python tools/passive_camera_probe.py \
  --base-url http://<camera-server>:21112 --camera Main --seconds 20
```

## 2. Learned autoframer 서비스

`autoframer/service.py`는 기존 autoframer 대신 다음 파이프라인을 실행한다.

```text
_pxrecon.reconstructed/ball,person ─┐
                                    ├─> C++ ball correction
_pxbcam.detect/<camera> ────────────┤
camera-server actual state ─────────┤
camera profile ─────────────────────┘
                 -> recurrent RL policy
                 -> <output-exchange>/<camera>
```

먼저 실제 출력 없이 `--dry-run`으로 확인한다.

2026-07-25 현장 테스트에서 사용할 고정 모델 경로는 다음과 같다.

- autoframer: `artifacts/live-test/autoframer-v3-best.pt`
- 공 보정: `artifacts/live-test/ball-correction-v1.pt`

```bash
MQ_PASSWORD='<password>' uv run python autoframer/service.py \
  --camera Goalpost-R \
  --policy-model artifacts/live-test/autoframer-v3-best.pt \
  --ball-model artifacts/live-test/ball-correction-v1.pt \
  --camera-profile output/camera_characterization/Goalpost-R.json \
  --calibration config/goalpost_r_live_test.json \
  --camera-server http://<camera-server>:21112 \
  --host <rabbitmq-host> --user <rabbitmq-user> \
  --tcam-exchange _pxrecon.reconstructed \
  --bcam-exchange _pxbcam.detect \
  --output-exchange _pxautoframer.learned.test \
  --dry-run
```

로그에서 ball/person/bcam count, target과 coverage가 정상인지 확인한 뒤 `--dry-run`을
제거한다.

```bash
MQ_PASSWORD='<password>' uv run python autoframer/service.py \
  --camera Goalpost-R \
  --policy-model artifacts/live-test/autoframer-v3-best.pt \
  --ball-model artifacts/live-test/ball-correction-v1.pt \
  --camera-profile output/camera_characterization/Goalpost-R.json \
  --calibration config/goalpost_r_live_test.json \
  --camera-server http://<camera-server>:21112 \
  --host <rabbitmq-host> --user <rabbitmq-user> \
  --output-exchange _pxautoframer.learned
```

기본 MQ 입력:

- t-cam exchange: `_pxrecon.reconstructed`, routing key `ball`, `person`
- b-cam exchange: `_pxbcam.detect`, routing key `<camera name>`
- 출력 routing key: `<camera name>`; `--output-routing-key`으로 변경 가능

출력 exchange는 필수 argument다. 운영 exchange로 전환하기 전에 camera-server consumer가
동일 exchange/routing key를 구독하는지 확인한다. 테스트 중에는 반드시 격리 exchange를
사용한다.

출력 예시:

```json
{
  "timestamp": 1784611010.235,
  "camera": [{
    "entity_id": "Goalpost-R",
    "pose": {"root": [12000.0, -8500.0, 0.0]},
    "hfov": 42.0,
    "zoom": -1.0
  }]
}
```

마지막 t-cam 공 이후 2초가 지나 공 보정기가 belief를 만들 수 없으면 새 카메라 명령을
발행하지 않는다. 2D bbox는 최신 59.94Hz 관측과 age로 사용하며 3D 스트림과 강제로 같은
프레임에 맞추지 않는다.

## 3. Camera-conditioned 모델 학습

현재 정책 contract는 `camera_conditioned_autoframer.v2`다. 이전 v1/v2/v2c 모델에는
14개 camera dynamics 입력이 없으므로 새 runtime에서 사용할 수 없다.

```bash
uv run python rl/training/train_autoframer_recurrent_ppo.py \
  --index output/tcam/replay0719.sqlite \
  --field-config config/jeju_bolin_goalpost_calibrated.json \
  --bcam output/full-conf010-iou010/detections.jsonl \
  --sync config/sync/0719_goalpost_first_half.json \
  --physics-ball-model models/physics_player_ball_v1.pt \
  --output models/camera_conditioned_autoframer_ppo_v3.pt \
  --report output/rl/camera-conditioned-v3-report.json \
  --tracking-dir output/rl/camera-conditioned-v3-training
```

학습 episode마다 pan/tilt/zoom 속도, 가속도, 명령·피드백·영상 지연과 제어 주기를
무작위화한다. 동일한 14개 값은 actor 입력에도 제공된다. 따라서 설치 후 측정된 프로파일을
넣어 재학습 없이 카메라별로 반응을 조절할 수 있다. 프로파일이 학습 범위를 벗어나면 바로
운영하지 말고 범위를 확장해 다시 학습해야 한다.

전체 `jeju_bolin_goalpost_calibrated.json`에는 현장 접속 정보가 있어 Git에서 제외한다.
학습할 때는 로컬 원본을 사용하고, 현장 실행에는 비밀정보를 제거한
`config/goalpost_r_live_test.json`을 사용한다.

학습은 FINAL과 BEST를 별도로 남긴다. 현재 독립 평가에서는
`camera_conditioned_autoframer_ppo_v3_best.pt`가 근소하게 우수하므로 기본 실행 예시는
BEST를 사용한다. 평가 결과는 `output/rl/camera-conditioned-v3-*-eval.json`에 있다.

## 검증

```bash
uv run python -m unittest discover -s tests -p 'test_*.py'
```

MQ replay와 기존 전달 데이터 사용법은 [delivery 문서](docs/delivery.md)를 참고한다.
