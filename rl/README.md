# Autoframer 강화학습

새 학습의 진입점은 `training/train_autoframer_recurrent_ppo.py`다. Player Set Encoder와
GRU 정책을 recurrent PPO로 학습하고 배포용 TorchScript actor를 내보낸다.

`training/framing_environment.py`는 시뮬레이션 환경과 replay 로더만 제공한다.
학습 진입점은 recurrent PPO 하나이며 이전 flat MLP, correction, preference 학습
코드는 제거했다.

배포 시 사용하는 계약과 추론 코드는 각각 `runtime/contracts.py`,
`runtime/policy_runtime.py`에 있다.

## 학습 모니터링

학습기는 기본적으로 모델 파일 옆의 `<model-name>-training/`에 `run.json`,
`metrics.jsonl`, `latest.json`을 기록한다. 위치는 `--tracking-dir`로 지정할 수 있다.

평상시에는 시뮬레이터 서버에 tracking 경로를 연결한다.

```bash
uv run python simulator/tcam_simulator.py serve \
  --index output/tcam/replay0719.sqlite \
  --field-config config/jeju_bolin_goalpost_calibrated.json \
  --physics-ball-model models/physics_player_ball_v1.pt \
  --bcam output/full-conf010-iou010/detections.jsonl \
  --sync config/sync/0719_goalpost_first_half.json \
  --training-run-dir output/rl/autoframer-v1-training \
  --port 8088
```

브라우저에서 `/training/`을 열면 reward뿐 아니라 공 가시율,
경기장 바깥 비율, 카메라 반전 움직임, PPO loss/KL/clipping, 처리속도와 GPU
메모리를 함께 확인할 수 있다. 웹 서버는 기록 파일만 읽으므로 학습 프로세스와
독립적이다.

통합 서버의 공통 내비게이션은 `/`(시뮬레이터), `/arena.html`(병렬 환경),
`/training/`(학습 지표)을 전환한다. `rl/tracking/server.py`는 시뮬레이터 없이
학습 화면만 확인해야 할 때 사용하는 독립 실행 대안이다.

기본적으로 5 update마다 exploration을 끈 고정 평가를 실행한다. 동일 시간 구간을
각 학습 카메라와 holdout `Test-Center-High`에서 반복하므로 checkpoint 사이의
실제 개선을 비교할 수 있다. `--eval-every`, `--eval-steps`, `--eval-scenarios`로
평가 비용과 범위를 조절한다. 평가 reward가 최고인 전체 학습 상태는
`checkpoints/best.pt`에 자동 저장된다.

학습 화면의 `GENERATE BEST`와 `GENERATE FINAL` 버튼은 궤적 생성을 백그라운드
job으로 실행한다. 완료된 `.npz`는 실행 중인 시뮬레이터에 즉시 hot-load되므로
서버 재시작이나 `--framing-trajectory` 재지정 없이 카메라 알고리즘 목록에서
`RECURRENT_BEST`와 `RECURRENT_FINAL`을 선택할 수 있다.
