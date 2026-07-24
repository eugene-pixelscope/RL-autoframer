# 시뮬레이터

- `tcam_simulator.py`: replay 인덱스 생성 및 3D 웹 시뮬레이터 서버
- `build_tcam_playback_cache.py`: 재생 성능용 캐시 생성
- `generate_framing_trajectory.py`: 정책/규칙 카메라 궤적 사전 계산
- `async_camera_sensor.py`: 서로 다른 센서 주기와 지연·dropout 모사

시뮬레이터는 학습과 검증용이며 배포 추론 API는 `rl/runtime/`에 있다.

`serve --training-run-dir <경로>`를 사용하면 RL 대시보드도 동일한 포트의
`/training/`에서 제공한다. 상단의 `SIMULATOR / ARENA / TRAINING` 내비게이션으로
세 화면을 전환할 수 있다.
