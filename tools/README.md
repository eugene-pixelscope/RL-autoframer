# 개발 도구 구조

`tools/`에는 핵심 모델이나 시뮬레이터가 아닌 보조 명령만 둔다.

- `detection/`: b-cam 검출 데이터 추출 및 변환
- `replay/`: b-cam/t-cam MQ 재생과 로컬 MQ 검사
- `calibration/`: 카메라 캘리브레이션 오프라인 도구
- `build/`: 네이티브 모듈 개발용 빌드 보조 도구

핵심 영역은 최상위 `ball_correction/`, `rl/`, `simulator/`가 소유한다.
실제 서비스에서 import하는 코드는 `tools/`에 두지 않는다.
