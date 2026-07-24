# Live test artifacts

2026-07-25 현장 테스트용으로 로컬에 고정한 모델이다. 모델 파일 자체는 Git에
포함하지 않는다.

| 역할 | 파일 | SHA-256 |
|---|---|---|
| Camera-conditioned learned autoframer | `autoframer-v3-best.pt` | `404c96db02012533a8738faa6cb277bfaf35429a794f9cc07a69696e11b75b2b` |
| C++/TorchScript ball correction | `ball-correction-v1.pt` | `8acdbcd286352396e1101379f8ce5c6728c764667346bd9ceb00cabea6156328` |

두 파일은 이름을 바꾸거나 다시 export하지 않고 이 경로에서 함께 사용한다.
카메라 동특성 파일은 설치 현장에서 `tools/active_camera_probe.py`로 별도 생성한다.

운영 카메라를 움직이기 전에 격리 output exchange와 `--dry-run`으로 먼저 검증한다.
