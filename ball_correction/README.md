# 공 보정 모델

`training/`과 실제 서비스가 사용하는 `runtime/`을 분리한다.

- `training/train_ball_gap_gru.py`: 공 검출 gap 기반 GRU 학습
- `training/train_ball_player_gru.py`: 사람 관측을 함께 사용하는 GRU 학습
- `training/train_physics_player_ball.py`: 물리·선수 통합 공 보정 모델 학습
- `training/evaluate_ball_gap_model.py`: 누락 구간 평가

배포 경로는 다음처럼 분리한다.

- C++ API: `runtime/cpp/include/px/ball_interpolator.hpp`
- C++ 구현: `runtime/cpp/src/ball_interpolator.cpp`
- Python facade: `runtime/ball_interpolator.py`
- Python binding: `runtime/cpp/python/ball_interpolator_bindings.cpp`

즉, 학습 산출물만 `runtime/`에 전달하며 `training/`의 Python 코드를
autoframer에서 직접 호출하지 않는다.
