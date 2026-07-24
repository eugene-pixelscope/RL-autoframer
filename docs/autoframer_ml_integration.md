# px-auto-framer ML integration contract

이 문서는 `/home/kwon/CppProjects/px-auto-framer`를 수정하지 않고 확인한 현재 C++/MQ
계약에 맞춰 공 보간기와 향후 learned autoframer를 연결하는 방법을 정의한다.

## 원칙

- 운영 알고리즘의 단일 구현은 C++이다.
- Python은 pybind11으로 동일한 C++ 공 보간 코어를 호출한다.
- 공/사람 MQ 좌표는 mm이며 C++ ML API 경계에서 m로 변환한다.
- 모든 sensor age는 수신 프로세스의 동일한 monotonic clock으로 계산한다.
- policy 최종 출력은 target point mm와 coverage m다.
- 현행 JSON의 `hfov` 필드에는 각도가 아니라 camera-server가 해석하는 coverage 지름 m를 넣는다.
- `px-auto-framer` 저장소는 이번 작업에서 변경하지 않는다.

## 공 보간 C++ 사용

헤더: `ball_correction/runtime/cpp/include/px/ball_interpolator.hpp`  
라이브러리 target: `px_ball_interpolator`

```cpp
#include "px/ball_interpolator.hpp"

using px::autoframer_ml::BallInterpolator;
using px::autoframer_ml::BallObservation;

BallInterpolator interpolator("models/physics_player_ball_v1.pt");

// MQ ball callback: root mm -> m, arrival monotonic time 사용
BallObservation observation;
observation.received_at_s = monotonic_seconds();
observation.position_m = {root_x / 1000.0F, root_y / 1000.0F, root_z / 1000.0F};
observation.velocity_mps = {vx, vy, vz};
observation.confidence = confidence;
observation.entity_id = ball_id;
interpolator.ingest_ball(observation);

// 기존 30Hz CameraWorker tick 직전
if (auto belief = interpolator.predict(monotonic_seconds())) {
    // belief.position_m * 1000을 기존 object[].pose.root로 전달한다.
    // status에는 confidence, covariance, observed, age를 보존한다.
}
```

사람 메시지 callback에서는 한 메시지의 전체 snapshot을
`ingest_person_snapshot(received_at_s, persons)`로 전달한다. C++ 코어가 ID별 속도를
계산하고 공에 가까운 6명을 모델 입력으로 선택한다.

첫 공 수신 전 또는 마지막 공 수신 후 2초가 지나면 `predict()`는 `nullopt`를 반환한다.
이 경우 autoframer는 마지막 안전 화면 유지 또는 wide fallback을 사용해야 한다.

## Python에서 같은 C++ 코어 사용

```bash
uv sync
MAX_JOBS=1 uv run python tools/build/build_ball_interpolator_binding.py
```

```python
import time
from ball_correction import BallInterpolator

interpolator = BallInterpolator("models/physics_player_ball_v1.pt")
interpolator.ingest_person_message(person_json, time.monotonic())
interpolator.ingest_ball_message(ball_json, time.monotonic())
belief = interpolator.predict(time.monotonic())
if belief is not None:
    corrected_json = belief.to_autoframer_ball_message(time.time())
```

Python facade는 JSON parsing과 dataclass 변환만 담당한다. 위치 예측, 선수 속도 계산,
공분산과 confidence 계산은 모두 C++ 코어에서 실행된다.

## 독립 LibTorch SDK로 C++ 빌드

운영 빌드에서는 Python wheel이 아니라 배포 환경과 ABI가 맞는 LibTorch SDK를 사용한다.

```bash
cmake -S . -B build/release \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/libtorch
cmake --build build/release --parallel
```

CUDA Torch wheel만 설치된 개발 PC에는 NVCC/CUDA Toolkit CMake package가 없을 수 있다.
그 경우 Python binding 검증은 위의 `build_ball_interpolator_binding.py`를 사용한다.

## Learned autoframer 입력

운영 dataclass 계약은 `rl/runtime/contracts.py`의 `PolicyInput`이다.

- 보간된 3D `BallBelief`
- 최신 person snapshot
- 해당 카메라의 최신 2D ball bbox와 age
- 카메라 calibration/world position
- actual camera target/coverage
- previous command target/coverage
- 새 ML 모듈이 만든 rule/safety baseline target/coverage

2D는 약 59.94Hz, 3D 공/사람은 약 30Hz이며 한 프레임으로 강제 resampling하지 않는다.
30Hz policy tick마다 최신 값과 age를 함께 넣는다.

## Policy TorchScript 계약

`TemporalAutoframerPolicy`의 forward 입력은 다음으로 고정한다.

| tensor | shape | 내용 |
|---|---:|---|
| ball | `[B,16]` | 3D belief, velocity, covariance, confidence, age, mode |
| persons | `[B,24,10]` | 공/카메라 상대 선수 상태 |
| person_mask | `[B,24]` | 유효 선수 mask |
| bcam | `[B,8]` | 최신 2D bbox, confidence, age, valid |
| camera | `[B,20]` | calibration, actual/previous/baseline target와 coverage |
| dynamics | `[B,14]` | 현장 측정 pan/tilt/zoom 응답, feedback/video delay, control rate |
| hidden | `[B,64]` | GRU 상태 |

출력:

- action `[B,3]`: `dx`, `dy`, `delta_log_coverage`
- next_hidden `[B,64]`

Python `FramingPolicyRuntime`은 이를 최종 `FramingCommand`로 바꾼다. 최종 C++ 통합도
동일한 정규화 상수와 residual 변환을 사용해야 하며, 학습 artifact와 함께 이 contract
version을 metadata로 저장한다.

## Learned autoframer 출력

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

- `pose.root`: target point, mm
- `hfov`: target plane coverage 지름, m
- `zoom`: `-1.0`, camera-server가 coverage를 사용하도록 함

Policy는 legacy px-auto-framer의 event/decision 모델을 초기값으로 사용하지 않는다.
새 baseline, safety recovery, camera-conditioned GRU policy가 하나의 learned-autoframer 모듈로 기존 기능을
대체한다.

`dynamics`는 경기 전 `tools/active_camera_probe.py`가 생성한
`camera_profile.dynamics`를 정규화한 값이다. 학습 시 동일 값이 actor 입력과
시뮬레이터 카메라 응답 양쪽에 적용된다. 이 입력이 없는 기존 TorchScript 정책은
`camera_conditioned_autoframer.v2` runtime과 호환되지 않는다.

## 새 모델 scratch 학습

학습 진입점은 `rl/training/train_autoframer_recurrent_ppo.py` 하나다.
`rl/training/framing_environment.py`는 replay 환경과 보상 계산만 제공한다.

```bash
uv run python rl/training/train_autoframer_recurrent_ppo.py \
  --index output/tcam/replay0719.sqlite \
  --field-config config/jeju_bolin_goalpost_calibrated.json \
  --bcam output/full-conf010-iou010/detections.jsonl \
  --sync config/sync/0719_goalpost_first_half.json \
  --physics-ball-model models/physics_player_ball_v1.pt \
  --output models/camera_conditioned_autoframer_ppo_v3.pt \
  --report output/rl/camera-conditioned-v3-report.json
```

- Actor는 배포 시 받을 수 있는 structured input만 사용한다.
- Critic은 학습 중에만 실제 공 위치 등 12개 privileged simulator feature를 사용한다.
- GRU는 rollout sequence 전체를 시간순으로 재계산해 BPTT로 학습한다.
- episode reset 시 해당 environment의 hidden state를 0으로 초기화한다.
- legacy checkpoint, imitation, correction, preference reward는 로드하지 않는다.
- 저장되는 TorchScript에는 Actor만 들어간다.
