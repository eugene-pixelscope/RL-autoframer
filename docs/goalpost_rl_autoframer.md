# Goalpost-R RL autoframer 설계 v0

## 목표

Goalpost-R의 framing policy는 보정 알고리즘이 만든 공 belief와 선수 분포, b-cam 2D 공 관측 및 현재 카메라 상태를 받아 다음 두 값을 결정한다.

```text
target_point = [field_x, field_y, 0]
coverage = horizontal_fov_deg
```

RL은 pan/tilt/zoom 모터를 직접 제어하지 않는다. 제한된 target/HFOV를 출력하고 별도의 trajectory generator가 카메라 속도·가속도·jerk 및 기계적 한계를 적용한다.

## 권장 구조

```text
t-cam ball/person 30Hz ─┐
                        ├─> state estimator v1 ─┐
b-cam ball bbox 59.94Hz ┘                      ├─> framing policy 30Hz
PTZ feedback / HFOV / latency ─────────────────┘
                                                     ↓
                                          target point + HFOV
                                                     ↓
                                      safety / trajectory generator
                                                     ↓
                                             pan / tilt / zoom
```

정책은 규칙 기반 baseline에 bounded residual만 더한다.

```text
base_target = ball_position + lead_time * ball_velocity
base_hfov   = uncertainty와 ball speed에 따른 안전 화각

target = base_target + bounded_delta_target
hfov   = clamp(base_hfov * exp(delta_log_hfov), min_hfov, max_hfov)
```

## 정책 상태

- 공: 위치, 속도, 공분산, confidence, missing age, measurement/prior innovation, 운동 모드
- 선수: 가까운 선수와 상대 위치·속도, 전체 중심과 분산, 접촉 후보
- b-cam: bbox 중심·크기·confidence·2D 속도·화면 경계 거리·관측 age
- 카메라: 현재 target/HFOV, PTZ feedback, 이동속도, 직전 action, 기계적 limit

b-cam 59.94Hz 입력은 30Hz policy tick마다 최신 두 관측을 요약한다. 오래된 메시지는 큐에 누적하지 않는다.

## Action과 안전 제한

초기 action은 `delta_target_x`, `delta_target_y`, `delta_log_hfov` 세 값이다.

- target residual: 기본 ±10m
- HFOV: calibration table 범위로 clamp
- target/HFOV 변화율과 가속도 제한
- 입력 stale, SDI loss, PTZ feedback loss 시 rule baseline 또는 안전한 wide shot으로 fallback

## Reward

```text
reward =
    ball_visibility
  + safe_margin
  + useful_tightness
  + uncertainty_coverage
  + lead_room
  + useful_player_context
  - lost_ball
  - target_velocity / acceleration / jerk
  - zoom_oscillation
  - direction_reversal
  - camera_limit
```

항상 zoom-out하는 해를 막기 위해 공과 uncertainty가 안전 영역에 들어온 경우에만 작은 HFOV에 보상을 준다. 미검출 중에는 공분산이 커질수록 zoom-out을 허용하고, b-cam 재검출 시 화면 좌표 오차를 이용해 target을 보정한다.

## 학습 단계

1. replay의 3D/평면 좌표와 Goalpost-R extrinsic으로 synthetic projection 환경 구성
2. 가상 target/HFOV로 화면 내 ball visibility와 2D 위치 계산
3. 동기화된 실제 b-cam detection에서 confidence 0.5 이상 검출/누락 패턴을 가져와 가상 2D 관측에 dropout으로 적용
4. 규칙 기반 baseline + bounded residual PPO 학습
5. track handover, calibration 오차와 지연을 추가로 domain randomization
6. 다음 경기에서 pan/tilt/zoom 명령·feedback·HFOV를 녹화
7. 실제 dynamics와 latency로 simulator 교체 및 재학습
8. 제한된 residual로 실기 검증 후 action 범위를 점진적으로 확대

현재 synthetic v0는 실제 영상의 counterfactual 장면과 카메라 구동 dynamics를 알 수 없으므로 framing policy의 초기화 및 UI 검증 용도다. 실제 배포 판단에는 PTZ 시계열이 반드시 필요하다.

초기 학습 명령:

```bash
uv run python rl/training/train_autoframer_recurrent_ppo.py \
  --index output/tcam/replay0719.sqlite \
  --field-config config/jeju_bolin_goalpost_calibrated.json \
  --bcam output/full-conf010-iou010/detections.jsonl \
  --sync config/sync/0719_goalpost_first_half.json \
  --output models/goalpost_framing_ppo_v0.pt \
  --report output/tcam/goalpost_framing_ppo_v0_report.json
```

## PPO v0 학습 결과

- RTX 5080, 512 parallel environments, 100 PPO updates
- synthetic 마지막 rollout 공 가상 화면 유지율: 96.9%
- 평균 HFOV: 23.6°
- 평균 공 중심 각도 오차: 1.55°
- TorchScript 모델 크기: 약 34KB
- 단일 CPU 추론 median 0.019ms, p99 0.023ms

이 값은 실제 PTZ dynamics가 없는 synthetic 환경의 초기 sanity check이며 실기 성능 수치가 아니다.

## 시뮬레이터 UI 계획

### Training Arena

`http://127.0.0.1:8088/arena.html`은 병렬 학습 환경의 진단 뷰다. 실제 PPO rollout 전체를 렌더링해 학습을 느리게 하지 않고, 저장된 최신 trajectory에서 12개 대표 환경을 4Hz로 동시에 재생한다.

- Goalpost-R / Replay-L / Replay-R
- baseline / field boundary / occlusion / sync-dropout episode
- actual target과 command target
- ACT/CMD HFOV, 2D LOCK/MISS, confidence, 경기장 외부 화각 비율

타일을 클릭하면 동일 프레임과 카메라를 Spatial Lab 상세 뷰로 연다. `RANDOMIZE EPISODES`는 서로 다른 경기 구간을 즉시 샘플링한다. 이후 학습 중 checkpoint evaluator가 같은 화면의 데이터 소스가 될 수 있도록 trajectory API와 분리했다.

GOALPOST-R preview 하단에 알고리즘 selector를 둔다.

- `STATIC CALIBRATION`
- `RULE BASELINE`
- `RL PPO V6 · SCREEN COMPOSITION`
- 이후 정책 checkpoint

선택된 정책마다 target point, HFOV frustum, 화면 내 공 위치, reward 구성요소와 카메라 이동 궤적을 동시에 표시한다. 동일 프레임에서 정책을 전환해 결과를 비교할 수 있게 한다.

현재 UI에는 `STATIC CALIBRATION`, `RULE BASELINE`, `RL PPO V6 · SCREEN COMPOSITION` selector가 구현되어 있다. V6는 Goalpost-R, Replay-L, Replay-R를 하나의 camera-conditioned 정책으로 학습한다. 매 episode마다 설치 위치를 x/y ±1m, z ±0.5m 범위로 바꾼다. 가까운 선수들의 screen-space 중심을 사용해 공만 중앙에 고정하면서 한쪽에 빈 여백이 생기는 구도를 감점한다.

센서는 독립 시계로 처리한다.

- t-cam 공은 JSONL의 실제 불규칙한 수신 시각과 age를 유지한다.
- t-cam 사람은 실제 약 30Hz 수신 시각과 age를 유지한다.
- 가상 b-cam은 60000/1001Hz로 3D 공을 각 카메라의 현재 target/HFOV에 투영한다.
- b-cam에는 episode별 ±150ms sync offset, 장시간 drift, 2~10ms jitter를 적용한다.
- 투영된 사람의 깊이와 화면 overlap으로 occlusion을 계산한다.
- 거리, 화면 가장자리, bbox 크기, occlusion에 따라 confidence와 burst dropout을 만든다.

정책은 3D 공/사람과 해당 카메라의 비동기 2D bbox를 함께 입력받는다. 가까운 공에서는 거리 기반 최소 HFOV보다 줌인할 수 없으며, 공이 멀거나 안정적인 경우에만 좁은 화각을 허용한다. confidence covariance가 커지면 거리 규칙보다 줌아웃이 우선한다.

V5는 known positions로 계산한 경기장 경계에 3m 방송용 padding을 두고, horizontal frustum을 경기장 평면에 투영해 바깥을 보는 비율을 reward에서 감점한다. target 자체도 이 범위를 벗어나지 못한다.

정책 출력은 command이고 프리뷰는 actual feedback을 사용한다. Goalpost-R과 Replay-L/R은 서로 다른 명령 지연, target 속도/가속도, zoom 속도/가속도를 갖는다. episode마다 렌즈의 command-to-HFOV scale ±5%와 bias ±1.5°를 무작위화한다. UI의 노란 선은 command와 actual target 사이의 오차이며 하단에 `ACT`, `CMD`, `OUT`을 함께 표시한다. 현재 motor 수치는 합성 기본값이며 실측 PTZ 로그를 받으면 카메라별 값으로 교체해야 한다.

```bash
uv run python simulator/generate_framing_trajectory.py \
  --index output/tcam/replay0719.sqlite \
  --field-config config/jeju_bolin_goalpost_calibrated.json \
  --bcam output/full-conf010-iou010/detections.jsonl \
  --sync config/sync/0719_goalpost_first_half.json \
  --physics-ball-model models/physics_player_ball_v1.pt \
  --model models/goalpost_framing_ppo_v6.pt \
  --output output/tcam/goalpost_framing_ppo_v6_trajectory.npz

uv run python simulator/tcam_simulator.py serve \
  --index output/tcam/replay0719.sqlite \
  --field-config config/jeju_bolin_goalpost_calibrated.json \
  --physics-ball-model models/physics_player_ball_v1.pt \
  --framing-trajectory output/tcam/goalpost_framing_ppo_v6_trajectory.npz \
  --host 127.0.0.1 --port 8088
```

## 다음 경기 필수 기록

- epoch 또는 공통 monotonic timestamp
- pan/tilt/zoom command와 feedback
- zoom에 대응하는 실제 HFOV
- command부터 움직임까지의 latency
- b-cam frame number/PTS와 2D bbox
- t-cam ball/person message timestamp
- 수동 동기 anchor 최소 2개
