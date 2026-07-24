# Autoframer 알고리즘 명세

시뮬레이터의 `ALGORITHM` 목록은 서버 실행 시 실제로 로드된 항목만 표시한다.
화면에 보이는 이름은 운용 목적을 나타내며, 내부 키는 API와 trajectory 식별에
사용한다.

## 현재 사용하는 알고리즘

| UI 이름 | 내부 키 | 종류 | 상태 |
|---|---|---|---|
| `CALIBRATION VIEW · NO CONTROL` | `static` | 정적 calibration 시점 | 제어 없음 |
| `RULE AUTOFRAMER · REFERENCE` | `rule` | 수식 기반 기준선 | 비교 기준 |
| `SAFETY PPO · BASELINE` | `rl_coverage_v2` | 명시적 안전 보상 PPO | 현재 기준 모델 |
| `USER PREFERENCE PPO · EXPERIMENT` | `rl_preference_v1` | 사용자 A/B 선호 보상으로 추가 학습한 PPO | 실험 모델 |

### CALIBRATION VIEW · NO CONTROL

- 카메라 calibration의 위치와 기본 자세만 적용한다.
- target point 또는 coverage 명령을 생성하지 않는다.
- extrinsic과 경기장 배치를 확인하기 위한 화면이다.

### RULE AUTOFRAMER · REFERENCE

- 보정된 3D 공 위치, 속도, uncertainty와 주변 선수 중심을 사용한다.
- 공의 진행 방향과 경기장 경계를 고려해 target point를 계산한다.
- 속도, 공 데이터 age와 uncertainty로 coverage를 계산한다.
- 학습 모델의 성능을 비교하기 위한 결정론적 기준선이다.

### SAFETY PPO · BASELINE

- 모델: `models/goalpost_framing_coverage_ppo_v2.pt`
- trajectory: `output/tcam/goalpost_framing_coverage_ppo_v2_trajectory.npz`
- 구조: `43 → 64 → 64 → 3` MLP Actor, 학습 시 별도 Critic 사용
- 출력: target X/Y residual과 coverage residual
- 입력: 3D 공·선수 상태, 가상 2D 공 관측, calibration, 카메라 동역학,
  sync 오차, 경기장 바깥 노출량
- 보상: 공 가시성, 화면 여유, 선수 구도, 경기장 경계, target/coverage의
  속도와 가속도
- 사용자 선호 데이터는 사용하지 않았다.

이 모델은 새 실험의 안전 기준선이다. 운영 모델이라는 의미는 아니며 실제 PTZ
로그가 확보되기 전까지 카메라 모터 특성은 가상 파라미터다.

### USER PREFERENCE PPO · EXPERIMENT

- 초기 모델: `SAFETY PPO · BASELINE`
- policy: `models/goalpost_framing_preference_ppo_v1.pt`
- trajectory: `output/tcam/goalpost_framing_preference_ppo_v1_trajectory.npz`
- reward model: `models/framing_preference_reward_v1_ranked.pt`
- 사용자 비교 데이터: `output/tcam/framing_preferences.jsonl`
- reward 구조: 프레임 특징 MLP `25 → 64 → 64`, GRU 64, reward head
  `64 → 32 → 1`
- 학습 데이터: RULE과 imitation V11의 3~8초 A/B 클립 200개
- 추가 PPO 가중치: preference reward `0.15`

현재 결과는 사용자의 구도 선호를 검증하기 위한 실험판이다. 전체 평가에서
coverage가 기준 모델보다 약 3m 넓어졌고 Replay 카메라의 공 가시율은 소폭
증가했으나 Goalpost-R 가시율과 경기장 바깥 노출은 악화된 구간이 있다. 따라서
`SAFETY PPO · BASELINE`과 직접 비교해 평가해야 한다.

## 공통 입출력

정책이 결정하는 값은 camera-server 계약과 동일하다.

```json
{
  "camera": "Replay-R",
  "target": {"x_mm": 0, "y_mm": 0, "z_mm": 0},
  "coverage_m": 52.0
}
```

- `target`: 카메라가 바라볼 경기장 world point
- `coverage_m`: target plane에서 화면 가로가 덮는 실제 거리
- 시뮬레이터의 `VIEW xx°`는 coverage와 카메라-target 거리에서 계산한 표시용
  full horizontal angle이다.
- `coverage`를 각도로 오해하면 안 된다.

## 레거시 이름

`rl_imitation_v11`, `rl_imitation_v13`, `rl_ppo_v9`, `rl_coverage_v1`은 과거
실험 결과다. 해당 trajectory를 서버에 명시적으로 로드한 경우에만 목록에
나타나며 현재 기본 비교에는 사용하지 않는다.
