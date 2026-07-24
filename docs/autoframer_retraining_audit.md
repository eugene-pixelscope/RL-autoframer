# Autoframer 전면 재학습 전 구성 감사

작성일: 2026-07-24  
상태: 감사 완료, 새 policy 본 학습 전 합의용

## 1. 현재 시뮬레이터에서 선택 가능한 모델

### SAFETY PPO · BASELINE

- 내부 키: `rl_coverage_v2`
- policy: `models/goalpost_framing_coverage_ppo_v2.pt`
- 명시적 공 가시성, 구도, 움직임, 경기장 바깥 노출 보상으로 학습했다.
- 당시 경기장 바깥 패널티는 `-3 * outside_fraction`이었다.
- 경계 구간을 별도로 많이 뽑는 curriculum은 없었다.
- 사용자 Preference 데이터는 사용하지 않았다.

### USER PREFERENCE PPO · EXPERIMENT

- 내부 키: `rl_preference_v1`
- policy: `models/goalpost_framing_preference_ppo_v1.pt`
- `SAFETY PPO · BASELINE`에서 추가 학습했다. 처음부터 학습한 모델이 아니다.
- reward model: `models/framing_preference_reward_v1_ranked.pt`
- preference weight: `0.15`
- 이 reward model의 마지막 특징은 실제 화면 바깥 비율이 아니라 target point가
  경기장 밖인지 나타내는 값이었다. target은 안에 있지만 화면은 밖을 보는 상황을
  충분히 표현하지 못한다.
- 학습 후 coverage가 평균 약 3m 넓어졌고 경기장 바깥 노출이 증가했다.

따라서 현재 두 모델은 앞으로 수행할 전면 재학습의 비교 기준일 뿐 최종 후보가
아니다.

## 2. 현재 policy 구조

```text
observation 43
  -> Linear 64 + Tanh
  -> Linear 64 + Tanh
  -> Actor Linear 3 + Tanh
```

출력 3개는 rule baseline에 더하는 residual이다.

1. target X residual
2. target Y residual
3. coverage residual

학습 시 Critic `64 -> 1`을 함께 사용하며 PPO 설정은 다음과 같다.

- gamma `0.99`
- GAE lambda `0.95`
- PPO clip `0.2`
- Adam learning rate `3e-4`
- 기본 512 parallel environments
- rollout 128

Policy 자체는 GRU가 없는 stateless MLP다. 공 보정 상태, 속도, covariance, 이전
action과 카메라 상태가 observation에 들어가 시간 정보를 간접 표현한다.

## 3. 현재 policy observation

- physics-informed 보정 3D 공 XY와 속도
- 공 관측 age와 covariance
- 전체 선수 위치의 평균/표준편차
- 공에 가까운 선수 최대 12명
- 현재 target과 coverage
- rule baseline target과 coverage
- 이전 action
- target/coverage 속도
- 가상 b-cam의 공 화면 좌표, bbox 크기, 검출 여부와 confidence
- 주변 선수의 화면 중심과 존재량
- 카메라 위치와 높이
- 2D/3D sync offset, drift, jitter
- command와 실제 카메라 상태의 차이
- 계산된 경기장 바깥 노출 비율

## 4. 입력 데이터 감사

### t-cam 3D 공

- `replay0719.jsonl`의 ball 좌표를 30fps timeline에서 사용한다.
- 공백 구간은 `physics_player_ball_v1.pt`가 belief와 covariance를 만든다.
- z=0 가정이며 XY 중심으로 policy를 학습한다.

### t-cam 사람

- 원본 person snapshot을 그대로 읽는다.
- 학습 데이터에는 경기장 밖 false track과 ID churn이 포함돼 있다.
- 시뮬레이터 playback cache에 적용한 경기장 내부 필터와 0.35초 안정화는 현재
  policy 학습 입력에는 적용되지 않는다.
- 원본에는 4,258개 entity ID와 10,091개의 80ms 이상 ID gap이 있다.

### 실제 b-cam 2D 검출

- `detections.jsonl`과 수동 sync는 `build_replay()`에서 로드된다.
- 그러나 현재 PPO observation과 reward에서는 로드한 `self.bcam`을 실제로
  사용하지 않는다.
- 대신 calibration으로 공과 사람을 projection한 가상 b-cam 검출기를 사용한다.
- 가상 검출기는 화면 가장자리, bbox 크기, 사람 가림으로 dropout과 confidence를
  합성한다.

실제 b-cam 데이터는 고정된 당시 카메라 움직임에서 얻었기 때문에 가상으로 다른
곳을 보는 policy의 2D bbox로 직접 사용할 수는 없다. 대신 실제 데이터에서
거리/bbox/가림/가장자리별 검출확률을 추정해 가상 센서 모델을 보정해야 한다.

## 5. calibration과 카메라 모델

- 학습 카메라: `Goalpost-R`, `Replay-L`, `Replay-R`
- holdout: `Test-Center-High`
- calibration에서 world position XYZ를 사용한다.
- target point가 방향을 결정하므로 정적 world pose는 policy projection에서 직접
  사용하지 않는다.
- camera-server 계약에 따라 coverage는 target plane에서의 가로 범위(m)다.
- 표시 각도는 `2 * atan((coverage/2) / camera-target 3D distance)`로 계산한다.
- 실제 PTZ/zoom 로그가 없으므로 모터와 렌즈 응답은 가상 값이다.

Domain randomization:

- 설치 위치: XYZ 각각 최대 약 `±1m, ±1m, ±0.5m`
- lens scale: `0.95~1.05`
- coverage bias: `±1.5m`
- sync offset: `±150ms`
- sync drift: 전체 경기에서 `±3초`
- jitter: 표준편차 `4ms`
- 카메라별 latency: 약 1~6 frame

가상 모터 한계:

| 카메라 | target speed | target accel | coverage speed | coverage accel |
|---|---:|---:|---:|---:|
| Goalpost-R | 6.5m/s | 4.5m/s² | 4m/s | 6m/s² |
| Replay-L | 8.5m/s | 6.5m/s² | 6m/s | 10m/s² |
| Replay-R | 8m/s | 6m/s² | 5.5m/s | 9m/s² |

이 값은 실제 로그로 검증되지 않았다.

## 6. rule baseline

Target:

- 보정 공 위치
- 공 속도의 0.25초 look-ahead
- 공 주변 선수 중심 방향
- 공이 경기장 가장자리일수록 선수 방향 pull 증가
- target point 자체는 경기장 경계 + 3m 범위로 clamp

Coverage:

```text
40m + ball_speed * 0.5 + ball_age * 10 + uncertainty * 1.5
범위: 30~72m
```

PPO는 이 baseline에 residual을 추가한다. 따라서 새 policy도 완전한 end-to-end
target 생성기가 아니라 rule residual policy다.

## 7. 가상 b-cam 센서

- 3D 공을 각 카메라의 현재 target/coverage에 projection한다.
- 2D 공 중심, bbox 크기, 화면 안/밖을 계산한다.
- 선수 bbox와 겹치면 occlusion을 증가시킨다.
- 작은 공, 화면 가장자리, occlusion으로 검출 약화를 합성한다.
- 59.94fps 센서의 sample age를 근사한다.
- t-cam과의 sync offset/drift/jitter를 적용한다.

현재 검출 확률 계수는 실제 b-cam 데이터로 fitting한 값이 아니라 수동 설정값이다.

## 8. 경기장 바깥 노출 계산

현재 PPO의 `outside_fraction()`은 화면 중앙 높이에서 가로 방향 11개 ray를 지면에
투영해 경기장 밖 비율을 계산한다.

한계:

- 화면 전체 2D 면적이 아니라 가로 한 줄의 표본이다.
- 화면 위/아래의 경기장 밖 영역은 직접 측정하지 않는다.
- 관중석/AD board를 어느 정도 허용할지 정의돼 있지 않다.

전면 재학습 전 가로×세로 ray grid 또는 field polygon의 screen-space coverage로
교체해야 한다.

## 9. 현재 코드에 반영됐지만 아직 policy로 학습하지 않은 변경

다음 내용은 소스에는 들어갔지만 현재 시뮬레이터의 policy 파일에는 적용되지 않았다.

- outside penalty: `-7 * outside - 4 * outside²`
- episode reset의 45%를 공이 경기장 경계에 가까운 시점에서 시작하는 curriculum
- Preference reward의 마지막 특징을 target outside boolean에서
  `view_outside_fraction`으로 변경

새 `framing_preference_reward_v2_field.pt`는 위 특징으로 생성했지만 validation의
결정적 A/B 정확도가 `52.6%`에 불과하므로 그대로 policy 학습에 사용하면 안 된다.

## 10. Preference 데이터

- 유효 비교: 200개
- Replay-L 101, Replay-R 50, Goalpost-R 49
- V11 선호 118, RULE 선호 16, BOTH BAD 52, TIE 14
- 기존 비교 후보가 RULE 대 legacy imitation V11에 치우쳐 있다.

이 데이터만으로는 새 coverage policy 사이의 미세한 target/coverage 취향을 충분히
학습하기 어렵다. 특히 경기장 바깥 노출에 체크된 reason은 14개뿐이다.

## 11. 전면 재학습 전에 확정할 변경안

1. 사람 입력에서 경기장 밖 false track 제거와 짧은 gap 안정화를 학습에도 적용
2. 실제 b-cam 검출 데이터로 가상 센서의 dropout/confidence 계수 fitting
3. 화면 전체를 반영하는 2D field occupancy/outside metric 구현
4. 경계 구간 curriculum 유지
5. outside penalty의 가중치별 ablation
6. 기존 policy checkpoint를 사용하지 않고 scratch 학습
7. Preference reward는 즉시 사용하지 않고 새 후보 trajectory 비교 데이터를 다시 수집
8. Test-Center-High는 계속 holdout으로 유지
9. 가시율, 실제 검출 가능률, outside, coverage 변화, target 속도를 별도 평가

## 12. 권장 재학습 순서

```text
입력 정제 및 센서 모델 보정
  -> 새 outside metric 단위 검증
  -> 명시적 보상만 사용한 scratch Safety PPO
  -> 전체 경기/카메라/holdout 평가
  -> 새 Safety PPO 주변 후보 A/B 생성
  -> Preference reward 재학습
  -> 낮은 가중치로 Preference PPO 추가 학습
  -> Safety PPO와 블라인드 비교
```

이 문서의 11번 변경안을 합의하기 전에는 새 policy 본 학습을 시작하지 않는다.
