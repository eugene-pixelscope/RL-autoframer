# Autoframer 재학습 목표 및 방법론

작성일: 2026-07-24  
상태: 설계 논의용 — 본 학습 전 합의 필요

## 현재 구현 상태

2026-07-24 기준 본 PPO 학습은 아직 시작하지 않았다. 다음 기반 변경과 smoke test만
완료했다.

- 2D/3D 센서, 보간, motion/recovery 상태를 구분하는 54차원 `belief_v1` observation
- t-cam 새 공 관측 여부, 원본 confidence, 보간 belief confidence를 별도 입력
- belief covariance와 confidence가 낮아질수록 baseline 안전 coverage 확대
- 3D 공의 30Hz tick별 실제 새 관측률 확인: 약 51.6%
- 화면 전체 17×9 ray grid 기반 field outside metric
- 사람의 경기장 밖 track 제거, 0.35초 gap hold, 12m/s 초과 순간 이동 억제
- target/coverage의 speed, acceleration, jerk 제한과 방향반전 상태
- 미래 공 belief를 담는 minimum safe coverage와 빠른 zoom-out/느린 zoom-in recovery
- camera miss와 detector miss를 분리한 reward 및 report
- 최대 24명 permutation-invariant player set input과 GRU 64 temporal policy
- 경계의 정지 공과 선수 밀집도를 이용한 연속 set-piece likelihood
- 관심 선수 화면 포함률 보상과 키커만 당기는 isolated-zoom 패널티
- rollout sequence 전체 BPTT recurrent PPO trainer

현재 `ball_belief_confidence`는 age와 covariance를 이용한 단조 품질값이며 아직 실제
확률로 calibration되지 않았다. held-out gap에서 confidence 구간별 위치 오차를 측정한
후 production 의미를 확정한다.

## 1. 목표 우선순위

### P0 — 반드시 지켜야 하는 안전 목표

1. 화면에서 공을 놓치지 않는다.
2. 경기장 바깥을 비추는 면적을 최소화한다.
3. 짧은 시간에 pan/tilt/zoom을 반복하거나 급격하게 움직이지 않는다.

두 목표는 일반적인 가중합의 한 항목으로만 취급하지 않는다. P1/P2 보상이 좋아져도
P0가 나빠지는 policy는 최종 후보에서 제외한다.

공 가시성은 다음처럼 나눠 측정한다.

- `ball_in_frame`: 실제 공 중심과 안전 여백을 포함한 bbox가 화면 안에 있는가
- `ball_detectable`: 화면 안에 있을 뿐 아니라 크기, 가림, 가장자리를 고려했을 때
  b-cam detector가 검출할 수 있는가
- `ball_miss_duration`: 연속으로 공을 놓친 시간
- `ball_edge_margin`: 다음 프레임의 움직임을 감당할 화면 여유가 있는가

여기서 `camera_miss`와 `detector_miss`를 분리한다. 공이 실제 화각 밖에 있으면 제어
실패이고, 화각 안에 있지만 가림이나 모델 성능 때문에 bbox가 없으면 센서 누락이다.
후자의 경우 보정된 3D 공 belief와 예측 불확실성으로 화면을 유지해야 하며, bbox가
사라졌다는 이유만으로 target을 급격히 움직이면 안 된다. 평가에서도 두 miss를 별도
집계한다.

카메라 움직임은 최종 위치만으로 평가하지 않고 시간축에서 평가한다.

- `pan_tilt_speed`: 화면 target의 이동 속도
- `zoom_speed`: coverage/HFOV의 변화 속도
- `acceleration`: 이동 및 줌 속도의 변화량
- `jerk`: 가속도의 급격한 변화
- `reversal_count`: 짧은 시간창 안에서 좌우·상하·줌 방향이 반전된 횟수
- `settling_time`: 큰 이동 후 안정된 구도를 유지하기까지 걸린 시간
- `command_actual_error`: 명령과 실제 카메라 상태 사이의 오차

특히 좌우, 상하, zoom-in/out 각각에 deadband와 최소 유지시간을 둔다. 작은 입력 변화로
방향을 반복해서 바꾸지 않고, 새 관측이 기존 구도를 크게 벗어나지 않으면 현재 명령을
유지한다. 단, 이 안정화 때문에 공을 놓칠 상황이면 공 가시성을 우선한다.

### 공 이탈 위험 시 pan/tilt와 zoom-out의 결합

공을 따라잡기 어려운 상황에서 pan/tilt 속도만 높이지 않는다. 현재 카메라 모터 응답을
적용한 미래 화면과 공 belief의 미래 분포를 짧은 horizon에서 예측하고, 그 영역을 담는
최소 coverage를 safety controller가 계산한다.

- 공 bbox가 안전 여백 안에 있고 belief가 안정적이면 기존 coverage를 유지
- 공이 가장자리로 접근하거나 카메라가 공의 각속도를 따라가지 못하면 즉시 zoom-out
- 3D 공 누락으로 covariance가 커지면 타원형 belief 영역이 들어오도록 zoom-out
- pan/tilt가 공을 다시 안전영역에 넣은 뒤에도 바로 zoom-in하지 않고 일정 시간 유지
- 안정된 관측이 누적된 뒤 천천히 필요한 coverage로 복귀

따라서 zoom 응답은 비대칭으로 둔다.

```text
위험 시 zoom-out: 빠르게 허용
안정 후 zoom-in: 느리게, hold time과 hysteresis 적용
```

위험도에는 `time-to-edge`, 예측된 화면 밖 확률, belief covariance, 카메라가 따라잡지
못한 command/actual error를 사용한다. zoom-out은 공을 놓치지 않기 위한 P0 예외이므로
일반적인 frequent zoom 패널티보다 우선하지만, 위험이 해소된 뒤 반복해서 zoom을
넣었다 빼지 않도록 recovery state를 유지한다.

경기장 바깥 노출은 화면 전체의 ray grid를 지면과 교차시켜 계산한다.

- `outside_ratio`: 유효 지면 영역 중 경기장 polygon 밖의 화면 면적 비율
- `severe_outside`: outside ratio가 허용 한계를 넘은 프레임
- 하늘, 관중석, AD board 허용 범위는 경기장 밖 지면과 별도로 정의한다.

### P1 — P0를 만족한 뒤 최적화할 방송 품질

1. 촬영 영역이 카메라에서 멀면 줌을 당기고, 가까우면 줌을 뺀다.
2. 공과 플레이에 무관한 빈 공간을 최소화한다.

거리와 줌의 관계는 단순히 coverage를 작게 만드는 보상이 아니다. 카메라-관심영역
거리와 coverage로부터 예상되는 선수/공의 화면 크기를 계산하고, 거리별 목표 화면
크기 범위를 둔다. 가까운 공을 과도하게 당겨 놓치는 현상도 P0 위반으로 먼저 막는다.

빈 공간은 화면 전체의 사람 수만 최대화하는 방식으로 정의하지 않는다.

- 공과 가까운 선수 및 공 진행방향의 선수를 주요 관심영역으로 사용
- 반대편의 무관한 선수 때문에 화면을 불필요하게 넓히지 않음
- 관심영역 convex hull 또는 가중 분포가 차지하는 화면 면적을 사용
- 공의 진행방향에는 다음 움직임을 위한 lead room을 남김
- P0의 움직임 제한을 통과한 범위에서 더 부드러운 구도를 선호

### P2 — 일반화와 운영 조건

1. 매 episode에서 카메라 calibration과 현재 카메라 상태를 입력으로 받는다.
2. 실제 설치 가능한 범위 안에서 카메라 위치와 렌즈/모터 특성을 다양화한다.
3. 학습에 쓰지 않은 카메라 위치에서도 일관된 동작을 평가한다.

## 2. 권장 학습 방법

이번 버전은 Preference reward나 강화학습 하나에 모든 판단을 맡기지 않는다.

```text
규칙 기반 feasible controller
  -> 공/경기장/카메라 움직임 P0 조건을 만족하는 target/coverage 범위 생성
  -> PPO가 그 범위 안에서 P1 품질을 최적화
  -> command를 실제 카메라 속도/가속도 모델에 통과
```

이를 `constrained residual PPO`로 정의한다.

- Rule은 공 예측 분포와 선수 관심영역으로 안전한 초기 target/coverage를 만든다.
- PPO는 target/coverage residual만 출력한다.
- 최종 action은 공 안전 여백과 경기장 경계를 확인하는 safety projection을 거친다.
- 최종 action은 속도·가속도·jerk limiter와 방향반전 hysteresis를 거친다.
- 안전한 action이 존재하지 않는 극단적 상황에서는 공 가시성을 경기장 바깥 노출보다
  우선한다. 이 예외 횟수와 노출량은 별도 기록한다.

정책과 카메라 이동 제어의 책임도 분리한다.

- policy: 앞으로 유지하고 싶은 framing target과 coverage를 결정
- stateful motion planner: pan/tilt/zoom의 속도, 가속도, jerk, deadband와 settling 처리
- safety recovery: 공 이탈 위험 시 pan/tilt와 zoom-out을 함께 계획하고 느리게 zoom-in
- camera model: 장비별 latency와 실제 응답을 적용

현재 stateless MLP에 이전 action 하나만 넣는 방식으로 진동 억제를 전부 학습시키지
않는다. policy observation에는 최근 움직임을 요약한 속도, 가속도, 방향반전 횟수와
명령 유지시간을 넣되, 장비 안전성과 최소한의 자연스러움은 deterministic motion
planner가 보장한다. 이후 필요하면 최근 시계열을 직접 다루는 GRU policy와 비교한다.

단순 reward 가중합 대신 다음 순서로 모델을 선별한다.

1. ball detectability와 연속 miss 제한 통과
2. pan/tilt/zoom 진동, jerk와 방향반전 제한 통과
3. 통과 모델 중 outside ratio가 가장 낮은 후보 선택
4. 위 지표가 허용 범위인 후보에서 거리별 zoom과 빈 공간 품질 비교

학습 중에는 reward를 사용하더라도 평가와 checkpoint 선택은 위의 계층적 기준으로
한다. 그러면 빈 공간이나 줌 보상을 얻기 위해 공을 놓치는 모델이 선택되지 않는다.

## 3. observation 초안

- 보정된 3D 공 위치, 속도, 불확실성, 관측 age
- 가상/실제 b-cam 2D bbox 중심, 크기, confidence, age
- 2D와 3D 입력의 주기 차이 및 sync uncertainty
- 공 주변/진행방향 선수들의 상대 위치와 분포
- camera world position과 calibration/lens parameters
- 실제 target/coverage 및 command target/coverage
- 모터 속도, 가속도, latency 상태
- 현재 ball edge margin, field occupancy, outside ratio

카메라 절대 위치만 암기하지 않도록 주요 기하 입력은 카메라 기준 상대 좌표와 거리,
각도로 표현하고, world 좌표는 경기장 경계를 판단하는 용도로 함께 제공한다.

## 4. 카메라 domain randomization

무작위 위치는 경기장 전체에 균일하게 뿌리지 않는다. 실제 설치군을 정의한 뒤 그
주변에서만 샘플링한다.

예시 설치군:

- 골라인 뒤 Goalpost 계열
- 사이드라인 Replay-L 계열
- 반대편 사이드라인 Replay-R 계열
- 각 설치군에서 위치, 높이, yaw 기준 오차를 제한적으로 perturb
- lens scale, command latency, motor speed/acceleration도 현실 범위에서 perturb

초기 범위는 현재 calibration 주변의 XYZ `±1m, ±1m, ±0.5m`를 기준으로 하되,
실제 설치 기록이 생기면 그 분포로 교체한다. 설치군 사이의 완전히 다른 기하를 한
정책이 감당하지 못하면 설치군 ID를 넣기보다 shared encoder + camera-family head를
비교한다.

`Test-Center-High`와 추가 가상 위치는 학습에서 제외해 일반화 검증에만 사용한다.

## 5. 데이터와 시뮬레이션에서 먼저 고칠 것

1. 사람 false track 제거 및 짧은 gap 안정화 결과를 학습 입력에도 적용
2. 실제 b-cam `detections.jsonl`로 거리, bbox 크기, 가림, 화면 가장자리별 검출률 fitting
3. 화면 전체 2D field occupancy/outside metric 구현
4. 59.94Hz b-cam과 약 30Hz t-cam을 독립 센서 clock으로 시뮬레이션
5. sync offset, drift, jitter와 검출 누락을 episode별로 변화
6. command와 actual camera state를 분리하고 카메라별 모터 응답을 적용

## 6. 학습 및 평가 단계

### 단계 A — metric 검증

- 대표 프레임에서 ball visibility와 outside ratio를 사람이 본 결과와 비교
- 카메라를 좌우/줌 이동했을 때 metric이 기대 방향으로 변하는지 단위 시험

### 단계 B — 명시적 목표로 scratch 학습

- 기존 PPO checkpoint와 preference reward를 사용하지 않음
- P0 중심 curriculum으로 시작
- 경기장 경계, 빠른 공, 공 누락, 가림 장면을 의도적으로 많이 샘플링

### 단계 C — 일반화 평가

- 학습 카메라별 전체 경기 평가
- holdout 카메라 및 calibration perturbation 평가
- 센서 sync/dropout과 모터 지연 stress test

### 단계 D — 사용자 취향 학습

P0를 통과한 모델들 사이에서만 A/B 화면을 만든다. Preference-based RL은 거리별
zoom, 여백, lead room처럼 수치로 완전히 표현하기 어려운 방송 취향을 다듬는 마지막
단계에 사용한다.

## 7. 본 학습 전 확정할 기준값

- 공 bbox에 요구할 최소 화면 안전 여백
- 허용 가능한 순간 miss와 최대 연속 miss 시간
- outside ratio의 정상/경고/실패 임계값
- 거리별 목표 공/선수 화면 크기 또는 coverage curve
- 관심 선수로 간주할 공과의 거리 및 진행방향 범위
- target/coverage의 허용 속도와 가속도
- pan/tilt/zoom별 jerk, 방향반전 시간창, deadband와 최소 유지시간
- 카메라 설치군별 현실적인 위치, 높이, 렌즈와 모터 범위

이 값은 처음부터 완벽히 정하지 않아도 된다. 대표 장면에 대한 metric overlay를 먼저
만들고 사람이 본 판단과 맞춘 뒤 학습을 시작한다.
