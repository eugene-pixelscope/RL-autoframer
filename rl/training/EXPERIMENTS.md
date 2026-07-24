# Autoframer 학습 실험 기록

이 문서는 autoframer 학습 모델별로 적용한 가설, 결과, 사용 여부를 간단히 기록한다.
평가할 때 모델 파일 이름만으로 실험 내용을 추측하지 않도록 새 학습을 시작할 때마다
항목을 추가한다.

## 공통 조건

- 입력: 보정된 3D 공 상태와 confidence, 3D 선수 위치, 카메라별 2D 공 관측,
  카메라 calibration 및 현재 카메라 상태
- 출력: 경기장 좌표계의 target point와 coverage(HFOV 제어값)
- 학습 카메라: `Goalpost-R`, `Replay-L`, `Replay-R`
- 일반화 확인용 카메라: `Test-Center-High` — 학습에서는 제외
- 정책: Player Set Encoder + GRU 기반 recurrent PPO
- 우선순위: 공 가시율, 경기장 외부 노출, 자연스러운 움직임, 거리와 선수 분포에
  맞는 화각 순서

## V1 — Recurrent PPO baseline

### 파일

- 최종 모델: `models/autoframer_recurrent_ppo_v1.pt`
- BEST 모델: `models/autoframer_recurrent_ppo_v1_best.pt`
- 학습 기록: `output/rl/autoframer-recurrent-v1-training/`

### 실험 내용

- 공 belief와 선수 분포를 이용하는 baseline target 위에 정책 residual을 더했다.
- 공 가시율, 경기장 외부 노출, 선수 포함률, 카메라 및 줌 움직임 안정성을 함께
  보상했다.
- 공 이탈 위험이 커지면 안전 coverage floor를 이용해 줌아웃하도록 했다.
- 카메라별 모터 지연, 속도, 가속도, 렌즈 오차와 2D/3D 입력 싱크 오차를
  무작위화했다.

### 결과

- 정책이 공의 진행을 선행하기보다 baseline을 천천히 따라가는 경향이 나타났다.
- `V1-BEST`는 매우 초기 checkpoint가 선택됐으며 action 출력이 거의 일정한
  residual로 수렴했다. 공의 움직임에 따른 action 표준편차가 지나치게 작았다.
- 공이 화면 밖으로 나간 뒤에도 target 추종과 줌아웃 복구가 느렸다.
- 평균 reward만으로 BEST를 선정하면 정적인 정책이 유리해질 수 있다는 문제가
  확인됐다.

### 상태

실험 기준 모델로만 보관한다. 이후 학습의 초기값으로 재사용하지 않는다.

## V2-A — 미래 이탈 및 긴급 복구 보상

### 파일

- 중간 checkpoint: `output/rl/autoframer-recurrent-v2-training/checkpoints/`
- 학습 기록: `output/rl/autoframer-recurrent-v2-training/`
- 완성된 배포 모델 없음

### 실험 내용

- 공 속도에 따라 baseline target을 약 `0.38~0.60초` 선행하도록 변경했다.
- 화면 가장자리 또는 공 이탈 시 다음 신호를 추가했다.
  - 미래 공 위치로 target을 이동하는 `anticipation_score`
  - 위험할 때 coverage를 넓히는 `zoom_out_intent`
  - 현재 및 단기 미래 이탈 위험을 나타내는 `recovery_risk`
- 복구 중에는 움직임 안정성 패널티를 완화해 빠른 pan/tilt/zoom을 허용했다.
- BEST 선정 기준을 평균 reward 대신 공 가시율, 최대 연속 miss, 경기장 외부 노출,
  방향 반전 및 anticipation의 조합으로 변경했다.

### 결과

- 공을 놓쳤을 때 적극적으로 줌아웃하는 행동은 나타났다.
- 반면 안전 coverage floor와 줌아웃 보상이 너무 자주 활성화되어 coverage가 약
  `72m` 부근으로 커지고 경기장 외부 노출이 약 `60%`까지 증가했다.
- 44/150 update에서 잘못된 수렴 방향으로 판단하여 학습을 중단했다.

### 상태

실패 실험이다. 모델로 사용하지 않으며 checkpoint는 분석 목적으로만 남긴다.

## V2-B — 조건부 긴급 복구

### 파일

- smoke 모델: `/tmp/autoframer_v2_smoke2.pt` — 임시 검증용
- 본 학습 모델 예정: `models/autoframer_recurrent_ppo_v2.pt`
- 본 학습 기록 예정: `output/rl/autoframer-recurrent-v2-training/`

### 실험 내용

- V2-A의 상시 줌아웃 문제를 막기 위해 안전 coverage floor를 다음 경우에만
  활성화하도록 제한했다.
  - 공이 이미 화면 밖에 있음
  - 공이 화면 가장자리 위험 구간에 있음
- 안전 trigger와 hold 시간을 축소하고 최대 안전 coverage를 제한했다.
- `zoom_out_intent`의 보상 비중을 낮추고 미래 공 위치를 향하는 target 보상을
  높였다.
- baseline보다 지나치게 넓은 coverage와 경기장 외부 노출에 대한 패널티를
  강화했다.
- 평상시에는 안정성을 유지하되 복구 위험 구간에서만 빠른 움직임을 허용한다.

### 현재 결과

- 10 update smoke test는 정상 완료됐다.
- V2-A처럼 즉시 최대 광각으로 고착되지는 않았지만, 짧은 검증 후반 coverage가
  약 `60m`까지 증가해 본 학습에서 계속 관찰해야 한다.
- 본 학습의 채택 여부는 평균 coverage가 아니라 다음 지표로 결정한다.
  - `eval_visible`
  - `eval_max_miss_s`
  - `eval_outside_fraction`
  - `eval_anticipation`
  - `eval_pan_reversal`, `eval_zoom_reversal`

### 상태

150 update 본 학습을 진행 중이다.

- 모델: `models/autoframer_recurrent_ppo_v2b.pt`
- 학습 기록: `output/rl/autoframer-recurrent-v2b-training/`
- V2-A와 분리된 scratch 학습이며, 대시보드에서
  `autoframer-recurrent-v2b-training`을 선택해 확인한다.

## V2-C — 관심 영역 기반 비대칭 공백 최소화

### 목적

V2-B 종료 후 학습한다. 넓은 화각 자체를 나쁘게 평가하지 않고, 실제 플레이와
무관한 빈 공간 때문에 화각이 넓어진 경우만 줄이는 것이 목적이다.

### 예정 실험 내용

- 공은 항상 핵심 관심 대상으로 둔다.
- 공과 가까운 선수, 선수 밀집 군집, 공의 진행 방향에 있는 선수의 framing
  가중치를 높인다.
- 공에서 멀고 골라인 근처에 고립되어 있으며 움직임이 적은 선수는 낮게
  가중한다. 골키퍼 라벨을 직접 사용하지 않고 위치·고립도·공과의 거리로
  근사한다.
- 공이 고립된 선수나 페널티 지역으로 접근하면 해당 선수의 가중치를 다시
  높인다.
- 관심 대상의 화면상 좌우 경계를 계산해 `empty_left_margin`과
  `empty_right_margin`을 별도로 측정한다.
- 한쪽 공백만 과도하면 zoom 대신 target point를 플레이 방향으로 이동한다.
- 양쪽 공백이 모두 크고 관심 대상 분포가 좁을 때만 zoom-in을 유도한다.
- 기존 `outside_fraction`은 경기장 바깥 노출에 대한 독립적인 안전 지표로
  유지하며 빈 여백과 혼용하지 않는다.

### 예정 평가 지표

- `empty_left_margin`, `empty_right_margin`
- `relevant_player_inclusion`
- `irrelevant_outlier_cost`
- 기존 `eval_visible`, `eval_max_miss_s`, `eval_outside_fraction`

### 상태

첫 실행은 94/150 update에서 중단했다. 골라인 위치로 골키퍼를 추정해 낮게
가중하는 가설이 포함됐지만, 현재 입력에는 선수 role이 없으므로 신뢰할 수 없는
가정이다.

수정 실행에서는 골라인이나 골키퍼 role을 추정하지 않는다. 공에서 멀고 선수
군집에서도 고립됐다는 역할 비의존 정보만 사용한다.

V2B-BEST 분석에서 공 이탈이 Goalpost-R에 집중됐다. 전체 가시율은 98.3%였지만
Goalpost-R은 93.2%, 최대 연속 miss는 2초였다. 수정 실행에는 화면 가장자리 접근
위험에 대한 선행 벌점과 연속 miss 시간에 따라 증가하는 벌점을 추가했다. BEST
선정에도 전체 평균뿐 아니라 최악 카메라 가시율을 반영한다.

- 모델: `models/autoframer_recurrent_ppo_v2c.pt`
- 중단된 기록: `output/rl/autoframer-recurrent-v2c-training/`
- 수정 학습 기록: `output/rl/autoframer-recurrent-v2c-clean-training/`
- 대시보드 EXPERIMENT에서 `autoframer-recurrent-v2c-clean-training`을 선택한다.

## V3 — Camera-conditioned dynamics

### 목적

카메라 설치 후 짧은 characterization으로 얻은 동특성을 입력해, 특정 벤더나
설치 위치마다 모델을 다시 학습하지 않고 하나의 정책을 재사용한다.

### 변경 내용

- 이전 RL checkpoint를 로드하지 않고 scratch로 학습한다.
- actor에 `dynamics[14]` 입력을 추가했다.
- pan/tilt 방향별 속도, 가속도와 지연, zoom-in/out coverage 속도,
  feedback/video delay, control rate를 episode마다 무작위화한다.
- 동일 프로파일이 시뮬레이터의 명령 지연과 카메라 응답에도 적용된다.
- 3D 공·사람은 약 30Hz, b-cam bbox는 59.94Hz 비동기 관측과 age를 유지한다.
- 실제 운영에서는 `tools/active_camera_probe.py`가 생성한
  `camera_profile.dynamics`를 actor 입력으로 사용한다.

### 산출물

- 모델: `models/camera_conditioned_autoframer_ppo_v3.pt`
- 보고서: `output/rl/camera-conditioned-v3-report.json`
- 학습 기록: `output/rl/camera-conditioned-v3-training/`
- policy contract: `camera_conditioned_autoframer.v2`

### 상태

150 update scratch 학습을 완료했다. 상태 확인 과정에서 불필요한 resume 세션이
중복 실행돼 중단했으며, FINAL은 처음부터 150 update를 연속 완료한 원본 artifact다.
BEST checkpoint는 독립 고정 시나리오로 다시 평가했다.

- 권장 artifact: `models/camera_conditioned_autoframer_ppo_v3_best.pt`
- BEST 가시율: 98.78%
- BEST 최악 카메라 가시율: 97.44%
- BEST 최대 연속 miss: 약 0.77초
- BEST 경기장 바깥 노출: 53.65%

카메라 조건부 정책의 첫 기준선으로는 사용할 수 있지만, 바깥 노출은 아직 높다.
최종 채택 전 MRMC profile 범위와 실제 2D bbox를 이용한 shadow/HIL 검증 및
경기장 바깥 노출 보상 개선이 필요하다.

## 기록 규칙

새 실험에는 최소한 다음 내용을 남긴다.

- 모델 버전과 파일 경로
- 이전 실험에서 변경한 가설과 보상
- 학습 update 수, 학습 카메라 및 holdout 카메라
- BEST 선정 기준
- 대표 평가 지표와 사람이 확인한 장면
- 채택, 보류 또는 폐기 여부와 이유
