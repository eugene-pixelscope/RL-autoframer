# t-cam simulator

## 7/19 수동 싱크 기준점

b-cam `517`번 프레임과 t-cam `1559`번 프레임을 같은 시점으로 매칭했다. MQ replay에서는 t-cam을 즉시 발행하고 b-cam을 `43.341717초` 지연시킨다.

대용량 JSONL 원본을 복사하지 않고 메시지의 byte offset과 공 위치만 SQLite에 인덱싱한다. 재생 시간축은 envelope의 `t`이며 기본 30fps로 표시한다.

```bash
uv run python simulator/tcam_simulator.py index \
  /home/kwon/Downloads/0719/replay0719.jsonl \
  --index output/tcam/replay0719.sqlite \
  --field-config /home/kwon/Downloads/jeju_bolin.json

uv run python simulator/tcam_simulator.py serve \
  --index output/tcam/replay0719.sqlite \
  --field-config config/jeju_bolin_goalpost_calibrated.json \
  --physics-ball-model models/physics_player_ball_v1.pt \
  --playback-cache output/tcam/replay0719_playback_30fps.npz \
  --framing-trajectory output/tcam/goalpost_framing_coverage_ppo_v2_trajectory.npz \
  --framing-trajectory output/tcam/goalpost_framing_preference_ppo_v1_trajectory.npz \
  --host 127.0.0.1 --port 8088
```

브라우저에서 `http://127.0.0.1:8088`을 연다.

## Preference feedback

카메라 LIVE PREVIEW의 `COMPARE A / B`를 누르면 동일한 시작 상태와 calibration을
사용한 두 정책의 5초 클립이 동시에 재생된다. 정책 이름은 평가 중 숨기고 좌우
배치를 무작위로 바꾼다. 클립을 본 뒤 다음 중 하나만 선택한다.

- `A IS BETTER` / `B IS BETTER`
- `ABOUT THE SAME`
- `BOTH BAD`
- `SKIP`

문제 원인은 선택 사항이다. 수치로 target point나 coverage를 직접 입력하지 않는다.
결과는 기본적으로 `output/tcam/framing_preferences.jsonl`에
`framing_preference.v1` 형식으로 저장된다. 각 레코드에는 카메라, calibration
파일, 시작/종료 프레임, 좌우 실제 정책, 선택 결과와 원인이 들어간다. 다른 파일은
`--framing-preferences <path>`로 지정한다.

Preference 화면에서는 `A`, `B`, `T`, `X`, `S`로 선택하고 `Space`로 클립을 다시
재생할 수 있다. 안전 조건, 공 가시성 및 경기장 경계는 별도 명시적 보상으로
유지하며 preference reward는 구도, 여백, 움직임과 줌의 자연스러움을 학습하는 데
사용한다.

SQLite는 replay 조회 인덱스이고, 경기장/카메라 설정은 `serve` 시점에 `jeju_bolin.json`에서 별도로 읽는다. calibration 파일이 바뀌어도 인덱스를 다시 만들 필요 없이 서버만 재시작하면 된다. `--field-config`를 생략하면 인덱스 생성 당시 기록된 설정 파일 경로를 사용한다.

기능:

- `t` 기반 30fps 재생, 일시정지, 한 프레임 전후 이동, seek
- 0.25×~4× 재생 속도
- 공/사람 표시 독립 토글
- 현재 프레임의 공 측정 위치를 평균으로 하는 정규화된 Gaussian 확률맵
- Gaussian sigma(미터 단위)와 표시 강도 조정
- Three.js/WebGL 기반 3D 경기장과 Perspective / Top View 카메라 프리셋
- PBR 재질, 실제 조명/그림자, fog, 3D Gaussian surface
- 좌클릭 회전, 우클릭 이동, 휠 확대/축소
- 사람 원기둥, 3D 축구공과 Goalpost 카메라 extrinsic/frustum 표시
- 경기장 네 모서리 floodlight와 보조광으로 전체 장면을 조명한다.
- 3D 카메라 본체나 이름표를 클릭하면 해당 extrinsic 시점으로 전환한다. 휠로 임시 FOV를 조절할 수 있고 `Esc`로 Perspective 시점에 복귀한다. 경기 당시 zoom 로그가 없으므로 기본 FOV는 48°다.
- 가설별 드롭다운 안에서 해당 가설의 파라미터 설정
- 최근 120ms 이내의 실제 ball 관측은 불투명한 축구공과 녹색 ring으로 표시한다. 오래된 마지막 관측은 주황색 반투명 wireframe 공과 `LAST OBSERVATION`으로 구분하며, 확률 surface와 motion 예측은 계속 표시한다.

단축키:

| 키 | 기능 |
|---|---|
| `←` / `→` | 이전 / 다음 프레임 |
| `Space` | 재생 / 일시정지 |
| `1` / `2` | Perspective / Top View |
| `B` | 공 표시 토글 |
| `P` | 사람 표시 토글 |
| `H` | 확률맵 표시 토글 |
| `R` | 현재 프레임 다시 읽기 |
| `?` | 단축키 도움말 |

Three.js는 `web/tcam/vendor`에 포함되어 있어 외부 CDN 없이 실행된다. 라이선스는 `web/tcam/vendor/THREE-LICENSE.txt`에 있다. 디버깅 시 `/?frame=1559`처럼 URL query로 시작 프레임을 지정할 수 있다.

확률 알고리즘:

- `measurement_gaussian`: fresh 측정이 있으면 즉시 최대 confidence로 표시하는 비교 기준.
- `temporal_gaussian`: 연속 검출 시 `1-exp(-t/riseτ)`로 상승하고 미검출 시 `exp(-t/fallτ)`로 감쇠.
- 재검출 직후에는 넓은 Gaussian에서 시작하고, 연속 검출로 temporal confidence가 올라갈수록 기본 σ까지 점진적으로 수축한다. `TEMPORAL > 재검출 확산`에서 초기 폭을 조절한다.
- 순차 재생에서는 직전 posterior heatmap을 다음 프레임의 prior로 감쇠해 전달한다. 새 검출이 prior와 겹치면 likelihood를 누적해 confidence를 높이며, `TEMPORAL > 재검출 증거`에서 한 관측의 상승량을 조절한다. 비연속 seek 시에는 해당 프레임에서 필터를 다시 시작한다.
- `motion_occlusion`: 시간차 기반 속도 gate, 마지막 속도 예측, 선형 궤적, 선수 가림 가설을 중첩한다. 왼쪽 `HYPOTHESIS LAYERS`에서 각 가설을 독립적으로 켜고 끈다.
- 선수 가림은 공이 미검출 상태일 때만 마지막 진행 방향의 전방 ray를 검사한다. 설정한 corridor와 탐색거리 안에 선수가 정확히 한 명일 때만 그 선수 위치에 확률을 부여한다. 후보가 없거나 둘 이상이면 특정 선수를 선택하지 않는다.
- 선형 궤적 가중치: 최근 1초의 연속 관측에 PCA 직선을 fitting하고 수직 RMSE, 진행 방향, 속도 안정성, 새 관측의 직선 이탈을 결합한다. 점수가 높으면 motion 가중치를 최대 2배까지 올리고, 진행 방향으로 긴 방향성 Gaussian을 만든다. 선수 근처에서는 터치 가능성을 고려해 motion 패널티 하한을 완화한다.
- `PHYSICS-INFORMED PLAYER-BALL`: 최근 공 12개 관측과 주변 선수 6명의 상대 위치·속도를 함께 사용한다. 모델은 정지, 땅볼 감쇠, 관성, 선수 상호작용 후보의 혼합 비율과 제한된 보정량을 학습하고 위치 공분산도 출력한다. 접촉 후보 ID와 점수는 실제 접촉 정답이 없는 관측 기반 추정값이다.

재학습:

```bash
uv run python ball_correction/training/train_physics_player_ball.py \
  --index output/tcam/replay0719.sqlite \
  --output models/physics_player_ball_v1.pt \
  --report output/tcam/physics_player_ball_v1_report.json
```

이후 히스토리, 속도 예측, covariance 등을 사용하는 알고리즘은 `web/tcam/app.js`의 `probabilityAlgorithms` registry에 하나씩 추가해 동일 프레임에서 비교한다.
