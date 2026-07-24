# px-bcamdetector 시스템 및 개발 범위 초안

작성일: 2026-07-22  
상태: 업무 싱크용 초안 — 구현 착수 전 합의 필요

## 1. 목표

`px-bcamdetector`는 방송 카메라(b-cam)의 SDI 영상을 받아 축구공의 2D bounding box를 검출하고, 그 결과를 MQ로 발행하는 실시간 모듈이다.

전체 autoframer는 다음 두 관측을 함께 사용해 b-cam의 pan/tilt/zoom 명령을 결정한다.

```text
t-cam / _pxrecon.reconstructed ── 3D 공 위치 ──┐
                                                ├─> autoframer ─> b-cam PTZ
b-cam SDI ─> px-bcamdetector ── 2D 공 bbox ─────┘
```

이 저장소의 1차 책임은 **2D 검출 결과의 생산과 전달**이다. 3D/2D 융합, PTZ 목표 계산, 실제 카메라 제어는 autoframer의 책임으로 분리한다.

## 2. 질문에 대한 현재 결론

### t-cam 데이터에서 ball만 쓰면 되는가?

1차 공 추적 및 2D/3D 정합 시뮬레이션에는 `rk == "ball"`만 사용하면 된다. ball 메시지의 `m.object[]` 중 `role == "ball"`인 항목의 `pose.root`가 핵심 3D 입력이다.

다만 장기적으로 “공 중심”이 아닌 “경기 장면 전체”를 구성하는 framing 정책(선수 군집, 공격 방향, 세트피스 등)을 만들 경우 person 데이터가 필요할 수 있다. 따라서 이번 모듈에서는 person을 처리하지 않되, 원본 replay와 인터페이스에서는 제거하지 않는 편이 좋다.

### MQ에서 전달할 JSON 형식

POC의 Python 검출기와 최종 C++/TensorRT 검출기가 동일한 payload를 발행하도록 다음 형식으로 정의한다.

```json
{
  "camera_name": "Goalpost-R",
  "frame_no": 12345,
  "image_size": {"width": 1920, "height": 1080},
  "object": [
    {
      "role": "ball",
      "bbox": {"xywh_px": [960.5, 511.2, 18.4, 18.1]},
      "status": {"confidence": 0.91}
    }
  ],
  "person": []
}
```

계약 규칙:

- `camera_name`: b-cam을 식별하는 설정 이름. 예시는 임시로 `Goalpost-R`을 사용하며 실제 카메라 ID 확인 후 확정한다.
- `frame_no`: 프로세스가 첫 수신 프레임에 부여하는 0 기반 단조 증가 번호. 프로세스 재시작 시 0으로 돌아갈 수 있다.
- `object`/`person`: t-cam과 같은 최상위 분류 배열이다. 공은 `object[].role == "ball"`로 식별한다.
- `bbox.xywh_px`: Ultralytics 방식과 동일하게 `[center_x, center_y, width, height]`, 원본 영상 픽셀 단위로 고정한다. 좌상단 기준 `xyxy`와 혼용하지 않는다.
- 미검출이어도 매 프레임 메시지를 발행하고 `object: [], person: []`로 표현한다. 그래야 소비자가 “검출 없음”과 “생산자/MQ 장애”를 구분할 수 있다.
- 단일 공만 선택할지, threshold를 통과한 복수 후보를 모두 보낼지는 검증 후 정한다. 계약의 `object` 배열은 복수 후보를 허용한다.
- b-cam MQ exchange는 `_pxbcam.detect`, routing key는 `camera_name`을 사용한다. 객체 종류는 t-cam과 유사하게 body의 `object`와 `person` 배열로 구분하며 공은 `object[].role == "ball"`이다. durability와 TTL은 소비자인 autoframer와 함께 확정해야 한다.

`schema_version`, `captured_at_us`, `published_at_us`는 현재 payload에 포함하지 않는다. 오프라인 수동 싱크에는 MQ payload가 아니라 별도 sync manifest의 영상 frame/PTS와 t-cam replay 시각을 사용한다.

## 3. 확인한 입력 자산

### b-cam 영상

`/home/kwon/Downloads/0719/Goalpost-전반.mov`

- codec: ProRes
- 해상도: 1920×1080
- pixel format: YUV 4:2:2 10-bit (`yuv422p10le`)
- frame rate: 정확히 `60000/1001` (약 59.94 fps)
- frame count: 174,480
- duration: 2,910.908초 (48분 30.908초)

59.94를 정수 60으로 계산하면 긴 구간에서 시각 오차가 누적된다. 프레임 시각은 `frame_no * 1001 / 60000`으로 계산해야 한다.

### YOLO 모델

`/home/kwon/Downloads/0719/best.pt`

- Ultralytics YOLO11s 계열 checkpoint
- checkpoint 메타데이터에서 `soccer_ball` 클래스 및 1920 학습 흔적 확인
- 실제 class index, 입력 크기, confidence/NMS 기본값은 짧은 샘플 추론으로 확정한다.

### t-cam replay

`/home/kwon/Downloads/0719/replay0719.jsonl`

- envelope: `{"t": <수신 epoch초>, "rk": "ball"|"person", "m": <원본 payload>}`
- 재생 시 원본 payload `m`만 MQ body로 발행하고 `rk`를 routing key로 사용
- ball 좌표: `m.object[].pose.root`, 단위 mm, 경기장 중앙 원점
- ball 메시지가 끊긴 구간은 보간으로 감추지 않고 원본 상태 그대로 재현하는 것이 기본
- wrapper의 `t`는 수신 간격 재생용 기준이다. payload 내부 `timestamp`, `source_timestamp_us`, `output_timestamp_us`는 서로 다른 시계/단계를 나타내므로 의미를 섞지 않는다.

### 경기장 및 카메라 설정

`/home/kwon/Downloads/jeju_bolin.json`

- 카메라 키: `Goalpost-R`, `Main`, `Replay-L`, `Replay-R`, `TightShot`
- Goalpost 계열은 현재 `Goalpost-R` 하나만 확인됨
- `Goalpost-R`에 world position/pose, 보정점별 pan/tilt bias, zoom-to-HFOV table, Bolin/FreeD 설정이 있음
- 민감한 접속정보도 포함되므로 이 파일 전체를 저장소에 복사하거나 로그/MQ에 노출하지 않는다. 시뮬레이터에는 필요한 기하 파라미터만 별도 추출한 비밀정보 없는 설정을 사용한다.

주의: 영상 파일명 `Goalpost-전반`이 실제로 설정의 `Goalpost-R`과 동일 카메라인지는 아직 확인되지 않았다.

## 4. 구현 대상

### A. 실시간 검출기

```text
DeckLink SDI (1080p59.94)
  -> GStreamer decklinkvideosrc/appsink
  -> 프레임 번호 및 시각 부여
  -> GPU 전처리 + YOLO 추론 + NMS
  -> bbox 결과 정규화
  -> MQ publisher
```

- Blackmagic Desktop Video/DeckLink SDK와 `px-overlay`의 장치 열거 및 SDI 입력 방식을 재사용한다.
- `px-overlay`는 `decklinkvideosrc mode=1080p5994 -> UYVY appsink` 패턴, 신호 상태 확인, frame timestamp 발번 구조를 이미 갖고 있다.
- POC와 오프라인 기준 데이터 생성은 Python Ultralytics로 빠르게 검증한다.
- 최종 운영 구현은 `px-overlay`와 같은 C++ 파이프라인으로 만들고, `best.pt`를 TensorRT engine으로 변환해 GPU 추론한다. Python은 최종 실시간 실행 경로에 포함하지 않는다.
- 입력 FPS와 추론 FPS가 다를 수 있으므로 bounded queue와 명시적 drop 정책이 필요하다. 오래된 프레임을 처리해 지연을 늘리기보다 최신 프레임 유지가 일반적으로 autoframer에 유리하다.

### B. 오프라인 2D 데이터 생성기

- MOV를 읽어 `best.pt`로 공 bbox를 추출한다.
- MQ 계약과 같은 JSONL 형식으로 저장한다.
- 선택적으로 bbox overlay 영상을 생성해 사람이 품질을 검수할 수 있게 한다.
- 원본 `frame_no`, 영상 PTS, confidence, 미검출을 보존한다.

이 산출물이 “다른 사람이 받아 쓸 수 있는 정제된 2D 데이터”의 기준 데이터셋이 된다.

### C. 현재 범위의 통합 replay/simulator

현재 확보된 데이터로 만드는 시뮬레이터의 범위는 다음과 같다.

1. t-cam JSONL에서 `rk == "ball"`만 읽어 원본 수신 간격으로 재생한다.
2. b-cam 영상에서 생성한 2D JSONL을 59.94 fps 기준으로 재생한다.
3. 사용자가 지정한 수동 sync anchor를 기준으로 두 스트림을 테스트 MQ에 함께 발행한다.

현재는 당시 b-cam의 프레임별 pan/tilt/zoom 데이터가 없으므로 카메라 projection, PTZ 동작 재현, 3D→2D 기하 검증은 구현 범위에서 제외한다. 다음 테스트에서 pan/tilt/zoom 시계열을 함께 저장해 가져온 뒤 2단계 시뮬레이터로 추가한다. `jeju_bolin.json`의 정적 카메라/경기장 설정은 그때 시계열 데이터와 함께 사용한다.

## 5. 시간 정렬: 수동 싱크를 기준으로 사용

JSONL은 t-cam에서 생성된 데이터이고 MOV는 b-cam 영상이므로 두 소스의 시각은 본래 일치하지 않는다. 현재 자산은 시작점을 그대로 맞출 수 없으며, **사용자가 영상을 보면서 지정한 수동 싱크를 기준값으로 사용한다.**

- 영상 길이: 약 48분 30.9초
- JSONL 수신 시각 범위: 약 41분 36.8초
- 두 파일의 시작/종료이 일치한다는 메타데이터가 없음
- JSONL wrapper 수신 시각과 payload 내부 source 시각에도 큰 고정 차이가 관찰됨

자동으로 두 소스의 offset을 확정하지 않는다. 사용자가 같은 경기 장면을 찾아 b-cam의 `frame_no` 또는 `video_pts_sec`와 t-cam JSONL의 `t`를 한 쌍 이상의 anchor로 입력한다. 구현 측에서는 anchor 입력, 미세 조정, 저장, 재사용을 지원한다. 공 궤적 비교는 수동 싱크를 돕고 결과를 검증하는 보조 수단으로만 사용한다.

공통 시각 매핑은 최소 다음 형태로 별도 manifest에 저장한다.

```json
{
  "video": "Goalpost-전반.mov",
  "replay": "replay0719.jsonl",
  "anchors": [
    {
      "video_frame_no": 0,
      "video_pts_sec": 0.0,
      "replay_t_epoch": 0.0,
      "note": "사용자가 확인한 동일 장면"
    }
  ],
  "method": "manual",
  "verified": false
}
```

anchor 하나면 단일 offset으로 재생한다. 구간이 길어질수록 싱크가 밀리면 시작과 후반의 anchor를 각각 지정하고 `replay_t = a * video_pts + b` 형태로 보정한다. 원본 파일은 바꾸지 않고 이 mapping manifest만 별도로 관리한다.

## 6. 권장 작업 순서와 완료 조건

### 단계 0 — 계약과 자산 식별 확정

- 영상 카메라가 `Goalpost-R`인지 확인
- MQ exchange/routing key 및 소비자 요구사항 확정
- 수동 싱크 anchor 입력 형식 확정

완료 조건: 2D MQ JSON 형식, 카메라 이름, 수동 싱크 manifest 형식이 합의됨.

### 단계 1 — 기준 검출 및 데이터 품질 측정

- 영상의 초반/중반/후반 및 난구간에서 짧은 샘플을 추출
- `best.pt`로 기준 추론
- 클래스, input size, confidence/NMS threshold 검증
- 검출률, false positive, bbox 안정성, 처리속도 측정

완료 조건: 모델이 이 영상에서 사용 가능한지 수치와 overlay 샘플로 판단 가능.

### 단계 2 — 전체 2D 데이터 정제

- 전체 영상 batch inference
- MQ와 동일한 JSON 형식의 JSONL 및 검수용 요약/overlay 생성
- 누락 구간, confidence 분포, 연속 검출 길이 통계 생성

완료 조건: 다른 개발자가 영상 없이 JSONL만으로 frame별 2D ball 관측을 재생할 수 있음.

### 단계 3 — 시간축 정합 및 통합 simulator

- t-cam은 `rk=ball`만 streaming filter
- 사용자가 지정한 b-cam 영상과 t-cam replay anchor 입력/저장
- anchor 기준 offset 적용 및 미세 조정 지원
- 테스트 전용 exchange로 동시 재생
- speed/loop/seek 구간 재생 지원

완료 조건: 동일 장면의 2D와 3D 메시지가 정의된 오차 범위 내에서 함께 소비됨.

### 단계 4 — C++ 실시간 SDI detector

- `px-overlay`의 DeckLink/GStreamer capture 구조 이식
- `best.pt` 변환 절차와 TensorRT engine 생성
- C++ TensorRT 추론 경로와 bounded pipeline 구현
- MQ publisher, health/metrics, reconnect, no-signal 처리 구현
- 녹화 영상 source와 실제 SDI source가 같은 detector core를 사용하도록 구성

완료 조건: Python 런타임 없이 1080p59.94 SDI 장시간 입력에서 지연이 누적되지 않고 합의된 JSON 메시지를 안정적으로 발행.

### 단계 5 — autoframer 통합 시험

- 격리 MQ에서 2D/3D 소비 및 PTZ 의사결정 시험
- stale detection, t-cam ball gap, false positive, SDI loss 시 fail-safe 확인
- 최종적으로 제한된 카메라 환경에서 실제 PTZ 시험

완료 조건: 잘못된/오래된 입력에서 카메라가 위험하게 움직이지 않고, 정상 구간에서 요구 framing을 유지.

## 7. 미확정 사항

구현 전 최소한 아래 항목을 함께 결정해야 한다.

1. `Goalpost-전반.mov`의 실제 camera ID는 `Goalpost-R`인가?
2. MQ의 목표 exchange, routing key, 인증/배포 환경은 무엇인가?
3. 소비자는 매 프레임 결과(약 59.94 msg/s)를 원하는가, 검출 프레임만 원하는가? 본 문서는 장애 판별을 위해 매 프레임 발행을 권장한다.
4. 한 프레임의 복수 공 후보를 모두 보낼 것인가, detector가 최종 하나만 선택할 것인가?
5. 실시간 목표 지연과 최소 처리 FPS는 얼마인가?
6. 2D/3D 융합과 PTZ 제어 코드는 이 저장소에 둘 것인가, 별도 autoframer 저장소에 둘 것인가? 본 문서는 별도 모듈을 권장한다.

다음 테스트에서 확보할 항목:

- b-cam의 프레임별 pan/tilt/zoom 또는 FreeD 시계열
- 해당 시계열과 SDI frame을 연결할 수 있는 frame 번호 또는 timestamp
- 이 데이터가 확보되면 `jeju_bolin.json`의 정적 calibration을 결합한 3D→2D 기하 검증을 후속 범위로 추가한다.

## 8. 이번 단계에서 하지 않은 일

- 모델 추론 또는 전체 영상 처리
- 원본 데이터 변경/복사
- MQ 연결 및 발행
- C++/Python 구현 및 빌드 시스템 생성
- 카메라 제어

이 문서에 대한 합의 후 단계 0과 단계 1부터 착수한다.
