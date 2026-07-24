# b-cam / t-cam 동기 MQ replay

`tools/replay/replay_bcam_tcam_mq.py`는 두 개의 자식 프로세스를 만든다. t-cam은 즉시 발행하고 b-cam은 지정한 시간만큼 기다린 뒤 frame 0부터 발행한다.

- b-cam clock: `60000/1001` fps
- t-cam clock: JSONL envelope의 `t`
- b-cam body: `detections.jsonl`의 JSON 값을 변경 없이 발행
- t-cam body/routing key: 기존 `replay0719_play.py`와 동일하게 `m`과 `rk`를 발행
- 각 자식 프로세스는 별도의 RabbitMQ connection/channel을 사용한다.

b-cam `517`번 프레임과 t-cam `1559`번 프레임이 같은 시점이다. t-cam 매칭 지점은 시작 후 `51.967000초`, b-cam 매칭 지점은 `517 / (60000 / 1001) = 8.625283초`다. 따라서 b-cam frame 0은 t-cam보다 `51.967000 - 8.625283 = 43.341717초` 늦게 시작해야 한다.

기본 MQ 계약은 다음과 같다.

- t-cam exchange: 기존 `_pxrecon.reconstructed`
- t-cam routing key: 원본의 `ball` 또는 `person`
- b-cam exchange: 신규 `_pxbcam.detect`
- b-cam routing key: payload의 `camera_name` (현재 `Goalpost-R`)

b-cam의 객체 종류는 body의 `object`와 `person`으로 구분한다. 공은 `object[].role == "ball"`이며, person 검출 모델을 추가하면 `person[]`에 넣는다. routing key는 카메라 이름이므로 여러 b-cam이 같은 exchange를 사용해도 consumer가 broker binding 단계에서 필요한 카메라만 선택할 수 있다. 모든 카메라를 구독하려면 topic exchange에 `#`을 binding한다.

```json
{
  "camera_name": "Goalpost-R",
  "frame_no": 517,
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

주의: 기본 t-cam exchange는 실 운영 이름이다. 연결된 autoframer 등의 consumer가 실제로 반응할 수 있으므로 운영 MQ에서 실행하기 전에 consumer 연결 상태를 확인한다. 격리 시험이 필요하면 `--tcam-exchange`와 `--bcam-exchange`를 테스트용 이름으로 명시한다.

```bash
export MQ_PASSWORD='<password>'
uv run python tools/replay/replay_bcam_tcam_mq.py \
  --host <MQ-host> \
  --user pxscope \
  --bcam-delay-sec 43.341717 \
  --duration 60
```

t-cam 공만 발행하려면 `--tcam-kinds ball`을 사용한다. 반복 재생은 두 프로세스의 회차 경계를 맞추기 위해 `--duration 60 --loop`처럼 duration과 함께 사용한다. 격리된 exchange가 필요할 때만 `--bcam-exchange`와 `--tcam-exchange`를 명시적으로 변경한다.
