# b-cam / t-cam MQ replay

## 전달 파일

다음 세 파일을 전달한다.

```text
delivery.md
detections.jsonl
replay_bcam_tcam_mq.py
```

t-cam 데이터 `replay0719.jsonl`은 수신자가 보유한 파일을 사용한다.

## MQ

| 구분 | exchange | routing key |
|---|---|---|
| t-cam | `_pxrecon.reconstructed` | `ball` 또는 `person` |
| b-cam | `_pxbcam.detect` | JSON의 `camera_name` (`Goalpost-R`) |

b-cam은 JSONL 한 줄을 그대로 MQ body로 발행한다. t-cam은 기존 replay 방식과 동일하게 envelope의 `m`을 body로, `rk`를 routing key로 발행한다.

## 동기화

b-cam frame `517`과 t-cam frame `1559`가 같은 시점이다.

```text
t-cam 매칭 시각 = 51.967000초
b-cam 매칭 시각 = 517 / (60000 / 1001)
                 = 8.625283초

b-cam 시작 지연 = 51.967000 - 8.625283
                 = 43.341717초
```

t-cam은 첫 메시지부터 즉시 발행한다. b-cam은 `43.341717초` 기다린 뒤 frame `0`부터 발행한다. 그러면 t-cam frame `1559`와 b-cam frame `517`이 같은 시점에 발행된다.

## 실행

Python 3.11 이상과 `pika`가 필요하다.

```bash
python -m pip install pika

export MQ_PASSWORD='<password>'

python replay_bcam_tcam_mq.py \
  --bcam detections.jsonl \
  --tcam /path/to/replay0719.jsonl \
  --host <MQ-host> \
  --user <MQ-user> \
  --bcam-delay-sec 43.341717
```

필요한 구간만 실행하려면 `--duration`, 배속은 `--speed`를 추가한다.

```bash
python replay_bcam_tcam_mq.py \
  --bcam detections.jsonl \
  --tcam /path/to/replay0719.jsonl \
  --host <MQ-host> \
  --user <MQ-user> \
  --bcam-delay-sec 43.341717 \
  --duration 60 \
  --speed 1
```
