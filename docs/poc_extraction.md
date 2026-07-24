# 2D 공 검출 POC

샘플 구간에서 `best.pt`의 검출 기준을 확인하기 위한 도구다. 한 번의 실행으로 MQ payload와 같은 형식의 JSONL, bbox overlay 영상, 요약 통계를 생성한다.

## 환경

```bash
uv sync
```

## 영상 시작부터 1분 처리

```bash
uv run python tools/detection/extract_ball_detections.py \
  /home/kwon/Downloads/0719/Goalpost-전반.mov \
  --model /home/kwon/Downloads/0719/best.pt \
  --start 0 \
  --duration 60 \
  --conf 0.25 \
  --imgsz 1920 \
  --output-dir output/sample-0000
```

다른 구간은 `--start`를 초 단위로 바꾼다. CPU에서 시험할 때는 `--device cpu`를 지정한다.

산출물:

- `detections.jsonl`: 매 프레임의 MQ 형식 데이터. 미검출 프레임도 포함한다.
- `overlay.mp4`: bbox, confidence, 원본 frame 번호와 영상 시각이 표시된 검수 영상.
- `summary.json`: 검출 프레임 비율, 평균 confidence, 처리속도와 실행 조건.

OpenCV가 생성한 `overlay.mp4`가 큰 경우 다음처럼 검수용 H.264 파일로 압축할 수 있다.

```bash
ffmpeg -i output/sample-0000/overlay.mp4 -c:v libx264 -preset medium -crf 23 -an output/sample-0000/overlay-h264.mp4
```

기준값을 결정할 때 동일 구간을 `--conf`와 `--imgsz`만 바꿔 실행해 오검출, 미검출, 처리속도를 비교한다.

전체 영상의 JSONL만 생성할 때는 디스크 사용량을 줄이기 위해 `--no-overlay`를 지정한다.
