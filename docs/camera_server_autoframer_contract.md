# camera-server autoframer 계약

참조 구현: `/home/kwon/PycharmProjects/camera-server`

## MQ 입력

```json
{
  "timestamp": 1784611010.235,
  "camera": [
    {
      "entity_id": "Replay-R",
      "pose": {"root": [12000.0, -8500.0, 0.0]},
      "hfov": 24.0,
      "zoom": null
    }
  ]
}
```

- `pose.root`: 월드 좌표의 target point, 단위 mm, `[x, y, z]`.
- `hfov`: 각도가 아니라 target plane에서 확보할 수평 coverage의 **지름**, 단위 m.
- `zoom`: `null` 또는 음수이면 `hfov`를 사용한다. `0~100`이면 zoom percent가 우선하며 `hfov`는 무시된다.

## camera-server 변환

1. target point를 카메라 extrinsic의 world position/pose로 변환한다.
2. calibration point로 만든 pan/tilt bias interpolation을 적용한다.
3. `hfov` 지름(m)을 `hfov_radius = hfov * 0.5 * 1000` mm로 변환한다.
4. 카메라와 target 사이 3D 거리 `distance`로 다음 반각을 계산한다.

```text
hfov_half_angle_deg = degrees(atan2(hfov_radius_mm, distance_mm))
```

5. 카메라별 zoom table에서 이 반각에 대응하는 실제 zoom 값을 구한다.
6. 계산된 pan/tilt/zoom target을 vendor별 controller로 전달한다.

렌더러에서 사용하는 전체 수평 FOV 각도는 다음과 같다.

```text
full_hfov_deg = 2 * hfov_half_angle_deg
```

## 현재 RL 시뮬레이터와의 차이

V9~V13은 정책 상태와 출력의 `hfov`를 전체 수평 각도(deg)로 직접 모델링했다.
실제 MQ 계약은 coverage 지름(m)이므로 이 모델들의 zoom 출력은 바로 운영 메시지로
사용할 수 없다. target point 학습 결과는 참고할 수 있지만 카메라 동역학도 월드
target 이동속도 근사이므로 실제 pan/tilt controller와 동일하지 않다.

다음 버전부터는 정책 출력을 `target_xyz_mm + coverage_m`로 정의하고, 관측/보상과
LIVE PREVIEW에서 camera-server와 같은 거리 및 zoom-table 변환을 사용한다.
