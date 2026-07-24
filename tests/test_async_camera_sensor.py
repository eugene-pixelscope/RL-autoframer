import importlib.util
from pathlib import Path
import sys

import numpy as np


path = Path(__file__).parents[1] / "simulator" / "async_camera_sensor.py"
spec = importlib.util.spec_from_file_location("sensor", path)
sensor = importlib.util.module_from_spec(spec); sys.modules[spec.name] = sensor; spec.loader.exec_module(sensor)


def test_projection_center_and_frequency():
    camera=np.asarray([-10,0,5],np.float32);target=np.asarray([0,0,0],np.float32)
    ball=np.asarray([0,0,0],np.float32)
    visible,box,occ=sensor.ball_geometry(ball,np.zeros((0,2)),camera,target,30)
    assert visible and abs(box[0]-.5)<1e-5 and abs(box[1]-.5)<1e-5 and occ==0
    model=sensor.AsyncBcamSensor(sensor.TimingConfig(jitter_std_s=0));model.reset(0)
    assert len(model.due_times(1.0)) == 60


def test_nearer_player_occludes_ball():
    camera=np.asarray([-10,0,1],np.float32);target=np.asarray([10,0,0],np.float32)
    ball=np.asarray([5,0,0],np.float32);people=np.asarray([[0,0]],np.float32)
    visible,_,occ=sensor.ball_geometry(ball,people,camera,target,35)
    assert visible and occ > .3


def test_episode_offset_is_coherent():
    model=sensor.AsyncBcamSensor(sensor.TimingConfig(sync_offset_s=.1,jitter_std_s=0))
    model.reset(100)
    assert abs(model.source_time(101)-100.9)<1e-9
    assert abs(model.source_time(102)-101.9)<1e-9


if __name__ == "__main__":
    test_projection_center_and_frequency()
    test_nearer_player_occludes_ball()
    test_episode_offset_is_coherent()
    print("3 async sensor tests passed")
