import pytest
import yaml
from src.env.carla_env import CarlaEnv

@pytest.mark.parametrize(
    "changes,progress,control,complete,collision,red,expected",
    [
        ({},10,0.4,False,False,False,2.0),
        ({},0,0.4,False,True,False,-100),
        ({},0,0.4,False,False,True,-50),
        ({},0,0.4,True,False,False,100),
        ({"min_ttc":1.0},0,0.4,False,False,False,-0.5),
        ({"speed":20.0},0,0.4,False,False,False,-0.44),
        ({"speed":0.0},0,0.4,False,False,False,-0.1),
        ({"speed":0.0,"light":"red"},0,0.4,False,False,False,0),
        ({},0,-1.0,False,False,False,-0.014)
    ]
)
def test_reward(changes,progress,control,complete,collision,red,expected):

    env = CarlaEnv.__new__(CarlaEnv)

    with open("configs/base.yaml",encoding="utf-8-sig") as f:
        config = yaml.safe_load(f)

    env.rw = config["reward"]
    env.cfg = config["environment"]
    env.collision = collision
    env.red_violation = red
    env.previous_control = 0.4

    state = {
        "speed":10.0,
        "speed_limit":50.0,
        "min_ttc":10.0,
        "light":"green",
        "clear":True
    }

    state.update(changes)

    assert env._reward(
        state,progress,control,complete
    ) == pytest.approx(expected)
