import pytest
from src.train.curriculum import Curriculum

@pytest.mark.parametrize("name,expected", [
    ("fixed_hard", [
        ("D2","A3"), ("D2","A3"), ("D2","A3")
    ]),
    ("density_only", [
        ("D0","A0"), ("D1","A0"), ("D2","A0")
    ]),
    ("density_then_aggression", [
        ("D0","A0"), ("D2","A0"), ("D2","A3")
    ]),
    ("aggression_then_density", [
        ("D0","A3"), ("D1","A3"), ("D2","A3")
    ])
])
def test_curriculum(name,expected):
    c = Curriculum(name,98304)

    assert c.get_conditions(0) == expected[0]
    assert c.get_conditions(32767) == expected[0]
    assert c.get_conditions(32768) == expected[1]
    assert c.get_conditions(65536) == expected[2]
    assert c.get_conditions(98304) == expected[2]
