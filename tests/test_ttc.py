import pytest
from src.metrics.ttc import SafetyMetrics

@pytest.mark.parametrize("p,v,expected", [
    ([23,0], [-10,0], 2.0),
    ([23,0], [10,0], 10.0),
    ([23,0], [0,0], 10.0),
    ([2,0], [-1,0], 0.0),
    ([20,20], [-10,-10], 1.7878679656),
    ([20,10], [-10,0], 10.0)
])
def test_ttc(p,v,expected):
    assert SafetyMetrics.time_to_collision(
        p,v
    ) == pytest.approx(expected)
