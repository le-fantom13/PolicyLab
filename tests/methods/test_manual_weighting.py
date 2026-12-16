import pytest

from policylab.core.alternative import Alternative
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.methods.weighting.manual import ManualWeighting


def make_problem(weights):
    criteria = [
        Criterion(f"C{i + 1}", f"Critère {i + 1}", OptimizationType.MAXIMIZE, w)
        for i, w in enumerate(weights)
    ]
    alternatives = [
        Alternative("A1", "Nord", values={c.id: 1 for c in criteria}),
        Alternative("A2", "Sud", values={c.id: 2 for c in criteria}),
    ]
    return Problem(id="P1", name="Test", alternatives=alternatives, criteria=criteria)


def test_name():
    assert ManualWeighting().get_name() == "manual"


def test_weights_already_normalized_are_unchanged():
    weights = ManualWeighting().compute_weights(make_problem([0.4, 0.6]))

    assert weights == pytest.approx({"C1": 0.4, "C2": 0.6})


def test_weights_are_normalized():
    weights = ManualWeighting().compute_weights(make_problem([0.2, 0.3]))

    assert weights == pytest.approx({"C1": 0.4, "C2": 0.6})
    assert sum(weights.values()) == pytest.approx(1.0)


def test_returns_a_weight_for_every_criterion():
    weights = ManualWeighting().compute_weights(make_problem([0.1, 0.2, 0.3]))

    assert set(weights) == {"C1", "C2", "C3"}


def test_all_zero_weights_are_rejected():
    with pytest.raises(ValueError, match="strictement positive"):
        ManualWeighting().compute_weights(make_problem([0.0, 0.0]))


def test_invalid_problem_is_rejected():
    problem = make_problem([0.5, 0.5])
    del problem.alternatives[0].values["C2"]

    with pytest.raises(ValueError, match="A1"):
        ManualWeighting().compute_weights(problem)