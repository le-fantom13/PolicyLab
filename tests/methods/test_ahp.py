import pytest

from policylab.core.alternative import Alternative
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.methods.weighting.ahp import AhpWeighting


def make_problem(n=3):
    criteria = [Criterion(f"C{i + 1}", f"Critère {i + 1}", OptimizationType.MAXIMIZE) for i in range(n)]
    alternatives = [
        Alternative("A1", "Nord", values={c.id: 1 for c in criteria}),
        Alternative("A2", "Sud", values={c.id: 2 for c in criteria}),
    ]
    return Problem(id="P1", name="Test", alternatives=alternatives, criteria=criteria)


def consistent_comparisons(weights):
    ids = [f"C{i + 1}" for i in range(len(weights))]
    return {
        (ids[i], ids[j]): weights[i] / weights[j]
        for i in range(len(ids))
        for j in range(i + 1, len(ids))
    }


def test_name():
    assert AhpWeighting({}).get_name() == "ahp"


def test_two_criteria():
    weights = AhpWeighting({("C1", "C2"): 3}).compute_weights(make_problem(2))

    assert weights == pytest.approx({"C1": 0.75, "C2": 0.25})


def test_reverse_comparison_is_deduced():
    weights = AhpWeighting({("C2", "C1"): 1 / 3}).compute_weights(make_problem(2))

    assert weights == pytest.approx({"C1": 0.75, "C2": 0.25})


def test_fully_consistent_judgments_recover_the_weights():
    comparisons = consistent_comparisons([0.5, 0.3, 0.2])

    result = AhpWeighting(comparisons).analyze(make_problem(3))

    assert result.weights == pytest.approx({"C1": 0.5, "C2": 0.3, "C3": 0.2})
    assert result.consistency_ratio == pytest.approx(0.0, abs=1e-9)
    assert result.lambda_max == pytest.approx(3.0)


def test_known_three_criteria_example():
    comparisons = {("C1", "C2"): 3, ("C1", "C3"): 5, ("C2", "C3"): 2}

    result = AhpWeighting(comparisons).analyze(make_problem(3))

    assert result.weights["C1"] == pytest.approx(0.648, abs=0.005)
    assert result.weights["C2"] == pytest.approx(0.230, abs=0.005)
    assert result.weights["C3"] == pytest.approx(0.122, abs=0.005)
    assert result.consistency_ratio < 0.1


def test_weights_sum_to_one_and_are_positive():
    comparisons = {("C1", "C2"): 4, ("C1", "C3"): 2, ("C2", "C3"): 1 / 2}

    weights = AhpWeighting(comparisons).compute_weights(make_problem(3))

    assert sum(weights.values()) == pytest.approx(1.0)
    assert all(w > 0 for w in weights.values())


def test_single_criterion():
    assert AhpWeighting({}).compute_weights(make_problem(1)) == {"C1": 1.0}


def test_inconsistent_judgments_are_rejected():
    cyclic = {("C1", "C2"): 9, ("C2", "C3"): 9, ("C3", "C1"): 9}

    with pytest.raises(ValueError, match="incohérents"):
        AhpWeighting(cyclic).compute_weights(make_problem(3))


def test_inconsistent_judgments_can_be_analyzed_or_accepted():
    cyclic = {("C1", "C2"): 9, ("C2", "C3"): 9, ("C3", "C1"): 9}

    assert AhpWeighting(cyclic).analyze(make_problem(3)).consistency_ratio > 0.1
    assert AhpWeighting(cyclic, max_consistency_ratio=None).compute_weights(make_problem(3))


def test_missing_comparison():
    with pytest.raises(ValueError, match="manquantes"):
        AhpWeighting({("C1", "C2"): 3}).compute_weights(make_problem(3))


def test_unknown_criterion():
    with pytest.raises(ValueError, match="C9"):
        AhpWeighting({("C1", "C9"): 3}).compute_weights(make_problem(2))


@pytest.mark.parametrize("value", [0, -2, 10, 0.1, float("nan"), float("inf"), True, "3"])
def test_invalid_judgment_value(value):
    with pytest.raises(ValueError):
        AhpWeighting({("C1", "C2"): value})


def test_self_comparison_rejected():
    with pytest.raises(ValueError, match="lui-même"):
        AhpWeighting({("C1", "C1"): 1})


def test_malformed_pair_rejected():
    with pytest.raises(ValueError, match="couple"):
        AhpWeighting({"C1": 3})


def test_contradictory_reverse_judgments_rejected():
    with pytest.raises(ValueError, match="inverses"):
        AhpWeighting({("C1", "C2"): 3, ("C2", "C1"): 3})


def test_invalid_max_consistency_ratio():
    with pytest.raises(ValueError, match="cohérence"):
        AhpWeighting({}, max_consistency_ratio=0)


def test_invalid_problem_is_rejected():
    problem = make_problem(2)
    del problem.alternatives[0].values["C2"]

    with pytest.raises(ValueError, match="A1"):
        AhpWeighting({("C1", "C2"): 3}).compute_weights(problem)