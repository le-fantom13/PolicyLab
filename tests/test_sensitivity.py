import pytest

from policylab.core.alternative import Alternative
from policylab.core.constraint import BudgetConstraint
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.evaluation.sensitivity import SensitivityAnalyzer
from policylab.methods.scoring.topsis import TopsisScoring
from policylab.methods.solvers.greedy import GreedySolver
from policylab.methods.solvers.linear_programming import LinearProgrammingSolver


def make_problem(max_budget=900):
    return Problem(
        id="P1",
        name="Test",
        alternatives=[
            Alternative("A1", "Nord", values={"C1": 500, "C2": 85, "C3": 70}),
            Alternative("A2", "Sud", values={"C1": 300, "C2": 60, "C3": 55}),
            Alternative("A3", "Est", values={"C1": 200, "C2": 40, "C3": 35}),
            Alternative("A4", "Ouest", values={"C1": 400, "C2": 70, "C3": 80}),
        ],
        criteria=[
            Criterion("C1", "Coût", OptimizationType.MINIMIZE),
            Criterion("C2", "Impact", OptimizationType.MAXIMIZE),
            Criterion("C3", "Couverture", OptimizationType.MAXIMIZE),
        ],
        constraints=[BudgetConstraint("K1", "Budget", "C1", max_budget)],
    )


WEIGHTS = {"C1": 0.3, "C2": 0.4, "C3": 0.3}


def analyze(variation=0.2, weights=None, solver=None, problem=None):
    return SensitivityAnalyzer().analyze(
        problem or make_problem(), weights or WEIGHTS, TopsisScoring(), solver or LinearProgrammingSolver(n_scenarios=1), variation
    )


def test_two_perturbations_per_criterion():
    result = analyze()

    assert len(result.rows) == 6
    assert {(r.criterion_id, r.change) for r in result.rows} == {
        (c, s) for c in ("C1", "C2", "C3") for s in ("+", "-")
    }
    assert result.skipped_criteria == []


def test_baseline_is_recorded_and_normalized():
    result = analyze(weights={"C1": 3, "C2": 4, "C3": 3})

    assert result.baseline_weights == pytest.approx(WEIGHTS)
    assert set(result.baseline_ranking) == {"A1", "A2", "A3", "A4"}
    assert result.baseline_best


def test_perturbed_weights_are_normalized_and_changed():
    result = analyze(variation=0.5)

    for row in result.rows:
        assert sum(row.weights.values()) == pytest.approx(1.0)
        expected_direction = 1 if row.change == "+" else -1
        assert (row.weights[row.criterion_id] - result.baseline_weights[row.criterion_id]) * expected_direction > 0


def test_tiny_variation_changes_nothing():
    result = analyze(variation=0.001)

    assert result.stability == 1.0
    assert result.ranking_stability == 1.0
    assert all(row.same_best and row.similarity == 1.0 for row in result.rows)


def test_large_variation_can_change_the_outcome():
    result = analyze(variation=1.0)

    assert any(not row.same_best or row.ranking_changed for row in result.rows)
    assert 0 <= result.stability <= 1
    assert all(0 <= row.similarity <= 1 for row in result.rows)


def test_zero_weight_criterion_is_skipped():
    result = analyze(weights={"C1": 0.5, "C2": 0.5, "C3": 0})

    assert result.skipped_criteria == ["C3"]
    assert {row.criterion_id for row in result.rows} == {"C1", "C2"}


def test_works_with_greedy_solver():
    result = analyze(solver=GreedySolver())

    assert len(result.rows) == 6
    assert all(row.completed for row in result.rows)


def test_problem_is_not_modified():
    problem = make_problem()
    before = [c.weight for c in problem.criteria]

    analyze(problem=problem)

    assert [c.weight for c in problem.criteria] == before


def test_failed_baseline_is_reported():
    with pytest.raises(ValueError, match="référence"):
        analyze(problem=make_problem(max_budget=50))


@pytest.mark.parametrize("variation", [0, -0.1, 1.5, float("nan"), True, "0.2"])
def test_invalid_variation(variation):
    with pytest.raises(ValueError, match="variation"):
        analyze(variation=variation)


@pytest.mark.parametrize(
    "weights, message",
    [
        ({"C1": 0.5, "C2": 0.5}, "correspondre"),
        ({"C1": 0.5, "C2": 0.5, "C3": 0.5, "C9": 1}, "correspondre"),
        ({"C1": -1, "C2": 0.5, "C3": 0.5}, "C1"),
        ({"C1": 0, "C2": 0, "C3": 0}, "strictement positive"),
    ],
)
def test_invalid_weights(weights, message):
    with pytest.raises(ValueError, match=message):
        analyze(weights=weights)
