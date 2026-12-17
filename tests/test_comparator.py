import pytest

from policylab.core.alternative import Alternative
from policylab.core.constraint import BudgetConstraint
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.evaluation.comparator import ScenarioComparator
from policylab.methods.registry import create_default_registry
from policylab.service.decision_service import DecisionService


def make_problem(max_budget=900):
    return Problem(
        id="P1",
        name="Test",
        alternatives=[
            Alternative("A1", "Nord", values={"C1": 500, "C2": 85}),
            Alternative("A2", "Sud", values={"C1": 300, "C2": 60}),
            Alternative("A3", "Est", values={"C1": 200, "C2": 40}),
            Alternative("A4", "Ouest", values={"C1": 400, "C2": 70}),
        ],
        criteria=[
            Criterion("C1", "Coût", OptimizationType.MINIMIZE, 0.5),
            Criterion("C2", "Impact", OptimizationType.MAXIMIZE, 0.5),
        ],
        constraints=[BudgetConstraint("K1", "Budget", "C1", max_budget)],
    )


def run_all(problem, service=None):
    registry = create_default_registry()
    service = service or DecisionService()
    return [
        service.run(problem, registry.get_weighting("manual"), registry.get_scoring("topsis"), registry.get_solver(name))
        for name in ("greedy", "linear_programming")
    ]


def test_compare_two_resolutions():
    resolutions = run_all(make_problem())

    result = ScenarioComparator().compare(resolutions)

    assert [row.solver_name for row in result.rows] == ["greedy", "linear_programming"]
    assert all(row.status == "completed" for row in result.rows)
    assert result.rows[1].best_score >= result.rows[0].best_score
    assert result.rows[0].best_alternatives == tuple(sorted(result.rows[0].best_alternatives))
    assert result.rows[0].execution_time_ms >= 0
    assert set(result.rows[0].indicators) == {"C1", "C2"}


def test_best_row_and_gap():
    resolutions = run_all(make_problem())

    result = ScenarioComparator().compare(resolutions)

    best = result.best_row()
    assert best.best_score == max(row.best_score for row in result.rows)
    assert result.gap_to_best(best) == 0
    assert all(0 <= result.gap_to_best(row) <= 1 for row in result.rows)


def test_scenario_ranking_covers_every_scenario_sorted():
    resolutions = run_all(make_problem())

    result = ScenarioComparator().compare(resolutions)

    assert len(result.scenario_ranking) == sum(len(r.scenarios) for r in resolutions)
    scores = [scenario.total_score for _, scenario in result.scenario_ranking]
    assert scores == sorted(scores, reverse=True)
    assert {rid for rid, _ in result.scenario_ranking} <= {r.id for r in resolutions}


def test_failed_resolution_is_listed_without_score():
    service = DecisionService()
    resolutions = run_all(make_problem(), service) + run_all(make_problem(max_budget=50), service)

    result = ScenarioComparator().compare(resolutions)

    failed = [row for row in result.rows if row.status == "failed"]
    assert len(failed) == 2
    assert all(row.best_score is None and row.error for row in failed)
    assert all(result.gap_to_best(row) is None for row in failed)
    assert len(result.completed_rows) == 2


def test_only_failed_resolutions():
    result = ScenarioComparator().compare(run_all(make_problem(max_budget=50)))

    assert result.best_row() is None


def test_requires_at_least_one_resolution():
    with pytest.raises(ValueError, match="au moins une"):
        ScenarioComparator().compare([])
