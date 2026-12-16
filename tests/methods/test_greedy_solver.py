import pytest

from policylab.core.alternative import Alternative
from policylab.core.constraint import BudgetConstraint, ExclusionConstraint, ThresholdConstraint
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.methods.solvers.greedy import GreedySolver


def make_problem(constraints=None, costs=(500, 300, 200), impacts=(80, 50, 30)):
    alternatives = [
        Alternative(f"A{i + 1}", f"Site {i + 1}", values={"C1": cost, "C2": impact})
        for i, (cost, impact) in enumerate(zip(costs, impacts))
    ]
    criteria = [
        Criterion("C1", "Coût", OptimizationType.MINIMIZE, 0.4),
        Criterion("C2", "Impact", OptimizationType.MAXIMIZE, 0.6),
    ]
    return Problem(
        id="P1",
        name="Test",
        alternatives=alternatives,
        criteria=criteria,
        constraints=constraints or [],
    )


SCORES = {"A1": 0.9, "A2": 0.6, "A3": 0.5}


def ids(scenario):
    return sorted(scenario.alternative_ids)


def test_name():
    assert GreedySolver().get_name() == "greedy"


def test_two_orders_give_two_scenarios_best_first():
    problem = make_problem([BudgetConstraint("K1", "Budget", "C1", 600)])

    scenarios = GreedySolver().solve(problem, SCORES)

    # par densité : A3 puis A2 (score 1.1) ; par score : A1 seul (score 0.9)
    assert [ids(s) for s in scenarios] == [["A2", "A3"], ["A1"]]
    assert [s.rank for s in scenarios] == [1, 2]
    assert scenarios[0].total_score == pytest.approx(1.1)
    assert scenarios[1].total_score == pytest.approx(0.9)


def test_all_scenarios_are_feasible():
    problem = make_problem([BudgetConstraint("K1", "Budget", "C1", 600)])

    for scenario in GreedySolver().solve(problem, SCORES):
        assert scenario.is_feasible(problem)


def test_scenarios_have_indicators():
    problem = make_problem([BudgetConstraint("K1", "Budget", "C1", 600)])

    best = GreedySolver().solve(problem, SCORES)[0]

    assert best.indicators == {"C1": 500, "C2": 80}


def test_no_constraint_selects_everything_in_a_single_scenario():
    scenarios = GreedySolver().solve(make_problem(), SCORES)

    assert len(scenarios) == 1
    assert ids(scenarios[0]) == ["A1", "A2", "A3"]


def test_exclusion_is_respected():
    problem = make_problem([ExclusionConstraint("K1", "Nord/Sud", ["A1", "A2"])])

    for scenario in GreedySolver().solve(problem, SCORES):
        assert not {"A1", "A2"} <= set(scenario.alternative_ids)


def test_threshold_satisfied_at_the_end():
    problem = make_problem(
        [BudgetConstraint("K1", "Budget", "C1", 800), ThresholdConstraint("K2", "Impact", "C2", 80)]
    )

    scenarios = GreedySolver().solve(problem, SCORES)

    assert scenarios
    assert all(s.total("C2") >= 80 for s in scenarios)


def test_unreachable_threshold_gives_no_scenario():
    problem = make_problem(
        [BudgetConstraint("K1", "Budget", "C1", 600), ThresholdConstraint("K2", "Impact", "C2", 1000)]
    )

    assert GreedySolver().solve(problem, SCORES) == []


def test_budget_too_low_gives_no_scenario():
    problem = make_problem([BudgetConstraint("K1", "Budget", "C1", 100)])

    assert GreedySolver().solve(problem, SCORES) == []


def test_free_alternative_is_taken_first_by_density():
    problem = make_problem(
        [BudgetConstraint("K1", "Budget", "C1", 300)], costs=(0, 300, 200), impacts=(10, 50, 30)
    )

    scenarios = GreedySolver().solve(problem, SCORES)

    assert "A1" in scenarios[0].alternative_ids


def test_scenario_ids_follow_ranking():
    problem = make_problem([BudgetConstraint("K1", "Budget", "C1", 600)])

    scenarios = GreedySolver().solve(problem, SCORES)

    assert [s.id for s in scenarios] == ["S1", "S2"]


def test_does_not_modify_the_problem():
    problem = make_problem([BudgetConstraint("K1", "Budget", "C1", 600)])
    before = [dict(a.values) for a in problem.alternatives]

    GreedySolver().solve(problem, SCORES)

    assert [dict(a.values) for a in problem.alternatives] == before


# --- erreurs ---

def test_missing_score():
    with pytest.raises(ValueError, match="A3"):
        GreedySolver().solve(make_problem(), {"A1": 0.9, "A2": 0.6})


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), "x", True])
def test_invalid_score(bad):
    with pytest.raises(ValueError, match="A1"):
        GreedySolver().solve(make_problem(), {"A1": bad, "A2": 0.6, "A3": 0.5})


def test_invalid_problem_is_rejected():
    problem = make_problem()
    del problem.alternatives[0].values["C2"]

    with pytest.raises(ValueError, match="A1"):
        GreedySolver().solve(problem, SCORES)