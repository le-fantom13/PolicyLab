import itertools
import random

import pytest

from policylab.core.alternative import Alternative
from policylab.core.constraint import (
    BudgetConstraint,
    Constraint,
    ExclusionConstraint,
    ThresholdConstraint,
)
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.methods.solvers.greedy import GreedySolver
from policylab.methods.solvers.linear_programming import LinearProgrammingSolver


def make_problem(constraints, costs, impacts):
    alternatives = [
        Alternative(f"A{i + 1}", f"Site {i + 1}", values={"C1": c, "C2": m})
        for i, (c, m) in enumerate(zip(costs, impacts))
    ]
    criteria = [
        Criterion("C1", "Coût", OptimizationType.MINIMIZE, 0.4),
        Criterion("C2", "Impact", OptimizationType.MAXIMIZE, 0.6),
    ]
    return Problem(id="P1", name="Test", alternatives=alternatives, criteria=criteria, constraints=constraints)


def brute_force_scores(problem, scores):
    """Scores de toutes les sélections non vides réalisables, du meilleur au moins bon."""
    found = []
    for size in range(1, len(problem.alternatives) + 1):
        for selection in itertools.combinations(problem.alternatives, size):
            if problem.is_feasible(selection):
                found.append(sum(scores[a.id] for a in selection))
    return sorted(found, reverse=True)


def random_case(seed):
    rng = random.Random(seed)
    n = 7
    costs = [rng.randint(50, 500) for _ in range(n)]
    impacts = [rng.randint(10, 100) for _ in range(n)]
    constraints = [BudgetConstraint("K1", "Budget", "C1", rng.randint(300, 1200))]
    first, second = rng.sample(range(1, n + 1), 2)
    constraints.append(ExclusionConstraint("K2", "Excl", [f"A{first}", f"A{second}"]))
    if rng.random() < 0.4:
        constraints.append(ThresholdConstraint("K3", "Seuil", "C2", rng.randint(50, 200)))
    problem = make_problem(constraints, costs, impacts)
    scores = {a.id: rng.uniform(0.05, 1.0) for a in problem.alternatives}
    return problem, scores


def test_name():
    assert LinearProgrammingSolver().get_name() == "linear_programming"


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "3"])
def test_invalid_number_of_scenarios(value):
    with pytest.raises(ValueError, match="scénarios"):
        LinearProgrammingSolver(n_scenarios=value)


def test_invalid_time_limit():
    with pytest.raises(ValueError, match="limite de temps"):
        LinearProgrammingSolver(time_limit_s=0)


@pytest.mark.parametrize("seed", range(25))
def test_best_scenario_matches_brute_force(seed):
    problem, scores = random_case(seed)
    expected = brute_force_scores(problem, scores)

    scenarios = LinearProgrammingSolver(n_scenarios=1).solve(problem, scores)

    if not expected:
        assert scenarios == []
    else:
        assert len(scenarios) == 1
        assert scenarios[0].total_score == pytest.approx(expected[0])


@pytest.mark.parametrize("seed", range(10))
def test_top_scenarios_match_brute_force(seed):
    problem, scores = random_case(seed)
    expected = brute_force_scores(problem, scores)[:3]

    scenarios = LinearProgrammingSolver(n_scenarios=3).solve(problem, scores)

    assert [s.total_score for s in scenarios] == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(25))
def test_never_worse_than_greedy(seed):
    problem, scores = random_case(seed)

    lp = LinearProgrammingSolver(n_scenarios=1).solve(problem, scores)
    greedy = GreedySolver().solve(problem, scores)

    if greedy:
        assert lp
        assert lp[0].total_score >= greedy[0].total_score - 1e-9


def test_finds_solution_where_greedy_fails():
    # Seule {A2, A3} (coût 600, impact 140) respecte budget ET seuil.
    problem = make_problem(
        [BudgetConstraint("K1", "Budget", "C1", 600), ThresholdConstraint("K2", "Seuil", "C2", 140)],
        costs=(500, 300, 300),
        impacts=(50, 70, 70),
    )
    scores = {"A1": 0.9, "A2": 0.5, "A3": 0.4}

    assert GreedySolver().solve(problem, scores) == []

    scenarios = LinearProgrammingSolver().solve(problem, scores)

    assert len(scenarios) == 1
    assert sorted(scenarios[0].alternative_ids) == ["A2", "A3"]


def test_scenarios_are_feasible_distinct_ranked_and_indicated():
    problem, scores = random_case(3)

    scenarios = LinearProgrammingSolver(n_scenarios=3).solve(problem, scores)

    assert 1 <= len(scenarios) <= 3
    assert all(s.is_feasible(problem) and not s.is_empty for s in scenarios)
    selections = [frozenset(s.alternative_ids) for s in scenarios]
    assert len(selections) == len(set(selections))
    assert [s.id for s in scenarios] == [f"S{i}" for i in range(1, len(scenarios) + 1)]
    assert [s.total_score for s in scenarios] == sorted((s.total_score for s in scenarios), reverse=True)
    assert [s.rank for s in scenarios][0] == 1
    assert all(set(s.indicators) == {"C1", "C2"} for s in scenarios)


def test_returns_fewer_scenarios_when_few_exist():
    problem = make_problem(
        [BudgetConstraint("K1", "Budget", "C1", 250)], costs=(200, 300, 400), impacts=(10, 20, 30)
    )

    scenarios = LinearProgrammingSolver(n_scenarios=5).solve(problem, {"A1": 0.5, "A2": 0.6, "A3": 0.7})

    assert [s.alternative_ids for s in scenarios] == [["A1"]]


def test_no_feasible_solution_gives_empty_list():
    problem = make_problem(
        [BudgetConstraint("K1", "Budget", "C1", 100)], costs=(200, 300), impacts=(10, 20)
    )

    assert LinearProgrammingSolver().solve(problem, {"A1": 0.5, "A2": 0.6}) == []


def test_never_returns_an_empty_scenario():
    problem = make_problem([], costs=(200, 300), impacts=(10, 20))

    scenarios = LinearProgrammingSolver(n_scenarios=10).solve(problem, {"A1": 0.0, "A2": 0.0})

    assert scenarios
    assert all(not s.is_empty for s in scenarios)


def test_unsupported_constraint_is_reported():
    class Custom(Constraint):
        def is_satisfied_by(self, selected):
            return True

    problem = make_problem([Custom("K9", "Spéciale")], costs=(200, 300), impacts=(10, 20))

    with pytest.raises(NotImplementedError, match="K9"):
        LinearProgrammingSolver().solve(problem, {"A1": 0.5, "A2": 0.6})


def test_score_errors():
    problem = make_problem([], costs=(200, 300), impacts=(10, 20))

    with pytest.raises(ValueError, match="A2"):
        LinearProgrammingSolver().solve(problem, {"A1": 0.5})
    with pytest.raises(ValueError, match="A1"):
        LinearProgrammingSolver().solve(problem, {"A1": float("nan"), "A2": 0.5})


def test_does_not_modify_the_problem():
    problem, scores = random_case(1)
    before = [dict(a.values) for a in problem.alternatives]

    LinearProgrammingSolver().solve(problem, scores)

    assert [dict(a.values) for a in problem.alternatives] == before