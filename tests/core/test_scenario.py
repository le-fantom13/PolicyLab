import pytest

from policylab.core.alternative import Alternative
from policylab.core.constraint import BudgetConstraint
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.core.scenario import Scenario, rank_scenarios


@pytest.fixture
def problem():
    return Problem(
        id="P1",
        name="Test",
        alternatives=[
            Alternative("A1", "Nord", values={"C1": 500, "C2": 80}),
            Alternative("A2", "Sud", values={"C1": 300, "C2": 50}),
            Alternative("A3", "Est", values={"C1": 200, "C2": 30}),
        ],
        criteria=[
            Criterion("C1", "Coût", OptimizationType.MINIMIZE, 0.4),
            Criterion("C2", "Impact", OptimizationType.MAXIMIZE, 0.6),
        ],
        constraints=[BudgetConstraint("K1", "Budget", criterion_id="C1", max_budget=600)],
    )


def test_create_scenario(problem):
    scenario = Scenario(id="S1", selected=[problem.alternatives[0]], total_score=0.7)

    assert scenario.id == "S1"
    assert scenario.alternative_ids == ["A1"]
    assert scenario.total_score == 0.7
    assert scenario.rank == 0
    assert scenario.indicators == {}
    assert not scenario.is_empty


def test_empty_scenario():
    assert Scenario(id="S1").is_empty


@pytest.mark.parametrize("id_", ["", "   "])
def test_scenario_without_id(id_):
    with pytest.raises(ValueError, match="identifiant"):
        Scenario(id=id_)


def test_scenario_rejects_duplicate_alternative(problem):
    a1 = problem.alternatives[0]

    with pytest.raises(ValueError, match="deux fois"):
        Scenario(id="S1", selected=[a1, a1])


@pytest.mark.parametrize("score", [float("nan"), float("inf")])
def test_scenario_rejects_invalid_score(score):
    with pytest.raises(ValueError, match="score"):
        Scenario(id="S1", total_score=score)


def test_scenario_rejects_negative_rank():
    with pytest.raises(ValueError, match="rang"):
        Scenario(id="S1", rank=-1)


def test_total_of_a_criterion(problem):
    scenario = Scenario(id="S1", selected=[problem.alternatives[0], problem.alternatives[2]])

    assert scenario.total("C1") == 700
    assert scenario.total("C2") == 110


def test_total_with_missing_value_raises():
    scenario = Scenario(id="S1", selected=[Alternative("A9", "Sans valeur")])

    with pytest.raises(ValueError, match="A9"):
        scenario.total("C1")


def test_compute_indicators(problem):
    scenario = Scenario(id="S1", selected=[problem.alternatives[1], problem.alternatives[2]])

    indicators = scenario.compute_indicators(problem.criteria)

    assert indicators == {"C1": 500, "C2": 80}
    assert scenario.indicators == indicators


def test_is_feasible(problem):
    feasible = Scenario(id="S1", selected=[problem.alternatives[1], problem.alternatives[2]])
    infeasible = Scenario(id="S2", selected=[problem.alternatives[0], problem.alternatives[1]])

    assert feasible.is_feasible(problem)
    assert not infeasible.is_feasible(problem)


# --- classement ---

def test_rank_scenarios_orders_by_score():
    s1 = Scenario("S1", total_score=0.4)
    s2 = Scenario("S2", total_score=0.9)
    s3 = Scenario("S3", total_score=0.6)

    ordered = rank_scenarios([s1, s2, s3])

    assert [s.id for s in ordered] == ["S2", "S3", "S1"]
    assert [s.rank for s in ordered] == [1, 2, 3]


def test_rank_scenarios_ties_share_rank():
    s1 = Scenario("S1", total_score=0.9)
    s2 = Scenario("S2", total_score=0.9)
    s3 = Scenario("S3", total_score=0.5)

    ordered = rank_scenarios([s3, s2, s1])

    assert [s.id for s in ordered] == ["S1", "S2", "S3"]
    assert [s.rank for s in ordered] == [1, 1, 3]


def test_rank_scenarios_empty_list():
    assert rank_scenarios([]) == []