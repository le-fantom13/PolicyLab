import pytest

from policylab.core.alternative import Alternative
from policylab.core.constraint import BudgetConstraint
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.core.resolution import ResolutionStatus
from policylab.core.scenario import Scenario
from policylab.methods.base import Solver
from policylab.methods.scoring.topsis import TopsisScoring
from policylab.methods.solvers.greedy import GreedySolver
from policylab.methods.weighting.manual import ManualWeighting
from policylab.service.decision_service import DecisionService


def make_problem(max_budget=900):
    return Problem(
        id="P1",
        name="Implantation de centres de santé",
        alternatives=[
            Alternative("A1", "Nord", values={"C1": 500, "C2": 85, "C3": 70}),
            Alternative("A2", "Sud", values={"C1": 300, "C2": 60, "C3": 55}),
            Alternative("A3", "Est", values={"C1": 200, "C2": 40, "C3": 35}),
            Alternative("A4", "Ouest", values={"C1": 400, "C2": 70, "C3": 80}),
        ],
        criteria=[
            Criterion("C1", "Coût", OptimizationType.MINIMIZE, 0.3),
            Criterion("C2", "Impact", OptimizationType.MAXIMIZE, 0.4),
            Criterion("C3", "Couverture", OptimizationType.MAXIMIZE, 0.3),
        ],
        constraints=[BudgetConstraint("K1", "Budget", "C1", max_budget)],
    )


def run(problem=None, service=None, solver=None, **kwargs):
    service = service or DecisionService()
    return service.run(
        problem or make_problem(),
        ManualWeighting(),
        TopsisScoring(),
        solver or GreedySolver(),
        **kwargs,
    )


class FixedSolver(Solver):
    """Solveur factice qui renvoie des scénarios imposés."""

    def __init__(self, scenarios):
        self._scenarios = scenarios

    def get_name(self):
        return "fixed"

    def solve(self, problem, scores):
        return self._scenarios


class BrokenSolver(Solver):
    def get_name(self):
        return "broken"

    def solve(self, problem, scores):
        raise RuntimeError("panne du solveur")


def test_successful_run():
    resolution = run()

    assert resolution.status == ResolutionStatus.COMPLETED
    assert resolution.problem_id == "P1"
    assert resolution.error is None
    assert resolution.execution_time_ms >= 0
    assert resolution.scenarios
    assert resolution.get_best_scenario().rank == 1


def test_resolution_records_methods_weights_and_scores():
    resolution = run(parameters={"note": "essai"})

    assert resolution.weighting_method == "manual"
    assert resolution.scoring_method == "topsis"
    assert resolution.solver_name == "greedy"
    assert resolution.parameters == {"note": "essai"}
    assert sum(resolution.weights.values()) == pytest.approx(1.0)
    assert set(resolution.scores) == {"A1", "A2", "A3", "A4"}


def test_all_returned_scenarios_are_feasible_and_ranked():
    problem = make_problem()

    resolution = run(problem)

    assert all(s.is_feasible(problem) for s in resolution.scenarios)
    assert [s.rank for s in resolution.scenarios] == sorted(s.rank for s in resolution.scenarios)


def test_resolution_ids_increment():
    service = DecisionService()

    first = run(service=service)
    second = run(service=service)

    assert (first.id, second.id) == ("R1", "R2")


def test_invalid_problem_is_rejected_before_running():
    problem = make_problem()
    del problem.alternatives[0].values["C2"]

    with pytest.raises(ValueError, match="A1"):
        run(problem)


def test_no_feasible_scenario_gives_failed_resolution():
    resolution = run(make_problem(max_budget=100))

    assert resolution.status == ResolutionStatus.FAILED
    assert "Aucun scénario réalisable" in resolution.error
    assert resolution.scenarios == []
    assert resolution.weights and resolution.scores  # la trace est conservée


def test_solver_exception_is_recorded():
    resolution = run(solver=BrokenSolver())

    assert resolution.status == ResolutionStatus.FAILED
    assert "RuntimeError" in resolution.error
    assert "panne du solveur" in resolution.error


def test_invalid_weights_are_recorded_as_failure():
    problem = make_problem()
    for criterion in problem.criteria:
        criterion.weight = 0.0

    resolution = run(problem)

    assert resolution.status == ResolutionStatus.FAILED
    assert "strictement positive" in resolution.error


def test_infeasible_scenario_from_solver_is_rejected():
    problem = make_problem(max_budget=600)
    too_expensive = Scenario("S1", selected=[problem.alternatives[0], problem.alternatives[1]], total_score=1.0)

    resolution = run(problem, solver=FixedSolver([too_expensive]))

    assert resolution.status == ResolutionStatus.FAILED
    assert "violent les contraintes" in resolution.error
    assert "S1" in resolution.error


def test_service_ranks_scenarios_returned_by_the_solver():
    problem = make_problem()
    low = Scenario("S1", selected=[problem.alternatives[2]], total_score=0.2)
    high = Scenario("S2", selected=[problem.alternatives[1]], total_score=0.8)

    resolution = run(problem, solver=FixedSolver([low, high]))

    assert [s.id for s in resolution.scenarios] == ["S2", "S1"]
    assert [s.rank for s in resolution.scenarios] == [1, 2]


def test_problem_is_not_modified():
    problem = make_problem()
    before = [dict(a.values) for a in problem.alternatives]
    weights_before = [c.weight for c in problem.criteria]

    run(problem)

    assert [dict(a.values) for a in problem.alternatives] == before
    assert [c.weight for c in problem.criteria] == weights_before