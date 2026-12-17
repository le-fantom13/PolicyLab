"""Intégration : registre + AHP + TOPSIS + solveurs, via DecisionService."""
import pytest

from policylab.core.alternative import Alternative
from policylab.core.constraint import BudgetConstraint, Constraint, ThresholdConstraint
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.core.resolution import ResolutionStatus
from policylab.methods.registry import create_default_registry
from policylab.methods.weighting.ahp import AhpWeighting
from policylab.service.decision_service import DecisionService


def make_problem(constraints=None):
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
            Criterion("C1", "Coût", OptimizationType.MINIMIZE),
            Criterion("C2", "Impact", OptimizationType.MAXIMIZE),
            Criterion("C3", "Couverture", OptimizationType.MAXIMIZE),
        ],
        constraints=constraints if constraints is not None else [BudgetConstraint("K1", "Budget", "C1", 900)],
    )


def registry_with_ahp():
    registry = create_default_registry()
    registry.register_weighting(
        AhpWeighting({("C1", "C2"): 1 / 2, ("C1", "C3"): 1 / 2, ("C2", "C3"): 1})
    )
    return registry


def run(solver_name, problem=None, weighting="ahp"):
    registry = registry_with_ahp()
    return DecisionService().run(
        problem or make_problem(),
        registry.get_weighting(weighting),
        registry.get_scoring("topsis"),
        registry.get_solver(solver_name),
    )


@pytest.mark.parametrize("solver_name", ["greedy", "linear_programming"])
def test_full_run_with_ahp(solver_name):
    resolution = run(solver_name)

    assert resolution.status == ResolutionStatus.COMPLETED
    assert resolution.weighting_method == "ahp"
    assert resolution.weights["C1"] < resolution.weights["C2"]
    assert resolution.get_best_scenario().total("C1") <= 900


def test_linear_programming_is_at_least_as_good_as_greedy():
    greedy = run("greedy").get_best_scenario()
    optimal = run("linear_programming").get_best_scenario()

    assert optimal.total_score >= greedy.total_score - 1e-9


def test_manual_and_ahp_runs_can_be_compared():
    problem = make_problem()
    for criterion, weight in zip(problem.criteria, (0.2, 0.4, 0.4)):
        criterion.weight = weight

    manual = run("linear_programming", problem, weighting="manual")
    ahp = run("linear_programming", problem, weighting="ahp")

    assert manual.is_completed and ahp.is_completed
    assert manual.weights != ahp.weights


def test_unsupported_constraint_is_recorded_as_failure():
    class Custom(Constraint):
        def is_satisfied_by(self, selected):
            return True

    resolution = run("linear_programming", make_problem([Custom("K9", "Spéciale")]))

    assert resolution.status == ResolutionStatus.FAILED
    assert "NotImplementedError" in resolution.error


def test_lp_succeeds_where_greedy_reports_failure():
    # TOPSIS favorise A1 (bon marché, fort impact), mais seule {A2, A3} atteint
    # le seuil de couverture dans le budget : le glouton échoue, la PL réussit.
    problem = Problem(
        id="P2",
        name="Seuil difficile",
        alternatives=[
            Alternative("A1", "Un", values={"C1": 100, "C2": 90, "C3": 50}),
            Alternative("A2", "Deux", values={"C1": 300, "C2": 20, "C3": 70}),
            Alternative("A3", "Trois", values={"C1": 300, "C2": 20, "C3": 70}),
        ],
        criteria=[
            Criterion("C1", "Coût", OptimizationType.MINIMIZE, 1 / 3),
            Criterion("C2", "Impact", OptimizationType.MAXIMIZE, 1 / 3),
            Criterion("C3", "Couverture", OptimizationType.MAXIMIZE, 1 / 3),
        ],
        constraints=[BudgetConstraint("K1", "Budget", "C1", 600), ThresholdConstraint("K2", "Seuil", "C3", 140)],
    )

    greedy = run("greedy", problem, weighting="manual")
    lp = run("linear_programming", problem, weighting="manual")

    assert greedy.status == ResolutionStatus.FAILED
    assert lp.status == ResolutionStatus.COMPLETED
    assert sorted(lp.get_best_scenario().alternative_ids) == ["A2", "A3"]