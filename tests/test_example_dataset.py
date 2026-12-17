"""Le jeu de données du cas d'usage doit se charger et se résoudre avec chaque méthode."""
from pathlib import Path

import pytest

from policylab.core.criterion import Criterion, OptimizationType
from policylab.data.csv_importer import CsvImporter
from policylab.data.json_importer import JsonImporter
from policylab.core.constraint import BudgetConstraint, ExclusionConstraint, ThresholdConstraint
from policylab.core.resolution import ResolutionStatus
from policylab.methods.registry import create_default_registry
from policylab.methods.weighting.ahp import AhpWeighting
from policylab.service.decision_service import DecisionService

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def load_json():
    return JsonImporter().load(EXAMPLES / "sante.json")


def test_json_example_loads():
    problem = load_json()

    assert len(problem.alternatives) == 12
    assert len(problem.criteria) == 4
    assert len(problem.constraints) == 3
    problem.validate(check_weights=True)


def test_csv_example_matches_json_example():
    criteria = [
        Criterion("C1", "Coût (millions)", OptimizationType.MINIMIZE, 0.30),
        Criterion("C2", "Population couverte (milliers)", OptimizationType.MAXIMIZE, 0.30),
        Criterion("C3", "Impact social (0-100)", OptimizationType.MAXIMIZE, 0.25),
        Criterion("C4", "Accessibilité routière (0-100)", OptimizationType.MAXIMIZE, 0.15),
    ]
    constraints = [
        BudgetConstraint("K1", "Budget total", "C1", 60),
        ThresholdConstraint("K2", "Couverture minimale", "C2", 80),
        ExclusionConstraint("K3", "Zones Est qui se chevauchent", ["S03", "S04"]),
    ]

    from_csv = CsvImporter(criteria, constraints).load(EXAMPLES / "sante_alternatives.csv")
    from_json = load_json()

    assert [(a.id, a.name, a.values) for a in from_csv.alternatives] == [
        (a.id, a.name, a.values) for a in from_json.alternatives
    ]


@pytest.mark.parametrize("solver", ["greedy", "linear_programming"])
def test_example_can_be_solved_with_manual_weights(solver):
    registry = create_default_registry()
    problem = load_json()

    resolution = DecisionService().run(
        problem, registry.get_weighting("manual"), registry.get_scoring("topsis"), registry.get_solver(solver)
    )

    assert resolution.status == ResolutionStatus.COMPLETED, resolution.error
    best = resolution.get_best_scenario()
    assert best.total("C1") <= 60
    assert best.total("C2") >= 80
    assert not {"S03", "S04"} <= set(best.alternative_ids)


def test_example_can_be_solved_with_ahp():
    registry = create_default_registry()
    registry.register_weighting(
        AhpWeighting(
            {("C1", "C2"): 1, ("C1", "C3"): 2, ("C1", "C4"): 3, ("C2", "C3"): 2, ("C2", "C4"): 3, ("C3", "C4"): 2}
        )
    )

    resolution = DecisionService().run(
        load_json(), registry.get_weighting("ahp"), registry.get_scoring("topsis"),
        registry.get_solver("linear_programming"),
    )

    assert resolution.status == ResolutionStatus.COMPLETED, resolution.error
    assert len(resolution.scenarios) == 3


def test_lp_is_at_least_as_good_as_greedy_on_the_example():
    registry = create_default_registry()
    scores = {}
    for solver in ("greedy", "linear_programming"):
        resolution = DecisionService().run(
            load_json(), registry.get_weighting("manual"), registry.get_scoring("topsis"),
            registry.get_solver(solver),
        )
        scores[solver] = resolution.get_best_scenario().total_score

    assert scores["linear_programming"] >= scores["greedy"] - 1e-9