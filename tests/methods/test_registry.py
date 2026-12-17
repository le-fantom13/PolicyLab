import pytest

from policylab.methods.base import ScoringMethod, Solver, WeightingMethod
from policylab.methods.registry import MethodRegistry, create_default_registry
from policylab.methods.scoring.topsis import TopsisScoring
from policylab.methods.solvers.greedy import GreedySolver
from policylab.methods.weighting.ahp import AhpWeighting
from policylab.methods.weighting.manual import ManualWeighting


def test_register_and_get():
    registry = MethodRegistry()
    registry.register_weighting(ManualWeighting())
    registry.register_scoring(TopsisScoring())
    registry.register_solver(GreedySolver())

    assert isinstance(registry.get_weighting("manual"), WeightingMethod)
    assert isinstance(registry.get_scoring("topsis"), ScoringMethod)
    assert isinstance(registry.get_solver("greedy"), Solver)


def test_unknown_method():
    with pytest.raises(KeyError, match="inconnue"):
        MethodRegistry().get_solver("magique")


def test_duplicate_name_is_rejected_unless_replaced():
    registry = MethodRegistry()
    registry.register_solver(GreedySolver())

    with pytest.raises(ValueError, match="déjà enregistrée"):
        registry.register_solver(GreedySolver())

    replacement = GreedySolver()
    registry.register_solver(replacement, replace=True)
    assert registry.get_solver("greedy") is replacement


def test_wrong_type_is_rejected():
    registry = MethodRegistry()

    with pytest.raises(TypeError, match="Solver"):
        registry.register_solver(TopsisScoring())
    with pytest.raises(TypeError, match="WeightingMethod"):
        registry.register_weighting(GreedySolver())


def test_blank_name_is_rejected():
    class Unnamed(Solver):
        def get_name(self):
            return "  "

        def solve(self, problem, scores):
            return []

    with pytest.raises(ValueError, match="nom"):
        MethodRegistry().register_solver(Unnamed())


def test_available_is_sorted():
    registry = create_default_registry()

    assert registry.available() == {
        "weighting": ["manual"],
        "scoring": ["topsis"],
        "solvers": ["greedy", "linear_programming"],
    }


def test_ahp_can_be_registered_with_user_judgments():
    registry = create_default_registry()

    registry.register_weighting(AhpWeighting({("C1", "C2"): 3}))

    assert registry.available()["weighting"] == ["ahp", "manual"]


def test_new_method_can_be_added_without_touching_the_rest():
    class FirstAlternativeSolver(Solver):
        def get_name(self):
            return "first"

        def solve(self, problem, scores):
            return []

    registry = create_default_registry()
    registry.register_solver(FirstAlternativeSolver())

    assert "first" in registry.available()["solvers"]