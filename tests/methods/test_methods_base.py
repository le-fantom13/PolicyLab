import pytest

from policylab.methods.base import ScoringMethod, Solver, WeightingMethod


@pytest.mark.parametrize("interface", [WeightingMethod, ScoringMethod, Solver])
def test_interfaces_are_abstract(interface):
    with pytest.raises(TypeError):
        interface()


def test_concrete_scoring_method_can_be_implemented():
    class Constant(ScoringMethod):
        def get_name(self):
            return "constant"

        def score(self, problem, weights):
            return {a.id: 1.0 for a in problem.alternatives}

    method = Constant()
    assert method.get_name() == "constant"