"""Test d'intégration : pondération -> TOPSIS -> glouton, sans DecisionService."""
from policylab.core.alternative import Alternative
from policylab.core.constraint import BudgetConstraint
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.methods.scoring.topsis import TopsisScoring
from policylab.methods.solvers.greedy import GreedySolver
from policylab.methods.weighting.manual import ManualWeighting


def test_full_pipeline():
    problem = Problem(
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
        constraints=[BudgetConstraint("K1", "Budget", "C1", 900)],
    )

    weights = ManualWeighting().compute_weights(problem)
    scores = TopsisScoring().score(problem, weights)
    scenarios = GreedySolver().solve(problem, scores)

    assert sum(weights.values()) == 1.0 or abs(sum(weights.values()) - 1.0) < 1e-9
    assert scenarios
    assert scenarios[0].rank == 1
    assert all(s.is_feasible(problem) for s in scenarios)
    assert scenarios[0].total("C1") <= 900