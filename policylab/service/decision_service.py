import itertools
import time
from typing import Dict, List, Optional

from policylab.core.problem import Problem
from policylab.core.resolution import Resolution
from policylab.core.scenario import rank_scenarios
from policylab.methods.base import ScoringMethod, Solver, WeightingMethod


class DecisionService:
    """Orchestre une résolution : pondération -> évaluation -> génération de scénarios.

    - Un problème invalide est refusé avant toute exécution (ValueError).
    - Toute erreur survenue pendant le calcul est conservée dans une Resolution
      au statut FAILED, avec son motif, plutôt que perdue.
    """

    def __init__(self) -> None:
        self._counter = itertools.count(1)

    def run(
        self,
        problem: Problem,
        weighting: WeightingMethod,
        scoring: ScoringMethod,
        solver: Solver,
        parameters: Optional[Dict[str, str]] = None,
    ) -> Resolution:
        problem.validate()

        resolution = Resolution(
            id=f"R{next(self._counter)}",
            problem_id=problem.id,
            weighting_method=weighting.get_name(),
            scoring_method=scoring.get_name(),
            solver_name=solver.get_name(),
            parameters=dict(parameters or {}),
        )

        start = time.perf_counter()
        try:
            weights = weighting.compute_weights(problem)
            resolution.weights = dict(weights)

            scores = scoring.score(problem, weights)
            resolution.scores = dict(scores)

            scenarios = solver.solve(problem, scores)
        except Exception as error:  # la résolution doit garder la trace de l'échec
            resolution.mark_failed(f"{type(error).__name__}: {error}", self._elapsed_ms(start))
            return resolution

        elapsed = self._elapsed_ms(start)

        if not scenarios:
            resolution.mark_failed("Aucun scénario réalisable avec les contraintes définies.", elapsed)
            return resolution

        infeasible = [s.id for s in scenarios if not s.is_feasible(problem)]
        if infeasible:
            resolution.mark_failed(
                f"Le solveur a produit des scénarios qui violent les contraintes : {infeasible}.",
                elapsed,
            )
            return resolution

        resolution.mark_completed(rank_scenarios(scenarios), elapsed)
        return resolution

    @staticmethod
    def _elapsed_ms(start: float) -> float:
        return (time.perf_counter() - start) * 1000