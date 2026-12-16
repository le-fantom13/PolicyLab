from typing import Dict

from policylab.core.problem import Problem
from policylab.methods.base import WeightingMethod


class ManualWeighting(WeightingMethod):
    """Poids saisis par l'utilisateur dans les critères, normalisés pour totaliser 1."""

    def get_name(self) -> str:
        return "manual"

    def compute_weights(self, problem: Problem) -> Dict[str, float]:
        problem.validate()

        total = sum(criterion.weight for criterion in problem.criteria)
        if total <= 0:
            raise ValueError("La somme des poids doit être strictement positive.")

        return {criterion.id: criterion.weight / total for criterion in problem.criteria}