import math
from typing import Dict

import numpy as np

from policylab.core.criterion import OptimizationType
from policylab.core.problem import Problem
from policylab.methods.base import ScoringMethod

NEUTRAL_SCORE = 0.5


class TopsisScoring(ScoringMethod):
    """Évaluation des alternatives par TOPSIS.

    Chaque alternative est notée selon sa proximité relative à la solution idéale
    (meilleure valeur sur chaque critère) et son éloignement de la solution
    anti-idéale (pire valeur). Le score est dans [0, 1] : 1 = idéale, 0 = anti-idéale.
    """

    def get_name(self) -> str:
        return "topsis"

    def score(self, problem: Problem, weights: Dict[str, float]) -> Dict[str, float]:
        problem.validate()
        self._validate_weights(problem, weights)

        criteria = problem.criteria
        alternatives = problem.alternatives

        # 1. Matrice de décision : lignes = alternatives, colonnes = critères
        matrix = np.array(
            [[alt.values[c.id] for c in criteria] for alt in alternatives],
            dtype=float,
        )

        # 2. Normalisation vectorielle (une colonne de zéros reste à zéro)
        norms = np.sqrt((matrix ** 2).sum(axis=0))
        norms[norms == 0] = 1.0
        normalized = matrix / norms

        # 3. Pondération
        weight_vector = np.array([weights[c.id] for c in criteria], dtype=float)
        weighted = normalized * weight_vector

        # 4. Solutions idéale et anti-idéale selon le sens d'optimisation
        maximize = np.array(
            [c.optimization_type == OptimizationType.MAXIMIZE for c in criteria]
        )
        ideal = np.where(maximize, weighted.max(axis=0), weighted.min(axis=0))
        anti_ideal = np.where(maximize, weighted.min(axis=0), weighted.max(axis=0))

        # 5. Distances et coefficient de proximité relative
        distance_to_ideal = np.sqrt(((weighted - ideal) ** 2).sum(axis=1))
        distance_to_anti = np.sqrt(((weighted - anti_ideal) ** 2).sum(axis=1))
        total = distance_to_ideal + distance_to_anti

        scores: Dict[str, float] = {}
        for index, alternative in enumerate(alternatives):
            if total[index] == 0:
                # Toutes les alternatives sont identiques : aucun écart à mesurer
                scores[alternative.id] = NEUTRAL_SCORE
            else:
                scores[alternative.id] = float(distance_to_anti[index] / total[index])

        return scores

    @staticmethod
    def _validate_weights(problem: Problem, weights: Dict[str, float]) -> None:
        criterion_ids = {c.id for c in problem.criteria}

        missing = criterion_ids - set(weights)
        if missing:
            raise ValueError(f"Poids manquants pour les critères : {sorted(missing)}.")

        unknown = set(weights) - criterion_ids
        if unknown:
            raise ValueError(f"Poids fournis pour des critères inconnus : {sorted(unknown)}.")

        for criterion_id, weight in weights.items():
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ValueError(f"Le poids du critère '{criterion_id}' doit être numérique.")
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(
                    f"Le poids du critère '{criterion_id}' doit être un nombre positif ou nul."
                )

        if sum(weights.values()) <= 0:
            raise ValueError("La somme des poids doit être strictement positive.")