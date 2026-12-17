import math
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Optional, Tuple

import numpy as np

from policylab.core.problem import Problem
from policylab.methods.base import WeightingMethod

SAATY_MIN = 1 / 9
SAATY_MAX = 9.0

# Indice aléatoire de Saaty, selon le nombre de critères
RANDOM_INDEX = {
    1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41,
    9: 1.45, 10: 1.49, 11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59,
}


@dataclass(frozen=True)
class AhpResult:
    weights: Dict[str, float]
    lambda_max: float
    consistency_index: float
    consistency_ratio: float


class AhpWeighting(WeightingMethod):
    """Détermination des poids par AHP (comparaisons par paires de Saaty).

    `comparisons[(i, j)] = a` signifie « le critère i est a fois plus important que j »
    (échelle de 1 à 9 ; 1/3 signifie que j est trois fois plus important que i).
    Il suffit de donner chaque paire une seule fois : l'inverse est déduit.

    Les poids sont le vecteur propre principal de la matrice des comparaisons.
    Le ratio de cohérence (CR) mesure la cohérence des jugements ; au-delà de
    `max_consistency_ratio` (0,1 par convention), les jugements sont rejetés.
    """

    def __init__(
        self,
        comparisons: Dict[Tuple[str, str], float],
        max_consistency_ratio: Optional[float] = 0.1,
    ):
        if max_consistency_ratio is not None and max_consistency_ratio <= 0:
            raise ValueError("Le ratio de cohérence maximal doit être strictement positif.")

        self.comparisons = self._validate_comparisons(comparisons)
        self.max_consistency_ratio = max_consistency_ratio

    def get_name(self) -> str:
        return "ahp"

    def compute_weights(self, problem: Problem) -> Dict[str, float]:
        result = self.analyze(problem)

        if (
            self.max_consistency_ratio is not None
            and result.consistency_ratio > self.max_consistency_ratio
        ):
            raise ValueError(
                f"Jugements incohérents : ratio de cohérence {result.consistency_ratio:.3f} "
                f"supérieur au maximum autorisé ({self.max_consistency_ratio})."
            )

        return result.weights

    def analyze(self, problem: Problem) -> AhpResult:
        """Calcule les poids et les indicateurs de cohérence, sans rejeter les jugements."""
        problem.validate()

        ids = [criterion.id for criterion in problem.criteria]
        size = len(ids)

        if size > max(RANDOM_INDEX):
            raise ValueError(f"AHP ne gère pas plus de {max(RANDOM_INDEX)} critères.")

        matrix = self._build_matrix(ids)

        if size == 1:
            return AhpResult({ids[0]: 1.0}, 1.0, 0.0, 0.0)

        eigenvalues, eigenvectors = np.linalg.eig(matrix)
        principal = int(np.argmax(eigenvalues.real))
        lambda_max = float(eigenvalues[principal].real)

        vector = np.abs(eigenvectors[:, principal].real)
        vector = vector / vector.sum()

        consistency_index = max(0.0, (lambda_max - size) / (size - 1))
        random_index = RANDOM_INDEX[size]
        consistency_ratio = consistency_index / random_index if random_index > 0 else 0.0

        return AhpResult(
            weights={criterion_id: float(w) for criterion_id, w in zip(ids, vector)},
            lambda_max=lambda_max,
            consistency_index=consistency_index,
            consistency_ratio=consistency_ratio,
        )

    def _build_matrix(self, ids) -> np.ndarray:
        known = set(ids)

        unknown = {criterion for pair in self.comparisons for criterion in pair} - known
        if unknown:
            raise ValueError(f"Comparaisons portant sur des critères inconnus : {sorted(unknown)}.")

        index = {criterion_id: position for position, criterion_id in enumerate(ids)}
        matrix = np.ones((len(ids), len(ids)))
        missing = []

        for first, second in combinations(ids, 2):
            if (first, second) in self.comparisons:
                value = self.comparisons[(first, second)]
            elif (second, first) in self.comparisons:
                value = 1 / self.comparisons[(second, first)]
            else:
                missing.append((first, second))
                continue

            matrix[index[first], index[second]] = value
            matrix[index[second], index[first]] = 1 / value

        if missing:
            raise ValueError(f"Comparaisons manquantes pour les paires : {missing}.")

        return matrix

    @staticmethod
    def _validate_comparisons(comparisons: Dict[Tuple[str, str], float]) -> Dict[Tuple[str, str], float]:
        validated: Dict[Tuple[str, str], float] = {}

        for pair, value in comparisons.items():
            if not (isinstance(pair, tuple) and len(pair) == 2 and all(isinstance(c, str) for c in pair)):
                raise ValueError(f"Une comparaison doit porter sur un couple d'identifiants : {pair!r}.")

            first, second = pair
            if not first.strip() or not second.strip():
                raise ValueError("Les identifiants des critères comparés sont obligatoires.")
            if first == second:
                raise ValueError(f"Un critère ne peut pas être comparé à lui-même : '{first}'.")

            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"La comparaison {pair} doit être un nombre fini.")
            if not SAATY_MIN - 1e-9 <= value <= SAATY_MAX + 1e-9:
                raise ValueError(f"La comparaison {pair} doit être comprise entre 1/9 et 9.")

            validated[pair] = float(value)

        for (first, second), value in validated.items():
            reverse = validated.get((second, first))
            if reverse is not None and not math.isclose(value * reverse, 1.0, rel_tol=1e-6):
                raise ValueError(
                    f"Les comparaisons {(first, second)} et {(second, first)} ne sont pas inverses."
                )

        return validated