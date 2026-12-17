import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from policylab.core.problem import Problem
from policylab.core.resolution import Resolution
from policylab.methods.base import ScoringMethod, Solver
from policylab.methods.weighting.manual import ManualWeighting
from policylab.service.decision_service import DecisionService


@dataclass(frozen=True)
class SensitivityRow:
    """Résultat d'une perturbation : le poids d'un critère varie de +/- variation."""

    criterion_id: str
    change: str                      # "+" ou "-"
    weights: Dict[str, float]        # poids normalisés utilisés
    completed: bool
    best_alternatives: Tuple[str, ...]
    best_score: Optional[float]
    same_best: bool                  # même meilleur scénario que la référence
    similarity: float                # similarité de Jaccard avec le meilleur scénario de référence
    alternative_ranking: Tuple[str, ...]
    ranking_changed: bool            # le classement des alternatives a changé
    error: Optional[str] = None


@dataclass
class SensitivityResult:
    variation: float
    baseline_weights: Dict[str, float]
    baseline_best: Tuple[str, ...]
    baseline_ranking: Tuple[str, ...]
    rows: List[SensitivityRow] = field(default_factory=list)
    skipped_criteria: List[str] = field(default_factory=list)   # poids nul : variation sans effet

    @property
    def stability(self) -> float:
        """Part des perturbations qui laissent inchangé le meilleur scénario (1 = très stable)."""
        if not self.rows:
            return 1.0
        return sum(row.same_best for row in self.rows) / len(self.rows)

    @property
    def ranking_stability(self) -> float:
        """Part des perturbations qui laissent inchangé le classement des alternatives."""
        if not self.rows:
            return 1.0
        return sum(not row.ranking_changed for row in self.rows) / len(self.rows)


class SensitivityAnalyzer:
    """Mesure l'influence des poids sur les résultats.

    Pour chaque critère, son poids est augmenté puis diminué de `variation` (en valeur
    relative), les poids sont renormalisés, et la résolution est relancée. On compare
    le meilleur scénario et le classement des alternatives à ceux de la référence.
    Le problème fourni n'est jamais modifié.
    """

    def analyze(
        self,
        problem: Problem,
        weights: Dict[str, float],
        scoring: ScoringMethod,
        solver: Solver,
        variation: float = 0.2,
    ) -> SensitivityResult:
        self._validate_variation(variation)
        base = self._normalize(problem, weights)

        baseline = self._run(problem, base, scoring, solver)
        if not baseline.is_completed:
            raise ValueError(f"La résolution de référence a échoué : {baseline.error}")

        baseline_best = self._best_alternatives(baseline)
        baseline_ranking = self._ranking(baseline)

        result = SensitivityResult(
            variation=variation,
            baseline_weights=base,
            baseline_best=baseline_best,
            baseline_ranking=baseline_ranking,
        )

        for criterion_id, weight in base.items():
            if weight == 0:
                result.skipped_criteria.append(criterion_id)
                continue

            for change, factor in (("+", 1 + variation), ("-", 1 - variation)):
                perturbed = dict(base)
                perturbed[criterion_id] = weight * factor
                result.rows.append(
                    self._perturbation_row(
                        problem, criterion_id, change, perturbed,
                        scoring, solver, baseline_best, baseline_ranking,
                    )
                )

        return result

    # --- internes ---

    def _perturbation_row(
        self, problem, criterion_id, change, weights, scoring, solver, baseline_best, baseline_ranking
    ) -> SensitivityRow:
        resolution = self._run(problem, weights, scoring, solver)
        used_weights = dict(resolution.weights)

        if not resolution.is_completed:
            return SensitivityRow(
                criterion_id=criterion_id, change=change, weights=used_weights, completed=False,
                best_alternatives=(), best_score=None, same_best=False, similarity=0.0,
                alternative_ranking=(), ranking_changed=True, error=resolution.error,
            )

        best = self._best_alternatives(resolution)
        ranking = self._ranking(resolution)
        union = set(best) | set(baseline_best)

        return SensitivityRow(
            criterion_id=criterion_id,
            change=change,
            weights=used_weights,
            completed=True,
            best_alternatives=best,
            best_score=resolution.get_best_scenario().total_score,
            same_best=best == baseline_best,
            similarity=len(set(best) & set(baseline_best)) / len(union) if union else 1.0,
            alternative_ranking=ranking,
            ranking_changed=ranking != baseline_ranking,
        )

    @staticmethod
    def _run(problem: Problem, weights: Dict[str, float], scoring: ScoringMethod, solver: Solver) -> Resolution:
        work = copy.deepcopy(problem)
        for criterion in work.criteria:
            criterion.weight = weights[criterion.id]

        return DecisionService().run(work, ManualWeighting(), scoring, solver)

    @staticmethod
    def _normalize(problem: Problem, weights: Dict[str, float]) -> Dict[str, float]:
        ids = {c.id for c in problem.criteria}

        if set(weights) != ids:
            raise ValueError("Les poids doivent correspondre exactement aux critères du problème.")

        for criterion_id, weight in weights.items():
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
                raise ValueError(f"Poids invalide pour le critère '{criterion_id}'.")

        total = sum(weights.values())
        if total <= 0:
            raise ValueError("La somme des poids doit être strictement positive.")

        return {criterion_id: weight / total for criterion_id, weight in weights.items()}

    @staticmethod
    def _best_alternatives(resolution: Resolution) -> Tuple[str, ...]:
        return tuple(sorted(resolution.get_best_scenario().alternative_ids))

    @staticmethod
    def _ranking(resolution: Resolution) -> Tuple[str, ...]:
        return tuple(sorted(resolution.scores, key=lambda alt_id: (-resolution.scores[alt_id], alt_id)))

    @staticmethod
    def _validate_variation(variation: float) -> None:
        if isinstance(variation, bool) or not isinstance(variation, (int, float)):
            raise ValueError("La variation doit être un nombre.")
        if not math.isfinite(variation) or not 0 < variation <= 1:
            raise ValueError("La variation doit être comprise entre 0 (exclu) et 1.")
