import math
from typing import Dict, List, Tuple

from policylab.core.alternative import Alternative
from policylab.core.constraint import BudgetConstraint
from policylab.core.problem import Problem
from policylab.core.scenario import Scenario, rank_scenarios
from policylab.methods.base import Solver


class GreedySolver(Solver):
    """Heuristique gloutonne : on retient les alternatives dans un ordre de priorité,
    tant que les contraintes le permettent.

    Deux ordres sont essayés, ce qui produit au plus deux scénarios :
      - par score décroissant ;
      - par densité décroissante (score divisé par la part de budget consommée).

    C'est une heuristique : rapide, mais elle peut rater la meilleure solution,
    ou ne trouver aucun scénario alors qu'il en existe (cas des seuils minimaux).
    """

    def get_name(self) -> str:
        return "greedy"

    def solve(self, problem: Problem, scores: Dict[str, float]) -> List[Scenario]:
        problem.validate()
        self._validate_scores(problem, scores)

        budgets = [c for c in problem.constraints if isinstance(c, BudgetConstraint)]
        orders = [
            self._order_by_score(problem, scores),
            self._order_by_density(problem, scores, budgets),
        ]

        selections: List[Tuple[Alternative, ...]] = []
        for order in orders:
            selection = self._build_selection(problem, order)
            if selection and problem.is_feasible(selection) and selection not in selections:
                selections.append(selection)

        # Les scénarios sont numérotés dans l'ordre de leur score
        selections.sort(key=lambda s: -sum(scores[a.id] for a in s))

        scenarios = []
        for index, selection in enumerate(selections, start=1):
            scenario = Scenario(
                id=f"S{index}",
                selected=list(selection),
                total_score=sum(scores[a.id] for a in selection),
            )
            scenario.compute_indicators(problem.criteria)
            scenarios.append(scenario)

        return rank_scenarios(scenarios)

    # --- ordres de priorité ---

    @staticmethod
    def _order_by_score(problem: Problem, scores: Dict[str, float]) -> List[Alternative]:
        return sorted(problem.alternatives, key=lambda a: (-scores[a.id], a.id))

    @staticmethod
    def _order_by_density(
        problem: Problem, scores: Dict[str, float], budgets: List[BudgetConstraint]
    ) -> List[Alternative]:
        def density(alternative: Alternative) -> float:
            consumption = 0.0
            for budget in budgets:
                if budget.max_budget > 0:
                    consumption += alternative.values[budget.criterion_id] / budget.max_budget
            score = scores[alternative.id]
            if consumption <= 0:
                return math.inf if score > 0 else 0.0
            return score / consumption

        return sorted(problem.alternatives, key=lambda a: (-density(a), a.id))

    # --- construction ---

    @staticmethod
    def _build_selection(problem: Problem, order: List[Alternative]) -> Tuple[Alternative, ...]:
        """Ajoute les alternatives dans l'ordre tant que les contraintes monotones tiennent.

        Les contraintes non monotones (seuils minimaux) ne peuvent être vérifiées
        qu'à la fin : elles sont contrôlées par l'appelant.
        """
        monotone = [c for c in problem.constraints if c.is_monotone]
        selected: List[Alternative] = []

        for alternative in order:
            candidate = selected + [alternative]
            if all(c.is_satisfied_by(candidate) for c in monotone):
                selected = candidate

        return tuple(sorted(selected, key=lambda a: a.id))

    @staticmethod
    def _validate_scores(problem: Problem, scores: Dict[str, float]) -> None:
        alternative_ids = {a.id for a in problem.alternatives}

        missing = alternative_ids - set(scores)
        if missing:
            raise ValueError(f"Scores manquants pour les alternatives : {sorted(missing)}.")

        for alternative_id in alternative_ids:
            score = scores[alternative_id]
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(f"Le score de l'alternative '{alternative_id}' doit être numérique.")
            if not math.isfinite(score) or score < 0:
                raise ValueError(
                    f"Le score de l'alternative '{alternative_id}' doit être un nombre positif ou nul."
                )