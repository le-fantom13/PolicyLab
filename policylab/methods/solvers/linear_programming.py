from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from policylab.core.alternative import Alternative
from policylab.core.constraint import (
    BudgetConstraint,
    ExclusionConstraint,
    ThresholdConstraint,
)
from policylab.core.problem import Problem
from policylab.core.scenario import Scenario, rank_scenarios
from policylab.methods.base import Solver
from policylab.methods.solvers.utils import validate_scores


class LinearProgrammingSolver(Solver):
    """Optimisation exacte par programmation linéaire en variables binaires.

    Une variable x_i (0 ou 1) indique si l'alternative i est retenue. On maximise la
    somme des scores des alternatives retenues, sous les contraintes du problème :
    budget (somme <= plafond), seuil (somme >= minimum) et exclusion (au plus une).

    Pour obtenir plusieurs scénarios, on résout plusieurs fois en interdisant à chaque
    fois les sélections déjà trouvées : on obtient les `n_scenarios` meilleures
    sélections distinctes, de la meilleure à la moins bonne.
    """

    def __init__(self, n_scenarios: int = 3, time_limit_s: float = 10.0):
        if isinstance(n_scenarios, bool) or not isinstance(n_scenarios, int) or n_scenarios < 1:
            raise ValueError("Le nombre de scénarios doit être un entier supérieur ou égal à 1.")

        if time_limit_s <= 0:
            raise ValueError("La limite de temps doit être strictement positive.")

        self.n_scenarios = n_scenarios
        self.time_limit_s = time_limit_s

    def get_name(self) -> str:
        return "linear_programming"

    def solve(self, problem: Problem, scores: Dict[str, float]) -> List[Scenario]:
        problem.validate()
        validate_scores(problem, scores)

        alternatives = problem.alternatives
        size = len(alternatives)
        objective = -np.array([scores[a.id] for a in alternatives], dtype=float)

        rows, lower, upper = self._constraint_rows(problem, alternatives)
        # Au moins une alternative retenue
        rows.append(np.ones(size))
        lower.append(1.0)
        upper.append(np.inf)

        selections: List[Tuple[Alternative, ...]] = []

        for _ in range(self.n_scenarios):
            result = milp(
                c=objective,
                constraints=LinearConstraint(np.array(rows), np.array(lower), np.array(upper)),
                integrality=np.ones(size),
                bounds=Bounds(0, 1),
                options={"time_limit": self.time_limit_s},
            )

            if result.status == 2:  # plus aucune solution réalisable
                break

            if result.status != 0:  # limite de temps ou erreur du solveur
                if not selections:
                    raise RuntimeError(f"Optimisation interrompue : {result.message}")
                break

            chosen = [bool(value > 0.5) for value in result.x]
            selection = tuple(a for a, keep in zip(alternatives, chosen) if keep)

            # Coupe : interdit de retrouver exactement cette sélection
            rows.append(np.array([1.0 if keep else -1.0 for keep in chosen]))
            lower.append(-np.inf)
            upper.append(float(len(selection) - 1))

            if selection and problem.is_feasible(selection):
                selections.append(selection)

        selections.sort(key=lambda s: (-sum(scores[a.id] for a in s), [a.id for a in s]))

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

    @staticmethod
    def _constraint_rows(problem: Problem, alternatives: List[Alternative]):
        """Traduit chaque contrainte du problème en une ligne a·x entre deux bornes."""
        rows, lower, upper = [], [], []

        for constraint in problem.constraints:
            if isinstance(constraint, BudgetConstraint):
                rows.append(np.array([a.values[constraint.criterion_id] for a in alternatives], dtype=float))
                lower.append(-np.inf)
                upper.append(float(constraint.max_budget))
            elif isinstance(constraint, ThresholdConstraint):
                rows.append(np.array([a.values[constraint.criterion_id] for a in alternatives], dtype=float))
                lower.append(float(constraint.min_value))
                upper.append(np.inf)
            elif isinstance(constraint, ExclusionConstraint):
                rows.append(np.array([1.0 if a.id in constraint.alternative_ids else 0.0 for a in alternatives]))
                lower.append(-np.inf)
                upper.append(1.0)
            else:
                raise NotImplementedError(
                    f"La contrainte '{constraint.id}' ({type(constraint).__name__}) "
                    f"n'est pas gérée par la programmation linéaire."
                )

        return rows, lower, upper