import math
from dataclasses import dataclass, field
from typing import Dict, List

from policylab.core.alternative import Alternative
from policylab.core.constraint import sum_criterion
from policylab.core.criterion import Criterion
from policylab.core.problem import Problem


@dataclass
class Scenario:
    """Solution possible : une sélection d'alternatives et ses indicateurs.

    `indicators` contient, pour chaque critère (clé = id du critère), la somme
    des valeurs des alternatives retenues. `rank` vaut 0 tant que le scénario
    n'a pas été classé.
    """

    id: str
    selected: List[Alternative] = field(default_factory=list)
    total_score: float = 0.0
    rank: int = 0
    indicators: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if not self.id.strip():
            raise ValueError("L'identifiant du scénario est obligatoire.")

        selected_ids = self.alternative_ids
        if len(selected_ids) != len(set(selected_ids)):
            raise ValueError("Un scénario ne peut pas retenir deux fois la même alternative.")

        if not math.isfinite(self.total_score):
            raise ValueError("Le score total doit être un nombre fini.")

        if self.rank < 0:
            raise ValueError("Le rang ne peut pas être négatif.")

    @property
    def alternative_ids(self) -> List[str]:
        return [alternative.id for alternative in self.selected]

    @property
    def is_empty(self) -> bool:
        return not self.selected

    def total(self, criterion_id: str) -> float:
        """Somme d'un critère sur les alternatives retenues."""
        return sum_criterion(self.selected, criterion_id)

    def compute_indicators(self, criteria: List[Criterion]) -> Dict[str, float]:
        """Calcule et enregistre les indicateurs (une somme par critère)."""
        self.indicators = {criterion.id: self.total(criterion.id) for criterion in criteria}
        return self.indicators

    def is_feasible(self, problem: Problem) -> bool:
        """Vrai si la sélection respecte toutes les contraintes du problème."""
        return problem.is_feasible(self.selected)


def rank_scenarios(scenarios: List[Scenario]) -> List[Scenario]:
    """Trie les scénarios par score décroissant et attribue leur rang.

    Les scénarios à égalité de score partagent le même rang (1, 1, 3...).
    À score égal, l'ordre suit l'identifiant, ce qui rend le résultat déterministe.
    """
    ordered = sorted(scenarios, key=lambda s: (-s.total_score, s.id))

    previous_score = None
    current_rank = 0
    for position, scenario in enumerate(ordered, start=1):
        if previous_score is None or not math.isclose(
            scenario.total_score, previous_score, abs_tol=1e-9
        ):
            current_rank = position
        scenario.rank = current_rank
        previous_score = scenario.total_score

    return ordered