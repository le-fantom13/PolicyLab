import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from policylab.core.scenario import Scenario


class ResolutionStatus(Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Resolution:
    """Exécution d'une méthode de résolution sur un problème, avec ses résultats.

    Cycle de vie : RUNNING -> COMPLETED (scénarios produits) ou FAILED (erreur).
    Une résolution terminée ou échouée n'est plus modifiable : elle sert de trace
    (méthodes, paramètres, poids, scores, durée) pour reproduire et comparer les calculs.
    """

    id: str
    problem_id: str
    weighting_method: str
    scoring_method: str
    solver_name: str
    parameters: Dict[str, str] = field(default_factory=dict)
    executed_at: datetime = field(default_factory=datetime.now)
    execution_time_ms: float = 0.0
    status: ResolutionStatus = ResolutionStatus.RUNNING
    weights: Dict[str, float] = field(default_factory=dict)
    scores: Dict[str, float] = field(default_factory=dict)
    scenarios: List[Scenario] = field(default_factory=list)
    error: Optional[str] = None

    def __post_init__(self):
        for label, value in [
            ("L'identifiant de la résolution", self.id),
            ("L'identifiant du problème", self.problem_id),
            ("La méthode de pondération", self.weighting_method),
            ("La méthode d'évaluation", self.scoring_method),
            ("Le solveur", self.solver_name),
        ]:
            if not value.strip():
                raise ValueError(f"{label} est obligatoire.")

        self._check_duration(self.execution_time_ms)

    @property
    def is_completed(self) -> bool:
        return self.status == ResolutionStatus.COMPLETED

    def mark_completed(self, scenarios: List[Scenario], execution_time_ms: float) -> None:
        self._require_running()

        if not scenarios:
            raise ValueError("Une résolution terminée doit contenir au moins un scénario.")

        self._check_duration(execution_time_ms)
        self.scenarios = list(scenarios)
        self.execution_time_ms = execution_time_ms
        self.status = ResolutionStatus.COMPLETED

    def mark_failed(self, error: str, execution_time_ms: float) -> None:
        self._require_running()

        if not error.strip():
            raise ValueError("Une résolution échouée doit indiquer le motif de l'échec.")

        self._check_duration(execution_time_ms)
        self.error = error
        self.execution_time_ms = execution_time_ms
        self.status = ResolutionStatus.FAILED

    def get_best_scenario(self) -> Optional[Scenario]:
        """Scénario de score le plus élevé (le premier en cas d'égalité), ou None."""
        if not self.scenarios:
            return None
        return max(self.scenarios, key=lambda scenario: scenario.total_score)

    def _require_running(self) -> None:
        if self.status != ResolutionStatus.RUNNING:
            raise ValueError("Cette résolution est déjà terminée et n'est plus modifiable.")

    @staticmethod
    def _check_duration(value: float) -> None:
        if not math.isfinite(value) or value < 0:
            raise ValueError("La durée d'exécution doit être un nombre positif ou nul.")