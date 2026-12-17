from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from policylab.core.resolution import Resolution
from policylab.core.scenario import Scenario


@dataclass(frozen=True)
class ComparisonRow:
    """Résumé d'une résolution : sa méthode, son meilleur scénario et ses performances."""

    resolution_id: str
    weighting_method: str
    scoring_method: str
    solver_name: str
    status: str
    n_scenarios: int
    best_scenario_id: Optional[str]
    best_score: Optional[float]
    best_alternatives: Tuple[str, ...]
    indicators: Dict[str, float]
    execution_time_ms: float
    error: Optional[str]


@dataclass
class ComparisonResult:
    rows: List[ComparisonRow] = field(default_factory=list)
    # Tous les scénarios de toutes les résolutions, du meilleur au moins bon
    scenario_ranking: List[Tuple[str, Scenario]] = field(default_factory=list)

    @property
    def completed_rows(self) -> List[ComparisonRow]:
        return [row for row in self.rows if row.best_score is not None]

    def best_row(self) -> Optional[ComparisonRow]:
        completed = self.completed_rows
        if not completed:
            return None
        return max(completed, key=lambda row: row.best_score)

    def gap_to_best(self, row: ComparisonRow) -> Optional[float]:
        """Écart relatif de score avec la meilleure résolution (0 = la meilleure)."""
        best = self.best_row()
        if best is None or row.best_score is None or best.best_score == 0:
            return None
        return (best.best_score - row.best_score) / best.best_score


class ScenarioComparator:
    """Compare les résultats de plusieurs résolutions."""

    def compare(self, resolutions: Sequence[Resolution]) -> ComparisonResult:
        if not resolutions:
            raise ValueError("Il faut au moins une résolution à comparer.")

        result = ComparisonResult()

        for resolution in resolutions:
            best = resolution.get_best_scenario()
            result.rows.append(
                ComparisonRow(
                    resolution_id=resolution.id,
                    weighting_method=resolution.weighting_method,
                    scoring_method=resolution.scoring_method,
                    solver_name=resolution.solver_name,
                    status=resolution.status.value,
                    n_scenarios=len(resolution.scenarios),
                    best_scenario_id=best.id if best else None,
                    best_score=best.total_score if best else None,
                    best_alternatives=tuple(sorted(best.alternative_ids)) if best else (),
                    indicators=dict(best.indicators) if best else {},
                    execution_time_ms=resolution.execution_time_ms,
                    error=resolution.error,
                )
            )
            result.scenario_ranking.extend((resolution.id, s) for s in resolution.scenarios)

        result.scenario_ranking.sort(key=lambda item: (-item[1].total_score, item[0], item[1].id))
        return result
