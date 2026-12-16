import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Sequence

from policylab.core.alternative import Alternative

TOLERANCE = 1e-9


def sum_criterion(selected: Sequence[Alternative], criterion_id: str) -> float:
    """Somme, sur les alternatives retenues, des valeurs d'un critère."""
    total = 0.0
    for alternative in selected:
        if criterion_id not in alternative.values:
            raise ValueError(
                f"L'alternative '{alternative.id}' n'a pas de valeur "
                f"pour le critère '{criterion_id}'."
            )
        total += alternative.values[criterion_id]
    return total


@dataclass
class Constraint(ABC):
    """Condition qu'un ensemble d'alternatives retenues doit respecter."""

    id: str
    name: str

    def __post_init__(self):
        if not self.id.strip():
            raise ValueError("L'identifiant de la contrainte est obligatoire.")

        if not self.name.strip():
            raise ValueError("Le nom de la contrainte est obligatoire.")

    @abstractmethod
    def is_satisfied_by(self, selected: Sequence[Alternative]) -> bool:
        """Vrai si la sélection respecte la contrainte."""

    @property
    def is_monotone(self) -> bool:
        """Vrai si ajouter des alternatives ne peut que violer la contrainte."""
        return True

    def referenced_criteria(self) -> List[str]:
        return []

    def referenced_alternatives(self) -> List[str]:
        return []


@dataclass
class BudgetConstraint(Constraint):
    """La somme d'un critère (ex. le coût) ne doit pas dépasser un plafond."""

    criterion_id: str
    max_budget: float

    def __post_init__(self):
        super().__post_init__()

        if not self.criterion_id.strip():
            raise ValueError("Le critère du budget est obligatoire.")

        if not math.isfinite(self.max_budget) or self.max_budget < 0:
            raise ValueError("Le budget maximal doit être un nombre positif ou nul.")

    def is_satisfied_by(self, selected: Sequence[Alternative]) -> bool:
        return sum_criterion(selected, self.criterion_id) <= self.max_budget + TOLERANCE

    def referenced_criteria(self) -> List[str]:
        return [self.criterion_id]


@dataclass
class ThresholdConstraint(Constraint):
    """La somme d'un critère doit atteindre un seuil minimal."""

    criterion_id: str
    min_value: float

    def __post_init__(self):
        super().__post_init__()

        if not self.criterion_id.strip():
            raise ValueError("Le critère du seuil est obligatoire.")

        if not math.isfinite(self.min_value):
            raise ValueError("Le seuil minimal doit être un nombre fini.")

    def is_satisfied_by(self, selected: Sequence[Alternative]) -> bool:
        return sum_criterion(selected, self.criterion_id) >= self.min_value - TOLERANCE

    @property
    def is_monotone(self) -> bool:
        return False

    def referenced_criteria(self) -> List[str]:
        return [self.criterion_id]


@dataclass
class ExclusionConstraint(Constraint):
    """Au plus une alternative du groupe peut être retenue."""

    alternative_ids: List[str]

    def __post_init__(self):
        super().__post_init__()

        if len(self.alternative_ids) < 2:
            raise ValueError("Une exclusion mutuelle porte sur au moins deux alternatives.")

        if len(self.alternative_ids) != len(set(self.alternative_ids)):
            raise ValueError("Les alternatives d'une exclusion doivent être distinctes.")

    def is_satisfied_by(self, selected: Sequence[Alternative]) -> bool:
        retained = [a for a in selected if a.id in self.alternative_ids]
        return len(retained) <= 1

    def referenced_alternatives(self) -> List[str]:
        return list(self.alternative_ids)
