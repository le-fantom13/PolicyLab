from dataclasses import dataclass
from enum import Enum


class OptimizationType(Enum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


@dataclass
class Criterion:
    id: str
    name: str
    optimization_type: OptimizationType
    weight: float = 0.0

    def __post_init__(self):
        if not self.id.strip():
            raise ValueError("L'identifiant du critère est obligatoire.")

        if not self.name.strip():
            raise ValueError("Le nom du critère est obligatoire.")

        if not 0 <= self.weight <= 1:
            raise ValueError("Le poids doit être compris entre 0 et 1.")
