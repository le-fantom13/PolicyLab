import math
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Alternative:
    """Option envisageable.

    Convention : les clés de `values` sont les identifiants des critères.
    """

    id: str
    name: str
    description: str = ""
    values: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if not self.id.strip():
            raise ValueError("L'identifiant de l'alternative est obligatoire.")

        if not self.name.strip():
            raise ValueError("Le nom de l'alternative est obligatoire.")

        for criterion, value in self.values.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"La valeur du critère '{criterion}' doit être numérique "
                    f"(nombre fini)."
                )
