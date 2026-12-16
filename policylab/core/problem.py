import math
from dataclasses import dataclass, field
from typing import List

from policylab.core.alternative import Alternative
from policylab.core.constraint import Constraint
from policylab.core.criterion import Criterion


@dataclass
class Problem:
    id: str
    name: str
    description: str = ""

    alternatives: List[Alternative] = field(default_factory=list)
    criteria: List[Criterion] = field(default_factory=list)
    constraints: List[Constraint] = field(default_factory=list)

    def __post_init__(self):
        if not self.id.strip():
            raise ValueError("L'identifiant du problème est obligatoire.")

        if not self.name.strip():
            raise ValueError("Le nom du problème est obligatoire.")

        self.validate_alternatives()
        self.validate_criteria()
        self.validate_constraints()

    def validate_alternatives(self):
        alternative_ids = [alternative.id for alternative in self.alternatives]

        if len(alternative_ids) != len(set(alternative_ids)):
            raise ValueError("Les identifiants des alternatives doivent être uniques.")

    def validate_criteria(self):
        criterion_ids = [criterion.id for criterion in self.criteria]

        if len(criterion_ids) != len(set(criterion_ids)):
            raise ValueError("Les identifiants des critères doivent être uniques.")

        for criterion in self.criteria:
            if not 0 <= criterion.weight <= 1:
                raise ValueError(
                    f"Le poids du critère '{criterion.id}' doit être compris entre 0 et 1."
                )

    def validate_weights(self):
        if not self.criteria:
            raise ValueError("Le problème doit contenir au moins un critère.")

        total_weight = sum(criterion.weight for criterion in self.criteria)

        if not math.isclose(total_weight, 1.0, abs_tol=1e-6):
            raise ValueError("La somme des poids des critères doit être égale à 1.")

    def validate_constraints(self):
        constraint_ids = [constraint.id for constraint in self.constraints]

        if len(constraint_ids) != len(set(constraint_ids)):
            raise ValueError("Les identifiants des contraintes doivent être uniques.")

        known_criteria = {criterion.id for criterion in self.criteria}
        known_alternatives = {alternative.id for alternative in self.alternatives}

        for constraint in self.constraints:
            for criterion_id in constraint.referenced_criteria():
                if criterion_id not in known_criteria:
                    raise ValueError(
                        f"La contrainte '{constraint.id}' référence le critère "
                        f"inconnu '{criterion_id}'."
                    )

            for alternative_id in constraint.referenced_alternatives():
                if alternative_id not in known_alternatives:
                    raise ValueError(
                        f"La contrainte '{constraint.id}' référence l'alternative "
                        f"inconnue '{alternative_id}'."
                    )

    def is_feasible(self, selected) -> bool:
        """Vrai si la sélection respecte toutes les contraintes du problème."""
        return all(constraint.is_satisfied_by(selected) for constraint in self.constraints)

    def validate_values(self):
        """Chaque alternative doit avoir une valeur pour chaque critère (clés = ids des critères)."""
        criterion_ids = {criterion.id for criterion in self.criteria}

        for alternative in self.alternatives:
            unknown = set(alternative.values) - criterion_ids
            if unknown:
                raise ValueError(
                    f"L'alternative '{alternative.id}' contient des valeurs pour des "
                    f"critères inconnus : {sorted(unknown)}."
                )

            missing = criterion_ids - set(alternative.values)
            if missing:
                raise ValueError(
                    f"L'alternative '{alternative.id}' n'a pas de valeur pour les "
                    f"critères : {sorted(missing)}."
                )

    def validate(self, check_weights: bool = False):
        """Revalide tout le problème (à appeler avant une résolution).

        Les validations du constructeur ne couvrent pas les modifications faites après
        la création (ajout d'une alternative, changement d'un poids...).
        """
        if not self.alternatives:
            raise ValueError("Le problème doit contenir au moins une alternative.")

        if not self.criteria:
            raise ValueError("Le problème doit contenir au moins un critère.")

        self.validate_alternatives()
        self.validate_criteria()
        self.validate_constraints()
        self.validate_values()

        if check_weights:
            self.validate_weights()
