import json
from pathlib import Path
from typing import Any, Dict, List, Union

from policylab.core.alternative import Alternative
from policylab.core.constraint import (
    BudgetConstraint,
    Constraint,
    ExclusionConstraint,
    ThresholdConstraint,
)
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.data.importer import DataImporter, DataImportError

OPTIMIZATION_ALIASES = {
    "maximize": OptimizationType.MAXIMIZE,
    "max": OptimizationType.MAXIMIZE,
    "maximiser": OptimizationType.MAXIMIZE,
    "minimize": OptimizationType.MINIMIZE,
    "min": OptimizationType.MINIMIZE,
    "minimiser": OptimizationType.MINIMIZE,
}


class JsonImporter(DataImporter):
    """Importe un problème complet (critères, alternatives, contraintes) depuis un JSON.

    Structure :
        {
          "id": "P1", "name": "...", "description": "...",
          "criteria": [{"id": "C1", "name": "Coût", "optimization": "minimize", "weight": 0.3}],
          "alternatives": [{"id": "A1", "name": "...", "values": {"C1": 12}}],
          "constraints": [
            {"type": "budget", "id": "K1", "name": "...", "criterion": "C1", "max": 60},
            {"type": "threshold", "id": "K2", "name": "...", "criterion": "C2", "min": 80},
            {"type": "exclusion", "id": "K3", "name": "...", "alternatives": ["A3", "A4"]}
          ]
        }
    """

    def loads(self, text: str) -> Problem:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise DataImportError(f"JSON invalide (ligne {error.lineno}) : {error.msg}.") from error

        if not isinstance(data, dict):
            raise DataImportError("la racine du JSON doit être un objet.")

        try:
            problem = Problem(
                id=_require(data, "id", str, "problème"),
                name=_require(data, "name", str, "problème"),
                description=data.get("description", ""),
                criteria=[_parse_criterion(c, i) for i, c in enumerate(_require(data, "criteria", list, "problème"), 1)],
                alternatives=[
                    _parse_alternative(a, i)
                    for i, a in enumerate(_require(data, "alternatives", list, "problème"), 1)
                ],
                constraints=[
                    _parse_constraint(c, i) for i, c in enumerate(data.get("constraints", []), 1)
                ],
            )
            problem.validate()
        except ValueError as error:
            if isinstance(error, DataImportError):
                raise
            raise DataImportError(str(error)) from error

        return problem


def _require(obj: Dict[str, Any], key: str, expected_type: type, where: str):
    if not isinstance(obj, dict):
        raise DataImportError(f"{where} : un objet JSON est attendu.")
    if key not in obj:
        raise DataImportError(f"{where} : le champ '{key}' est obligatoire.")
    if isinstance(obj[key], bool) or not isinstance(obj[key], expected_type):
        raise DataImportError(f"{where} : le champ '{key}' a un type invalide.")
    return obj[key]


def _parse_criterion(data: Any, position: int) -> Criterion:
    where = f"critère n°{position}"
    label = str(_require(data, "optimization", str, where)).strip().lower()

    if label not in OPTIMIZATION_ALIASES:
        raise DataImportError(f"{where} : optimisation inconnue '{label}' (maximize ou minimize).")

    return Criterion(
        id=_require(data, "id", str, where),
        name=_require(data, "name", str, where),
        optimization_type=OPTIMIZATION_ALIASES[label],
        weight=_number(data, "weight", where, default=0.0),
    )


def _parse_alternative(data: Any, position: int) -> Alternative:
    where = f"alternative n°{position}"
    return Alternative(
        id=_require(data, "id", str, where),
        name=_require(data, "name", str, where),
        description=data.get("description", ""),
        values=_require(data, "values", dict, where),
    )


def _parse_constraint(data: Any, position: int) -> Constraint:
    where = f"contrainte n°{position}"
    kind = _require(data, "type", str, where)
    common = {"id": _require(data, "id", str, where), "name": _require(data, "name", str, where)}

    if kind == "budget":
        return BudgetConstraint(
            **common, criterion_id=_require(data, "criterion", str, where),
            max_budget=_number(data, "max", where),
        )
    if kind == "threshold":
        return ThresholdConstraint(
            **common, criterion_id=_require(data, "criterion", str, where),
            min_value=_number(data, "min", where),
        )
    if kind == "exclusion":
        return ExclusionConstraint(**common, alternative_ids=_require(data, "alternatives", list, where))

    raise DataImportError(f"{where} : type inconnu '{kind}' (budget, threshold ou exclusion).")


def _number(data: Dict[str, Any], key: str, where: str, default=None) -> float:
    if key not in data:
        if default is None:
            raise DataImportError(f"{where} : le champ '{key}' est obligatoire.")
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DataImportError(f"{where} : le champ '{key}' doit être un nombre.")
    return value


# --- export (sauvegarde d'un problème) ---

def problem_to_dict(problem: Problem) -> Dict[str, Any]:
    return {
        "id": problem.id,
        "name": problem.name,
        "description": problem.description,
        "criteria": [
            {
                "id": c.id,
                "name": c.name,
                "optimization": c.optimization_type.value,
                "weight": c.weight,
            }
            for c in problem.criteria
        ],
        "alternatives": [
            {"id": a.id, "name": a.name, "description": a.description, "values": dict(a.values)}
            for a in problem.alternatives
        ],
        "constraints": [_constraint_to_dict(c) for c in problem.constraints],
    }


def _constraint_to_dict(constraint: Constraint) -> Dict[str, Any]:
    base = {"id": constraint.id, "name": constraint.name}

    if isinstance(constraint, BudgetConstraint):
        return {"type": "budget", **base, "criterion": constraint.criterion_id, "max": constraint.max_budget}
    if isinstance(constraint, ThresholdConstraint):
        return {"type": "threshold", **base, "criterion": constraint.criterion_id, "min": constraint.min_value}
    if isinstance(constraint, ExclusionConstraint):
        return {"type": "exclusion", **base, "alternatives": list(constraint.alternative_ids)}

    raise ValueError(f"La contrainte '{constraint.id}' ({type(constraint).__name__}) ne peut pas être sauvegardée.")


def save_problem_json(problem: Problem, path: Union[str, Path]) -> None:
    Path(path).write_text(
        json.dumps(problem_to_dict(problem), ensure_ascii=False, indent=2), encoding="utf-8"
    )