"""Fonctions de l'interface qui ne dépendent pas de Streamlit (donc testables).

Convertissent un Problem en tableaux éditables (et inversement), préparent les
tableaux d'affichage des résultats et construisent le registre des méthodes.
"""
import hashlib
import json
import math
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from policylab.core.constraint import BudgetConstraint, ExclusionConstraint, ThresholdConstraint
from policylab.core.criterion import Criterion
from policylab.core.problem import Problem
from policylab.core.resolution import Resolution
from policylab.data.importer import DataImportError
from policylab.data.json_importer import OPTIMIZATION_ALIASES, JsonImporter, problem_to_dict
from policylab.evaluation.comparator import ComparisonResult
from policylab.evaluation.sensitivity import SensitivityResult
from policylab.methods.registry import MethodRegistry, create_default_registry
from policylab.methods.solvers.linear_programming import LinearProgrammingSolver
from policylab.methods.weighting.ahp import AhpWeighting

OPTIMIZATION_LABELS = {"maximize": "Maximiser", "minimize": "Minimiser"}
CONSTRAINT_LABELS = {"budget": "Budget", "threshold": "Seuil", "exclusion": "Exclusion"}
CONSTRAINT_TYPES = {label.lower(): key for key, label in CONSTRAINT_LABELS.items()}

METHOD_LABELS = {
    "manual": "Manuelle",
    "ahp": "AHP",
    "topsis": "TOPSIS",
    "greedy": "Glouton",
    "linear_programming": "Programmation linéaire",
}
STATUS_LABELS = {"completed": "Terminée", "failed": "Échouée", "running": "En cours"}

CRITERIA_COLUMNS = ["id", "name", "optimization", "weight"]
ALTERNATIVE_BASE_COLUMNS = ["id", "name", "description"]
CONSTRAINT_COLUMNS = ["type", "id", "name", "criterion", "limit", "alternatives"]

SAATY_LABELS = ["1/9", "1/8", "1/7", "1/6", "1/5", "1/4", "1/3", "1/2", "1",
                "2", "3", "4", "5", "6", "7", "8", "9"]


def method_label(name: str) -> str:
    return METHOD_LABELS.get(name, name)


# --- Problem <-> tableaux éditables ---

def empty_frames() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        pd.DataFrame({"id": [], "name": [], "optimization": [], "weight": []}).astype(
            {"id": str, "name": str, "optimization": str, "weight": float}
        ),
        pd.DataFrame({"id": [], "name": [], "description": []}).astype(str),
        pd.DataFrame({"type": [], "id": [], "name": [], "criterion": [], "limit": [], "alternatives": []}).astype(
            {"type": str, "id": str, "name": str, "criterion": str, "limit": float, "alternatives": str}
        ),
    )


def problem_to_frames(problem: Problem) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    criteria = pd.DataFrame(
        [
            {"id": c.id, "name": c.name, "optimization": OPTIMIZATION_LABELS[c.optimization_type.value],
             "weight": float(c.weight)}
            for c in problem.criteria
        ],
        columns=CRITERIA_COLUMNS,
    )

    alternatives = pd.DataFrame(
        [
            {"id": a.id, "name": a.name, "description": a.description,
             **{c.id: float(a.values[c.id]) for c in problem.criteria if c.id in a.values}}
            for a in problem.alternatives
        ],
        columns=ALTERNATIVE_BASE_COLUMNS + [c.id for c in problem.criteria],
    )

    constraints = []
    for c in problem.constraints:
        row = {"type": "", "id": c.id, "name": c.name, "criterion": "", "limit": math.nan, "alternatives": ""}
        if isinstance(c, BudgetConstraint):
            row.update(type=CONSTRAINT_LABELS["budget"], criterion=c.criterion_id, limit=float(c.max_budget))
        elif isinstance(c, ThresholdConstraint):
            row.update(type=CONSTRAINT_LABELS["threshold"], criterion=c.criterion_id, limit=float(c.min_value))
        elif isinstance(c, ExclusionConstraint):
            row.update(type=CONSTRAINT_LABELS["exclusion"], alternatives=", ".join(c.alternative_ids))
        constraints.append(row)

    return criteria, alternatives, pd.DataFrame(constraints, columns=CONSTRAINT_COLUMNS)


def reshape_alternatives(alternatives: pd.DataFrame, criterion_ids: Sequence[str]) -> pd.DataFrame:
    """Adapte les colonnes du tableau des alternatives aux critères (garde les valeurs existantes)."""
    result = pd.DataFrame(index=alternatives.index)
    for column in ALTERNATIVE_BASE_COLUMNS:
        result[column] = alternatives[column] if column in alternatives else ""
    for criterion_id in criterion_ids:
        result[criterion_id] = (
            pd.to_numeric(alternatives[criterion_id], errors="coerce") if criterion_id in alternatives else math.nan
        )
    return result.reset_index(drop=True)


def _blank(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or str(value).strip() == ""


def _text(value) -> str:
    return "" if _blank(value) else str(value).strip()


def _non_blank_rows(frame: pd.DataFrame):
    for position, (_, row) in enumerate(frame.iterrows(), start=1):
        if not all(_blank(value) for value in row):
            yield position, row


def build_problem(
    problem_id: str,
    name: str,
    description: str,
    criteria: pd.DataFrame,
    alternatives: pd.DataFrame,
    constraints: pd.DataFrame,
) -> Problem:
    """Construit et valide un Problem à partir des tableaux de l'interface.

    Lève DataImportError (message en français, avec le numéro de ligne) si quelque
    chose est incohérent.
    """
    criteria_data = []
    for position, row in _non_blank_rows(criteria):
        label = _text(row.get("optimization")).lower()
        criteria_data.append(
            {
                "id": _text(row.get("id")),
                "name": _text(row.get("name")),
                "optimization": label,
                "weight": 0.0 if _blank(row.get("weight")) else float(row.get("weight")),
            }
        )

    criterion_ids = [c["id"] for c in criteria_data]
    unknown_columns = [c for c in alternatives.columns if c not in ALTERNATIVE_BASE_COLUMNS and c not in criterion_ids]
    missing_columns = [c for c in criterion_ids if c not in alternatives.columns]
    if unknown_columns or missing_columns:
        raise DataImportError(
            "Les colonnes du tableau des alternatives ne correspondent plus aux critères "
            "(cliquez sur « Appliquer les critères »)."
        )

    alternatives_data = []
    for position, row in _non_blank_rows(alternatives):
        values = {}
        for criterion_id in criterion_ids:
            if _blank(row.get(criterion_id)):
                raise DataImportError(
                    f"Alternative n°{position} ('{_text(row.get('id'))}') : valeur manquante pour '{criterion_id}'."
                )
            try:
                values[criterion_id] = float(row.get(criterion_id))
            except (TypeError, ValueError):
                raise DataImportError(
                    f"Alternative n°{position} : '{row.get(criterion_id)}' n'est pas un nombre ({criterion_id})."
                ) from None
        alternatives_data.append(
            {"id": _text(row.get("id")), "name": _text(row.get("name")),
             "description": _text(row.get("description")), "values": values}
        )

    constraints_data = []
    for position, row in _non_blank_rows(constraints):
        label = _text(row.get("type")).lower()
        if label not in CONSTRAINT_TYPES:
            raise DataImportError(f"Contrainte n°{position} : type inconnu '{label}' (Budget, Seuil ou Exclusion).")

        kind = CONSTRAINT_TYPES[label]
        entry = {"type": kind, "id": _text(row.get("id")), "name": _text(row.get("name"))}

        if kind == "exclusion":
            entry["alternatives"] = [a.strip() for a in _text(row.get("alternatives")).replace(";", ",").split(",") if a.strip()]
        else:
            if _blank(row.get("limit")):
                raise DataImportError(f"Contrainte n°{position} : la limite est obligatoire.")
            entry["criterion"] = _text(row.get("criterion"))
            entry["max" if kind == "budget" else "min"] = float(row.get("limit"))

        constraints_data.append(entry)

    document = {
        "id": problem_id.strip(),
        "name": name.strip(),
        "description": description,
        "criteria": criteria_data,
        "alternatives": alternatives_data,
        "constraints": constraints_data,
    }
    return JsonImporter().loads(json.dumps(document))


def criteria_from_frame(criteria: pd.DataFrame) -> List[Criterion]:
    """Critères définis dans le tableau (pour importer un CSV d'alternatives)."""
    result = []
    for _, row in _non_blank_rows(criteria):
        label = _text(row.get("optimization")).lower()
        if label not in OPTIMIZATION_ALIASES:
            raise DataImportError(f"Critère '{_text(row.get('id'))}' : sens d'optimisation inconnu '{label}'.")
        try:
            result.append(
                Criterion(
                    id=_text(row.get("id")),
                    name=_text(row.get("name")),
                    optimization_type=OPTIMIZATION_ALIASES[label],
                    weight=0.0 if _blank(row.get("weight")) else float(row.get("weight")),
                )
            )
        except ValueError as error:
            raise DataImportError(str(error)) from error
    return result


def fingerprint(problem: Problem) -> str:
    """Empreinte du contenu d'un problème (détecte une modification après une résolution)."""
    return hashlib.sha1(json.dumps(problem_to_dict(problem), sort_keys=True).encode("utf-8")).hexdigest()


# --- AHP ---

def saaty_value(label: str) -> float:
    if label not in SAATY_LABELS:
        raise ValueError(f"Valeur de comparaison inconnue : '{label}'.")
    if "/" in label:
        numerator, denominator = label.split("/")
        return int(numerator) / int(denominator)
    return float(label)


def criterion_pairs(problem: Problem) -> List[Tuple[str, str]]:
    return list(combinations([c.id for c in problem.criteria], 2))


def ahp_comparisons(problem: Problem, choices: Dict[Tuple[str, str], str]) -> Dict[Tuple[str, str], float]:
    """Convertit les choix de l'utilisateur (« 3 », « 1/5 »...) en comparaisons AHP ; défaut : 1."""
    return {pair: saaty_value(choices.get(pair, "1")) for pair in criterion_pairs(problem)}


def build_registry(
    n_scenarios: int = 3,
    ahp: Optional[Dict[Tuple[str, str], float]] = None,
    max_consistency_ratio: Optional[float] = 0.1,
) -> MethodRegistry:
    registry = create_default_registry()
    registry.register_solver(LinearProgrammingSolver(n_scenarios=n_scenarios), replace=True)
    if ahp is not None:
        registry.register_weighting(AhpWeighting(ahp, max_consistency_ratio=max_consistency_ratio))
    return registry


# --- tableaux d'affichage ---

def resolution_label(resolution: Resolution) -> str:
    return (
        f"{resolution.id} : {method_label(resolution.weighting_method)} / "
        f"{method_label(resolution.solver_name)} ({STATUS_LABELS.get(resolution.status.value)})"
    )


def weights_frame(problem: Problem, resolution: Resolution) -> pd.DataFrame:
    names = {c.id: c.name for c in problem.criteria}
    return pd.DataFrame(
        [{"Critère": f"{i} : {names.get(i, i)}", "Poids": round(w, 4)} for i, w in resolution.weights.items()]
    )


def scores_frame(problem: Problem, resolution: Resolution) -> pd.DataFrame:
    names = {a.id: a.name for a in problem.alternatives}
    rows = sorted(resolution.scores.items(), key=lambda item: (-item[1], item[0]))
    return pd.DataFrame(
        [{"Rang": rank, "Alternative": f"{i} : {names.get(i, i)}", "Score TOPSIS": round(s, 4)}
         for rank, (i, s) in enumerate(rows, start=1)]
    )


def scenarios_frame(problem: Problem, resolution: Resolution) -> pd.DataFrame:
    names = {a.id: a.name for a in problem.alternatives}
    rows = []
    for scenario in resolution.scenarios:
        row = {
            "Rang": scenario.rank,
            "Scénario": scenario.id,
            "Score": round(scenario.total_score, 4),
            "Alternatives retenues": ", ".join(names.get(i, i) for i in sorted(scenario.alternative_ids)),
        }
        for criterion in problem.criteria:
            row[f"{criterion.id} : {criterion.name}"] = scenario.indicators.get(criterion.id, 0)
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_frame(result: ComparisonResult) -> pd.DataFrame:
    rows = []
    for row in result.rows:
        gap = result.gap_to_best(row)
        rows.append(
            {
                "Résolution": row.resolution_id,
                "Pondération": method_label(row.weighting_method),
                "Solveur": method_label(row.solver_name),
                "Statut": STATUS_LABELS.get(row.status, row.status),
                "Scénarios": row.n_scenarios,
                "Meilleur score": None if row.best_score is None else round(row.best_score, 4),
                "Écart au meilleur (%)": None if gap is None else round(gap * 100, 1),
                "Temps (ms)": round(row.execution_time_ms, 2),
                "Alternatives du meilleur scénario": ", ".join(row.best_alternatives),
                "Erreur": row.error or "",
            }
        )
    return pd.DataFrame(rows)


def sensitivity_frame(result: SensitivityResult) -> pd.DataFrame:
    rows = []
    for row in result.rows:
        rows.append(
            {
                "Critère": row.criterion_id,
                "Variation": f"{row.change}{round(result.variation * 100)} %",
                "Meilleur scénario inchangé": "Oui" if row.same_best else "Non",
                "Similarité": round(row.similarity, 2),
                "Classement inchangé": "Non" if row.ranking_changed else "Oui",
                "Meilleur score": None if row.best_score is None else round(row.best_score, 4),
                "Alternatives": ", ".join(row.best_alternatives),
                "Erreur": row.error or "",
            }
        )
    return pd.DataFrame(rows)
