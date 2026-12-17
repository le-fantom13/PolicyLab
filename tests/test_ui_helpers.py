import math
from pathlib import Path

import pandas as pd
import pytest

from policylab.core.criterion import OptimizationType
from policylab.core.resolution import ResolutionStatus
from policylab.data.importer import DataImportError
from policylab.data.json_importer import JsonImporter, problem_to_dict
from policylab.evaluation.comparator import ScenarioComparator
from policylab.evaluation.sensitivity import SensitivityAnalyzer
from policylab.methods.scoring.topsis import TopsisScoring
from policylab.methods.solvers.greedy import GreedySolver
from policylab.service.decision_service import DecisionService
from policylab.ui import helpers

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sante.json"


@pytest.fixture
def problem():
    return JsonImporter().load(EXAMPLE)


def rebuild(problem, criteria=None, alternatives=None, constraints=None, **meta):
    c, a, k = helpers.problem_to_frames(problem)
    return helpers.build_problem(
        meta.get("problem_id", problem.id),
        meta.get("name", problem.name),
        meta.get("description", problem.description),
        c if criteria is None else criteria,
        a if alternatives is None else alternatives,
        k if constraints is None else constraints,
    )


def test_frames_have_expected_shape(problem):
    criteria, alternatives, constraints = helpers.problem_to_frames(problem)

    assert list(criteria.columns) == helpers.CRITERIA_COLUMNS
    assert list(alternatives.columns) == ["id", "name", "description", "C1", "C2", "C3", "C4"]
    assert list(constraints.columns) == helpers.CONSTRAINT_COLUMNS
    assert (len(criteria), len(alternatives), len(constraints)) == (4, 12, 3)
    assert set(constraints["type"]) == {"Budget", "Seuil", "Exclusion"}
    assert set(criteria["optimization"]) == {"Maximiser", "Minimiser"}


def test_round_trip_through_frames(problem):
    assert problem_to_dict(rebuild(problem)) == problem_to_dict(problem)


def test_blank_rows_are_ignored(problem):
    criteria, alternatives, constraints = helpers.problem_to_frames(problem)
    alternatives.loc[len(alternatives)] = [""] * 3 + [math.nan] * 4
    criteria.loc[len(criteria)] = ["", "", "", math.nan]
    constraints.loc[len(constraints)] = ["", "", "", "", math.nan, ""]

    assert problem_to_dict(rebuild(problem, criteria, alternatives, constraints)) == problem_to_dict(problem)


def test_missing_weight_defaults_to_zero(problem):
    criteria, _, _ = helpers.problem_to_frames(problem)
    criteria.loc[0, "weight"] = math.nan

    assert rebuild(problem, criteria=criteria).criteria[0].weight == 0.0


def test_missing_value_is_reported_with_its_row(problem):
    _, alternatives, _ = helpers.problem_to_frames(problem)
    alternatives.loc[2, "C2"] = math.nan

    with pytest.raises(DataImportError, match=r"n°3.*S03.*C2"):
        rebuild(problem, alternatives=alternatives)


def test_non_numeric_value_is_reported(problem):
    _, alternatives, _ = helpers.problem_to_frames(problem)
    alternatives["C1"] = alternatives["C1"].astype(object)
    alternatives.loc[0, "C1"] = "cher"

    with pytest.raises(DataImportError, match="pas un nombre"):
        rebuild(problem, alternatives=alternatives)


def test_unknown_constraint_type(problem):
    _, _, constraints = helpers.problem_to_frames(problem)
    constraints.loc[0, "type"] = "Magique"

    with pytest.raises(DataImportError, match="type inconnu"):
        rebuild(problem, constraints=constraints)


def test_constraint_without_limit(problem):
    _, _, constraints = helpers.problem_to_frames(problem)
    constraints.loc[0, "limit"] = math.nan

    with pytest.raises(DataImportError, match="limite"):
        rebuild(problem, constraints=constraints)


def test_exclusion_accepts_commas_and_semicolons(problem):
    _, _, constraints = helpers.problem_to_frames(problem)
    constraints.loc[2, "alternatives"] = "S03 ; S04"

    assert rebuild(problem, constraints=constraints).constraints[2].alternative_ids == ["S03", "S04"]


def test_domain_errors_are_surfaced(problem):
    _, _, constraints = helpers.problem_to_frames(problem)
    constraints.loc[0, "criterion"] = "C9"

    with pytest.raises(DataImportError, match="C9"):
        rebuild(problem, constraints=constraints)


def test_empty_problem_is_rejected():
    criteria, alternatives, constraints = helpers.empty_frames()

    with pytest.raises(DataImportError):
        helpers.build_problem("P1", "Vide", "", criteria, alternatives, constraints)


def test_id_and_name_are_trimmed_and_required(problem):
    assert rebuild(problem, problem_id=" P9 ", name=" Mon nom ").id == "P9"

    with pytest.raises(DataImportError, match="identifiant"):
        rebuild(problem, problem_id="  ")


def test_mismatched_alternative_columns(problem):
    criteria, alternatives, _ = helpers.problem_to_frames(problem)
    criteria.loc[len(criteria)] = ["C5", "Nouveau", "Maximiser", 0.1]

    with pytest.raises(DataImportError, match="Appliquer les critères"):
        rebuild(problem, criteria=criteria)


def test_reshape_alternatives_keeps_values_and_adds_columns(problem):
    _, alternatives, _ = helpers.problem_to_frames(problem)

    reshaped = helpers.reshape_alternatives(alternatives, ["C1", "C2", "C5"])

    assert list(reshaped.columns) == ["id", "name", "description", "C1", "C2", "C5"]
    assert reshaped["C1"].tolist() == alternatives["C1"].tolist()
    assert reshaped["C5"].isna().all()


def test_fingerprint_detects_changes(problem):
    first = helpers.fingerprint(problem)

    assert helpers.fingerprint(JsonImporter().load(EXAMPLE)) == first
    problem.alternatives[0].values["C1"] += 1
    assert helpers.fingerprint(problem) != first


# --- AHP ---

@pytest.mark.parametrize("label, value", [("1", 1.0), ("9", 9.0), ("1/3", 1 / 3), ("1/9", 1 / 9), ("5", 5.0)])
def test_saaty_values(label, value):
    assert helpers.saaty_value(label) == pytest.approx(value)


def test_unknown_saaty_label():
    with pytest.raises(ValueError, match="inconnue"):
        helpers.saaty_value("10")


def test_ahp_comparisons_default_to_one(problem):
    pairs = helpers.criterion_pairs(problem)
    comparisons = helpers.ahp_comparisons(problem, {pairs[0]: "3"})

    assert len(pairs) == 6
    assert comparisons[pairs[0]] == 3
    assert all(v == 1 for p, v in comparisons.items() if p != pairs[0])


def test_build_registry_uses_requested_number_of_scenarios(problem):
    registry = helpers.build_registry(n_scenarios=2, ahp=helpers.ahp_comparisons(problem, {}))

    assert registry.get_solver("linear_programming").n_scenarios == 2
    assert "ahp" in registry.available()["weighting"]
    assert "ahp" not in helpers.build_registry().available()["weighting"]


# --- tableaux d'affichage ---

@pytest.fixture
def resolutions(problem):
    registry = helpers.build_registry()
    service = DecisionService()
    done = [
        service.run(problem, registry.get_weighting("manual"), registry.get_scoring("topsis"), registry.get_solver(s))
        for s in ("greedy", "linear_programming")
    ]
    problem.constraints[0].max_budget = 1  # rend la résolution suivante impossible
    done.append(
        service.run(problem, registry.get_weighting("manual"), registry.get_scoring("topsis"), registry.get_solver("greedy"))
    )
    return done


def test_display_frames(problem, resolutions):
    good, _, failed = resolutions

    assert helpers.resolution_label(good).startswith("R1 : Manuelle / Glouton")
    assert failed.status == ResolutionStatus.FAILED
    assert "Échouée" in helpers.resolution_label(failed)

    weights = helpers.weights_frame(problem, good)
    assert weights["Poids"].sum() == pytest.approx(1.0, abs=1e-3)

    scores = helpers.scores_frame(problem, good)
    assert len(scores) == 12 and scores["Rang"].tolist() == list(range(1, 13))
    assert scores["Score TOPSIS"].is_monotonic_decreasing

    scenarios = helpers.scenarios_frame(problem, good)
    assert scenarios.loc[0, "Rang"] == 1
    assert "C1 : Coût (millions)" in scenarios.columns


def test_comparison_frame_marks_failures_and_gaps(problem, resolutions):
    frame = helpers.comparison_frame(ScenarioComparator().compare(resolutions))

    assert frame["Statut"].tolist() == ["Terminée", "Terminée", "Échouée"]
    assert frame["Écart au meilleur (%)"].iloc[1] == 0
    assert frame["Écart au meilleur (%)"].iloc[0] > 0
    assert pd.isna(frame["Meilleur score"].iloc[2]) and frame["Erreur"].iloc[2]


def test_sensitivity_frame(problem):
    result = SensitivityAnalyzer().analyze(
        problem, {c.id: c.weight for c in problem.criteria}, TopsisScoring(), GreedySolver(), 0.2
    )

    frame = helpers.sensitivity_frame(result)

    assert len(frame) == 8
    assert set(frame["Variation"]) == {"+20 %", "-20 %"}
    assert set(frame["Meilleur scénario inchangé"]) <= {"Oui", "Non"}
