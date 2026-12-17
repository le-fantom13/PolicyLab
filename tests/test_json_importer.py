import copy
import json

import pytest

from policylab.core.constraint import BudgetConstraint, ExclusionConstraint, ThresholdConstraint
from policylab.core.criterion import OptimizationType
from policylab.data.importer import DataImportError
from policylab.data.json_importer import JsonImporter, problem_to_dict, save_problem_json

VALID = {
    "id": "P1",
    "name": "Test",
    "description": "Un problème",
    "criteria": [
        {"id": "C1", "name": "Coût", "optimization": "minimize", "weight": 0.4},
        {"id": "C2", "name": "Impact", "optimization": "Maximiser", "weight": 0.6},
    ],
    "alternatives": [
        {"id": "A1", "name": "Nord", "values": {"C1": 500, "C2": 80}},
        {"id": "A2", "name": "Sud", "description": "Site sud", "values": {"C1": 300, "C2": 50}},
    ],
    "constraints": [
        {"type": "budget", "id": "K1", "name": "Budget", "criterion": "C1", "max": 600},
        {"type": "threshold", "id": "K2", "name": "Seuil", "criterion": "C2", "min": 60},
        {"type": "exclusion", "id": "K3", "name": "Excl", "alternatives": ["A1", "A2"]},
    ],
}


def loads(data):
    return JsonImporter().loads(json.dumps(data))


def modified(path, value):
    """Copie de VALID où la clé désignée par `path` (liste de clés/indices) reçoit `value`."""
    data = copy.deepcopy(VALID)
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is DELETE:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return data


DELETE = object()


def test_load_valid_problem():
    problem = loads(VALID)

    assert (problem.id, problem.name, problem.description) == ("P1", "Test", "Un problème")
    assert [c.optimization_type for c in problem.criteria] == [
        OptimizationType.MINIMIZE, OptimizationType.MAXIMIZE,
    ]
    assert problem.alternatives[1].description == "Site sud"
    assert [type(c) for c in problem.constraints] == [
        BudgetConstraint, ThresholdConstraint, ExclusionConstraint,
    ]
    assert problem.constraints[0].max_budget == 600


def test_constraints_and_weights_are_optional():
    data = copy.deepcopy(VALID)
    del data["constraints"]
    del data["criteria"][0]["weight"]

    problem = loads(data)

    assert problem.constraints == []
    assert problem.criteria[0].weight == 0.0


def test_load_from_file(tmp_path):
    file = tmp_path / "p.json"
    file.write_text(json.dumps(VALID), encoding="utf-8")

    assert JsonImporter().load(file).id == "P1"


def test_round_trip(tmp_path):
    problem = loads(VALID)
    file = tmp_path / "saved.json"

    save_problem_json(problem, file)
    reloaded = JsonImporter().load(file)

    assert problem_to_dict(reloaded) == problem_to_dict(problem)


def test_save_keeps_accents(tmp_path):
    file = tmp_path / "saved.json"

    save_problem_json(loads(VALID), file)

    assert "Coût" in file.read_text(encoding="utf-8")


def test_example_problem_survives_a_round_trip():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples" / "sante.json"
    problem = JsonImporter().load(path)

    assert problem_to_dict(JsonImporter().loads(json.dumps(problem_to_dict(problem)))) == problem_to_dict(problem)


def test_invalid_json_syntax():
    with pytest.raises(DataImportError, match="JSON invalide"):
        JsonImporter().loads("{ pas du json")


@pytest.mark.parametrize("text", ["[]", "42", '"texte"'])
def test_root_must_be_an_object(text):
    with pytest.raises(DataImportError, match="objet"):
        JsonImporter().loads(text)


@pytest.mark.parametrize(
    "path, value, message",
    [
        (["id"], DELETE, "'id'"),
        (["name"], 5, "type invalide"),
        (["criteria"], DELETE, "'criteria'"),
        (["alternatives"], "oups", "type invalide"),
        (["criteria", 0, "optimization"], "grandir", "optimisation inconnue"),
        (["criteria", 0, "optimization"], DELETE, "critère n°1"),
        (["criteria", 0, "weight"], "lourd", "nombre"),
        (["criteria", 0, "weight"], 3, "poids"),
        (["alternatives", 1, "values"], {"C1": "cher", "C2": 1}, "numérique"),
        (["alternatives", 1, "values"], {"C1": 1}, "C2"),
        (["alternatives", 0, "id"], "A2", "uniques"),
        (["constraints", 0, "type"], "magique", "type inconnu"),
        (["constraints", 0, "max"], DELETE, "'max'"),
        (["constraints", 0, "criterion"], "C9", "C9"),
        (["constraints", 2, "alternatives"], ["A1", "A9"], "A9"),
        (["constraints", 2, "alternatives"], ["A1"], "au moins deux"),
        (["constraints", 1, "min"], True, "nombre"),
    ],
)
def test_invalid_content(path, value, message):
    with pytest.raises(DataImportError, match=message):
        loads(modified(path, value))


def test_errors_from_a_file_mention_its_name(tmp_path):
    file = tmp_path / "mauvais.json"
    file.write_text("{}", encoding="utf-8")

    with pytest.raises(DataImportError, match="mauvais.json"):
        JsonImporter().load(file)


def test_save_rejects_unknown_constraint_type(tmp_path):
    from policylab.core.constraint import Constraint

    class Custom(Constraint):
        def is_satisfied_by(self, selected):
            return True

    problem = loads(VALID)
    problem.constraints.append(Custom("K9", "Spéciale"))

    with pytest.raises(ValueError, match="K9"):
        save_problem_json(problem, tmp_path / "x.json")