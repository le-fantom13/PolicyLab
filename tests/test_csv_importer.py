import pytest

from policylab.core.constraint import BudgetConstraint
from policylab.core.criterion import Criterion, OptimizationType
from policylab.data.csv_importer import CsvImporter
from policylab.data.importer import DataImportError


def make_importer(**kwargs):
    criteria = [
        Criterion("C1", "Coût", OptimizationType.MINIMIZE, 0.4),
        Criterion("C2", "Impact", OptimizationType.MAXIMIZE, 0.6),
    ]
    return CsvImporter(criteria, **kwargs)


def test_load_comma_separated():
    problem = make_importer().loads("id,name,C1,C2\nA1,Nord,500,80\nA2,Sud,300,50\n")

    assert [a.id for a in problem.alternatives] == ["A1", "A2"]
    assert problem.alternatives[0].values == {"C1": 500, "C2": 80}
    assert problem.alternatives[0].name == "Nord"
    assert len(problem.criteria) == 2


def test_load_semicolon_with_decimal_commas():
    problem = make_importer().loads("id;name;C1;C2\nA1;Nord;500,5;80,25\n")

    assert problem.alternatives[0].values == {"C1": 500.5, "C2": 80.25}


def test_load_tab_separated():
    problem = make_importer().loads("id\tname\tC1\tC2\nA1\tNord\t500\t80\n")

    assert problem.alternatives[0].values["C1"] == 500


def test_description_column_and_case_insensitive_fixed_columns():
    problem = make_importer().loads("ID,Name,Description,C1,C2\nA1,Nord,Site nord,500,80\n")

    assert problem.alternatives[0].description == "Site nord"


def test_bom_blank_lines_and_spaces_are_tolerated():
    text = "\ufeffid , name , C1 , C2\n\nA1 , Nord , 500 , 80\n,,,\n"

    problem = make_importer().loads(text)

    assert len(problem.alternatives) == 1


def test_problem_metadata_and_constraints_are_used():
    importer = make_importer(
        problem_id="P9",
        name="Mon problème",
        constraints=[BudgetConstraint("K1", "Budget", "C1", 600)],
    )

    problem = importer.loads("id,name,C1,C2\nA1,Nord,500,80\n")

    assert (problem.id, problem.name) == ("P9", "Mon problème")
    assert len(problem.constraints) == 1


def test_importer_does_not_share_criteria_between_problems():
    importer = make_importer()

    first = importer.loads("id,name,C1,C2\nA1,Nord,500,80\n")
    first.criteria[0].weight = 0.9
    second = importer.loads("id,name,C1,C2\nA1,Nord,500,80\n")

    assert second.criteria[0].weight == 0.4


def test_load_from_file(tmp_path):
    file = tmp_path / "alts.csv"
    file.write_text("id,name,C1,C2\nA1,Nord,500,80\n", encoding="utf-8")

    assert make_importer().load(file).alternatives[0].id == "A1"
    assert make_importer().load(str(file)).alternatives[0].id == "A1"


def test_missing_file():
    with pytest.raises(DataImportError, match="introuvable"):
        make_importer().load("n_existe_pas.csv")


def test_non_utf8_file(tmp_path):
    file = tmp_path / "alts.csv"
    file.write_bytes("id,name,C1,C2\nA1,Nôrd,1,2\n".encode("latin-1"))

    with pytest.raises(DataImportError, match="UTF-8"):
        make_importer().load(file)


def test_errors_from_a_file_mention_its_name(tmp_path):
    file = tmp_path / "alts.csv"
    file.write_text("id,name,C1,C2\nA1,Nord,abc,80\n", encoding="utf-8")

    with pytest.raises(DataImportError, match="alts.csv"):
        make_importer().load(file)


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "vide"),
        ("   \n\n", "vide"),
        ("name,C1,C2\nNord,1,2\n", "'id'"),
        ("id,C1,C2\nA1,1,2\n", "'name'"),
        ("id,name,C1\nA1,Nord,1\n", "C2"),                    # critère manquant
        ("id,name,C1,C2,C3\nA1,Nord,1,2,3\n", "C3"),          # colonne inconnue
        ("id,name,C1,C1,C2\nA1,Nord,1,1,2\n", "double"),
        ("id,name,,C2\nA1,Nord,1,2\n", "sans nom"),
        ("id,name,C1,C2\nA1,Nord,1\n", "ligne 2"),            # colonnes en moins
        ("id,name,C1,C2\nA1,Nord,,80\n", "manquante"),
        ("id,name,C1,C2\nA1,Nord,cher,80\n", "n'est pas un nombre"),
        ("id,name,C1,C2\nA1,Nord,nan,80\n", "non finie"),
        ("id,name,C1,C2\n,Nord,1,2\n", "identifiant"),
        ("id,name,C1,C2\nA1,Nord,1,2\nA1,Sud,3,4\n", "uniques"),
        ("id,name,C1,C2\n", "au moins une alternative"),
    ],
)
def test_invalid_files(text, message):
    with pytest.raises(DataImportError, match=message):
        make_importer().loads(text)


def test_error_reports_the_right_line():
    text = "id,name,C1,C2\nA1,Nord,1,2\nA2,Sud,x,4\n"

    with pytest.raises(DataImportError, match="ligne 3"):
        make_importer().loads(text)


def test_importer_requires_criteria():
    with pytest.raises(ValueError, match="critère"):
        CsvImporter([])


def test_invalid_delimiter():
    with pytest.raises(ValueError, match="séparateur"):
        make_importer(delimiter="|")