import pytest

from policylab.core.problem import Problem
from policylab.core.alternative import Alternative
from policylab.core.criterion import Criterion, OptimizationType


def test_create_problem():
    problem = Problem(
        id="P1",
        name="Implantation de centres de santé",
        description="Étude des sites potentiels",
    )

    assert problem.id == "P1"
    assert problem.name == "Implantation de centres de santé"
    assert problem.alternatives == []
    assert problem.criteria == []


def test_problem_without_id_or_name():
    with pytest.raises(ValueError, match="identifiant"):
        Problem(id="", name="Test")

    with pytest.raises(ValueError, match="nom"):
        Problem(id="P1", name="")


def test_problem_with_alternatives_and_criteria():
    alternative = Alternative(id="A1", name="Site Nord")
    criterion = Criterion(
        id="C1",
        name="Impact social",
        optimization_type=OptimizationType.MAXIMIZE,
        weight=1.0,
    )

    problem = Problem(
        id="P1",
        name="Implantation de centres",
        alternatives=[alternative],
        criteria=[criterion],
    )

    assert len(problem.alternatives) == 1
    assert len(problem.criteria) == 1


def test_duplicate_alternative_ids():
    alternatives = [
        Alternative(id="A1", name="Site Nord"),
        Alternative(id="A1", name="Site Sud"),
    ]

    with pytest.raises(ValueError, match="alternatives"):
        Problem(id="P1", name="Test", alternatives=alternatives)


def test_duplicate_criterion_ids():
    criteria = [
        Criterion("C1", "Coût", OptimizationType.MINIMIZE, 0.5),
        Criterion("C1", "Impact", OptimizationType.MAXIMIZE, 0.5),
    ]

    with pytest.raises(ValueError, match="critères"):
        Problem(id="P1", name="Test", criteria=criteria)


def test_valid_weights():
    criteria = [
        Criterion("C1", "Coût", OptimizationType.MINIMIZE, 0.4),
        Criterion("C2", "Impact", OptimizationType.MAXIMIZE, 0.6),
    ]

    problem = Problem(id="P1", name="Test", criteria=criteria)

    problem.validate_weights()


def test_invalid_weights():
    criteria = [
        Criterion("C1", "Coût", OptimizationType.MINIMIZE, 0.3),
        Criterion("C2", "Impact", OptimizationType.MAXIMIZE, 0.5),
    ]

    problem = Problem(id="P1", name="Test", criteria=criteria)

    with pytest.raises(ValueError, match="égale à 1"):
        problem.validate_weights()


def test_weights_without_criteria():
    problem = Problem(id="P1", name="Test")

    with pytest.raises(ValueError, match="au moins un critère"):
        problem.validate_weights()


def test_weights_tolerate_rounding():
    criteria = [
        Criterion("C1", "A", OptimizationType.MAXIMIZE, 0.333333),
        Criterion("C2", "B", OptimizationType.MAXIMIZE, 0.333333),
        Criterion("C3", "C", OptimizationType.MAXIMIZE, 0.333334),
    ]

    Problem(id="P1", name="Test", criteria=criteria).validate_weights()


# --- validate_values et validate ---

def make_valid_problem():
    return Problem(
        id="P1",
        name="Test",
        alternatives=[
            Alternative("A1", "Nord", values={"C1": 500, "C2": 80}),
            Alternative("A2", "Sud", values={"C1": 300, "C2": 50}),
        ],
        criteria=[
            Criterion("C1", "Coût", OptimizationType.MINIMIZE, 0.4),
            Criterion("C2", "Impact", OptimizationType.MAXIMIZE, 0.6),
        ],
    )


def test_validate_valid_problem():
    make_valid_problem().validate(check_weights=True)


def test_validate_values_missing_criterion():
    problem = make_valid_problem()
    del problem.alternatives[1].values["C2"]

    with pytest.raises(ValueError, match="A2"):
        problem.validate_values()


def test_validate_values_unknown_criterion():
    problem = make_valid_problem()
    problem.alternatives[0].values["C9"] = 1

    with pytest.raises(ValueError, match="C9"):
        problem.validate_values()


def test_validate_detects_alternative_added_after_creation():
    problem = make_valid_problem()
    problem.alternatives.append(Alternative("A1", "Doublon", values={"C1": 1, "C2": 1}))

    with pytest.raises(ValueError, match="uniques"):
        problem.validate()


def test_validate_detects_weight_changed_after_creation():
    problem = make_valid_problem()
    problem.criteria[0].weight = 5

    with pytest.raises(ValueError, match="C1"):
        problem.validate()


def test_validate_requires_alternatives_and_criteria():
    with pytest.raises(ValueError, match="alternative"):
        Problem(id="P1", name="Vide").validate()

    problem = Problem(id="P1", name="Test", alternatives=[Alternative("A1", "Nord")])
    with pytest.raises(ValueError, match="critère"):
        problem.validate()


def test_validate_checks_weights_only_on_request():
    problem = make_valid_problem()
    problem.criteria[0].weight = 0.1  # somme = 0.7

    problem.validate()
    with pytest.raises(ValueError, match="égale à 1"):
        problem.validate(check_weights=True)
