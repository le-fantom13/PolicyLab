import pytest

from policylab.core.alternative import Alternative
from policylab.core.constraint import (
    BudgetConstraint,
    Constraint,
    ExclusionConstraint,
    ThresholdConstraint,
)


@pytest.fixture
def alternatives():
    return [
        Alternative("A1", "Site Nord", values={"cout": 500, "impact": 80}),
        Alternative("A2", "Site Sud", values={"cout": 300, "impact": 50}),
        Alternative("A3", "Site Est", values={"cout": 200, "impact": 30}),
    ]


def test_constraint_is_abstract():
    with pytest.raises(TypeError):
        Constraint(id="K1", name="Abstraite")


@pytest.mark.parametrize("id_, name", [("", "Budget"), ("K1", ""), ("  ", "Budget")])
def test_constraint_requires_id_and_name(id_, name):
    with pytest.raises(ValueError):
        BudgetConstraint(id=id_, name=name, criterion_id="cout", max_budget=100)


# --- Budget ---

def test_budget_satisfied(alternatives):
    c = BudgetConstraint("K1", "Budget", criterion_id="cout", max_budget=800)
    assert c.is_satisfied_by([alternatives[0], alternatives[1]])


def test_budget_exactly_at_limit(alternatives):
    c = BudgetConstraint("K1", "Budget", criterion_id="cout", max_budget=500)
    assert c.is_satisfied_by([alternatives[1], alternatives[2]])


def test_budget_exceeded(alternatives):
    c = BudgetConstraint("K1", "Budget", criterion_id="cout", max_budget=700)
    assert not c.is_satisfied_by([alternatives[0], alternatives[1]])


def test_budget_empty_selection(alternatives):
    c = BudgetConstraint("K1", "Budget", criterion_id="cout", max_budget=0)
    assert c.is_satisfied_by([])


def test_budget_missing_value():
    c = BudgetConstraint("K1", "Budget", criterion_id="cout", max_budget=100)
    with pytest.raises(ValueError, match="A9"):
        c.is_satisfied_by([Alternative("A9", "Sans coût")])


@pytest.mark.parametrize("budget", [-1, float("inf"), float("nan")])
def test_budget_invalid_amount(budget):
    with pytest.raises(ValueError):
        BudgetConstraint("K1", "Budget", criterion_id="cout", max_budget=budget)


def test_budget_requires_criterion():
    with pytest.raises(ValueError):
        BudgetConstraint("K1", "Budget", criterion_id="", max_budget=100)


# --- Seuil ---

def test_threshold_satisfied(alternatives):
    c = ThresholdConstraint("K2", "Impact min", criterion_id="impact", min_value=100)
    assert c.is_satisfied_by([alternatives[0], alternatives[1]])


def test_threshold_not_reached(alternatives):
    c = ThresholdConstraint("K2", "Impact min", criterion_id="impact", min_value=100)
    assert not c.is_satisfied_by([alternatives[2]])


def test_threshold_empty_selection_fails(alternatives):
    c = ThresholdConstraint("K2", "Impact min", criterion_id="impact", min_value=1)
    assert not c.is_satisfied_by([])


# --- Exclusion ---

def test_exclusion_satisfied(alternatives):
    c = ExclusionConstraint("K3", "Nord/Sud", alternative_ids=["A1", "A2"])
    assert c.is_satisfied_by([alternatives[0], alternatives[2]])


def test_exclusion_violated(alternatives):
    c = ExclusionConstraint("K3", "Nord/Sud", alternative_ids=["A1", "A2"])
    assert not c.is_satisfied_by([alternatives[0], alternatives[1]])


def test_exclusion_needs_two_alternatives():
    with pytest.raises(ValueError):
        ExclusionConstraint("K3", "Seule", alternative_ids=["A1"])


def test_exclusion_rejects_duplicates():
    with pytest.raises(ValueError):
        ExclusionConstraint("K3", "Doublon", alternative_ids=["A1", "A1"])


# --- Monotonie ---

def test_monotony_flags():
    assert BudgetConstraint("K1", "B", criterion_id="cout", max_budget=1).is_monotone
    assert ExclusionConstraint("K3", "E", alternative_ids=["A1", "A2"]).is_monotone
    assert not ThresholdConstraint("K2", "T", criterion_id="impact", min_value=1).is_monotone
