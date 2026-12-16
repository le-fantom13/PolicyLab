import pytest

from policylab.core.alternative import Alternative
from policylab.core.constraint import BudgetConstraint, ExclusionConstraint
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem


def make_problem(constraints):
    return Problem(
        id="P1",
        name="Test",
        alternatives=[
            Alternative("A1", "Nord", values={"C1": 500}),
            Alternative("A2", "Sud", values={"C1": 300}),
        ],
        criteria=[Criterion("C1", "Coût", OptimizationType.MINIMIZE, 1.0)],
        constraints=constraints,
    )


def test_problem_with_valid_constraints():
    problem = make_problem([
        BudgetConstraint("K1", "Budget", criterion_id="C1", max_budget=600),
        ExclusionConstraint("K2", "Nord/Sud", alternative_ids=["A1", "A2"]),
    ])
    assert len(problem.constraints) == 2


def test_duplicate_constraint_ids():
    with pytest.raises(ValueError, match="uniques"):
        make_problem([
            BudgetConstraint("K1", "B1", criterion_id="C1", max_budget=600),
            BudgetConstraint("K1", "B2", criterion_id="C1", max_budget=700),
        ])


def test_constraint_on_unknown_criterion():
    with pytest.raises(ValueError, match="C9"):
        make_problem([BudgetConstraint("K1", "Budget", criterion_id="C9", max_budget=600)])


def test_constraint_on_unknown_alternative():
    with pytest.raises(ValueError, match="A9"):
        make_problem([ExclusionConstraint("K2", "Excl", alternative_ids=["A1", "A9"])])


def test_problem_is_feasible():
    problem = make_problem([BudgetConstraint("K1", "Budget", criterion_id="C1", max_budget=600)])
    a1, a2 = problem.alternatives
    assert problem.is_feasible([a2])
    assert not problem.is_feasible([a1, a2])
