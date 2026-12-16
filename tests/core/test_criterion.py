import pytest

from policylab.core.criterion import Criterion, OptimizationType


def test_create_criterion():
    criterion = Criterion(
        id="C1",
        name="Impact social",
        optimization_type=OptimizationType.MAXIMIZE,
        weight=0.4
    )

    assert criterion.id == "C1"
    assert criterion.name == "Impact social"
    assert criterion.optimization_type == OptimizationType.MAXIMIZE
    assert criterion.weight == 0.4


def test_default_weight():
    criterion = Criterion(
        id="C1",
        name="Coût",
        optimization_type=OptimizationType.MINIMIZE
    )

    assert criterion.weight == 0.0


def test_invalid_weight():
    with pytest.raises(ValueError, match="poids"):
        Criterion(
            id="C1",
            name="Coût",
            optimization_type=OptimizationType.MINIMIZE,
            weight=1.5
        )


def test_negative_weight():
    with pytest.raises(ValueError, match="poids"):
        Criterion(
            id="C1",
            name="Coût",
            optimization_type=OptimizationType.MINIMIZE,
            weight=-0.2
        )


def test_nan_weight():
    with pytest.raises(ValueError, match="poids"):
        Criterion(
            id="C1",
            name="Coût",
            optimization_type=OptimizationType.MINIMIZE,
            weight=float("nan")
        )


@pytest.mark.parametrize("weight", [0, 1])
def test_weight_bounds_are_accepted(weight):
    criterion = Criterion("C1", "Coût", OptimizationType.MINIMIZE, weight)
    assert criterion.weight == weight


def test_empty_id():
    with pytest.raises(ValueError, match="identifiant"):
        Criterion(
            id="",
            name="Coût",
            optimization_type=OptimizationType.MINIMIZE
        )


def test_empty_name():
    with pytest.raises(ValueError, match="nom"):
        Criterion(
            id="C1",
            name="",
            optimization_type=OptimizationType.MINIMIZE
        )
