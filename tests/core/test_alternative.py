import pytest

from policylab.core.alternative import Alternative


def test_create_alternative():
    alternative = Alternative(
        id="A1",
        name="Centre de santé Nord",
        description="Construction d'un centre de santé",
        values={
            "cout": 500000,
            "impact": 85,
            "couverture": 70
        }
    )

    assert alternative.id == "A1"
    assert alternative.name == "Centre de santé Nord"
    assert alternative.values["cout"] == 500000


def test_alternative_without_id():
    with pytest.raises(ValueError, match="identifiant"):
        Alternative(
            id="",
            name="Centre de santé Nord"
        )


def test_alternative_without_name():
    with pytest.raises(ValueError, match="nom"):
        Alternative(
            id="A1",
            name=""
        )


def test_alternative_with_invalid_value():
    with pytest.raises(ValueError, match="cout"):
        Alternative(
            id="A1",
            name="Centre de santé Nord",
            values={"cout": "cher"}
        )


@pytest.mark.parametrize("id_, name", [("   ", "Site"), ("A1", "   ")])
def test_alternative_with_blank_id_or_name(id_, name):
    with pytest.raises(ValueError):
        Alternative(id=id_, name=name)


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), float("-inf")])
def test_alternative_rejects_bool_nan_and_infinite(value):
    with pytest.raises(ValueError, match="cout"):
        Alternative(id="A1", name="Site", values={"cout": value})


def test_alternative_accepts_int_float_and_negative():
    alternative = Alternative(id="A1", name="Site", values={"a": 3, "b": 2.5, "c": -1})
    assert alternative.values == {"a": 3, "b": 2.5, "c": -1}
