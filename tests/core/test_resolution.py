import pytest

from policylab.core.alternative import Alternative
from policylab.core.resolution import Resolution, ResolutionStatus
from policylab.core.scenario import Scenario


def make_resolution(**overrides):
    data = dict(
        id="R1",
        problem_id="P1",
        weighting_method="manual",
        scoring_method="topsis",
        solver_name="greedy",
    )
    data.update(overrides)
    return Resolution(**data)


def make_scenarios():
    a = Alternative("A1", "Nord")
    return [
        Scenario("S1", selected=[a], total_score=0.9, rank=1),
        Scenario("S2", total_score=0.4, rank=2),
    ]


def test_create_resolution():
    resolution = make_resolution(parameters={"n_scenarios": "2"})

    assert resolution.id == "R1"
    assert resolution.problem_id == "P1"
    assert resolution.status == ResolutionStatus.RUNNING
    assert resolution.parameters == {"n_scenarios": "2"}
    assert resolution.scenarios == []
    assert resolution.error is None
    assert resolution.executed_at is not None
    assert not resolution.is_completed


@pytest.mark.parametrize(
    "field_name",
    ["id", "problem_id", "weighting_method", "scoring_method", "solver_name"],
)
def test_required_text_fields(field_name):
    with pytest.raises(ValueError):
        make_resolution(**{field_name: "  "})


@pytest.mark.parametrize("duration", [-1, float("nan"), float("inf")])
def test_invalid_duration(duration):
    with pytest.raises(ValueError, match="durée"):
        make_resolution(execution_time_ms=duration)


def test_mark_completed():
    resolution = make_resolution()

    resolution.mark_completed(make_scenarios(), execution_time_ms=12.5)

    assert resolution.status == ResolutionStatus.COMPLETED
    assert resolution.is_completed
    assert len(resolution.scenarios) == 2
    assert resolution.execution_time_ms == 12.5


def test_mark_completed_requires_scenarios():
    with pytest.raises(ValueError, match="au moins un scénario"):
        make_resolution().mark_completed([], execution_time_ms=1)


def test_mark_failed():
    resolution = make_resolution()

    resolution.mark_failed("Aucun scénario réalisable.", execution_time_ms=3)

    assert resolution.status == ResolutionStatus.FAILED
    assert resolution.error == "Aucun scénario réalisable."
    assert resolution.execution_time_ms == 3
    assert not resolution.is_completed


def test_mark_failed_requires_reason():
    with pytest.raises(ValueError, match="motif"):
        make_resolution().mark_failed("  ", execution_time_ms=1)


def test_finished_resolution_cannot_be_modified():
    completed = make_resolution()
    completed.mark_completed(make_scenarios(), 1)

    with pytest.raises(ValueError, match="terminée"):
        completed.mark_failed("trop tard", 1)
    with pytest.raises(ValueError, match="terminée"):
        completed.mark_completed(make_scenarios(), 1)

    failed = make_resolution()
    failed.mark_failed("erreur", 1)

    with pytest.raises(ValueError, match="terminée"):
        failed.mark_completed(make_scenarios(), 1)


def test_best_scenario():
    resolution = make_resolution()
    assert resolution.get_best_scenario() is None

    resolution.mark_completed(make_scenarios(), 1)

    assert resolution.get_best_scenario().id == "S1"