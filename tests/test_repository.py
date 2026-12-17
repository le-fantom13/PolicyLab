import pytest

from policylab.data.repository import SQLiteRepository
from policylab.core.problem import Problem
from policylab.core.alternative import Alternative
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.resolution import Resolution, ResolutionStatus
from policylab.core.scenario import Scenario


@pytest.fixture
def repository(tmp_path):
    return SQLiteRepository(tmp_path / "test.db")


@pytest.fixture
def problem():
    criterion = Criterion(
        id="C1",
        name="Impact social",
        optimization_type=OptimizationType.MAXIMIZE,
        weight=1.0
    )

    alternative = Alternative(
        id="A1",
        name="Site Nord",
        values={"C1": 80}
    )

    return Problem(
        id="P1",
        name="Implantation de centres",
        criteria=[criterion],
        alternatives=[alternative]
    )


def test_save_and_get_problem(repository, problem):
    repository.save_problem(problem)

    loaded = repository.get_problem("P1")

    assert loaded is not None
    assert loaded.name == problem.name
    assert loaded.alternatives[0].values == {"C1": 80}


def test_list_problems(repository, problem):
    repository.save_problem(problem)

    problems = repository.list_problems()

    assert len(problems) == 1
    assert problems[0]["id"] == "P1"


def test_delete_problem(repository, problem):
    repository.save_problem(problem)

    assert repository.delete_problem("P1") is True
    assert repository.get_problem("P1") is None


def test_get_unknown_problem(repository):
    assert repository.get_problem("UNKNOWN") is None


def test_update_problem(repository, problem):
    repository.save_problem(problem)

    problem.name = "Nouvelle étude"
    repository.save_problem(problem)

    loaded = repository.get_problem("P1")

    assert loaded.name == "Nouvelle étude"
    assert len(repository.list_problems()) == 1


def test_save_and_get_resolution(repository, problem):
    repository.save_problem(problem)

    scenario = Scenario(
        id="S1",
        selected=[problem.alternatives[0]],
        total_score=0.85,
        rank=1,
        indicators={"C1": 80}
    )

    resolution = Resolution(
        id="R1",
        problem_id="P1",
        weighting_method="Manual",
        scoring_method="TOPSIS",
        solver_name="Greedy",
        weights={"C1": 1.0},
        scores={"A1": 0.85},
        status=ResolutionStatus.COMPLETED,
        scenarios=[scenario]
    )

    repository.save_resolution(resolution)

    loaded = repository.get_resolutions("P1")

    assert len(loaded) == 1
    assert loaded[0].id == "R1"
    assert loaded[0].is_completed
    assert loaded[0].scenarios[0].alternative_ids == ["A1"]


def test_delete_problem_deletes_resolutions(repository, problem):
    repository.save_problem(problem)

    resolution = Resolution(
        id="R1",
        problem_id="P1",
        weighting_method="Manual",
        scoring_method="TOPSIS",
        solver_name="Greedy"
    )

    repository.save_resolution(resolution)
    repository.delete_problem("P1")

    assert repository.get_resolutions("P1") == []
