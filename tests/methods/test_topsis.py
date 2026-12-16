import random

import pytest

from policylab.core.alternative import Alternative
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.methods.scoring.topsis import TopsisScoring

MAX = OptimizationType.MAXIMIZE
MIN = OptimizationType.MINIMIZE


def make_problem(rows, directions):
    """rows : {id alternative: [valeurs]} ; directions : liste de MAX/MIN, un par critère."""
    criteria = [
        Criterion(f"C{j + 1}", f"Critère {j + 1}", direction)
        for j, direction in enumerate(directions)
    ]
    alternatives = [
        Alternative(alt_id, f"Alt {alt_id}", values={c.id: v for c, v in zip(criteria, values)})
        for alt_id, values in rows.items()
    ]
    return Problem(id="P1", name="Test", alternatives=alternatives, criteria=criteria)


def equal_weights(problem):
    return {c.id: 1 / len(problem.criteria) for c in problem.criteria}


def test_name():
    assert TopsisScoring().get_name() == "topsis"


def test_known_example():
    # Calcul fait à la main : A = 0.5659, B = 0.4341
    problem = make_problem({"A": [4, 3], "B": [2, 5]}, [MAX, MAX])

    scores = TopsisScoring().score(problem, {"C1": 0.5, "C2": 0.5})

    assert scores["A"] == pytest.approx(0.5659, abs=1e-3)
    assert scores["B"] == pytest.approx(0.4341, abs=1e-3)


def test_returns_a_score_for_every_alternative():
    problem = make_problem({"A": [1, 2], "B": [3, 4], "C": [5, 6]}, [MAX, MAX])

    scores = TopsisScoring().score(problem, equal_weights(problem))

    assert set(scores) == {"A", "B", "C"}


def test_dominant_alternative_gets_one_and_dominated_zero():
    problem = make_problem({"A": [10, 10], "B": [1, 1]}, [MAX, MAX])

    scores = TopsisScoring().score(problem, equal_weights(problem))

    assert scores["A"] == pytest.approx(1.0)
    assert scores["B"] == pytest.approx(0.0)


def test_minimize_criterion_prefers_lower_values():
    problem = make_problem({"A": [100], "B": [200]}, [MIN])

    scores = TopsisScoring().score(problem, {"C1": 1.0})

    assert scores["A"] == pytest.approx(1.0)
    assert scores["B"] == pytest.approx(0.0)


def test_mixed_directions():
    # A : cher mais très efficace ; B : bon marché mais peu efficace ; C : mauvais partout
    problem = make_problem(
        {"A": [500, 90], "B": [200, 40], "C": [600, 30]}, [MIN, MAX]
    )

    scores = TopsisScoring().score(problem, {"C1": 0.5, "C2": 0.5})

    assert scores["C"] < scores["A"]
    assert scores["C"] < scores["B"]


def test_weights_change_the_ranking():
    problem = make_problem({"A": [10, 1], "B": [1, 10]}, [MAX, MAX])
    method = TopsisScoring()

    favors_first = method.score(problem, {"C1": 0.9, "C2": 0.1})
    favors_second = method.score(problem, {"C1": 0.1, "C2": 0.9})

    assert favors_first["A"] > favors_first["B"]
    assert favors_second["B"] > favors_second["A"]


def test_scores_are_invariant_to_weight_scaling():
    problem = make_problem({"A": [4, 3], "B": [2, 5], "C": [3, 3]}, [MAX, MAX])
    method = TopsisScoring()

    normal = method.score(problem, {"C1": 0.4, "C2": 0.6})
    scaled = method.score(problem, {"C1": 4, "C2": 6})

    for alt_id in normal:
        assert scaled[alt_id] == pytest.approx(normal[alt_id])


def test_scores_stay_between_zero_and_one():
    rng = random.Random(42)
    for _ in range(20):
        rows = {f"A{i}": [rng.uniform(1, 100) for _ in range(4)] for i in range(8)}
        directions = [rng.choice([MAX, MIN]) for _ in range(4)]
        problem = make_problem(rows, directions)
        weights = {c.id: rng.uniform(0.1, 1) for c in problem.criteria}

        scores = TopsisScoring().score(problem, weights)

        assert all(0.0 <= s <= 1.0 for s in scores.values())


def test_identical_alternatives_get_neutral_score():
    problem = make_problem({"A": [5, 5], "B": [5, 5]}, [MAX, MAX])

    scores = TopsisScoring().score(problem, equal_weights(problem))

    assert scores == {"A": 0.5, "B": 0.5}


def test_single_alternative_gets_neutral_score():
    problem = make_problem({"A": [5, 5]}, [MAX, MAX])

    assert TopsisScoring().score(problem, equal_weights(problem)) == {"A": 0.5}


def test_criterion_with_only_zeros_is_ignored():
    problem = make_problem({"A": [4, 0], "B": [2, 0]}, [MAX, MAX])

    scores = TopsisScoring().score(problem, equal_weights(problem))

    assert scores["A"] == pytest.approx(1.0)
    assert scores["B"] == pytest.approx(0.0)


def test_does_not_modify_the_problem():
    problem = make_problem({"A": [4, 3], "B": [2, 5]}, [MAX, MAX])
    before = [dict(a.values) for a in problem.alternatives]

    TopsisScoring().score(problem, equal_weights(problem))

    assert [dict(a.values) for a in problem.alternatives] == before


# --- erreurs ---

def test_missing_weight():
    problem = make_problem({"A": [4, 3], "B": [2, 5]}, [MAX, MAX])

    with pytest.raises(ValueError, match="C2"):
        TopsisScoring().score(problem, {"C1": 1.0})


def test_unknown_weight():
    problem = make_problem({"A": [4, 3], "B": [2, 5]}, [MAX, MAX])

    with pytest.raises(ValueError, match="C9"):
        TopsisScoring().score(problem, {"C1": 0.5, "C2": 0.5, "C9": 0.1})


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), "x", True])
def test_invalid_weight_value(bad):
    problem = make_problem({"A": [4, 3], "B": [2, 5]}, [MAX, MAX])

    with pytest.raises(ValueError, match="C1"):
        TopsisScoring().score(problem, {"C1": bad, "C2": 0.5})


def test_all_zero_weights():
    problem = make_problem({"A": [4, 3], "B": [2, 5]}, [MAX, MAX])

    with pytest.raises(ValueError, match="strictement positive"):
        TopsisScoring().score(problem, {"C1": 0, "C2": 0})


def test_problem_with_missing_values_is_rejected():
    problem = make_problem({"A": [4, 3], "B": [2, 5]}, [MAX, MAX])
    del problem.alternatives[0].values["C2"]

    with pytest.raises(ValueError, match="A"):
        TopsisScoring().score(problem, {"C1": 0.5, "C2": 0.5})