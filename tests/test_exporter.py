import csv
import io

import pytest

from policylab.core.alternative import Alternative
from policylab.core.constraint import BudgetConstraint, ExclusionConstraint, ThresholdConstraint
from policylab.core.criterion import Criterion, OptimizationType
from policylab.core.problem import Problem
from policylab.evaluation.comparator import ScenarioComparator
from policylab.methods.registry import create_default_registry
from policylab.reporting.exporter import ReportExporter, describe_constraint
from policylab.service.decision_service import DecisionService


def make_problem(max_budget=900):
    return Problem(
        id="P1",
        name="Centres & <santé>",
        description="Cas d'usage, données simulées",
        alternatives=[
            Alternative("A1", "Nord", values={"C1": 500, "C2": 85}),
            Alternative("A2", "Sud, éloigné", values={"C1": 300, "C2": 60}),
            Alternative("A3", "Est", values={"C1": 200, "C2": 40}),
            Alternative("A4", "Ouest", values={"C1": 400, "C2": 70}),
        ],
        criteria=[
            Criterion("C1", "Coût", OptimizationType.MINIMIZE, 0.5),
            Criterion("C2", "Impact", OptimizationType.MAXIMIZE, 0.5),
        ],
        constraints=[
            BudgetConstraint("K1", "Budget", "C1", max_budget),
            ThresholdConstraint("K2", "Seuil", "C2", 50),
            ExclusionConstraint("K3", "Excl", ["A3", "A4"]),
        ],
    )


def run_all(problem):
    registry = create_default_registry()
    service = DecisionService()
    return [
        service.run(problem, registry.get_weighting("manual"), registry.get_scoring("topsis"), registry.get_solver(n))
        for n in ("greedy", "linear_programming")
    ]


def parse(text):
    return list(csv.reader(io.StringIO(text)))


def test_scenarios_csv_has_one_row_per_scenario():
    problem = make_problem()
    resolutions = run_all(problem)

    rows = parse(ReportExporter().scenarios_csv(problem, resolutions))

    assert rows[0][:7] == ["resolution", "weighting", "solver", "scenario", "rank", "total_score", "alternatives"]
    assert rows[0][7:] == ["C1 (Coût)", "C2 (Impact)"]
    assert len(rows) - 1 == sum(len(r.scenarios) for r in resolutions)
    assert all(len(row) == len(rows[0]) for row in rows)


def test_scenarios_csv_uses_names_and_handles_commas():
    problem = make_problem()
    resolutions = run_all(problem)

    rows = parse(ReportExporter().scenarios_csv(problem, resolutions))

    alternatives_cells = [row[6] for row in rows[1:]]
    assert any("Sud, éloigné" in cell or "Nord" in cell for cell in alternatives_cells)
    assert all("A1" not in cell for cell in alternatives_cells)


def test_scenarios_csv_values_match_the_scenarios():
    problem = make_problem()
    resolution = run_all(problem)[1]

    rows = parse(ReportExporter().scenarios_csv(problem, [resolution]))
    best = resolution.get_best_scenario()

    first = rows[1]
    assert float(first[5]) == pytest.approx(best.total_score)
    assert float(first[7]) == best.indicators["C1"]


def test_comparison_csv():
    result = ScenarioComparator().compare(run_all(make_problem()) + run_all(make_problem(max_budget=10)))

    rows = parse(ReportExporter().comparison_csv(result))

    assert rows[0][0] == "resolution"
    assert len(rows) == 1 + 4
    statuses = [row[4] for row in rows[1:]]
    assert statuses.count("completed") == 2 and statuses.count("failed") == 2
    failed = [row for row in rows[1:] if row[4] == "failed"][0]
    assert failed[7] == "" and failed[-1] != ""


def test_export_csv_writes_utf8_with_bom(tmp_path):
    path = tmp_path / "out.csv"

    ReportExporter().export_csv("a,é\n", path)

    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert path.read_text(encoding="utf-8-sig") == "a,é\n"


def test_pdf_is_generated():
    problem = make_problem()

    data = ReportExporter().pdf_bytes(problem, run_all(problem))

    assert data.startswith(b"%PDF")
    assert len(data) > 2000


def test_pdf_with_failed_resolution_and_special_characters():
    problem = make_problem(max_budget=10)

    data = ReportExporter().pdf_bytes(problem, run_all(problem))

    assert data.startswith(b"%PDF")


def test_pdf_without_resolutions(tmp_path):
    path = tmp_path / "report.pdf"

    ReportExporter().export_pdf(make_problem(), [], path)

    assert path.read_bytes().startswith(b"%PDF")


@pytest.mark.parametrize(
    "constraint, expected",
    [
        (BudgetConstraint("K1", "B", "C1", 900), "Budget : somme de C1 <= 900"),
        (ThresholdConstraint("K2", "S", "C2", 50), "Seuil : somme de C2 >= 50"),
        (ExclusionConstraint("K3", "E", ["A3", "A4"]), "Exclusion : au plus une parmi A3, A4"),
    ],
)
def test_describe_constraint(constraint, expected):
    assert describe_constraint(constraint) == expected
