import csv
import io
from datetime import datetime
from pathlib import Path
from typing import Sequence, Union

from policylab.core.constraint import (
    BudgetConstraint,
    Constraint,
    ExclusionConstraint,
    ThresholdConstraint,
)
from policylab.core.problem import Problem
from policylab.core.resolution import Resolution
from policylab.evaluation.comparator import ComparisonResult, ScenarioComparator


def describe_constraint(constraint: Constraint) -> str:
    """Description lisible d'une contrainte (pour les rapports)."""
    if isinstance(constraint, BudgetConstraint):
        return f"Budget : somme de {constraint.criterion_id} <= {constraint.max_budget:g}"
    if isinstance(constraint, ThresholdConstraint):
        return f"Seuil : somme de {constraint.criterion_id} >= {constraint.min_value:g}"
    if isinstance(constraint, ExclusionConstraint):
        return f"Exclusion : au plus une parmi {', '.join(constraint.alternative_ids)}"
    return type(constraint).__name__


class ReportExporter:
    """Exporte les résultats en CSV ou en PDF."""

    # --- CSV ---

    def scenarios_csv(self, problem: Problem, resolutions: Sequence[Resolution]) -> str:
        """Un ligne par scénario, toutes résolutions confondues."""
        names = {a.id: a.name for a in problem.alternatives}
        header = (
            ["resolution", "weighting", "solver", "scenario", "rank", "total_score", "alternatives"]
            + [f"{c.id} ({c.name})" for c in problem.criteria]
        )

        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(header)

        for resolution in resolutions:
            for scenario in resolution.scenarios:
                writer.writerow(
                    [
                        resolution.id,
                        resolution.weighting_method,
                        resolution.solver_name,
                        scenario.id,
                        scenario.rank,
                        f"{scenario.total_score:.6f}",
                        " | ".join(names.get(i, i) for i in sorted(scenario.alternative_ids)),
                    ]
                    + [f"{scenario.indicators.get(c.id, 0):g}" for c in problem.criteria]
                )

        return buffer.getvalue()

    def comparison_csv(self, result: ComparisonResult) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            ["resolution", "weighting", "scoring", "solver", "status", "scenarios",
             "best_scenario", "best_score", "gap_to_best", "time_ms", "best_alternatives", "error"]
        )

        for row in result.rows:
            gap = result.gap_to_best(row)
            writer.writerow(
                [
                    row.resolution_id, row.weighting_method, row.scoring_method, row.solver_name,
                    row.status, row.n_scenarios, row.best_scenario_id or "",
                    "" if row.best_score is None else f"{row.best_score:.6f}",
                    "" if gap is None else f"{gap:.6f}",
                    f"{row.execution_time_ms:.3f}",
                    " | ".join(row.best_alternatives),
                    row.error or "",
                ]
            )

        return buffer.getvalue()

    def export_csv(self, text: str, path: Union[str, Path]) -> None:
        Path(path).write_text(text, encoding="utf-8-sig")

    # --- PDF ---

    def pdf_bytes(self, problem: Problem, resolutions: Sequence[Resolution]) -> bytes:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        styles = getSampleStyleSheet()
        cell = styles["BodyText"]
        cell.fontSize = 8
        cell.leading = 10

        def table(rows, widths=None):
            wrapped = [[Paragraph(str(value), cell) for value in row] for row in rows]
            result = Table(wrapped, colWidths=widths, repeatRows=1)
            result.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F1")),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ]
                )
            )
            return result

        names = {a.id: a.name for a in problem.alternatives}
        story = [
            Paragraph("Rapport PolicyLab", styles["Title"]),
            Paragraph(f"<b>Problème :</b> {_escape(problem.name)} ({_escape(problem.id)})", styles["Normal"]),
        ]
        if problem.description:
            story.append(Paragraph(_escape(problem.description), styles["Normal"]))
        story.append(Paragraph(f"Généré le {datetime.now():%d/%m/%Y à %H:%M}", styles["Normal"]))
        story.append(Spacer(1, 0.4 * cm))

        story.append(Paragraph("Critères", styles["Heading2"]))
        story.append(
            table(
                [["Id", "Nom", "Sens", "Poids"]]
                + [[c.id, _escape(c.name), c.optimization_type.value, f"{c.weight:g}"] for c in problem.criteria],
                [2 * cm, 8 * cm, 3 * cm, 3 * cm],
            )
        )

        story.append(Paragraph(f"Alternatives ({len(problem.alternatives)})", styles["Heading2"]))
        story.append(
            table(
                [["Id", "Nom"] + [c.id for c in problem.criteria]]
                + [[a.id, _escape(a.name)] + [f"{a.values.get(c.id, ''):g}" for c in problem.criteria]
                   for a in problem.alternatives]
            )
        )

        if problem.constraints:
            story.append(Paragraph("Contraintes", styles["Heading2"]))
            story.append(
                table([["Id", "Nom", "Règle"]]
                      + [[c.id, _escape(c.name), _escape(describe_constraint(c))] for c in problem.constraints])
            )

        if resolutions:
            comparison = ScenarioComparator().compare(resolutions)
            story.append(Paragraph("Comparaison des résolutions", styles["Heading2"]))
            story.append(
                table(
                    [["Résolution", "Pondération", "Solveur", "Statut", "Meilleur score", "Temps (ms)"]]
                    + [
                        [r.resolution_id, r.weighting_method, r.solver_name, r.status,
                         "-" if r.best_score is None else f"{r.best_score:.4f}", f"{r.execution_time_ms:.1f}"]
                        for r in comparison.rows
                    ]
                )
            )

        for resolution in resolutions:
            story.append(
                Paragraph(
                    f"Résolution {resolution.id} : {resolution.weighting_method} / "
                    f"{resolution.scoring_method} / {resolution.solver_name}",
                    styles["Heading2"],
                )
            )
            story.append(
                Paragraph(
                    f"Statut : {resolution.status.value} | Durée : {resolution.execution_time_ms:.1f} ms",
                    styles["Normal"],
                )
            )

            if resolution.weights:
                story.append(
                    Paragraph("Poids : " + ", ".join(f"{k} = {v:.3f}" for k, v in resolution.weights.items()),
                              styles["Normal"])
                )

            if resolution.error:
                story.append(Paragraph(f"Échec : {_escape(resolution.error)}", styles["Normal"]))
                continue

            story.append(Spacer(1, 0.2 * cm))
            story.append(
                table(
                    [["Rang", "Scénario", "Score", "Alternatives retenues"] + [c.id for c in problem.criteria]]
                    + [
                        [s.rank, s.id, f"{s.total_score:.4f}",
                         _escape(", ".join(names.get(i, i) for i in sorted(s.alternative_ids)))]
                        + [f"{s.indicators.get(c.id, 0):g}" for c in problem.criteria]
                        for s in resolution.scenarios
                    ]
                )
            )

        buffer = io.BytesIO()
        SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                          topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="Rapport PolicyLab").build(story)
        return buffer.getvalue()

    def export_pdf(self, problem: Problem, resolutions: Sequence[Resolution], path: Union[str, Path]) -> None:
        Path(path).write_bytes(self.pdf_bytes(problem, resolutions))


def _escape(text: str) -> str:
    """Échappe les caractères spéciaux du mini-HTML de ReportLab."""
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
