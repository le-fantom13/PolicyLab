"""Tests de l'interface Streamlit avec AppTest (simulation de clics, sans navigateur)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "policylab" / "ui" / "app.py")


def new_app():
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    assert not app.exception
    return app


def click(app, key):
    app.button(key=key).click().run()
    assert not app.exception, [e.value for e in app.exception]


def loaded_app():
    app = new_app()
    click(app, "load_example")
    return app


def test_app_starts_without_problem():
    app = new_app()

    assert len(app.tabs) == 6
    assert any("Aucun problème validé" in i.value for i in app.sidebar.info)


def test_load_example():
    app = loaded_app()

    assert app.session_state["problem"].name == "Implantation de centres de santé"
    assert len(app.session_state["problem"].alternatives) == 12
    assert any("12 alternatives" in info.value for info in app.info)


def test_validate_problem_from_editor_tables():
    app = loaded_app()

    click(app, "validate_problem")

    assert any("Problème valide" in s.value for s in app.success)
    assert app.session_state["problem"].id == "SANTE-01"


def test_new_problem_then_validate_shows_an_error():
    app = new_app()
    click(app, "new_problem")

    click(app, "validate_problem")

    assert app.error
    assert app.session_state["problem"] is None


def test_run_both_solvers_with_manual_weights():
    app = loaded_app()

    click(app, "run_resolution")

    resolutions = app.session_state["resolutions"]
    assert [r.solver_name for r in resolutions] == ["greedy", "linear_programming"]
    assert all(r.is_completed for r in resolutions)
    assert resolutions[1].get_best_scenario().total_score >= resolutions[0].get_best_scenario().total_score
    assert any("2 résolution(s)" in s.value for s in app.success)


def test_run_with_ahp():
    app = loaded_app()
    app.radio(key="weighting_choice").set_value("ahp").run()
    assert not app.exception

    click(app, "run_resolution")

    resolutions = app.session_state["resolutions"]
    assert resolutions and all(r.weighting_method == "ahp" for r in resolutions)
    assert all(r.is_completed for r in resolutions)  # tous les jugements à 1 : parfaitement cohérents


def test_ahp_shows_consistency_ratio():
    app = loaded_app()

    app.radio(key="weighting_choice").set_value("ahp").run()

    assert any(m.label == "Ratio de cohérence" for m in app.metric)


def test_inconsistent_ahp_judgments_fail_unless_accepted():
    app = loaded_app()
    app.radio(key="weighting_choice").set_value("ahp").run()
    version = app.session_state["version"]
    app.select_slider(key=f"ahp_{version}_C1_C2").set_value("9")
    app.select_slider(key=f"ahp_{version}_C2_C3").set_value("9")
    app.select_slider(key=f"ahp_{version}_C1_C3").set_value("1/9")
    app.run()

    click(app, "run_resolution")

    assert all(r.status.value == "failed" and "incohérents" in r.error for r in app.session_state["resolutions"])

    app.checkbox(key="ahp_accept").check().run()
    click(app, "run_resolution")

    assert app.session_state["resolutions"][-1].is_completed


def test_run_requires_a_solver():
    app = loaded_app()

    app.multiselect(key="solver_choice").set_value([]).run()

    assert app.button(key="run_resolution").disabled


def test_results_comparison_and_stale_warning():
    app = loaded_app()
    click(app, "run_resolution")

    assert any(m.label == "Meilleur score" for m in app.metric)
    assert app.dataframe  # tableaux affichés

    # le problème change : les résultats existants sont signalés comme périmés
    app.session_state["problem"].alternatives[0].values["C1"] += 5
    app.run()
    assert any("périmés" in w.value for w in app.warning)


def test_sensitivity_analysis():
    app = loaded_app()
    click(app, "run_resolution")

    click(app, "run_sensitivity")

    resolution_id, result = app.session_state["sensitivity"]
    assert resolution_id in {"R1", "R2"}
    assert len(result.rows) == 8
    assert any(m.label.startswith("Stabilité du meilleur") for m in app.metric)


def test_clear_resolutions():
    app = loaded_app()
    click(app, "run_resolution")

    click(app, "clear_resolutions")

    assert app.session_state["resolutions"] == []


def test_export_tab_generates_pdf():
    app = loaded_app()
    click(app, "run_resolution")

    click(app, "make_pdf")

    assert app.session_state["pdf"].startswith(b"%PDF")


def test_new_problem_clears_previous_results():
    app = loaded_app()
    click(app, "run_resolution")

    click(app, "new_problem")

    assert app.session_state["resolutions"] == []
    assert app.session_state["problem"] is None
