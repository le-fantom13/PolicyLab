"""Interface Streamlit de PolicyLab.  Lancement :  streamlit run policylab/ui/app.py"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from policylab.data.csv_importer import CsvImporter
from policylab.data.importer import DataImportError
from policylab.data.json_importer import JsonImporter, problem_to_dict
from policylab.data.repository import SQLiteRepository
from policylab.evaluation.comparator import ScenarioComparator
from policylab.evaluation.sensitivity import SensitivityAnalyzer
from policylab.methods.weighting.ahp import AhpWeighting
from policylab.reporting.exporter import ReportExporter
from policylab.service.decision_service import DecisionService
from policylab.ui import helpers

EXAMPLE_PATH = Path(__file__).resolve().parents[2] / "examples" / "sante.json"
LP_DEFAULT_SCENARIOS = 3
DATABASE_PATH = Path(__file__).resolve().parents[2] / "data" / "policylab.db"


# ---------------------------------------------------------------- état
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
def init_state() -> None:
    defaults = {
        "problem": None,
        "draft": None,
        "resolutions": [],
        "fingerprints": {},
        "version": 0,
        "sensitivity": None,
        "pdf": None,
        "service": DecisionService(),
        "last_upload": None,
        "repository": SQLiteRepository(DATABASE_PATH),
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    if st.session_state.draft is None:
        reset_draft()


def reset_draft() -> None:
    criteria, alternatives, constraints = helpers.empty_frames()
    st.session_state.draft = {
        "id": "P1", "name": "Nouveau problème", "description": "",
        "criteria": criteria, "alternatives": alternatives, "constraints": constraints,
    }


def clear_results() -> None:
    st.session_state.resolutions = []
    st.session_state.fingerprints = {}
    st.session_state.sensitivity = None
    st.session_state.pdf = None
    st.session_state.service = DecisionService()


def set_problem(problem) -> None:
    """Charge un problème validé : remplit les tableaux d'édition et efface les résultats."""
    criteria, alternatives, constraints = helpers.problem_to_frames(problem)
    st.session_state.problem = problem
    st.session_state.draft = {
        "id": problem.id, "name": problem.name, "description": problem.description,
        "criteria": criteria, "alternatives": alternatives, "constraints": constraints,
    }
    st.session_state.version += 1
    clear_results()


def is_stale(resolution_id: str) -> bool:
    problem = st.session_state.problem
    return problem is not None and st.session_state.fingerprints.get(resolution_id) != helpers.fingerprint(problem)


# ---------------------------------------------------------------- onglet 1 : problème

def render_problem_tab() -> None:
    draft = st.session_state.draft
    version = st.session_state.version

    st.markdown(
        "Définissez le problème dans l'ordre : **informations, critères, alternatives, contraintes**, "
        "puis cliquez sur **Valider le problème**."
    )

    col_example, col_new = st.columns(2)
    if col_example.button("Charger l'exemple (centres de santé)", key="load_example", disabled=not EXAMPLE_PATH.exists()):
        set_problem(JsonImporter().load(EXAMPLE_PATH))
        st.rerun()
    if col_new.button("Nouveau problème vide", key="new_problem"):
        st.session_state.problem = None
        reset_draft()
        st.session_state.version += 1
        clear_results()
        st.rerun()

    with st.expander("Importer un fichier"):
        render_uploads()

    st.subheader("Informations")
    col_id, col_name = st.columns([1, 3])
    problem_id = col_id.text_input("Identifiant", value=draft["id"], key=f"meta_id_{version}")
    name = col_name.text_input("Nom du problème", value=draft["name"], key=f"meta_name_{version}")
    description = st.text_area("Description", value=draft["description"], key=f"meta_desc_{version}", height=80)

    st.subheader("Critères")
    st.caption("Le coût est un critère comme les autres (sens : Minimiser). Poids entre 0 et 1.")
    criteria_edit = st.data_editor(
        draft["criteria"], num_rows="dynamic", hide_index=True, key=f"criteria_{version}",
        column_config={
            "id": st.column_config.TextColumn("Identifiant", required=True),
            "name": st.column_config.TextColumn("Nom", required=True),
            "optimization": st.column_config.SelectboxColumn("Sens", options=["Maximiser", "Minimiser"], required=True),
            "weight": st.column_config.NumberColumn("Poids", min_value=0.0, max_value=1.0, step=0.05),
        },
    )
    if st.button("Appliquer les critères", key="apply_criteria"):
        ids = [str(i).strip() for i in criteria_edit["id"] if str(i).strip() not in ("", "nan", "None")]
        draft.update(id=problem_id, name=name, description=description, criteria=criteria_edit,
                     alternatives=helpers.reshape_alternatives(draft["alternatives"], ids))
        st.session_state.version += 1
        st.rerun()
    st.caption("Après avoir modifié les identifiants des critères, cliquez sur « Appliquer les critères » : "
               "les colonnes du tableau des alternatives sont mises à jour.")

    st.subheader("Alternatives")
    alternative_columns = {
        column: st.column_config.NumberColumn(column) for column in draft["alternatives"].columns
        if column not in helpers.ALTERNATIVE_BASE_COLUMNS
    }
    alternatives_edit = st.data_editor(
        draft["alternatives"], num_rows="dynamic", hide_index=True, key=f"alternatives_{version}",
        column_config={
            "id": st.column_config.TextColumn("Identifiant", required=True),
            "name": st.column_config.TextColumn("Nom", required=True),
            "description": st.column_config.TextColumn("Description"),
            **alternative_columns,
        },
    )

    st.subheader("Contraintes")
    st.caption("Budget : somme du critère ≤ limite. Seuil : somme du critère ≥ limite. "
               "Exclusion : au plus une des alternatives listées (séparées par des virgules).")
    criterion_options = [str(i) for i in draft["criteria"]["id"] if str(i).strip()]
    constraints_edit = st.data_editor(
        draft["constraints"], num_rows="dynamic", hide_index=True, key=f"constraints_{version}",
        column_config={
            "type": st.column_config.SelectboxColumn("Type", options=["Budget", "Seuil", "Exclusion"], required=True),
            "id": st.column_config.TextColumn("Identifiant", required=True),
            "name": st.column_config.TextColumn("Nom", required=True),
            "criterion": st.column_config.SelectboxColumn("Critère", options=criterion_options),
            "limit": st.column_config.NumberColumn("Limite"),
            "alternatives": st.column_config.TextColumn("Alternatives (exclusion)"),
        },
    )

    if st.button("Valider le problème", type="primary", key="validate_problem"):
        try:
            problem = helpers.build_problem(problem_id, name, description, criteria_edit, alternatives_edit, constraints_edit)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state.problem = problem
            st.success("Problème valide. Passez à l'onglet « 2. Méthodes ».")

    problem = st.session_state.problem
    if problem is not None:
        st.info(
            f"Problème validé : **{problem.name}** — {len(problem.alternatives)} alternatives, "
            f"{len(problem.criteria)} critères, {len(problem.constraints)} contraintes."
        )


def render_uploads() -> None:
    uploaded_json = st.file_uploader("Problème complet (JSON)", type=["json"], key="upload_json")
    uploaded_csv = st.file_uploader(
        "Alternatives (CSV) — utilise les critères définis ci-dessous ; remplace les alternatives du tableau",
        type=["csv"], key="upload_csv",
    )

    for kind, uploaded in (("json", uploaded_json), ("csv", uploaded_csv)):
        if uploaded is None:
            continue

        signature = (kind, uploaded.name, uploaded.size)
        if st.session_state.last_upload == signature:
            continue
        st.session_state.last_upload = signature

        text = uploaded.getvalue().decode("utf-8-sig", errors="replace")
        try:
            if kind == "json":
                set_problem(JsonImporter().loads(text))
            else:
                criteria = helpers.criteria_from_frame(st.session_state.draft["criteria"])
                imported = CsvImporter(criteria).loads(text)
                st.session_state.draft["alternatives"] = helpers.problem_to_frames(imported)[1]
                st.session_state.version += 1
        except DataImportError as error:
            st.error(f"{uploaded.name} : {error}")
        except ValueError as error:
            st.error(str(error))
        else:
            st.rerun()


# ---------------------------------------------------------------- onglet 2 : méthodes

def render_methods_tab() -> None:
    problem = st.session_state.problem
    if problem is None:
        st.info("Validez d'abord un problème (onglet « 1. Problème »).")
        return

    version = st.session_state.version

    st.subheader("Pondération des critères")
    weighting = st.radio("Méthode de pondération", ["manual", "ahp"], horizontal=True, key="weighting_choice",
                         format_func=helpers.method_label)
    ahp_comparisons, max_ratio = None, 0.1

    if weighting == "manual":
        total = sum(c.weight for c in problem.criteria)
        if total <= 0:
            st.warning("Tous les poids sont nuls : renseignez-les dans l'onglet 1, ou utilisez AHP.")
        else:
            st.dataframe(pd.DataFrame(
                [{"Critère": f"{c.id} : {c.name}", "Poids saisi": c.weight, "Poids normalisé": round(c.weight / total, 4)}
                 for c in problem.criteria]), hide_index=True)
    else:
        ahp_comparisons, max_ratio = render_ahp(problem, version)

    st.subheader("Méthode de résolution")
    solvers = st.multiselect("Solveurs à exécuter", ["greedy", "linear_programming"],
                             default=["greedy", "linear_programming"], format_func=helpers.method_label, key="solver_choice")
    n_scenarios = st.slider("Nombre de scénarios (programmation linéaire)", 1, 5, LP_DEFAULT_SCENARIOS, key="n_scenarios")
    st.caption("Le glouton est rapide mais approximatif ; la programmation linéaire trouve l'optimum. "
               "Les exécuter ensemble permet de les comparer (onglet 4).")

    col_run, col_clear = st.columns([1, 1])
    if col_run.button("Lancer la résolution", type="primary", key="run_resolution", disabled=not solvers):
        run_resolutions(problem, weighting, solvers, n_scenarios, ahp_comparisons, max_ratio)
    if col_clear.button("Effacer les résolutions", key="clear_resolutions", disabled=not st.session_state.resolutions):
        clear_results()
        st.rerun()

    if st.session_state.resolutions:
        st.dataframe(helpers.comparison_frame(ScenarioComparator().compare(st.session_state.resolutions))
                     [["Résolution", "Pondération", "Solveur", "Statut", "Meilleur score", "Temps (ms)", "Erreur"]],
                     hide_index=True)


def render_ahp(problem, version):
    pairs = helpers.criterion_pairs(problem)
    if not pairs:
        st.info("Un seul critère : son poids vaut 1.")
        return {}, None

    st.caption("Pour chaque paire, indiquez l'importance du premier critère par rapport au second : "
               "1 = égale, 3 = modérément plus, 5 = fortement plus, 7 = très fortement, 9 = extrêmement ; "
               "1/3, 1/5... = c'est le second qui compte davantage.")
    names = {c.id: c.name for c in problem.criteria}
    choices = {}
    columns = st.columns(2)
    for index, (first, second) in enumerate(pairs):
        choices[(first, second)] = columns[index % 2].select_slider(
            f"{names[first]} / {names[second]}", options=helpers.SAATY_LABELS, value="1",
            key=f"ahp_{version}_{first}_{second}",
        )

    comparisons = helpers.ahp_comparisons(problem, choices)
    analysis = AhpWeighting(comparisons, max_consistency_ratio=None).analyze(problem)

    accept = st.checkbox("Accepter des jugements incohérents", key="ahp_accept")
    col_weights, col_ratio = st.columns([2, 1])
    col_weights.dataframe(pd.DataFrame(
        [{"Critère": f"{i} : {names[i]}", "Poids AHP": round(w, 4)} for i, w in analysis.weights.items()]),
        hide_index=True)
    col_ratio.metric("Ratio de cohérence", f"{analysis.consistency_ratio:.3f}")
    if analysis.consistency_ratio > 0.1:
        col_ratio.warning("Supérieur à 0,1 : jugements incohérents.")
    else:
        col_ratio.success("Jugements cohérents.")

    return comparisons, (None if accept else 0.1)


def run_resolutions(problem, weighting, solvers, n_scenarios, ahp_comparisons, max_ratio) -> None:
    registry = helpers.build_registry(n_scenarios, ahp_comparisons if weighting == "ahp" else None, max_ratio)
    service = st.session_state.service
    fingerprint = helpers.fingerprint(problem)
    completed = 0

    for solver_name in solvers:
        parameters = {"n_scenarios": str(n_scenarios)} if solver_name == "linear_programming" else {}
        try:
            resolution = service.run(
                problem, registry.get_weighting(weighting), registry.get_scoring("topsis"),
                registry.get_solver(solver_name), parameters,
            )
        except ValueError as error:
            st.error(f"Problème invalide : {error}")
            return

        st.session_state.resolutions.append(resolution)
        st.session_state.fingerprints[resolution.id] = fingerprint
        completed += resolution.is_completed

    st.session_state.pdf = None
    st.success(f"{len(solvers)} résolution(s) exécutée(s), {completed} terminée(s). "
               "Consultez l'onglet « 3. Résultats ».")


# ---------------------------------------------------------------- onglet 3 : résultats

def render_results_tab() -> None:
    problem, resolutions = st.session_state.problem, st.session_state.resolutions
    if not resolutions:
        st.info("Aucune résolution pour le moment (onglet « 2. Méthodes »).")
        return

    resolution = st.selectbox("Résolution", list(reversed(resolutions)), format_func=helpers.resolution_label,
                              key="result_select")

    if is_stale(resolution.id):
        st.warning("Le problème a été modifié depuis cette résolution : ces résultats sont peut-être périmés.")

    best = resolution.get_best_scenario()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Statut", helpers.STATUS_LABELS[resolution.status.value])
    col2.metric("Durée", f"{resolution.execution_time_ms:.1f} ms")
    col3.metric("Scénarios", len(resolution.scenarios))
    col4.metric("Meilleur score", "-" if best is None else f"{best.total_score:.4f}")

    if resolution.error:
        st.error(resolution.error)
        return

    names = {a.id: a.name for a in problem.alternatives}
    st.subheader("Meilleur scénario")
    st.success("Alternatives retenues : " + ", ".join(names.get(i, i) for i in sorted(best.alternative_ids)))

    st.subheader("Scénarios")
    st.dataframe(helpers.scenarios_frame(problem, resolution), hide_index=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Poids utilisés")
        st.dataframe(helpers.weights_frame(problem, resolution), hide_index=True)
    with right:
        st.subheader("Scores TOPSIS des alternatives")
        scores = helpers.scores_frame(problem, resolution)
        st.dataframe(scores, hide_index=True)
    st.bar_chart(scores.set_index("Alternative")["Score TOPSIS"])


# ---------------------------------------------------------------- onglet 4 : comparaison

def render_comparison_tab() -> None:
    resolutions = st.session_state.resolutions
    if not resolutions:
        st.info("Aucune résolution à comparer (onglet « 2. Méthodes »).")
        return

    result = ScenarioComparator().compare(resolutions)
    table = helpers.comparison_frame(result)
    st.dataframe(table, hide_index=True)

    completed = table.dropna(subset=["Meilleur score"])
    if not completed.empty:
        best = result.best_row()
        st.success(f"Meilleure résolution : {best.resolution_id} ({helpers.method_label(best.solver_name)}), "
                   f"score {best.best_score:.4f}.")
        left, right = st.columns(2)
        left.subheader("Meilleur score")
        left.bar_chart(completed.set_index("Résolution")["Meilleur score"])
        right.subheader("Temps d'exécution (ms)")
        right.bar_chart(completed.set_index("Résolution")["Temps (ms)"])

    with st.expander("Classement de tous les scénarios"):
        problem = st.session_state.problem
        names = {a.id: a.name for a in problem.alternatives}
        st.dataframe(pd.DataFrame(
            [{"Résolution": rid, "Scénario": s.id, "Score": round(s.total_score, 4),
              "Alternatives": ", ".join(names.get(i, i) for i in sorted(s.alternative_ids))}
             for rid, s in result.scenario_ranking]), hide_index=True)


# ---------------------------------------------------------------- onglet 5 : sensibilité

def render_sensitivity_tab() -> None:
    problem = st.session_state.problem
    completed = [r for r in st.session_state.resolutions if r.is_completed]
    if not completed:
        st.info("Lancez d'abord au moins une résolution terminée.")
        return

    st.markdown("On fait varier le poids de chaque critère (+ puis −) et l'on observe si le meilleur "
                "scénario et le classement des alternatives changent.")
    resolution = st.selectbox("Résolution de référence", list(reversed(completed)),
                              format_func=helpers.resolution_label, key="sensitivity_select")
    variation = st.slider("Variation des poids (%)", 5, 50, 20, step=5, key="sensitivity_variation") / 100

    if st.button("Lancer l'analyse de sensibilité", key="run_sensitivity"):
        registry = helpers.build_registry(int(resolution.parameters.get("n_scenarios", LP_DEFAULT_SCENARIOS)))
        try:
            result = SensitivityAnalyzer().analyze(
                problem, resolution.weights, registry.get_scoring(resolution.scoring_method),
                registry.get_solver(resolution.solver_name), variation,
            )
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state.sensitivity = (resolution.id, result)

    stored = st.session_state.sensitivity
    if stored is None:
        return

    resolution_id, result = stored
    st.subheader(f"Résultats (référence : {resolution_id}, variation ±{round(result.variation * 100)} %)")
    col1, col2 = st.columns(2)
    col1.metric("Stabilité du meilleur scénario", f"{result.stability:.0%}")
    col2.metric("Stabilité du classement des alternatives", f"{result.ranking_stability:.0%}")
    if result.skipped_criteria:
        st.caption(f"Critères ignorés (poids nul) : {', '.join(result.skipped_criteria)}")

    table = helpers.sensitivity_frame(result)
    st.dataframe(table, hide_index=True)
    if not table.empty:
        chart = table.assign(Cas=table["Critère"] + " " + table["Variation"]).set_index("Cas")["Similarité"]
        st.caption("Similarité du meilleur scénario avec celui de référence (1 = identique)")
        st.bar_chart(chart)


# ---------------------------------------------------------------- onglet 6 : export

def render_export_tab() -> None:
    problem, resolutions = st.session_state.problem, st.session_state.resolutions
    if problem is None:
        st.info("Validez d'abord un problème.")
        return

    exporter = ReportExporter()
    st.subheader("Problème")
    st.download_button("Télécharger le problème (JSON)", key="download_problem",
                       data=json.dumps(problem_to_dict(problem), ensure_ascii=False, indent=2).encode("utf-8"),
                       file_name=f"{problem.id}.json", mime="application/json")

    if not resolutions:
        st.info("Les exports de résultats apparaissent après une résolution.")
        return

    st.subheader("Résultats")
    st.download_button("Scénarios (CSV)", key="download_scenarios",
                       data=exporter.scenarios_csv(problem, resolutions).encode("utf-8-sig"),
                       file_name=f"{problem.id}_scenarios.csv", mime="text/csv")
    st.download_button("Comparaison des résolutions (CSV)", key="download_comparison",
                       data=exporter.comparison_csv(ScenarioComparator().compare(resolutions)).encode("utf-8-sig"),
                       file_name=f"{problem.id}_comparaison.csv", mime="text/csv")

    if st.button("Générer le rapport PDF", key="make_pdf"):
        st.session_state.pdf = exporter.pdf_bytes(problem, resolutions)
    if st.session_state.pdf:
        st.download_button("Télécharger le rapport (PDF)", key="download_pdf", data=st.session_state.pdf,
                           file_name=f"{problem.id}_rapport.pdf", mime="application/pdf")


# ---------------------------------------------------------------- page

def render_sidebar() -> None:
    problem = st.session_state.problem
    st.sidebar.title("PolicyLab")
    st.sidebar.caption("Moteur d'aide à la décision et d'analyse de scénarios")
    if problem is None:
        st.sidebar.info("Aucun problème validé.")
    else:
        st.sidebar.markdown(f"**{problem.name}**")
        st.sidebar.write(f"{len(problem.alternatives)} alternatives · {len(problem.criteria)} critères · "
                         f"{len(problem.constraints)} contraintes")
    st.sidebar.write(f"{len(st.session_state.resolutions)} résolution(s)")


def main() -> None:
    st.set_page_config(page_title="PolicyLab", page_icon="🧭", layout="wide")
    init_state()
    render_sidebar()

    st.title("PolicyLab")
    tabs = st.tabs(["1. Problème", "2. Méthodes", "3. Résultats", "4. Comparaison", "5. Sensibilité", "6. Export"])
    for tab, render in zip(
        tabs,
        [render_problem_tab, render_methods_tab, render_results_tab, render_comparison_tab,
         render_sensitivity_tab, render_export_tab],
    ):
        with tab:
            render()


main()
