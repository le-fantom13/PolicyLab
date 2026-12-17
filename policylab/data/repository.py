import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from policylab.core.problem import Problem
from policylab.core.resolution import Resolution, ResolutionStatus
from policylab.core.scenario import Scenario
from policylab.data.json_importer import JsonImporter, problem_to_dict


class SQLiteRepository:
    """Gère la persistance des problèmes et de leurs résolutions."""

    def __init__(self, database_path="policylab.db"):
        self.database_path = str(database_path)
        self.initialize_database()

    def _connect(self):
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize_database(self):
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS problems (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    data TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS resolutions (
                    id TEXT PRIMARY KEY,
                    problem_id TEXT NOT NULL,
                    data TEXT NOT NULL,
                    executed_at TEXT NOT NULL,
                    FOREIGN KEY (problem_id)
                        REFERENCES problems(id)
                        ON DELETE CASCADE
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_resolutions_problem
                ON resolutions(problem_id)
            """)

    # -------------------------------------------------
    # PROBLÈMES
    # -------------------------------------------------

    def save_problem(self, problem: Problem):
        """Enregistre un problème ou actualise ses données."""

        now = datetime.now().isoformat()
        data = json.dumps(
            problem_to_dict(problem),
            ensure_ascii=False
        )

        with self._connect() as connection:
            existing = connection.execute(
                "SELECT created_at FROM problems WHERE id = ?",
                (problem.id,)
            ).fetchone()

            created_at = existing["created_at"] if existing else now

            connection.execute("""
                INSERT INTO problems
                    (id, name, description, data, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    data = excluded.data,
                    updated_at = excluded.updated_at
            """, (
                problem.id,
                problem.name,
                problem.description,
                data,
                created_at,
                now
            ))

    def get_problem(self, problem_id: str) -> Optional[Problem]:
        """Récupère un problème à partir de son identifiant."""

        with self._connect() as connection:
            row = connection.execute(
                "SELECT data FROM problems WHERE id = ?",
                (problem_id,)
            ).fetchone()

        if row is None:
            return None

        return JsonImporter().loads(row["data"])

    def list_problems(self):
        """Retourne les informations principales des problèmes enregistrés."""

        with self._connect() as connection:
            rows = connection.execute("""
                SELECT id, name, description, created_at, updated_at
                FROM problems
                ORDER BY updated_at DESC
            """).fetchall()

        return [dict(row) for row in rows]

    def delete_problem(self, problem_id: str) -> bool:
        """Supprime un problème et ses résolutions associées."""

        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM problems WHERE id = ?",
                (problem_id,)
            )

        return cursor.rowcount > 0

    # -------------------------------------------------
    # RÉSOLUTIONS
    # -------------------------------------------------

    @staticmethod
    def _resolution_to_dict(resolution: Resolution):
        return {
            "id": resolution.id,
            "problem_id": resolution.problem_id,
            "weighting_method": resolution.weighting_method,
            "scoring_method": resolution.scoring_method,
            "solver_name": resolution.solver_name,
            "parameters": resolution.parameters,
            "executed_at": resolution.executed_at.isoformat(),
            "execution_time_ms": resolution.execution_time_ms,
            "status": resolution.status.value,
            "weights": resolution.weights,
            "scores": resolution.scores,
            "error": resolution.error,
            "scenarios": [
                {
                    "id": scenario.id,
                    "alternative_ids": scenario.alternative_ids,
                    "total_score": scenario.total_score,
                    "rank": scenario.rank,
                    "indicators": scenario.indicators,
                }
                for scenario in resolution.scenarios
            ],
        }

    def save_resolution(self, resolution: Resolution):
        """Enregistre une résolution associée à un problème existant."""

        data = json.dumps(
            self._resolution_to_dict(resolution),
            ensure_ascii=False
        )

        with self._connect() as connection:
            connection.execute("""
                INSERT INTO resolutions (id, problem_id, data, executed_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    problem_id = excluded.problem_id,
                    data = excluded.data,
                    executed_at = excluded.executed_at
            """, (
                resolution.id,
                resolution.problem_id,
                data,
                resolution.executed_at.isoformat()
            ))

    def get_resolutions(self, problem_id: str):
        """Récupère toutes les résolutions d'un problème."""

        with self._connect() as connection:
            rows = connection.execute("""
                SELECT data
                FROM resolutions
                WHERE problem_id = ?
                ORDER BY executed_at DESC
            """, (problem_id,)).fetchall()

        problem = self.get_problem(problem_id)

        if problem is None:
            return []

        alternatives = {
            alternative.id: alternative
            for alternative in problem.alternatives
        }

        results = []

        for row in rows:
            data = json.loads(row["data"])

            scenarios = []

            for item in data["scenarios"]:
                selected = []

                for alternative_id in item["alternative_ids"]:
                    if alternative_id not in alternatives:
                        raise ValueError(
                            f"Alternative inconnue dans la résolution : {alternative_id}"
                        )
                    selected.append(alternatives[alternative_id])

                scenarios.append(Scenario(
                    id=item["id"],
                    selected=selected,
                    total_score=item["total_score"],
                    rank=item["rank"],
                    indicators=item["indicators"]
                ))

            results.append(Resolution(
                id=data["id"],
                problem_id=data["problem_id"],
                weighting_method=data["weighting_method"],
                scoring_method=data["scoring_method"],
                solver_name=data["solver_name"],
                parameters=data["parameters"],
                executed_at=datetime.fromisoformat(data["executed_at"]),
                execution_time_ms=data["execution_time_ms"],
                status=ResolutionStatus(data["status"]),
                weights=data["weights"],
                scores=data["scores"],
                scenarios=scenarios,
                error=data["error"]
            ))

        return results
