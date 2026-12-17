import copy
import csv
import io
import math
from typing import List, Optional

from policylab.core.alternative import Alternative
from policylab.core.constraint import Constraint
from policylab.core.criterion import Criterion
from policylab.core.problem import Problem
from policylab.data.importer import DataImporter, DataImportError

FIXED_COLUMNS = ("id", "name", "description")


class CsvImporter(DataImporter):
    """Importe les alternatives depuis un CSV ; critères et contraintes sont fournis à part.

    Format : une ligne d'en-tête, puis une ligne par alternative.
        id ; name ; [description] ; <id d'un critère> ; <id d'un critère> ; ...
    Le séparateur (virgule ou point-virgule) est détecté automatiquement. Avec un
    point-virgule (export Excel français), la virgule décimale est acceptée.
    """

    def __init__(
        self,
        criteria: List[Criterion],
        constraints: Optional[List[Constraint]] = None,
        problem_id: str = "P1",
        name: str = "Problème importé",
        description: str = "",
        delimiter: Optional[str] = None,
    ):
        if not criteria:
            raise ValueError("Il faut définir au moins un critère pour importer des alternatives.")

        if delimiter is not None and delimiter not in (",", ";", "\t"):
            raise ValueError("Le séparateur doit être ',', ';' ou une tabulation.")

        self.criteria = criteria
        self.constraints = constraints or []
        self.problem_id = problem_id
        self.name = name
        self.description = description
        self.delimiter = delimiter

    def loads(self, text: str) -> Problem:
        text = text.lstrip("\ufeff")
        if not text.strip():
            raise DataImportError("le fichier est vide.")

        delimiter = self.delimiter or self._detect_delimiter(text)
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
        header = [cell.strip() for cell in rows[0]]

        kind = self._classify_columns(header)
        criterion_columns = [column for column, role in zip(header, kind) if role == "criterion"]
        self._check_criteria_columns(criterion_columns)

        alternatives = []
        for line_number, row in enumerate(rows[1:], start=2):
            if not any(cell.strip() for cell in row):
                continue  # ligne vide

            if len(row) != len(header):
                raise DataImportError(
                    f"ligne {line_number} : {len(row)} colonnes trouvées, {len(header)} attendues."
                )

            alternatives.append(self._build_alternative(line_number, header, kind, row, delimiter))

        return self._build_problem(alternatives)

    # --- en-tête ---

    @staticmethod
    def _detect_delimiter(text: str) -> str:
        first_line = next(line for line in text.splitlines() if line.strip())
        if first_line.count("\t") > max(first_line.count(";"), first_line.count(",")):
            return "\t"
        return ";" if first_line.count(";") > first_line.count(",") else ","

    @staticmethod
    def _classify_columns(header: List[str]) -> List[str]:
        roles = []
        for column in header:
            if not column:
                raise DataImportError("l'en-tête contient une colonne sans nom.")
            roles.append(column.lower() if column.lower() in FIXED_COLUMNS else "criterion")

        if len(set(header)) != len(header) or len(set(roles) - {"criterion"}) != len(
            [r for r in roles if r != "criterion"]
        ):
            raise DataImportError("l'en-tête contient des colonnes en double.")

        for required in ("id", "name"):
            if required not in roles:
                raise DataImportError(f"la colonne obligatoire '{required}' est absente.")

        return roles

    def _check_criteria_columns(self, columns: List[str]) -> None:
        expected = {criterion.id for criterion in self.criteria}

        missing = expected - set(columns)
        if missing:
            raise DataImportError(f"colonnes manquantes pour les critères : {sorted(missing)}.")

        unknown = set(columns) - expected
        if unknown:
            raise DataImportError(f"colonnes qui ne correspondent à aucun critère : {sorted(unknown)}.")

    # --- lignes ---

    @staticmethod
    def _build_alternative(line_number, header, kind, row, delimiter) -> Alternative:
        fields = {"id": "", "name": "", "description": ""}
        values = {}

        for column, role, cell in zip(header, kind, row):
            cell = cell.strip()
            if role == "criterion":
                values[column] = CsvImporter._parse_number(line_number, column, cell, delimiter)
            else:
                fields[role] = cell

        try:
            return Alternative(
                id=fields["id"], name=fields["name"], description=fields["description"], values=values
            )
        except ValueError as error:
            raise DataImportError(f"ligne {line_number} : {error}") from error

    @staticmethod
    def _parse_number(line_number: int, column: str, cell: str, delimiter: str) -> float:
        if not cell:
            raise DataImportError(f"ligne {line_number} : valeur manquante pour '{column}'.")

        text = cell.replace(",", ".") if delimiter != "," else cell
        try:
            value = float(text)
        except ValueError:
            raise DataImportError(
                f"ligne {line_number} : '{cell}' n'est pas un nombre (colonne '{column}')."
            ) from None

        if not math.isfinite(value):
            raise DataImportError(f"ligne {line_number} : valeur non finie pour '{column}'.")

        return value

    def _build_problem(self, alternatives: List[Alternative]) -> Problem:
        try:
            problem = Problem(
                id=self.problem_id,
                name=self.name,
                description=self.description,
                alternatives=alternatives,
                criteria=copy.deepcopy(self.criteria),
                constraints=copy.deepcopy(self.constraints),
            )
            problem.validate()
        except ValueError as error:
            raise DataImportError(str(error)) from error

        return problem