from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union

from policylab.core.problem import Problem


class DataImportError(ValueError):
    """Fichier de données illisible ou incohérent (le message indique où et pourquoi)."""


class DataImporter(ABC):
    """Construit un Problem à partir d'un fichier ou d'un texte."""

    @abstractmethod
    def loads(self, text: str) -> Problem:
        """Construit le problème à partir du contenu du fichier (utile pour un upload)."""

    def load(self, path: Union[str, Path]) -> Problem:
        path = Path(path)

        try:
            text = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            raise DataImportError(f"Fichier introuvable : {path}") from None
        except UnicodeDecodeError:
            raise DataImportError(f"{path.name} : le fichier doit être encodé en UTF-8.") from None

        try:
            return self.loads(text)
        except DataImportError as error:
            raise DataImportError(f"{path.name} : {error}") from error