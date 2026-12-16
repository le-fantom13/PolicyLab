"""Interfaces des méthodes de calcul (patron Strategy).

Un calcul se fait en trois étapes enchaînées par DecisionService :
    1. pondération  -> poids des critères
    2. évaluation   -> score de chaque alternative
    3. génération   -> scénarios respectant les contraintes
"""
from abc import ABC, abstractmethod
from typing import Dict, List

from policylab.core.problem import Problem
from policylab.core.scenario import Scenario


class WeightingMethod(ABC):
    """Étape 1 : détermine les poids des critères."""

    @abstractmethod
    def get_name(self) -> str:
        """Nom unique de la méthode (utilisé par le registre et dans la Resolution)."""

    @abstractmethod
    def compute_weights(self, problem: Problem) -> Dict[str, float]:
        """Retourne {id du critère: poids}."""


class ScoringMethod(ABC):
    """Étape 2 : attribue un score à chaque alternative."""

    @abstractmethod
    def get_name(self) -> str:
        """Nom unique de la méthode."""

    @abstractmethod
    def score(self, problem: Problem, weights: Dict[str, float]) -> Dict[str, float]:
        """Retourne {id de l'alternative: score}."""


class Solver(ABC):
    """Étape 3 : génère des scénarios réalisables à partir des scores."""

    @abstractmethod
    def get_name(self) -> str:
        """Nom unique de la méthode."""

    @abstractmethod
    def solve(self, problem: Problem, scores: Dict[str, float]) -> List[Scenario]:
        """Retourne les scénarios trouvés (liste vide si aucun n'est réalisable)."""