from typing import Dict, List

from policylab.methods.base import ScoringMethod, Solver, WeightingMethod


class MethodRegistry:
    """Catalogue des méthodes disponibles, retrouvées par leur nom.

    Ajouter une méthode = implémenter l'interface correspondante et l'enregistrer ici :
    aucun autre module n'est modifié.
    """

    def __init__(self) -> None:
        self._weighting: Dict[str, WeightingMethod] = {}
        self._scoring: Dict[str, ScoringMethod] = {}
        self._solvers: Dict[str, Solver] = {}

    def register_weighting(self, method: WeightingMethod, replace: bool = False) -> None:
        self._register(self._weighting, method, WeightingMethod, replace)

    def register_scoring(self, method: ScoringMethod, replace: bool = False) -> None:
        self._register(self._scoring, method, ScoringMethod, replace)

    def register_solver(self, method: Solver, replace: bool = False) -> None:
        self._register(self._solvers, method, Solver, replace)

    def get_weighting(self, name: str) -> WeightingMethod:
        return self._get(self._weighting, name, "pondération")

    def get_scoring(self, name: str) -> ScoringMethod:
        return self._get(self._scoring, name, "évaluation")

    def get_solver(self, name: str) -> Solver:
        return self._get(self._solvers, name, "résolution")

    def available(self) -> Dict[str, List[str]]:
        return {
            "weighting": sorted(self._weighting),
            "scoring": sorted(self._scoring),
            "solvers": sorted(self._solvers),
        }

    @staticmethod
    def _register(store: dict, method, interface: type, replace: bool) -> None:
        if not isinstance(method, interface):
            raise TypeError(f"La méthode doit implémenter {interface.__name__}.")

        name = method.get_name()
        if not name.strip():
            raise ValueError("Le nom de la méthode est obligatoire.")

        if name in store and not replace:
            raise ValueError(f"Une méthode nommée '{name}' est déjà enregistrée.")

        store[name] = method

    @staticmethod
    def _get(store: dict, name: str, kind: str):
        if name not in store:
            raise KeyError(
                f"Méthode de {kind} inconnue : '{name}'. Disponibles : {sorted(store)}."
            )
        return store[name]


def create_default_registry() -> MethodRegistry:
    """Registre avec les méthodes qui n'ont pas besoin de paramètres.

    AhpWeighting n'y figure pas : il dépend des comparaisons saisies par l'utilisateur,
    il s'enregistre donc au moment où elles sont connues.
    """
    from policylab.methods.scoring.topsis import TopsisScoring
    from policylab.methods.solvers.greedy import GreedySolver
    from policylab.methods.solvers.linear_programming import LinearProgrammingSolver
    from policylab.methods.weighting.manual import ManualWeighting

    registry = MethodRegistry()
    registry.register_weighting(ManualWeighting())
    registry.register_scoring(TopsisScoring())
    registry.register_solver(GreedySolver())
    registry.register_solver(LinearProgrammingSolver())
    return registry