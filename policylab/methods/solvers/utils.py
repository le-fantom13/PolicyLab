import math
from typing import Dict

from policylab.core.problem import Problem


def validate_scores(problem: Problem, scores: Dict[str, float]) -> None:
    """Vérifie qu'il y a un score fini et positif (ou nul) pour chaque alternative."""
    alternative_ids = {a.id for a in problem.alternatives}

    missing = alternative_ids - set(scores)
    if missing:
        raise ValueError(f"Scores manquants pour les alternatives : {sorted(missing)}.")

    for alternative_id in sorted(alternative_ids):
        score = scores[alternative_id]
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"Le score de l'alternative '{alternative_id}' doit être numérique.")
        if not math.isfinite(score) or score < 0:
            raise ValueError(
                f"Le score de l'alternative '{alternative_id}' doit être un nombre positif ou nul."
            )