"""Persian name intelligence: gender + origin classification.

Hybrid design: an exact dictionary lookup over the bundled seed dataset
(308 hand-curated names) first; unseen names fall back to a
character n-gram Naive Bayes model trained on the same data. The
``source`` field of every prediction says which path produced it, so
downstream systems can route low-confidence model guesses to review.

Example:
    >>> from persian_name_intelligence import predict
    >>> predict("نیلوفر").gender
    'female'
    >>> predict("داریوش").gender
    'male'
"""
from __future__ import annotations

from dataclasses import dataclass

from .data import GENDERS, NAMES, ORIGINS
from .model import CharNGramNB, EvalResult, evaluate, normalize_name

__version__ = "0.1.0"
__all__ = [
    "GENDERS", "NAMES", "ORIGINS", "CharNGramNB", "EvalResult",
    "NameClassifier", "Prediction", "evaluate", "normalize_name", "predict",
]


@dataclass(frozen=True)
class Prediction:
    """Gender/origin prediction with provenance."""

    name: str
    gender: str
    gender_probability: float
    origin: str
    origin_probability: float
    source: str  # "dictionary" | "model"


class NameClassifier:
    """Dictionary-first Persian name classifier with NB fallback."""

    def __init__(self, names: tuple[tuple[str, str, str], ...] = NAMES) -> None:
        self._dictionary = {
            normalize_name(n): (g, o) for n, g, o in names
        }
        self._gender_model = CharNGramNB().fit(
            [n for n, _, _ in names], [g for _, g, _ in names]
        )
        self._origin_model = CharNGramNB().fit(
            [n for n, _, _ in names], [o for _, _, o in names]
        )

    def predict(self, name: str) -> Prediction:
        """Predict gender and origin for one first name."""
        key = normalize_name(name)
        if not key:
            raise ValueError("name must not be empty")
        if key in self._dictionary:
            gender, origin = self._dictionary[key]
            return Prediction(name, gender, 1.0, origin, 1.0, "dictionary")
        gender_proba = self._gender_model.predict_proba(key)
        origin_proba = self._origin_model.predict_proba(key)
        gender = max(gender_proba, key=lambda c: gender_proba[c])
        origin = max(origin_proba, key=lambda c: origin_proba[c])
        return Prediction(
            name, gender, round(gender_proba[gender], 4),
            origin, round(origin_proba[origin], 4), "model",
        )


_DEFAULT = NameClassifier()


def predict(name: str) -> Prediction:
    """Predict gender/origin using the bundled classifier."""
    return _DEFAULT.predict(name)
