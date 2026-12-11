"""Character n-gram Naive Bayes, implemented from scratch.

Why this model for Persian names? Gender in Persian given names is carried
largely by morphology — endings such as ـه/ـا/ـین for many female names,
religious and heroic stems for many male names — so character n-grams with
explicit start/end markers capture most of the signal with a tiny,
fully-inspectable model. Naive Bayes with Laplace smoothing trains in
milliseconds, needs no dependencies, and its per-n-gram log-likelihoods can
be audited name by name, which matters when the output feeds a registry or
a CRM rather than a demo.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

_ARABIC_TO_PERSIAN = {"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ؤ": "و"}
_DIACRITICS = re.compile("[\u064b-\u0652\u0670\u0640]")


def normalize_name(name: str) -> str:
    """Normalise a name for lookup/model input: unify Arabic/Persian code
    points, strip diacritics and spaces/ZWNJ (names are single tokens)."""
    name = name.strip()
    for src, dst in _ARABIC_TO_PERSIAN.items():
        name = name.replace(src, dst)
    name = _DIACRITICS.sub("", name)
    return re.sub(r"[\s\u200c]+", "", name)


def char_ngrams(name: str, ngram_range: tuple[int, int] = (2, 4)) -> list[str]:
    """Character n-grams with ``^``/``$`` boundary markers.

    Boundary markers are what let the model learn prefixes and — crucially
    for Persian names — suffixes.
    """
    padded = f"^{name}$"
    lo, hi = ngram_range
    grams: list[str] = []
    for n in range(lo, hi + 1):
        grams.extend(padded[i:i + n] for i in range(len(padded) - n + 1))
    # Boundary grams carry the morphology (prefixes/suffixes); weight them
    # by repetition, and add explicit suffix features of length 1-3.
    grams.extend(g for g in list(grams) if g.startswith("^") or g.endswith("$"))
    grams.extend(f"suf{length}:{name[-length:]}" for length in (1, 2, 3) if len(name) >= length)
    grams.extend(f"pre{length}:{name[:length]}" for length in (2, 3) if len(name) >= length)
    return grams


class CharNGramNB:
    """Multinomial Naive Bayes over character n-grams."""

    def __init__(self, ngram_range: tuple[int, int] = (2, 4), alpha: float = 1.0) -> None:
        self.ngram_range = ngram_range
        self.alpha = alpha
        self.classes_: list[str] = []
        self._log_prior: dict[str, float] = {}
        self._counts: dict[str, Counter[str]] = {}
        self._totals: dict[str, int] = {}
        self._vocab: set[str] = set()

    def fit(self, names: list[str], labels: list[str]) -> "CharNGramNB":
        """Train on parallel ``names``/``labels`` lists."""
        if len(names) != len(labels) or not names:
            raise ValueError("names and labels must be non-empty and equal length")
        self.classes_ = sorted(set(labels))
        class_counts = Counter(labels)
        self._log_prior = {
            c: math.log(class_counts[c] / len(labels)) for c in self.classes_
        }
        self._counts = {c: Counter() for c in self.classes_}
        for name, label in zip(names, labels):
            grams = char_ngrams(normalize_name(name), self.ngram_range)
            self._counts[label].update(grams)
            self._vocab.update(grams)
        self._totals = {c: sum(cnt.values()) for c, cnt in self._counts.items()}
        return self

    def predict_proba(self, name: str) -> dict[str, float]:
        """Posterior probability per class (softmax of log-posteriors)."""
        if not self.classes_:
            raise RuntimeError("model is not fitted")
        grams = char_ngrams(normalize_name(name), self.ngram_range)
        vocab_size = len(self._vocab)
        log_post: dict[str, float] = {}
        for c in self.classes_:
            denom = self._totals[c] + self.alpha * vocab_size
            score = self._log_prior[c]
            counts = self._counts[c]
            for gram in grams:
                score += math.log((counts.get(gram, 0) + self.alpha) / denom)
            log_post[c] = score
        peak = max(log_post.values())
        exps = {c: math.exp(s - peak) for c, s in log_post.items()}
        total = sum(exps.values())
        return {c: v / total for c, v in exps.items()}

    def predict(self, name: str) -> str:
        """Most probable class label."""
        proba = self.predict_proba(name)
        return max(proba, key=lambda c: proba[c])


@dataclass(frozen=True)
class EvalResult:
    """Held-out evaluation summary (honest, reproducible, seed-fixed)."""

    accuracy: float
    n_train: int
    n_test: int
    confusion: dict[tuple[str, str], int]


def stratified_split(
    items: list[tuple[str, str]], *, test_ratio: float = 0.25, seed: int = 42
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Deterministic stratified split of (name, label) pairs."""
    rng = random.Random(seed)
    by_label: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for item in items:
        by_label[item[1]].append(item)
    train, test = [], []
    for label in sorted(by_label):
        group = by_label[label][:]
        rng.shuffle(group)
        cut = max(1, round(len(group) * test_ratio))
        test.extend(group[:cut])
        train.extend(group[cut:])
    return train, test


def evaluate(items: list[tuple[str, str]], *, seed: int = 42) -> EvalResult:
    """Train on a stratified 75% split and report held-out accuracy."""
    train, test = stratified_split(items, seed=seed)
    model = CharNGramNB().fit([n for n, _ in train], [label for _, label in train])
    confusion: Counter[tuple[str, str]] = Counter()
    correct = 0
    for name, label in test:
        predicted = model.predict(name)
        confusion[(label, predicted)] += 1
        correct += int(predicted == label)
    return EvalResult(correct / len(test), len(train), len(test), dict(confusion))
