import pytest
from persian_name_intelligence import NAMES, NameClassifier, evaluate, normalize_name, predict

def test_dataset_is_balanced_and_labelled():
    assert len(NAMES) >= 300
    female = sum(1 for _, g, _ in NAMES if g == "female")
    male = sum(1 for _, g, _ in NAMES if g == "male")
    assert female > 100 and male > 100
    assert all(o in {"persian", "arabic", "turkic", "other"} for _, _, o in NAMES)
    assert len({n for n, _, _ in NAMES}) == len(NAMES)  # no duplicates

def test_dictionary_lookup():
    p = predict("نیلوفر")
    assert (p.gender, p.origin, p.source) == ("female", "persian", "dictionary")
    assert predict("داریوش").gender == "male"
    assert predict("فاطمه").origin == "arabic"

def test_arabic_spelling_normalised():
    # علي with Arabic ي must resolve to علی
    assert normalize_name("علي") == "علی"
    assert predict("علي").gender == "male"

def test_unseen_name_uses_model_with_probability():
    p = predict("مهرانه")  # plausible female name, not in the seed set
    assert p.source == "model"
    assert p.gender == "female"
    assert 0.5 < p.gender_probability <= 1.0

def test_empty_name_rejected():
    with pytest.raises(ValueError):
        predict("   ")

def test_held_out_gender_accuracy_is_reported_honestly():
    items = [(n, g) for n, g, _ in NAMES]
    result = evaluate(items, seed=42)
    assert result.n_train + result.n_test == len(NAMES)
    # The seed set is small; we assert a sane floor, not a marketing number.
    # The exact reproducible figure is printed by examples/evaluate.py.
    assert result.accuracy > 0.70

def test_classifier_is_deterministic():
    a, b = NameClassifier().predict("سارینا"), NameClassifier().predict("سارینا")
    assert a == b
