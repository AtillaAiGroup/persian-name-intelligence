"""Reproducible held-out evaluation on the bundled seed dataset.

Run this to see the exact accuracy — we deliberately do not hard-code a
marketing number into the README, because it depends on the seed set size.
"""
from persian_name_intelligence import NAMES, evaluate

for label_index, task in [(1, "gender"), (2, "origin")]:
    items = [(row[0], row[label_index]) for row in NAMES]
    accuracies = [evaluate(items, seed=seed).accuracy for seed in range(10)]
    mean = sum(accuracies) / len(accuracies)
    print(f"{task}: mean held-out accuracy={mean:.3f} "
          f"(10 stratified 75/25 splits, seeds 0-9, n={len(items)})")
