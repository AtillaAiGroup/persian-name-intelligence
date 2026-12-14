# Persian Name Intelligence

**Gender and origin classification for Persian first names — dictionary-first,
with a character n-gram Naive Bayes model implemented from scratch for unseen
names, and a transparent hand-curated seed dataset.**

[![CI](https://github.com/AtillaAiGroup/persian-name-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/AtillaAiGroup/persian-name-intelligence/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![AtillAI](https://img.shields.io/badge/by-AtillAI-orange)](https://atillai.ir)

![Held-out accuracy per seed for gender and origin, and seed-dataset composition by gender and origin](docs/assets/results.svg)

![Architecture: normalisation, dictionary lookup, and character n-gram Naive Bayes fallback for unseen names](docs/assets/architecture.svg)

*Figures are generated from live measurements, not illustrations — regenerate with
`PYTHONPATH=src python3 scripts/plot_results.py` (10 stratified 75/25 splits, seeds 0–9).*

CRM, banking, insurance and registry systems in Iran constantly need to infer
gender from a first name (for salutations, data cleaning, deduplication).
This library does it with an auditable hybrid design: exact lookup over a
bundled seed dataset first, a fully inspectable statistical model second,
and a `source` field on every prediction so downstream systems know which
path produced the answer and can route low-confidence guesses to review.

## Quickstart

```bash
pip install git+https://github.com/AtillaAiGroup/persian-name-intelligence.git
```

```python
from persian_name_intelligence import predict

predict("نیلوفر")   # Prediction(gender='female', origin='persian', source='dictionary', ...)
predict("داریوش")   # Prediction(gender='male',   origin='persian', source='dictionary', ...)
predict("مهرانه")   # unseen name -> character n-gram model, source='model'
predict("علي")      # Arabic spelling is normalised to علی first
```

Zero runtime dependencies. Python 3.10+.

## How it works

```mermaid
flowchart LR
    A[First name] --> B[normalize_name<br/>ي/ك · diacritics · ZWNJ]
    B --> C{In seed<br/>dictionary?}
    C -->|yes| D[Exact label<br/>source = dictionary]
    C -->|no| E[Char n-gram Naive Bayes<br/>boundary + suffix features]
    E --> F[Posterior probabilities<br/>source = model]
```

Gender in Persian given names is carried largely by morphology — endings
such as ـه/ـا/ـین, religious and heroic stems — so character n-grams with
explicit start/end markers plus suffix features capture most of the signal
in a model small enough to audit name by name. No black box, no model
download, trains in milliseconds.

## Dataset — provenance, stated plainly

- **308 names** (149 female, 159 male), **hand-curated** by AtillAI from
  common given names in contemporary Iran, each labelled with gender and an
  approximate etymological origin (`persian` / `arabic` / `turkic` / `other`).
- It is a **seed set**, not a census extract and not frequency-weighted.
  Origin labels follow common onomastic usage and are approximate for names
  that travelled between languages centuries ago.
- No personal data: dictionary given names only.

## Measured performance (reproducible)

Held-out evaluation on the seed set itself — run
[`examples/evaluate.py`](examples/evaluate.py) to reproduce exactly:

```
gender: mean held-out accuracy=0.727 (10 stratified 75/25 splits, seeds 0-9, n=308)
origin: mean held-out accuracy=0.649 (10 stratified 75/25 splits, seeds 0-9, n=308)
```

Read those numbers correctly: they measure the **model fallback on unseen
names** from a deliberately small seed set. Names in the dictionary are
exact by construction. We publish the honest held-out figure instead of a
marketing number — and the gap between the two is precisely what a larger
frequency-weighted name database closes (see Production).

## API

| Symbol | Purpose |
|---|---|
| `predict(name)` | Gender + origin `Prediction` with probabilities and `source` |
| `NameClassifier(names=NAMES)` | Classifier over a custom dataset |
| `CharNGramNB` | The from-scratch n-gram Naive Bayes model |
| `evaluate(items, seed=42)` | Stratified held-out evaluation |
| `normalize_name(name)` | Arabic/Persian code-point normalisation |
| `NAMES` | The bundled seed dataset (name, gender, origin) |

## Roadmap

- [ ] Community-grown dataset with per-name sources (PRs welcome — see CONTRIBUTING)
- [ ] Compound-name segmentation (امیرعلی، محمدحسین، فاطمه‌زهرا)
- [ ] Transliteration input (Latin-script Persian names)
- [ ] Calibration of model probabilities on held-out data

## Production version & enterprise support

This open-source core is complete and usable as-is — it is not a crippled
demo. What AtillAI offers commercially, for teams that need to ship to
production rather than experiment, is the layer around it:

- A much larger, frequency-weighted Iranian name database (registry-scale coverage, compound names, regional variants) — the difference between seed-set accuracy and production accuracy
- Batch enrichment APIs for CRM/banking/insurance data cleaning, with confidence thresholds and review queues
- Deduplication and record-linkage tuned for Persian names
- On-premise deployment for regulated data

Engagements start with a technical assessment of your data and constraints,
not a sales call. Contact: **[atillai.ir](https://atillai.ir)**.

## Citation

```bibtex
@software{atillai_persian_name_intelligence,
  author  = {AtillAI (Fardis Data Pardazan Atilla)},
  title   = {Persian Name Intelligence},
  year    = {2026},
  url     = {https://github.com/AtillaAiGroup/persian-name-intelligence}
}
```

## License

MIT — see [LICENSE](LICENSE). Built and maintained by
[AtillAI](https://atillai.ir), Tabriz, Iran.


## خلاصه فارسی

تشخیص جنسیت و خاستگاه (فارسی/عربی/ترکی/سایر) نام‌های کوچک فارسی:
ابتدا جست‌وجوی دقیق در واژه‌نامهٔ همراه کتابخانه (۳۰۸ نام گزینش‌شدهٔ
شفاف) و برای نام‌های دیده‌نشده، مدل آماری «بیز ساده» روی n-gramهای
حرفی که از صفر پیاده‌سازی شده است. دقت مدل روی دادهٔ کنارگذاشته‌شده
به‌صورت شفاف و قابل بازتولید گزارش شده است (جنسیت: ۰٫۷۲۷). پایگاه
دادهٔ بزرگ و وزن‌دار فراوانی برای کاربرد سازمانی از طریق
[atillai.ir](https://atillai.ir) ارائه می‌شود.
