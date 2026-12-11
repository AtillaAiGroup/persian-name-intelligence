"""Predict gender/origin for known and unseen Persian names."""
from persian_name_intelligence import predict

for name in ["نیلوفر", "داریوش", "فاطمه", "آیلین", "مهرانه", "کیانمهر"]:
    p = predict(name)
    print(f"{p.name:10s} gender={p.gender:6s} ({p.gender_probability:.2f})  "
          f"origin={p.origin:8s} ({p.origin_probability:.2f})  via {p.source}")
