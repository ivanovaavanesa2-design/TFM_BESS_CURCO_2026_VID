
import os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RUTA = os.path.join(BASE, "..", "data", "dataset_final_v3.csv")

d = pd.read_csv(RUTA, parse_dates=["datetime"])
n = d.groupby(d["datetime"].dt.date).size()
raros = n[n != 24]

print(f"Dias totales: {len(n)} | dias con != 24 h: {len(raros)}")
print(raros.to_string())

ini, fin = pd.Timestamp("2026-06-01").date(), pd.Timestamp("2026-09-20").date()
en_test = raros[(raros.index >= ini) & (raros.index <= fin)]
print(f"\nDe ellos en el periodo de test (2026-06-01 a 2026-09-20): {len(en_test)}")
if len(en_test):
    print(en_test.to_string())