# -*- coding: utf-8 -*-
"""Fase 8b. TIR, VAN y capex maximo con el ingreso MEDIDO en el backtest de 12 meses (fase8), 10 MW / 40 MWh.
Mismas hipotesis que fase7e. Entrada: data/fase8_resumen.csv y fase8_resumen_sec.csv. Salida: data/fase8b_economia.csv"""
import os, sys
import numpy as np, pandas as pd
from scipy.optimize import brentq
D = sys.argv[1] if len(sys.argv) > 1 else "data"
U = 1.0813; P, E, L = 10.0, 40.0, 16
OM = 4.59 / U; REC = 2.65 / U
C = {"PNNL 2023 (EE. UU.)": 404.66 / U, "NREL 2025 (EE. UU.)": 321 / U, "BloombergNEF 2025 (Europa)": 177 / U, "Ember oct-2025": 125 / U}
def lee(f): return pd.read_csv(os.path.join(D, f), index_col=0)["valor"]
r80, r60 = lee("fase8_resumen.csv"), lee("fase8_resumen_sec.csv")
filas = []
for modo, r in (("DoD 80 %", r80), ("DoD 60 %", r60)):
    for est in ("hibrido", "pers7", "perfecta"):
        ing = float(r[f"ingreso_anual_{est}"])
        f = np.full(L, ing * E - OM * P * 1000); f[-1] -= REC * E * 1000
        van = lambda x, I0: -I0 + sum(v / (1 + x) ** (t + 1) for t, v in enumerate(f))
        cm = lambda x: sum(v / (1 + x) ** (t + 1) for t, v in enumerate(f)) / (E * 1000)
        for n, c in C.items():
            I0 = c * E * 1000
            try: tir = 100 * brentq(lambda x: van(x, I0), -0.6, 1.0)
            except ValueError: tir = np.nan
            filas.append(dict(modo=modo, prevision=est, ingreso_eur_MWh_anio=ing, fuente=n, coste_eur_kwh=c, TIR_pct=tir,
                              VAN_8_eur=van(0.08, I0), capex_max_6=cm(0.06), capex_max_8=cm(0.08), capex_max_10=cm(0.10)))
o = pd.DataFrame(filas); o.to_csv(os.path.join(D, "fase8b_economia.csv"), index=False)
print(o.round(2).to_string())
