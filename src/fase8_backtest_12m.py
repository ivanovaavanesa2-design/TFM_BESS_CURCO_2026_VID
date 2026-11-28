# -*- coding: utf-8 -*-
"""Fase 8. Bateria LFP 4 h sobre el backtest de 12 meses (oct-2025 a sep-2026), prevision fuera de muestra.
Entrada: data/backtest_predicciones.csv (real, pred=hibrido, sarimax, naive_168=persistencia semanal)
Estrategias (decision con la prevision, liquidacion al precio real): perfecta, hibrido, sarimax, pers7.
Salida: data/fase8_diario{suf}.csv, fase8_mensual{suf}.csv, fase8_resumen{suf}.csv
Uso: py fase8_backtest_12m.py [--modo primario|secundario]
"""
import argparse, os, sys
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, BASE)
from bess_utils import dias_completos, simular, dm_test, ic_bootstrap, DATA, sufijo, argumentos_bateria
from fase0_parametros_bateria import crear_bateria

a = argumentos_bateria(argparse.ArgumentParser()).parse_args()
suf = sufijo(a)
bat = crear_bateria(a.tecnologia, 1.0, a.duracion, a.anio, a.modo)
tope = None if a.sin_tope else bat.tope_ciclos_dia
df = pd.read_csv(os.path.join(DATA, "backtest_predicciones.csv"), parse_dates=["datetime"])
df = df.rename(columns={"pred": "hibrido", "naive_168": "pers7"}).sort_values("datetime").reset_index(drop=True)
df["fecha"] = df["datetime"].dt.date; df["hora"] = df["datetime"].dt.hour
E = ["perfecta", "hibrido", "sarimax", "pers7"]
dias = dias_completos(df, ["real", "hibrido", "sarimax", "pers7"])
print(f"{bat.nombre} | tope {tope} | {len(dias)} dias completos", flush=True)
r = simular(df, bat, E, dias, tope)
r["fecha"] = pd.to_datetime(r["fecha"]); r["mes"] = r["fecha"].dt.to_period("M").astype(str)
r.to_csv(os.path.join(DATA, f"fase8_diario{suf}.csv"), index=False)
m = r.groupby("mes")[E].mean(); m["dias"] = r.groupby("mes").size()
m["captura_hibrido_%"] = 100 * m.hibrido / m.perfecta; m["captura_pers7_%"] = 100 * m.pers7 / m.perfecta
m.round(2).to_csv(os.path.join(DATA, f"fase8_mensual{suf}.csv"))
res = {}
for e in E:
    res[f"ingreso_medio_dia_{e}"] = r[e].mean()
    res[f"ingreso_anual_{e}"] = 365 * r[e].mean()
    res[f"IC95_anual_{e}"] = tuple(365 * np.array(ic_bootstrap(r[e])))
res["captura_hibrido_%"] = 100 * r.hibrido.mean() / r.perfecta.mean()
res["captura_pers7_%"] = 100 * r.pers7.mean() / r.perfecta.mean()
res["captura_sarimax_%"] = 100 * r.sarimax.mean() / r.perfecta.mean()
res["DM_hibrido_vs_pers7"], res["p_DM_hibrido_vs_pers7"] = dm_test(r.perfecta - r.hibrido, r.perfecta - r.pers7)
res["DM_hibrido_vs_sarimax"], res["p_DM_hibrido_vs_sarimax"] = dm_test(r.perfecta - r.hibrido, r.perfecta - r.sarimax)
res["ciclos_medios_dia_hibrido"] = r.ciclos_hibrido.mean()
pd.Series(res).astype(str).to_csv(os.path.join(DATA, f"fase8_resumen{suf}.csv"), header=["valor"])
print(m.round(2).to_string()); print(pd.Series(res).to_string())
