"""

FASE 5: cuanto dinero vale predecir bien? Se compara, en el periodo de test:
  perfecta  >  hibrido  >  sarimax solo  >  persistencia semanal / diaria
y se contrasta con Diebold-Mariano (1995, correccion de Harvey et al., 1997) si las
diferencias de ingreso son estadisticamente distintas de cero.
Tambien se relaciona el error de prediccion (MAE) con el ingreso que se pierde.

Uso : py src\fase5_valor_prediccion.py            (LFP 4 h, datos PNNL 2023, con tope de ciclos)
      py src\fase5_valor_prediccion.py --duracion 2
Sal.: data/fase5_diario.csv, data/fase5_resumen.csv, data/fase5_dm.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from bess_utils import (cargar_horario, dias_completos, simular, dm_test, ic_bootstrap,  # noqa: E402
                        argumentos_bateria, DATA)
from fase0_parametros_bateria import crear_bateria  # noqa: E402

ESTRATEGIAS = ["perfecta", "hibrido", "sarimax", "pers1", "pers7"]
NOMBRES = {"perfecta": "Prevision perfecta", "hibrido": "Hibrido (SARIMAX+XGBoost)",
           "sarimax": "SARIMAX solo", "pers1": "Persistencia diaria (D-1)",
           "pers7": "Persistencia semanal (D-7)"}


def main():
    a = argumentos_bateria(argparse.ArgumentParser()).parse_args()
    bat = crear_bateria(a.tecnologia, 1.0, a.duracion, a.anio, a.modo)
    tope = None if a.sin_tope else bat.tope_ciclos_dia
    df = cargar_horario()
    test = df[df["periodo"] == "test"]
    dias = [d for d in dias_completos(test, ["real", "hibrido", "sarimax", "pers1", "pers7"])]
    print("=" * 92)
    print(f"FASE 5: VALOR ECONOMICO DE LA PREDICCION | {bat.nombre} | tope ciclos: "
          f"{'ninguno' if tope is None else round(tope, 2)} | {len(dias)} dias de test")
    print("=" * 92)
    r = simular(df, bat, ESTRATEGIAS, dias, tope)
    r.to_csv(os.path.join(DATA, "fase5_diario.csv"), index=False)

    g = test.groupby("fecha")
    err = pd.DataFrame({
        "mae_hibrido": g.apply(lambda x: (x["real"] - x["hibrido"]).abs().mean()),
        "mae_sarimax": g.apply(lambda x: (x["real"] - x["sarimax"]).abs().mean()),
        "mae_pers1": g.apply(lambda x: (x["real"] - x["pers1"]).abs().mean()),
        "mae_pers7": g.apply(lambda x: (x["real"] - x["pers7"]).abs().mean()),
    }).loc[dias]

    per = r["perfecta"].mean()
    filas = []
    for e in ESTRATEGIAS:
        lo, hi = ic_bootstrap(r[e])
        mae = np.nan if e == "perfecta" else err["mae_" + e].mean()
        filas.append(dict(estrategia=NOMBRES[e], ingreso_dia=r[e].mean(), ic95_bajo=lo, ic95_alto=hi,
                          captura_pct=100 * r[e].mean() / per, perdida_vs_perfecta=per - r[e].mean(),
                          mae_eur_mwh=mae, ciclos_dia=r["ciclos_" + e].mean()))
    res = pd.DataFrame(filas)
    res.to_csv(os.path.join(DATA, "fase5_resumen.csv"), index=False)
    print("\nINGRESO BRUTO (EUR/dia por MWh instalado) en test")
    print(res.round(2).to_string(index=False))

    perd = {e: r["perfecta"] - r[e] for e in ESTRATEGIAS if e != "perfecta"}
    pares = [("hibrido", "sarimax"), ("hibrido", "pers7"), ("hibrido", "pers1"),
             ("sarimax", "pers7"), ("sarimax", "pers1"), ("pers1", "pers7")]
    dmf = []
    print("\nDIEBOLD-MARIANO sobre la perdida diaria frente a la prevision perfecta (DM<0: el primero pierde menos)")
    for x, y in pares:
        dm, p = dm_test(perd[x], perd[y])
        dif = r[x].mean() - r[y].mean()
        dmf.append(dict(A=NOMBRES[x], B=NOMBRES[y], ingreso_A_menos_B=dif, DM=dm, p_valor=p,
                        dias_A_gana=int((r[x] > r[y]).sum()), dias=len(r)))
        print(f"  {NOMBRES[x]:28s} vs {NOMBRES[y]:28s} dif {dif:+6.2f} EUR/dia | DM {dm:+6.2f} | p {p:.4f} | "
              f"gana A en {int((r[x] > r[y]).sum())}/{len(r)} dias")
    pd.DataFrame(dmf).to_csv(os.path.join(DATA, "fase5_dm.csv"), index=False)

    # relacion error -> dinero perdido (entre dias)
    print("\nERROR DE PREDICCION Y DINERO PERDIDO (correlacion entre dias; perdida = perfecta - estrategia)")
    for e in ["hibrido", "sarimax", "pers7"]:
        rho = np.corrcoef(err["mae_" + e].to_numpy(), perd[e].to_numpy())[0, 1]
        pen = np.polyfit(err["mae_" + e].to_numpy(), perd[e].to_numpy(), 1)[0]
        print(f"  {NOMBRES[e]:28s} corr(MAE diario, perdida) = {rho:.2f} | cada +1 EUR/MWh de MAE cuesta {pen:.2f} EUR/dia")

    # por tramos de volatilidad real (dias de spread alto/bajo)
    spread = test.groupby("fecha")["real"].agg(lambda x: x.max() - x.min()).loc[dias]
    r["tramo_spread"] = pd.qcut(spread.to_numpy(), 3, labels=["bajo", "medio", "alto"])
    print("\nINGRESO POR TERCIL DE SPREAD DIARIO REAL (EUR/dia por MWh)")
    print(r.groupby("tramo_spread", observed=True)[ESTRATEGIAS].mean().round(1).to_string())
    print("\nFicheros: data/fase5_diario.csv, fase5_resumen.csv, fase5_dm.csv")


if __name__ == "__main__":
    main()
