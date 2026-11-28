"""
que duracion (horas de almacenamiento) conviene instalar, y que parte del coste es potencia y que
parte es energia?

1) Reparto potencia/energia (CRITERIO PROPIO sobre datos PNNL): el coste total de inversion por kW de cada
   duracion h se ajusta a una recta   coste_kW = A + B * h   con las 5 duraciones de la fuente (2, 4, 6, 8, 10 h).
   A (EUR/kW) es la parte que se paga por potencia (inversor, conexion, obra) y B (EUR/kWh) la que se paga por
   energia (celdas). Se informa del R^2: si es ~1, el reparto es fiable.
2) Valor de cada hora extra: se simula la bateria de 1 MW con cada duracion y se mide el ingreso anual por MW.
   La hora marginal rinde cada vez menos (el spread util se agota); se compara con su coste (B).
3) Duracion optima: la que maximiza el VAN por MW (tasa descuento 8 % por defecto, igual que 7b).
Uso : py src\fase7c_dimensionado.py [--dias_paso 3] [--tasa 0.08] [--modo secundario]
Sal.: data/fase7c_costes_potencia_energia.csv, data/fase7c_duraciones.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from bess_utils import sufijo, cargar_backtest, dias_completos, simular, DATA  # noqa: E402
from fase0_parametros_bateria import crear_bateria, DATOS_PNNL  # noqa: E402
from fase7b_financiero import flujos, van  # noqa: E402

DURS = [2.0, 4.0, 6.0, 8.0, 10.0]
TECS = ["LFP", "NMC"]


def reparto(tec, anio):
    """Ajuste lineal coste_kW = A + B*h. Devuelve A, B, R2 para inversion y O&M."""
    out = {}
    for nombre, attr, esc in (("inversion", "capex_eur_kwh", None), ("om", "om_eur_kw_anio", "kw")):
        h = np.array(DURS)
        y = []
        for d in DURS:
            b = crear_bateria(tec, d, d, anio)       # 1 MW con d horas
            y.append(b.capex_eur_kwh * d if esc is None else b.om_eur_kw_anio)   # inversion en EUR/kW
        y = np.array(y)
        B, A = np.polyfit(h, y, 1)
        r2 = 1 - ((y - (A + B * h)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out[nombre] = (A, B, r2)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dias_paso", type=int, default=3)
    p.add_argument("--tasa", type=float, default=0.08)
    p.add_argument("--modo", default="primario", choices=["primario", "secundario"])
    a = p.parse_args()
    suf = sufijo(a)
    df = cargar_backtest()      # 12 meses fuera de muestra: el ingreso del hibrido es MEDIDO, no estimado
    dias = dias_completos(df, ["real", "hibrido", "pers7"])[::a.dias_paso]
    print("=" * 96)
    print(f"FASE 7c: DIMENSIONADO POR DURACION | bateria de 1 MW | tasa {100 * a.tasa:.0f} % | {len(dias)} dias")
    print("=" * 96)

    filas_cp = []
    print("\n1) REPARTO DEL COSTE ENTRE POTENCIA Y ENERGIA (ajuste lineal sobre las 5 duraciones PNNL)")
    for tec in TECS:
        for anio in (2023,):
            if (tec, anio) not in DATOS_PNNL:
                continue
            r = reparto(tec, anio)
            Ai, Bi, R2i = r["inversion"]
            Ao, Bo, R2o = r["om"]
            filas_cp.append(dict(tecnologia=tec, anio=anio, inv_potencia_eur_kw=Ai, inv_energia_eur_kwh=Bi, R2_inv=R2i,
                                 om_potencia_eur_kw_anio=Ao, om_energia_eur_kwh_anio=Bo, R2_om=R2o))
            print(f"  {tec} {anio}: inversion = {Ai:7.0f} EUR/kW (potencia) + {Bi:6.1f} EUR/kWh (energia), R2 = {R2i:.4f} | "
                  f"O&M = {Ao:5.1f} EUR/kW-año + {Bo:5.2f} EUR/kWh-año, R2 = {R2o:.3f}")
    pd.DataFrame(filas_cp).to_csv(os.path.join(DATA, f"fase7c_costes_potencia_energia{suf}.csv"), index=False)

    filas = []
    for tec in TECS:
        for anio in (2023,):
            if (tec, anio) not in DATOS_PNNL:
                continue
            for d in DURS:
                try:
                    bat = crear_bateria(tec, d, d, anio, a.modo)         # 1 MW, d MWh
                except KeyError:
                    continue      # sin DoD secundario en la fuente
                tope = bat.tope_ciclos_dia
                r = simular(df, bat, ["perfecta", "pers7", "hibrido"], dias, tope, verbose=False)
                ing = {"perfecta": r["perfecta"].mean() * 365, "persistencia": r["pers7"].mean() * 365,
                       "hibrido": r["hibrido"].mean() * 365}
                for esc, v in ing.items():
                    cf = flujos(bat, v)
                    filas.append(dict(tecnologia=tec, anio_datos=anio, duracion_h=d, escenario=esc,
                                      ingreso_anual_por_MW=v, ciclos_dia=r["ciclos_perfecta"].mean(),
                                      tope_ciclos_dia=tope, VAN_por_MW=van(cf, a.tasa),
                                      VAN_por_kWh=van(cf, a.tasa) / (d * 1000),
                                      inversion_por_MW=bat.capex_eur_kwh * d * 1000))
                print(f"  {tec} {anio} {d:4.0f} h: ingreso hibrido {ing['hibrido']:8.0f} EUR/MW-año | "
                      f"VAN {van(flujos(bat, ing['hibrido']), a.tasa):11.0f} EUR/MW | tope {tope:.2f}", flush=True)
    res = pd.DataFrame(filas)
    res.to_csv(os.path.join(DATA, f"fase7c_duraciones{suf}.csv"), index=False)

    print(f"\n2) INGRESO ANUAL POR MW Y VALOR DE CADA HORA EXTRA (escenario hibrido medido, EUR/MW-año)")
    for (tec, anio), g in res[res.escenario == "hibrido"].groupby(["tecnologia", "anio_datos"]):
        g = g.sort_values("duracion_h").reset_index(drop=True)
        g["ingreso_marginal_por_hora_extra"] = g["ingreso_anual_por_MW"].diff() / g["duracion_h"].diff()
        print(f"\n  {tec} {anio}")
        print(g[["duracion_h", "ingreso_anual_por_MW", "ingreso_marginal_por_hora_extra", "VAN_por_MW",
                 "VAN_por_kWh"]].round(0).to_string(index=False))
    print("\n3) DURACION QUE MAXIMIZA EL VAN POR MW (y por kWh invertido)")
    for esc in ("hibrido", "persistencia", "perfecta"):
        for (tec, anio), g in res[res.escenario == esc].groupby(["tecnologia", "anio_datos"]):
            b1 = g.loc[g["VAN_por_MW"].idxmax()]
            b2 = g.loc[g["VAN_por_kWh"].idxmax()]
            print(f"  {esc:10s} {tec} {anio}: mejor por MW = {b1.duracion_h:.0f} h (VAN {b1.VAN_por_MW:,.0f}); "
                  f"mejor por kWh = {b2.duracion_h:.0f} h (VAN {b2.VAN_por_kWh:,.0f} EUR/kWh)")
    print("\nOJO: la recta potencia/energia es un ajuste propio sobre 5 puntos de PNNL; los ingresos no incluyen "
          "servicios de ajuste, que premian mas la potencia que la energia (por eso el optimo real puede ser mas corto).")
    print("Ficheros: data/fase7c_costes_potencia_energia.csv, fase7c_duraciones.csv")


if __name__ == "__main__":
    main()
