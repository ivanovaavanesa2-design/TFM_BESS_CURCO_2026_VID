"""

Que se puede medir y que no?
  - prevision perfecta y persistencia semanal: se pueden simular los 12 meses (solo necesitan el precio real)
  - SARIMAX solo: en todos los dias en que la columna Price_sarimax_pred existe (si es walk-forward fuera de
    muestra, vale para todo el año; COMPRUEBALO en tu script de entrenamiento)
  - hibrido: solo en validacion y test (mayo-septiembre 2026); fuera de ahi el XGBoost ya vio esos datos.
Para estimar el hibrido de un año completo se usan DOS aproximaciones, con sus hipotesis explicitas:
  (A) ingreso_perfecta(mes) x captura_hibrido_en_test            (la captura de verano se mantiene todo el año)
  (B) ingreso_persistencia(mes) + mejora_hibrido_sobre_persistencia_en_test
Ambas son CRITERIO PROPIO y se presentan como un rango, no como un dato medido.

Uso : py src\fase7a_anual.py      (LFP 4 h, PNNL 2023, con tope)
Sal.: data/fase7a_diario.csv, data/fase7a_mensual.csv, data/fase7a_anual.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from bess_utils import cargar_horario, dias_completos, simular, argumentos_bateria, DATA  # noqa: E402
from fase0_parametros_bateria import crear_bateria  # noqa: E402


def main():
    a = argumentos_bateria(argparse.ArgumentParser()).parse_args()
    bat = crear_bateria(a.tecnologia, 1.0, a.duracion, a.anio, a.modo)
    tope = None if a.sin_tope else bat.tope_ciclos_dia
    df = cargar_horario()
    dias = dias_completos(df, ["real", "pers7"])
    dias_sx = set(dias_completos(df, ["real", "sarimax"]))
    dias_hi = set(dias_completos(df, ["real", "hibrido"]))
    print("=" * 92)
    print(f"FASE 7a: AÑO COMPLETO | {bat.nombre} | tope {'ninguno' if tope is None else round(tope, 2)} | "
          f"{len(dias)} dias ({min(dias)} a {max(dias)})")
    print("=" * 92)

    r = simular(df, bat, ["perfecta", "pers7"], dias, tope)
    for nombre, conj in [("sarimax", dias_sx), ("hibrido", dias_hi)]:
        sub = [d for d in dias if d in conj]
        if sub:
            x = simular(df, bat, [nombre], sub, tope, verbose=False)
            r = r.merge(x, on="fecha", how="left")
        else:
            r[nombre] = np.nan
            r["ciclos_" + nombre] = np.nan
    r["fecha"] = pd.to_datetime(r["fecha"])
    r["anio"] = r["fecha"].dt.year
    r["mes"] = r["fecha"].dt.month
    r["estacion"] = r["mes"].map(lambda m: "verano (jun-sep)" if m in (6, 7, 8, 9) else
                                 "resto del año")
    r.to_csv(os.path.join(DATA, "fase7a_diario.csv"), index=False)

    cols = ["perfecta", "pers7", "sarimax", "hibrido"]
    print("\nINGRESO BRUTO MEDIO POR MES CALENDARIO (EUR/dia por MWh; promedio de todos los años disponibles)")
    mens = r.groupby("mes")[cols + ["ciclos_perfecta"]].mean()
    mens["dias"] = r.groupby("mes").size()
    print(mens.round(1).to_string())
    mens.to_csv(os.path.join(DATA, "fase7a_mensual.csv"))

    print("\nINGRESO BRUTO MEDIO POR AÑO Y ESTACION (EUR/dia por MWh)")
    pe = r.groupby(["anio", "estacion"])[cols].mean()
    pe["dias"] = r.groupby(["anio", "estacion"]).size()
    print(pe.round(1).to_string())

    # --- estimacion del año completo ---
    test = r[r["hibrido"].notna() & (r["fecha"] >= "2026-06-01")]
    cap_h = test["hibrido"].mean() / test["perfecta"].mean()
    mej_h = test["hibrido"].mean() - test["pers7"].mean()
    print(f"\nPARAMETROS DEL TEST (jun-sep 2026, {len(test)} dias): captura hibrido = {100 * cap_h:.1f} % de la perfecta; "
          f"mejora sobre persistencia semanal = {mej_h:+.2f} EUR/dia")
    anual = []
    for y in sorted(r["anio"].unique()):
        s = r[r["anio"] == y]
        n = len(s)
        completo = n >= 360
        # media diaria x 365 para años incompletos (2026 llega a 19-sep)
        perf = s["perfecta"].mean() * 365
        pers = s["pers7"].mean() * 365
        sx = s["sarimax"].mean() * 365 if s["sarimax"].notna().sum() > 0.8 * n else np.nan
        anual.append(dict(anio=y, dias_simulados=n, año_completo=completo, perfecta_eur_anio=perf,
                          persistencia7_eur_anio=pers, sarimax_eur_anio=sx,
                          hibrido_A_eur_anio=perf * cap_h, hibrido_B_eur_anio=pers + mej_h * 365,
                          captura_persistencia_pct=100 * pers / perf))
    an = pd.DataFrame(anual)
    an.to_csv(os.path.join(DATA, "fase7a_anual.csv"), index=False)
    print("\nESTIMACION ANUAL (EUR/año por MWh instalado; años incompletos = media diaria x 365)")
    print(an.round(0).to_string(index=False))

    # peso del verano frente al resto
    ver = r[r["estacion"].str.startswith("verano")]["perfecta"].mean()
    res = r[~r["estacion"].str.startswith("verano")]["perfecta"].mean()
    print(f"\nLa prevision perfecta gana de media {ver:.1f} EUR/dia en verano y {res:.1f} en el resto del año "
          f"(cociente verano/resto = {ver / res:.2f}). Si es >1, extrapolar el test al año SOBREESTIMA; si es <1, subestima.")
    print(f"Dias en que el tope de ciclos esta activo (perfecta usa >= 99 % del tope): "
          f"{100 * (r['ciclos_perfecta'] >= 0.99 * (tope or 99)).mean():.0f} %")
    print("\nFicheros: data/fase7a_diario.csv, fase7a_mensual.csv, fase7a_anual.csv")


if __name__ == "__main__":
    main()
