"""

PLANTEmIENTO (una sola forma de contar el desgaste, sin duplicar):
  - Presupuesto diario de ciclos = ciclos de vida / (vida de calendario x 365).
        LFP 2023: 2.400 / (16 x 365) = 0,41 ciclos/dia.
    El optimizador puede ciclar hasta ese tope sin pagar nada extra por ciclo.
    Por encima del tope cada ciclo adelantaria el fin de vida y costaria capex/N
    (LFP: ~156 EUR por MWh de capacidad y ciclo), mucho mas de lo que deja un ciclo
    extra; por eso el tope es una buena aproximacion. (CRITERIO PROPIO.)
  - Costes diarios, repartidos linealmente en la vida de calendario (CRITERIO PROPIO,
    sin tasa de descuento):
        capital   = coste instalado / (vida x 365)
        O&M       = O&M fijo (EUR/kW-anio) x potencia / 365
        garantia  = garantia (EUR/kWh-anio) x kWh x (vida-3) / (vida x 365)  [desde el anio 4]
        reciclaje = reciclaje (EUR/kWh) x kWh / (vida x 365)
  - Beneficio final = ingreso bruto - costes diarios.

DURACIONES: ahora hay un coste real por duracion (2, 4, 6, 8 h), asi que SI se comparan.
Uso : py src\\fase2_degradacion.py
Sale: data/fase2_comparacion_tecnologias.csv
"""
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from fase0_parametros_bateria import crear_bateria, TECNOLOGIAS_ESTUDIO, DATOS_PNNL  # noqa: E402
from fase1_optimizador_lp import optimizar_dia, liquidar  # noqa: E402

DATA = os.path.join(BASE_DIR, "..", "data")
DURACIONES = [2, 4, 6, 8]
ANIOS = [2023]   # parametros PNNL 2023; el coste de inversion actual se aplica en fase8b


def evaluar(df, dias, bat, tope_ciclos):
    E_util = (bat.soc_max - bat.soc_min) * bat.energia_mwh
    bruto_p = bruto_m = ciclos_m = 0.0
    for dia in dias:
        g = df[df["fecha"] == dia].sort_values("hora")
        real, pred = g["precio_real"].to_numpy(), g["precio_pred"].to_numpy()
        cp, dp, _ = optimizar_dia(real, bat, 0.0, max_ciclos_dia=tope_ciclos)
        cm, dm, _ = optimizar_dia(pred, bat, 0.0, max_ciclos_dia=tope_ciclos)
        bruto_p += liquidar(cp, dp, real)
        bruto_m += liquidar(cm, dm, real)
        ciclos_m += dm.sum() / E_util
    n = len(dias)
    return bruto_p / n, bruto_m / n, ciclos_m / n


from bess_utils import dias_completos  # noqa: E402


def main():
    from bess_utils import cargar_backtest
    df = cargar_backtest().rename(columns={"real": "precio_real", "hibrido": "precio_pred"})
    dias = dias_completos(df, ["precio_real", "precio_pred", "sarimax", "pers7"])
    print("=" * 96)
    print(f"FASE 2: COSTES REALES Y COMPARACION ({len(dias)} dias del backtest de 12 meses, 1 MWh; parametros PNNL 2023)")
    print("=" * 96)

    filas = []
    for anio in ANIOS:
        for tec in TECNOLOGIAS_ESTUDIO:
            if (tec, anio) not in DATOS_PNNL:
                print(f"[aviso] sin datos de {tec} para {anio}: se omite (falta la captura).")
                continue
            for dur in DURACIONES:
                bat = crear_bateria(tec, energia_mwh=1.0, duracion_h=dur, anio=anio)
                tope = bat.tope_ciclos_dia
                perf, mod, ciclos = evaluar(df, dias, bat, tope)
                c = bat.costes_dia()
                final = mod - c["total"]
                fila = dict(anio=anio, tecnologia=tec, duracion_h=dur, tope_ciclos_dia=tope,
                            ciclos_dia=ciclos, bruto_perfecta_dia=perf, bruto_modelo_dia=mod,
                            captura=mod / perf if perf > 1 else np.nan,
                            coste_capital_dia=c["capital"], coste_om_dia=c["om"],
                            coste_garantia_dia=c["garantia"], coste_reciclaje_dia=c["reciclaje"],
                            coste_total_dia=c["total"], final_dia_por_MWh=final,
                            final_dia_por_MW=final * dur,
                            capex_eur_kwh=bat.capex_eur_kwh,
                            capex_maximo_eur_kwh=(mod - c["om"] - c["garantia"] - c["reciclaje"])
                            * bat.vida_calendario_anios * 365 / 1000.0)
                filas.append(fila)
                print(f"{anio} {tec:16s} {dur:2d}h | tope {tope:.2f} usa {ciclos:.2f} ciclos/dia | "
                      f"bruto {mod:6.1f} (perfecta {perf:6.1f}) | costes {c['total']:6.1f} | "
                      f"FINAL {final:7.1f} EUR/dia por MWh")
    res = pd.DataFrame(filas)
    res.to_csv(os.path.join(DATA, "fase2_comparacion_tecnologias.csv"), index=False)

    for anio in ANIOS:
        r = res[(res.anio == anio) & (res.duracion_h == 4)]
        print(f"\nRESUMEN A 4 H, DATOS {anio} (EUR/dia por MWh; backtest de 12 meses)")
        print("-" * 96)
        print(r[["tecnologia", "ciclos_dia", "bruto_modelo_dia", "captura", "coste_capital_dia",
                 "coste_om_dia", "coste_garantia_dia", "coste_reciclaje_dia",
                 "final_dia_por_MWh"]].round(2).to_string(index=False))
        print("Coste de inversion maximo para recuperar la inversion (EUR/kWh) frente al real:")
        print(r[["tecnologia", "capex_eur_kwh", "capex_maximo_eur_kwh"]].round(0).to_string(index=False))
    print("\nBENEFICIO FINAL POR DURACION (EUR/dia por MW instalado), datos 2023")
    p = res[res.anio == 2023].pivot(index="tecnologia", columns="duracion_h", values="final_dia_por_MW")
    print(p.round(1).to_string())
    print("\nNOTA: backtest de 12 meses. Costes repartidos linealmente en la vida de calendario,")
    print("sin tasa de descuento. Es un orden de magnitud, no un beneficio anual garantizado.")


if __name__ == "__main__":
    main()
