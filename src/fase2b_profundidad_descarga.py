"""


MOTIVO (limitacion detectada en la fase 2): con el DoD primario del PNNL (80 %) el LFP solo
puede hacer 0,41 ciclos/dia (2.400 ciclos en 16 anios) y su ingreso baja de ~99 a ~49 EUR/dia.
La fuente da tambien un DoD SECUNDARIO (60 %) con muchos mas ciclos (LFP 2023: 8.000).
Ciclar mas superficial da menos energia por ciclo pero muchos mas ciclos:
        primario  : 0,41 ciclos/dia x 0,8 MWh = 0,33 MWh descargados al dia por MWh
        secundario: 1,37 ciclos/dia x 0,6 MWh = 0,82 MWh descargados al dia por MWh
Esta fase compara los dos modos de operacion con el mismo optimizador y los mismos costes.

INTERPRETACION (criterio propio, comprobar con la documentacion del PNNL): la nota de la
fuente dice 'Cycle Life represents available cycles until remaining energy is equivalent
to DOD (%)'. Se interpreta que la bateria cicla a ese DoD hasta que su capacidad restante
baja a ese mismo porcentaje; con el DoD secundario (60 %) se tolera mas degradacion y por
eso hay mas ciclos. Solo hay dos puntos (80 % y 60 %): no se interpola entre ellos.

Solo LFP y NMC tienen DoD secundario en las capturas.

Uso : py src\fase2b_profundidad_descarga.py
Sale: data/fase2b_comparacion_dod.csv
"""
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from fase0_parametros_bateria import crear_bateria  # noqa: E402
from fase2_degradacion import evaluar  # noqa: E402

DATA = os.path.join(BASE_DIR, "..", "data")
TECNOLOGIAS = ["LFP", "NMC"]
DURACIONES = [2, 4, 6, 8]
ANIOS = [2023]   # parametros PNNL 2023; el coste de inversion actual se aplica en fase8b


from bess_utils import dias_completos  # noqa: E402


def main():
    from bess_utils import cargar_backtest
    df = cargar_backtest().rename(columns={"real": "precio_real", "hibrido": "precio_pred"})
    dias = dias_completos(df, ["precio_real", "precio_pred", "sarimax", "pers7"])
    print("=" * 100)
    print(f"FASE 2b: DoD PRIMARIO (80 %) FRENTE A SECUNDARIO (60 %)  ({len(dias)} dias del backtest de 12 meses, 1 MWh)")
    print("=" * 100)

    filas = []
    for anio in ANIOS:
        for tec in TECNOLOGIAS:
            for dur in DURACIONES:
                for modo in ["primario", "secundario"]:
                    bat = crear_bateria(tec, 1.0, dur, anio, modo)
                    tope = bat.tope_ciclos_dia
                    perf, mod, ciclos = evaluar(df, dias, bat, tope)
                    c = bat.costes_dia()
                    e_util = (bat.soc_max - bat.soc_min) * bat.energia_mwh
                    filas.append(dict(
                        anio=anio, tecnologia=tec, duracion_h=dur, modo=modo,
                        dod=bat.dod_referencia, ciclos_vida=bat.ciclos_vida, tope_ciclos_dia=tope,
                        ciclos_dia=ciclos, energia_descargada_dia_mwh=ciclos * e_util,
                        bruto_perfecta_dia=perf, bruto_modelo_dia=mod,
                        captura=mod / perf if perf > 1 else np.nan,
                        coste_total_dia=c["total"], final_dia_por_MWh=mod - c["total"],
                        final_dia_por_MW=(mod - c["total"]) * dur))
                    print(f"{anio} {tec:4s} {dur}h {modo:10s} DoD {bat.dod_referencia:.0%} | tope {tope:4.2f} usa {ciclos:4.2f} "
                          f"| {ciclos * e_util:4.2f} MWh/dia | bruto {mod:6.1f} (perfecta {perf:6.1f}) | "
                          f"costes {c['total']:6.1f} | FINAL {mod - c['total']:7.1f}")
    res = pd.DataFrame(filas)
    res.to_csv(os.path.join(DATA, "fase2b_comparacion_dod.csv"), index=False)

    print("\nGANANCIA DE CICLAR AL 60 % FRENTE AL 80 % (EUR/dia por MWh de capacidad, beneficio final)")
    print("-" * 100)
    p = res.pivot_table(index=["anio", "tecnologia", "duracion_h"], columns="modo", values="final_dia_por_MWh")
    p["mejora"] = p["secundario"] - p["primario"]
    print(p.round(1).to_string())
    print("\nRESUMEN A 4 H (todo en EUR/dia por MWh)")
    r4 = res[res.duracion_h == 4][["anio", "tecnologia", "modo", "tope_ciclos_dia", "energia_descargada_dia_mwh",
                                   "bruto_modelo_dia", "coste_total_dia", "final_dia_por_MWh"]]
    print(r4.round(2).to_string(index=False))
    print("\nNOTA: backtest de 12 meses; costes repartidos linealmente en la vida de calendario.")
    print("El DoD secundario es una interpretacion del PNNL (ver cabecera): comprobar su definicion.")


if __name__ == "__main__":
    main()
