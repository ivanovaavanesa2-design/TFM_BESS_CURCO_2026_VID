"""
FASE 7b: de los euros/dia a la rentabilidad de la inversion. Sustituye el reparto lineal del coste de capital
(Fase 2, sin tasa de descuento) por un flujo de caja descontado:
   año 0      : -inversion (PNNL, $/kWh -> EUR/kWh)
   años 1..L  : + ingreso anual de arbitraje - O&M fijo - garantia (desde el año 4) ; L = vida de calendario
   año L      : - reciclaje
Todo en euros constantes (tasa de descuento REAL), sin impuestos, sin financiacion, sin otros ingresos
(servicios de ajuste, mercado de capacidad) y sin perdida de capacidad: son limitaciones que se dicen en la memoria.
Salidas: VAN, TIR, plazo de recuperacion descontado y COSTE DE INVERSION MAXIMO (break-even) por tasa.

Ingreso anual por tecnologia (se simulan todos los dias del dataset, 1 MWh a 4 h, con el tope de ciclos):
   perfecta      : prevision perfecta
   persistencia  : persistencia semanal
   hibrido_A/B   : las dos aproximaciones de la Fase 7a (captura y mejora medidas en el test de verano)
Uso : py src\fase7b_financiero.py [--duracion 4] [--dias_paso 1] [--modo secundario] [--capex_usd_kwh 177]
Sal.: data/fase7b_ingresos.csv, data/fase7b_financiero.csv, data/fase7b_sensibilidad.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from bess_utils import sufijo, cargar_horario, dias_completos, simular, DATA  # noqa: E402
from fase0_parametros_bateria import crear_bateria, TECNOLOGIAS_ESTUDIO, DATOS_PNNL  # noqa: E402

TASAS = [0.04, 0.06, 0.08, 0.10]


def flujos(bat, ingreso_anual, caida=0.0):
    """Flujo de caja (EUR) por año 0..L para la bateria entera. caida = perdida anual de ingreso (criterio propio)."""
    L = int(round(bat.vida_calendario_anios))
    kwh, kw = bat.energia_mwh * 1000, bat.potencia_mw * 1000
    cf = np.zeros(L + 1)
    cf[0] = -bat.capex_eur_kwh * kwh
    for t in range(1, L + 1):
        cf[t] = ingreso_anual * (1 - caida) ** (t - 1) - bat.om_eur_kw_anio * kw
        if t >= 4:
            cf[t] -= bat.garantia_eur_kwh_anio * kwh
    cf[L] -= bat.reciclaje_eur_kwh * kwh
    return cf


def van(cf, r):
    return float(sum(c / (1 + r) ** t for t, c in enumerate(cf)))


def _tir(cf):
    try:
        return float(brentq(lambda r: van(cf, r), -0.99, 5.0))
    except ValueError:
        return np.nan


def payback(cf, r):
    acum = 0.0
    for t, c in enumerate(cf):
        acum += c / (1 + r) ** t
        if t > 0 and acum >= 0:
            return t
    return np.nan


def capex_maximo(bat, ingreso_anual, r, caida=0.0):
    """EUR/kWh de inversion para los que VAN = 0 con la tasa r."""
    cf = flujos(bat, ingreso_anual, caida)
    cf0 = cf.copy()
    cf0[0] = 0.0
    return van(cf0, r) / (bat.energia_mwh * 1000)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--duracion", type=float, default=4.0)
    p.add_argument("--modo", default="primario", choices=["primario", "secundario"])
    p.add_argument("--capex_usd_kwh", type=float, default=None,
                   help="sustituye la inversion PNNL por este valor ($/kWh, sistema llave en mano) en LFP y NMC")
    p.add_argument("--dias_paso", type=int, default=1, help="1 = todos los dias; 2 = uno de cada dos (mas rapido)")
    a = p.parse_args()
    suf = sufijo(a) + (f"_capex{a.capex_usd_kwh:g}" if a.capex_usd_kwh is not None else "")
    print(f">>> fase7b_nuevo.py | modo = {a.modo} | inversion forzada = "
          f"{'no (PNNL)' if a.capex_usd_kwh is None else str(a.capex_usd_kwh) + ' $/kWh'} | CSV con sufijo '{suf}'")
    df = cargar_horario()
    dias = dias_completos(df, ["real", "pers7"])[::a.dias_paso]
    dias_hi = [d for d in dias_completos(df, ["real", "hibrido", "pers7"])
               if str(d) >= "2026-06-01"]
    print("=" * 96)
    print(f"FASE 7b: RENTABILIDAD (flujo de caja descontado, euros constantes) | {a.duracion:g} h | {len(dias)} dias simulados")
    print("=" * 96)

    ing_filas, fin_filas = [], []
    bat_lfp = None
    for anio in (2023, 2030):
        for tec in TECNOLOGIAS_ESTUDIO:
            if (tec, anio) not in DATOS_PNNL:
                continue
            try:
                bat = crear_bateria(tec, 1.0, a.duracion, anio, a.modo)
            except KeyError:
                continue          # la fuente no da DoD secundario para esa tecnologia
            if a.capex_usd_kwh is not None:
                if tec not in ("LFP", "NMC"):
                    continue
                import dataclasses
                from fase0_parametros_bateria import USD_POR_EUR
                bat = dataclasses.replace(bat, capex_eur_kwh=a.capex_usd_kwh / USD_POR_EUR)
            if tec == "LFP" and anio == 2023:
                bat_lfp = bat
            tope = bat.tope_ciclos_dia
            r = simular(df, bat, ["perfecta", "pers7"], dias, tope, verbose=False)
            t = simular(df, bat, ["perfecta", "pers7", "hibrido"], dias_hi, tope, verbose=False)
            cap = t["hibrido"].mean() / t["perfecta"].mean()
            mej = t["hibrido"].mean() - t["pers7"].mean()
            ing = {"perfecta": r["perfecta"].mean() * 365, "persistencia": r["pers7"].mean() * 365}
            ing["hibrido_A"] = ing["perfecta"] * cap
            ing["hibrido_B"] = ing["persistencia"] + mej * 365
            ing_filas.append(dict(anio_datos=anio, tecnologia=tec, captura_hibrido=cap, mejora_hibrido_eur_dia=mej,
                                  **{"ingreso_" + k: v for k, v in ing.items()}))
            print(f"\n{tec} (datos PNNL {anio}): ingreso anual por MWh -> perfecta {ing['perfecta']:.0f} | "
                  f"hibrido A {ing['hibrido_A']:.0f} / B {ing['hibrido_B']:.0f} | persistencia {ing['persistencia']:.0f} EUR")
            for esc, v in ing.items():
                cf = flujos(bat, v)
                fila = dict(anio_datos=anio, tecnologia=tec, escenario=esc, ingreso_anual=v,
                            inversion_eur_kwh=bat.capex_eur_kwh, vida_anios=bat.vida_calendario_anios,
                            TIR_pct=100 * _tir(cf))
                for rr in TASAS:
                    fila[f"VAN_{int(rr * 100)}%"] = van(cf, rr)
                    fila[f"capex_max_{int(rr * 100)}%"] = capex_maximo(bat, v, rr)
                    fila[f"payback_{int(rr * 100)}%"] = payback(cf, rr)
                fin_filas.append(fila)
    pd.DataFrame(ing_filas).to_csv(os.path.join(DATA, f"fase7b_ingresos{suf}.csv"), index=False)
    fin = pd.DataFrame(fin_filas)
    fin.to_csv(os.path.join(DATA, f"fase7b_financiero{suf}.csv"), index=False)

    for anio in (2023, 2030):
        print(f"\nRENTABILIDAD POR MWh, DATOS PNNL {anio} (VAN en EUR; TIR real; capex_max = inversion maxima rentable, EUR/kWh)")
        s = fin[(fin.anio_datos == anio) & fin.escenario.isin(["hibrido_A", "hibrido_B", "persistencia", "perfecta"])]
        print(s[["tecnologia", "escenario", "ingreso_anual", "inversion_eur_kwh", "TIR_pct", "VAN_6%", "VAN_8%",
                 "capex_max_6%", "capex_max_8%"]].round(1).to_string(index=False))

    # sensibilidad del LFP: ingreso x factor y caida anual de ingreso
    print("\nSENSIBILIDAD LFP (datos 2023, escenario hibrido A): VAN al 8 % (EUR por MWh) segun ingreso y perdida anual")
    bat = bat_lfp
    base = fin[(fin.anio_datos == 2023) & (fin.tecnologia == "LFP") & (fin.escenario == "hibrido_A")]["ingreso_anual"].iloc[0]
    sens = []
    for f in (0.5, 0.75, 1.0, 1.25, 1.5):
        for caida in (0.0, 0.01, 0.02, 0.03):
            cf = flujos(bat, base * f, caida)
            sens.append(dict(factor_ingreso=f, caida_anual=caida, VAN_8=van(cf, 0.08), TIR_pct=100 * _tir(cf)))
    sens = pd.DataFrame(sens)
    sens.to_csv(os.path.join(DATA, f"fase7b_sensibilidad{suf}.csv"), index=False)
    print(sens.pivot(index="factor_ingreso", columns="caida_anual", values="VAN_8").round(0).to_string())
    f_eq = brentq(lambda f: van(flujos(bat, base * f), 0.08), 0.05, 20)
    print(f"Factor de ingreso para VAN = 0 al 8 %: x{f_eq:.2f} del ingreso estimado")
    print("\nOJO: sin impuestos, sin financiacion, sin servicios de ajuste ni mercado de capacidad, sin perdida de "
          "capacidad (salvo la columna 'caida_anual', que es una hipotesis). La TIR/VAN son de ARBITRAJE PURO.")
    print("Ficheros: data/fase7b_ingresos.csv, fase7b_financiero.csv, fase7b_sensibilidad.csv")


if __name__ == "__main__":
    main()
