import dataclasses
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from bess_utils import cargar_horario, dias_completos, simular, DATA  # noqa: E402
from fase0_parametros_bateria import crear_bateria, USD_POR_EUR  # noqa: E402

DURACION = 4.0
DIAS_PASO = 6
TECS = ["LFP", "NMC"]
ANIOS = [2023, 2030]
TASAS = [0.04, 0.06, 0.08, 0.10]
PRUEBAS = [("1) DoD secundario 60 %, inversion PNNL", "secundario", None),
           ("2) inversion 177 $/kWh (BNEF Europa 2025)", "primario", 177.0),
           ("3) inversion 125 $/kWh (Ember oct-2025)", "primario", 125.0),
           ("4) inversion 321 $/kWh (NREL 2025, EE.UU.)", "primario", 321.0)]


def flujos(bat, ingreso_anual):
    L = int(round(bat.vida_calendario_anios))
    kwh, kw = bat.energia_mwh * 1000, bat.potencia_mw * 1000
    cf = np.zeros(L + 1)
    cf[0] = -bat.capex_eur_kwh * kwh
    for t in range(1, L + 1):
        cf[t] = ingreso_anual - bat.om_eur_kw_anio * kw
        if t >= 4:
            cf[t] -= bat.garantia_eur_kwh_anio * kwh
    cf[L] -= bat.reciclaje_eur_kwh * kwh
    return cf


def van(cf, r):
    return float(sum(c / (1 + r) ** t for t, c in enumerate(cf)))


def tir(cf):
    try:
        return float(brentq(lambda r: van(cf, r), -0.99, 5.0))
    except ValueError:
        return np.nan


def capex_max(bat, ingreso, r):
    cf = flujos(bat, ingreso)
    cf[0] = 0.0
    return van(cf, r) / (bat.energia_mwh * 1000)


def ingresos(df, bat, dias, dias_hi):
    tope = bat.tope_ciclos_dia
    r = simular(df, bat, ["perfecta", "pers7"], dias, tope, verbose=False)
    t = simular(df, bat, ["perfecta", "pers7", "hibrido"], dias_hi, tope, verbose=False)
    cap = t["hibrido"].mean() / t["perfecta"].mean()
    mej = t["hibrido"].mean() - t["pers7"].mean()
    ing = {"perfecta": r["perfecta"].mean() * 365, "persistencia": r["pers7"].mean() * 365}
    ing["hibrido_A"] = ing["perfecta"] * cap
    ing["hibrido_B"] = ing["persistencia"] + mej * 365
    return ing, r["ciclos_perfecta"].mean(), bat.tope_ciclos_dia


def main():
    print(">>> pruebas_finales (sin argumentos): 4 pruebas, solo LFP y NMC, 4 h")
    df = cargar_horario()
    dias = dias_completos(df, ["real", "pers7"])[::DIAS_PASO]
    dias_hi = [d for d in dias_completos(df, ["real", "hibrido", "pers7"]) if str(d) >= "2026-06-01"]
    print(f"{len(dias)} dias simulados (1 de cada {DIAS_PASO}); {len(dias_hi)} dias de test para el hibrido\n")

    cache = {}
    for modo in ("secundario", "primario"):
        for tec in TECS:
            for anio in ANIOS:
                bat = crear_bateria(tec, 1.0, DURACION, anio, modo)
                cache[(modo, tec, anio)] = ingresos(df, bat, dias, dias_hi)
                ing, ciclos, tope = cache[(modo, tec, anio)]
                print(f"[{modo:10s}] {tec} {anio}: tope {tope:.2f} ciclos/dia, usa {ciclos:.2f} | "
                      f"perfecta {ing['perfecta']:.0f} | hibrido A {ing['hibrido_A']:.0f} / B {ing['hibrido_B']:.0f} | "
                      f"persistencia {ing['persistencia']:.0f} EUR/año por MWh", flush=True)

    filas = []
    for nombre, modo, capex_usd in PRUEBAS:
        for tec in TECS:
            for anio in ANIOS:
                bat = crear_bateria(tec, 1.0, DURACION, anio, modo)
                if capex_usd is not None:
                    bat = dataclasses.replace(bat, capex_eur_kwh=capex_usd / USD_POR_EUR)
                ing, ciclos, tope = cache[(modo, tec, anio)]
                for esc in ("perfecta", "hibrido_A", "hibrido_B", "persistencia"):
                    cf = flujos(bat, ing[esc])
                    f = dict(prueba=nombre, modo=modo, tecnologia=tec, anio_datos=anio, escenario=esc,
                             ingreso_eur_anio_MWh=ing[esc], inversion_eur_kwh=bat.capex_eur_kwh,
                             vida_anios=bat.vida_calendario_anios, TIR_pct=100 * tir(cf),
                             tope_ciclos_dia=tope, ciclos_dia_usados=ciclos)
                    for r in TASAS:
                        f[f"VAN_{int(r * 100)}%"] = van(cf, r)
                        f[f"capex_max_{int(r * 100)}%"] = capex_max(bat, ing[esc], r)
                    filas.append(f)
    res = pd.DataFrame(filas)
    res.to_csv(os.path.join(DATA, "fase7b_cuatro_pruebas.csv"), index=False)

    for nombre, modo, capex_usd in PRUEBAS:
        print("\n" + "=" * 100)
        print(nombre)
        print("=" * 100)
        s = res[(res.prueba == nombre) & (res.escenario == "hibrido_A")]
        print(s[["tecnologia", "anio_datos", "ingreso_eur_anio_MWh", "inversion_eur_kwh", "TIR_pct", "VAN_6%", "VAN_8%",
                 "capex_max_6%", "capex_max_8%"]].round(1).to_string(index=False))
    print("\nescenario mostrado: hibrido_A (el resto esta en data/fase7b_cuatro_pruebas.csv). "
          "VAN en EUR por MWh instalado; TIR real; capex_max en EUR/kWh.")


if __name__ == "__main__":
    main()