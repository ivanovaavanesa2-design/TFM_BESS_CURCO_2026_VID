"""
fase1_optimizador_lp.py
-----------------------
FASE 1: optimizador diario de bateria (programa lineal, Pyomo + HiGHS).

Cada dia se decide, hora a hora, cuanto cargar y descargar para maximizar el
ingreso con los precios que se le dan. Se evalua con tres "informaciones":
  - PERFECTA: decide conociendo de antemano el precio REAL (prevision perfecta:
              el maximo que se podria ganar)
  - MODELO  : decide con la PREDICCION del hibrido, pero se liquida al precio REAL
  - PERSISTENCIA SEMANAL: decide con el precio de la misma hora de hace 7 dias
              (referencia 'naive' habitual: Lago et al., 2021, seccion 5.4.2)

Requisitos:   pip install pyomo highspy
Entradas  :   data/optimizador_entrada.csv  (fase 0)
              fase0_parametros_bateria.py
Salidas   :   data/fase1_resultados_diarios.csv
              data/fase1_horario_modelo.csv
              data/fase1_dia_ejemplo.png
Uso       :   py src\fase1_optimizador_lp.py                  (LFP, 4 h)
              py src\fase1_optimizador_lp.py --tecnologia NMC --duracion 2
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyomo.environ as pyo

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from Fase_0_Parametros_baterias import crear_bateria  # noqa: E402

DATA = os.path.join(BASE_DIR, "..", "data")

# Coste de degradacion que se resta en la optimizacion (EUR por MWh que entra o sale).
# FASE 1: 0 (sin degradacion). En la FASE 2 se pondra bat.coste_degradacion_eur_mwh.
USAR_DEGRADACION = False


# ----------------------------------------------------------------------
# 1. EL OPTIMIZADOR DE UN DIA
# ----------------------------------------------------------------------
def optimizar_dia(precio, bat, c_deg=0.0, soc0=None, soc_fin_min=None, max_ciclos_dia=None):
    """
    precio : vector de T precios (EUR/MWh) con los que se DECIDE.
    Devuelve carga c[t], descarga d[t] (MW = MWh por hora) y SoC al final de cada hora.

    Modelo. Es lineal salvo una variable binaria por hora (u[t]) que impide cargar y
    descargar a la vez. Con precios positivos no haria falta (el rendimiento < 1 hace
    que no compense), pero con precios NEGATIVOS el optimizador "quemaria" energia
    cargando y descargando a la vez para cobrar por consumir, algo fisicamente imposible:
        maximizar  sum_t  precio[t] * (d[t] - c[t])  -  c_deg * (c[t] + d[t])
        SoC[t] = SoC[t-1] + eta_c * c[t] - d[t] / eta_d
        soc_min*E <= SoC[t] <= soc_max*E
        0 <= c[t], d[t] <= P
        c[t] <= P*u[t] ,  d[t] <= P*(1-u[t])      (u[t] = 1 si se carga esa hora)
        SoC[T-1] >= soc_fin_min      (por defecto, acabar el dia como se empezo)
        sum_t d[t] <= max_ciclos_dia * energia_util   (opcional, limite de ciclos al dia)
    """
    T = len(precio)
    E = bat.energia_mwh
    soc_ini = bat.soc_inicial * E if soc0 is None else soc0
    soc_fin = soc_ini if soc_fin_min is None else soc_fin_min

    m = pyo.ConcreteModel()
    m.T = pyo.RangeSet(0, T - 1)
    m.c = pyo.Var(m.T, bounds=(0, bat.potencia_mw))
    m.d = pyo.Var(m.T, bounds=(0, bat.potencia_mw))
    m.soc = pyo.Var(m.T, bounds=(bat.soc_min * E, bat.soc_max * E))
    # La exclusion carga/descarga solo hace falta si hay precios negativos; sin ellos
    # el rendimiento < 1 ya la garantiza y el problema es puramente lineal (mucho mas rapido).
    if np.min(precio) < 0:
        m.u = pyo.Var(m.T, within=pyo.Binary)
        m.excl_c = pyo.Constraint(m.T, rule=lambda m, t: m.c[t] <= bat.potencia_mw * m.u[t])
        m.excl_d = pyo.Constraint(m.T, rule=lambda m, t: m.d[t] <= bat.potencia_mw * (1 - m.u[t]))

    def dinamica(m, t):
        previo = soc_ini if t == 0 else m.soc[t - 1]
        return m.soc[t] == previo + bat.eta_carga * m.c[t] - m.d[t] / bat.eta_descarga
    m.dinamica = pyo.Constraint(m.T, rule=dinamica)
    m.final = pyo.Constraint(expr=m.soc[T - 1] >= soc_fin)
    if max_ciclos_dia is not None:   # limite de ciclos: energia descargada al dia <= n * energia util
        e_util = (bat.soc_max - bat.soc_min) * E
        m.lim_ciclos = pyo.Constraint(expr=sum(m.d[t] for t in m.T) <= max_ciclos_dia * e_util)

    m.obj = pyo.Objective(
        expr=sum(precio[t] * (m.d[t] - m.c[t]) - c_deg * (m.c[t] + m.d[t]) for t in m.T),
        sense=pyo.maximize,
    )

    res = pyo.SolverFactory("appsi_highs").solve(m)
    if str(res.solver.termination_condition) != "optimal":
        raise RuntimeError(f"El solver no encontro optimo: {res.solver.termination_condition}")

    c = np.array([pyo.value(m.c[t]) for t in m.T])
    d = np.array([pyo.value(m.d[t]) for t in m.T])
    soc = np.array([pyo.value(m.soc[t]) for t in m.T])
    return c, d, soc


def liquidar(c, d, precio_real, c_deg=0.0):
    """Ingreso real: se paga/cobra al precio REAL aunque se decidiera con otro."""
    return float(np.sum(precio_real * (d - c)) - c_deg * np.sum(c + d))


# ----------------------------------------------------------------------
# 3. BUCLE SOBRE TODOS LOS DIAS
# ----------------------------------------------------------------------
def main(tecnologia, duracion, energia):
    bat = crear_bateria(tecnologia, energia_mwh=energia, duracion_h=duracion)
    c_deg = bat.coste_degradacion_eur_mwh if USAR_DEGRADACION else 0.0
    E_util = (bat.soc_max - bat.soc_min) * bat.energia_mwh

    print("=" * 62)
    print("FASE 1: OPTIMIZADOR LINEAL DIARIO")
    print("=" * 62)
    print(f"Bateria: {bat.nombre} | {bat.energia_mwh:g} MWh, {bat.potencia_mw:g} MW | "
          f"rendimiento ida y vuelta {bat.eta_roundtrip:.2f} | "
          f"SoC {bat.soc_min:.0%}-{bat.soc_max:.0%} | degradacion en optimizador: "
          f"{c_deg:.1f} EUR/MWh")

    df = pd.read_csv(os.path.join(DATA, "optimizador_entrada.csv"), parse_dates=["datetime"])
    df["fecha"] = pd.to_datetime(df["fecha"]).dt.date
    horas = df.groupby("fecha").size()
    dias_ok = horas[horas == 24].index
    print(f"Dias disponibles: {len(horas)} | completos (24 h): {len(dias_ok)} | "
          f"excluidos: {len(horas) - len(dias_ok)}")

    # Precios reales por dia (para la referencia de persistencia semanal)
    real_por_dia = {d: g.sort_values("hora")["precio_real"].to_numpy()
                    for d, g in df.groupby("fecha") if len(g) == 24}

    filas, horario = [], []
    for dia in dias_ok:
        g = df[df["fecha"] == dia].sort_values("hora")
        real = g["precio_real"].to_numpy()
        pred = g["precio_pred"].to_numpy()
        periodo = g["periodo"].iloc[0]

        c_p, d_p, _ = optimizar_dia(real, bat, c_deg)           # prevision perfecta
        c_m, d_m, soc_m = optimizar_dia(pred, bat, c_deg)       # modelo
        # persistencia semanal: precio de la misma hora de hace 7 dias (si existe ese dia)
        dia_ref = dia - pd.Timedelta(days=7).to_pytimedelta()
        if dia_ref in real_por_dia:
            c_n, d_n, _ = optimizar_dia(real_por_dia[dia_ref], bat, c_deg)
            persistencia = liquidar(c_n, d_n, real, c_deg)
        else:
            persistencia = np.nan

        # simultaneidad carga-descarga (debe ser 0)
        simul = int(np.sum((c_m > 1e-6) & (d_m > 1e-6)))

        filas.append(dict(
            fecha=dia, periodo=periodo,
            perfecta=liquidar(c_p, d_p, real, c_deg),
            modelo=liquidar(c_m, d_m, real, c_deg),
            persistencia=persistencia,
            ciclos_modelo=d_m.sum() / E_util,
            spread_real=real.max() - real.min(),
            horas_simultaneas=simul,
        ))
        for h in range(24):
            horario.append(dict(fecha=dia, hora=h, precio_real=real[h], precio_pred=pred[h],
                                carga_mw=c_m[h], descarga_mw=d_m[h], soc_mwh=soc_m[h]))

    res = pd.DataFrame(filas)
    hor = pd.DataFrame(horario)
    res.to_csv(os.path.join(DATA, "fase1_resultados_diarios.csv"), index=False)
    hor.to_csv(os.path.join(DATA, "fase1_horario_modelo.csv"), index=False)

    # ------------------------------------------------------------------
    # RESUMEN
    # ------------------------------------------------------------------
    print("\nRESULTADOS (EUR por bateria de "
          f"{bat.energia_mwh:g} MWh; el beneficio escala con el tamano)")
    print("-" * 62)
    for nombre, sub in [("TEST", res[res.periodo == "test"]), ("VALIDACION", res[res.periodo == "val"])]:
        if len(sub) == 0:
            continue
        o, m = sub.perfecta.sum(), sub.modelo.sum()
        print(f"\n{nombre} ({len(sub)} dias)")
        print(f"  Prevision perfecta       : {o:10.1f} EUR  ({o/len(sub):6.2f} EUR/dia)")
        print(f"  Modelo (prediccion)      : {m:10.1f} EUR  ({m/len(sub):6.2f} EUR/dia)")
        print(f"  Captura modelo / perfecta : {m/o:6.1%}")
        con = sub[sub.persistencia.notna()]
        if len(con):
            oc, mc, pc = con.perfecta.sum(), con.modelo.sum(), con.persistencia.sum()
            print(f"  Comparacion en los {len(con)} dias con referencia semanal:")
            print(f"    Perfecta {oc/len(con):6.2f} | Modelo {mc/len(con):6.2f} | "
                  f"Persistencia semanal {pc/len(con):6.2f} EUR/dia")
            print(f"    Captura modelo {mc/oc:6.1%} | Captura persistencia {pc/oc:6.1%}")
        print(f"  Ciclos equivalentes/dia  : {sub.ciclos_modelo.mean():.2f}")
        print(f"  Dias con perdidas (modelo): {(sub.modelo < 0).sum()}")

    print(f"\nControl: horas con carga y descarga simultaneas = {int(res.horas_simultaneas.sum())}"
          " (debe ser 0)")

    # ------------------------------------------------------------------
    # FIGURA DE UN DIA EJEMPLO (el de ingreso mediano en test)
    # ------------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sub = res[res.periodo == "test"].sort_values("modelo")
        dia = sub.iloc[len(sub) // 2].fecha
        h = hor[hor.fecha == dia]
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.8), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 1]})
        a1.plot(h.hora, h.precio_real, label="Precio real")
        a1.plot(h.hora, h.precio_pred, "--", label="Precio previsto")
        a1.set_ylabel("Precio (€/MWh)")
        a1.set_title(f"Decisión de la batería el {dia}")
        a2.bar(h.hora - 0.2, -h.carga_mw, width=0.4, color="tab:blue", label="Carga (MW)")
        a2.bar(h.hora + 0.2, h.descarga_mw, width=0.4, color="tab:red", label="Descarga (MW)")
        a2.axhline(0, color="grey", lw=0.6)
        a2.set_ylabel("Potencia (MW)")
        a3 = a2.twinx()
        a3.plot(h.hora, h.soc_mwh / bat.energia_mwh * 100, "k-", label="Nivel de carga (%)")
        a3.set_ylabel("Nivel de carga (%)")
        a3.set_ylim(0, 100)
        a2.set_xlabel("Hora del día")
        a2.set_xticks(range(0, 24, 2))
        todos = [x.get_legend_handles_labels() for x in (a1, a2, a3)]
        fig.legend([h_ for t in todos for h_ in t[0]], [l_ for t in todos for l_ in t[1]],
                   loc="lower center", ncol=5, frameon=False, fontsize=9)
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        plt.savefig(os.path.join(DATA, "fase1_dia_ejemplo.png"), dpi=150)
        print("Figura guardada: data/fase1_dia_ejemplo.png")
    except Exception as e:  # la figura no es esencial
        print("No se pudo generar la figura:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tecnologia", default="LFP", help="LFP | NMC | Flujo (vanadio)")
    ap.add_argument("--duracion", type=float, default=4.0, help="horas de duracion (1, 2, 4)")
    ap.add_argument("--energia", type=float, default=1.0, help="MWh de la bateria")
    a = ap.parse_args()
    main(a.tecnologia, a.duracion, a.energia)