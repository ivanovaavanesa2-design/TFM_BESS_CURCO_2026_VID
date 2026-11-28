"""
bess_lp.py
----------
Optimizador lineal de bateria GENERAL, compartido por las fases 2b, 3 y 4.
(La fase 1 conserva su propio optimizar_dia; este modulo lo generaliza.)

Variables (por hora t): carga c[t], descarga d[t], nivel de carga soc[t].
  soc[t] = soc[t-1] + eta_c*c[t] - d[t]/eta_d ;  soc_min*E <= soc[t] <= soc_max*E ; 0 <= c,d <= P
  soc[T-1] >= soc_fin_min   (por defecto, el nivel con el que se empezo)
  tope de ciclos POR BLOQUE de `bloque` horas (24 = por dia):  sum d <= n * energia_util

Que se maximiza (segun lo que se pase):
  (a) DETERMINISTA     : sum_t precio[t]*(d[t]-c[t])
  (b) ESTOCASTICO/CVaR : con `escenarios` (matriz S x T de precios posibles):
        maximizar (1-lam)*media_s R_s  +  lam*CVaR_alpha(R),   R_s = sum_t escenarios[s,t]*(d[t]-c[t])
        CVaR de Rockafellar y Uryasev (2000): eta - 1/((1-alpha)*S) * sum_s u_s ,  u_s >= eta - R_s , u_s >= 0
      Con lam = 0 es neutro al riesgo y equivale a decidir con el precio medio de los escenarios.
  (c) ROBUSTO          : con `delta` (desviacion posible del precio de cada hora) y `gamma`
        (presupuesto: cuantas horas pueden desviarse a la vez), contrapartida robusta de
        Bertsimas y Sim (2004):
        maximizar sum_t precio[t]*(d[t]-c[t]) - gamma*z - sum_t q[t] ,  z + q[t] >= delta[t]*(c[t]+d[t]) ,  z,q >= 0
"""
import numpy as np
import pyomo.environ as pyo


def resolver(bat, precio, soc0=None, soc_fin_min=None, max_ciclos_dia=None, bloque=24,
             escenarios=None, lam=0.0, alpha=0.9, delta=None, gamma=None):
    precio = np.asarray(precio, dtype=float)
    T = len(precio)
    E = bat.energia_mwh
    soc_ini = bat.soc_inicial * E if soc0 is None else soc0
    soc_fin = soc_ini if soc_fin_min is None else soc_fin_min
    esc = None if escenarios is None else np.asarray(escenarios, dtype=float)

    m = pyo.ConcreteModel()
    m.T = pyo.RangeSet(0, T - 1)
    m.c = pyo.Var(m.T, bounds=(0, bat.potencia_mw))
    m.d = pyo.Var(m.T, bounds=(0, bat.potencia_mw))
    m.soc = pyo.Var(m.T, bounds=(bat.soc_min * E, bat.soc_max * E))

    hay_negativos = precio.min() < 0 or (esc is not None and esc.min() < 0)
    if hay_negativos:   # evita cargar y descargar a la vez cuando hay precios negativos
        m.ub = pyo.Var(m.T, within=pyo.Binary)
        m.excl_c = pyo.Constraint(m.T, rule=lambda m, t: m.c[t] <= bat.potencia_mw * m.ub[t])
        m.excl_d = pyo.Constraint(m.T, rule=lambda m, t: m.d[t] <= bat.potencia_mw * (1 - m.ub[t]))

    def dinamica(m, t):
        previo = soc_ini if t == 0 else m.soc[t - 1]
        return m.soc[t] == previo + bat.eta_carga * m.c[t] - m.d[t] / bat.eta_descarga
    m.dinamica = pyo.Constraint(m.T, rule=dinamica)
    m.final = pyo.Constraint(expr=m.soc[T - 1] >= soc_fin)

    if max_ciclos_dia is not None:
        e_util = (bat.soc_max - bat.soc_min) * E
        nb = int(np.ceil(T / bloque))
        m.B = pyo.RangeSet(0, nb - 1)

        def tope(m, b):
            horas = [t for t in range(b * bloque, min((b + 1) * bloque, T))]
            return sum(m.d[t] for t in horas) <= max_ciclos_dia * e_util
        m.lim_ciclos = pyo.Constraint(m.B, rule=tope)

    neto = lambda t: m.d[t] - m.c[t]
    if esc is not None:                                   # (b) estocastico / CVaR
        S = esc.shape[0]
        m.S = pyo.RangeSet(0, S - 1)
        R = {s: sum(float(esc[s, t]) * neto(t) for t in m.T) for s in range(S)}
        media = sum(R[s] for s in range(S)) / S
        if lam > 0:
            m.eta = pyo.Var()
            m.us = pyo.Var(m.S, bounds=(0, None))
            m.cv = pyo.Constraint(m.S, rule=lambda m, s: m.us[s] >= m.eta - R[s])
            cvar = m.eta - sum(m.us[s] for s in m.S) / ((1.0 - alpha) * S)
            obj = (1.0 - lam) * media + lam * cvar
        else:
            obj = media
    elif delta is not None and gamma is not None:        # (c) robusto Bertsimas-Sim
        delta = np.asarray(delta, dtype=float)
        m.z = pyo.Var(bounds=(0, None))
        m.q = pyo.Var(m.T, bounds=(0, None))
        m.rob = pyo.Constraint(m.T, rule=lambda m, t: m.z + m.q[t] >= float(delta[t]) * (m.c[t] + m.d[t]))
        obj = sum(float(precio[t]) * neto(t) for t in m.T) - gamma * m.z - sum(m.q[t] for t in m.T)
    else:                                                  # (a) determinista
        obj = sum(float(precio[t]) * neto(t) for t in m.T)
    m.obj = pyo.Objective(expr=obj, sense=pyo.maximize)

    res = pyo.SolverFactory("appsi_highs").solve(m)
    if str(res.solver.termination_condition) != "optimal":
        raise RuntimeError(f"El solver no encontro optimo: {res.solver.termination_condition}")
    c = np.array([pyo.value(m.c[t]) for t in m.T])
    d = np.array([pyo.value(m.d[t]) for t in m.T])
    soc = np.array([pyo.value(m.soc[t]) for t in m.T])
    return c, d, soc


def liquidar(c, d, precio_real):
    """Ingreso real: se cobra/paga al precio REAL aunque se decidiera con otro."""
    return float(np.sum(np.asarray(precio_real) * (np.asarray(d) - np.asarray(c))))
