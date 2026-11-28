"""
bess_utils.py
-------------
  perfecta   : precio real del propio dia (maximo posible; Sioshansi et al., 2009)
  hibrido    : prediccion del modelo hibrido (solo hay en validacion y test)
  sarimax    : prediccion SARIMAX sola (columna Price_sarimax_pred del dataset)
  pers7      : precio de la misma hora de hace 7 dias (Lago et al., 2021, sec. 5.4.2)
  pers1      : precio de la misma hora del dia anterior (CRITERIO PROPIO: variante diaria de la anterior)
"""
import os
import sys

import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from bess_lp import resolver, liquidar  # noqa: E402

DATA = os.path.join(BASE_DIR, "..", "data")


def cargar_horario():
    """Dataset horario completo con precio real, prediccion SARIMAX, persistencias y (si existe) hibrido."""
    df = pd.read_csv(os.path.join(DATA, "dataset_model_final_sarimax.csv"), parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    df["fecha"] = df["datetime"].dt.date
    df["hora"] = df["datetime"].dt.hour
    s = df.set_index("datetime")["Price"]
    df["pers7"] = s.reindex(df["datetime"] - pd.Timedelta(days=7)).to_numpy()
    df["pers1"] = s.reindex(df["datetime"] - pd.Timedelta(days=1)).to_numpy()
    ruta = os.path.join(DATA, "optimizador_entrada.csv")
    if os.path.exists(ruta):
        o = pd.read_csv(ruta, parse_dates=["datetime"])[["datetime", "precio_pred", "periodo"]]
        o = o.rename(columns={"precio_pred": "hibrido"})
        df = df.merge(o, on="datetime", how="left")
    else:
        df["hibrido"] = np.nan
        df["periodo"] = np.nan
    df = df.rename(columns={"Price": "real", "Price_sarimax_pred": "sarimax"})
    return df


def cargar_backtest():
    """Backtest de 12 meses (fuera de muestra): real, hibrido (=pred), sarimax y persistencia semanal (pers7).
    Es la unica fuente de prevision hibrida del TFM (data/backtest_predicciones.csv)."""
    df = pd.read_csv(os.path.join(DATA, "backtest_predicciones.csv"), parse_dates=["datetime"])
    df = df.rename(columns={"pred": "hibrido", "naive_168": "pers7"}).sort_values("datetime").reset_index(drop=True)
    df["fecha"] = df["datetime"].dt.date
    df["hora"] = df["datetime"].dt.hour
    return df


def dias_completos(df, columnas):
    """Dias con 24 horas y sin huecos en las columnas pedidas."""
    ok = df.dropna(subset=columnas).groupby("fecha").size()
    return list(ok[ok == 24].index)


def ingreso_dia(bat, g, estrategia, tope=None, **kw):
    """Ingreso bruto (EUR) de un dia 'g' (24 filas) decidiendo con la estrategia indicada."""
    real = g["real"].to_numpy()
    dec = real if estrategia == "perfecta" else g[estrategia].to_numpy()
    c, d, _ = resolver(bat, dec, max_ciclos_dia=tope, **kw)
    e_util = (bat.soc_max - bat.soc_min) * bat.energia_mwh
    return liquidar(c, d, real), float(d.sum() / e_util)


def simular(df, bat, estrategias, dias, tope="auto", verbose=True):
    """Devuelve DataFrame diario con ingreso y ciclos de cada estrategia."""
    t = bat.tope_ciclos_dia if tope == "auto" else tope
    grp = {k: g.sort_values("hora") for k, g in df[df["fecha"].isin(set(dias))].groupby("fecha")}
    filas = []
    for i, dia in enumerate(dias):
        g = grp[dia]
        f = {"fecha": dia}
        for e in estrategias:
            f[e], f["ciclos_" + e] = ingreso_dia(bat, g, e, t)
        filas.append(f)
        if verbose and (i + 1) % 200 == 0:
            print(f"   ... {i + 1}/{len(dias)} dias", flush=True)
    return pd.DataFrame(filas)


def dm_test(perdida_a, perdida_b):
    """Diebold-Mariano (1995) con correccion de muestra pequena de Harvey et al. (1997), horizonte h=1.
    H0: misma perdida esperada. Devuelve (DM, p bilateral). Perdida = lo que se deja de ganar frente
    a la prevision perfecta; si DM<0, A pierde menos (es mejor) que B."""
    d = np.asarray(perdida_a) - np.asarray(perdida_b)
    n = len(d)
    var = np.var(d, ddof=1) / n
    if var <= 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(var)
    dm *= np.sqrt((n - 1) / n)           # h = 1: factor de Harvey
    return float(dm), float(2 * stats.t.sf(abs(dm), df=n - 1))


def ic_bootstrap(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = rng.choice(x, (n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def argumentos_bateria(p):
    p.add_argument("--tecnologia", default="LFP")
    p.add_argument("--anio", type=int, default=2023)
    p.add_argument("--duracion", type=float, default=4.0)
    p.add_argument("--modo", default="primario", choices=["primario", "secundario"])
    p.add_argument("--sin_tope", action="store_true")
    return p


def sufijo(a):
    """Sufijo para no sobrescribir CSV al repetir con --modo secundario o --sin_tope."""
    s = ""
    if getattr(a, "modo", "primario") == "secundario":
        s += "_sec"
    if getattr(a, "sin_tope", False):
        s += "_sintope"
    return s
