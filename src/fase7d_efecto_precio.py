"""

q pasa si TODOS instalan baterias? Hasta ahora la bateria era "price-taker": su operacion no mueve
el precio (hipotesis de Sioshansi et al., 2009: dispositivo "lo bastante pequeño para no afectar al precio").
Con mucha potencia instalada, cargar sube el precio de las horas baratas y descargar baja el de las caras: el
spread (y el negocio) se aplana (efecto canibalizacion).

Metodo (CRITERIO PROPIO, simplificado; es un orden de magnitud, no una prediccion de mercado):
 1. Demanda residual R_t = Demanda - Solar - Eolica (MW), de dataset_model_final_sarimax.csv.
 2. Para cada mes de cada año se estima una curva precio = f(R) con 10 tramos (media del precio en cada decil
    de R, forzada a ser creciente). Es una curva de oferta empirica; NO controla gas, hidraulica ni
    exportaciones (limitacion).
 3. Una flota de K MW (cada MW = 1 MW / 4 h, LFP) carga y descarga con prevision perfecta. Su operacion
    suma c_t - d_t a la demanda residual, y el precio pasa a  p'_t = p_t + f(R_t + K(c_t-d_t)) - f(R_t).
    Se itera (con amortiguacion) hasta que la flota y el precio son coherentes.
 4. Se mide el ingreso por MW de la flota y el spread medio diario para cada K.
Al usar prevision perfecta, el resultado es una COTA SUPERIOR del ingreso (con prevision imperfecta la
flota arbitra peor, y tambien mueve menos el precio).
Uso : py src\fase7d_efecto_precio.py [--dias_paso 4] [--flotas 0 500 1000 2500 5000 10000]
Sal.: data/fase7d_efecto_precio.csv, data/fase7d_curvas.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from bess_utils import sufijo, cargar_horario, dias_completos, argumentos_bateria, DATA  # noqa: E402
from bess_lp import resolver, liquidar  # noqa: E402
from fase0_parametros_bateria import crear_bateria  # noqa: E402


def curva(x, y, nb=10):
    """Curva monotona creciente price=f(R) por deciles de R. Devuelve (xs, ys)."""
    q = pd.qcut(x, nb, duplicates="drop")
    g = pd.DataFrame({"x": x, "y": y, "q": q}).groupby("q", observed=True).mean()
    xs, ys = g["x"].to_numpy(), np.maximum.accumulate(g["y"].to_numpy())
    return xs, ys


def evalua(xs, ys, r):
    """Interpolacion lineal con extrapolacion lineal con la pendiente de los extremos."""
    r = np.asarray(r, dtype=float)
    out = np.interp(r, xs, ys)
    if len(xs) > 1:
        s0 = (ys[1] - ys[0]) / (xs[1] - xs[0]) if xs[1] > xs[0] else 0.0
        s1 = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]) if xs[-1] > xs[-2] else 0.0
        out = np.where(r < xs[0], ys[0] + s0 * (r - xs[0]), out)
        out = np.where(r > xs[-1], ys[-1] + s1 * (r - xs[-1]), out)
    return out


def buscar_columna(df, claves, excluir=("lag", "roll", "mean", "std", "diff", "sin", "cos", "ratio", "pct", "max", "min")):
    """Busca una columna cuyo nombre contenga alguna de las claves (sin distinguir mayusculas)."""
    cand = [c for c in df.columns
            if any(k in c.lower() for k in claves) and not any(x in c.lower() for x in excluir)]
    return sorted(cand, key=len)[0] if cand else None


def main():
    p = argumentos_bateria(argparse.ArgumentParser())
    p.add_argument("--escala_demanda", type=float, default=None,
                   help="divide la demanda por este numero (por defecto: 12 si la media supera 100.000, es decir, "
                        "si parece una suma de 12 lecturas de 5 min por hora)")
    p.add_argument("--col_demanda", default=None, help="nombre de la columna de demanda (MW)")
    p.add_argument("--col_solar", default=None, help="nombre de la columna de solar (MW)")
    p.add_argument("--col_eolica", default=None, help="nombre de la columna de eolica (MW)")
    p.add_argument("--dias_paso", type=int, default=4)
    p.add_argument("--flotas", type=float, nargs="+", default=[0, 500, 1000, 2500, 5000, 10000])
    p.add_argument("--iter", type=int, default=6)
    a = p.parse_args()
    suf = sufijo(a)
    bat = crear_bateria(a.tecnologia, a.duracion, a.duracion, a.anio, a.modo)  # 1 MW de potencia
    tope = None if a.sin_tope else bat.tope_ciclos_dia
    df = cargar_horario()
    # Se usan las series ORIGINALES (ESIOS) Demand, Solar y Wind. Si no estan en el dataset del modelo,
    # se leen de data/dataset_final.csv (el mismo que usa fase0_test_alineacion.py).
    cd, cs, cw = a.col_demanda or "Demand", a.col_solar or "Solar", a.col_eolica or "Wind"
    if not all(c in df.columns for c in (cd, cs, cw)):
        ruta = os.path.join(DATA, "dataset_final.csv")
        if os.path.exists(ruta):
            ext = pd.read_csv(ruta)
            # las variables ESIOS estan en UTC: se pasan a hora local de Madrid (como en fase0_corregir_alineacion.py)
            ext["datetime"] = (pd.to_datetime(ext["datetime"], utc=True)
                               .dt.tz_convert("Europe/Madrid").dt.tz_localize(None))
            if all(c in ext.columns for c in (cd, cs, cw)):
                ext = ext[["datetime", cd, cs, cw]].drop_duplicates("datetime")
                df = df.drop(columns=[c for c in (cd, cs, cw) if c in df.columns]).merge(ext, on="datetime", how="left")
                print(f"Demanda, solar y eolica leidas de data/dataset_final.csv ({cd}, {cs}, {cw})")
    if not all(c in df.columns for c in (cd, cs, cw)):
        print("No encuentro las columnas ORIGINALES de demanda, solar y eolica.")
        print("Columnas disponibles:", list(df.columns))
        print("Indica los nombres: py src\\fase7d_efecto_precio.py --col_demanda NOMBRE --col_solar NOMBRE --col_eolica NOMBRE")
        sys.exit(1)
    esc = a.escala_demanda
    if esc is None and df[cd].mean() > 100000:
        esc = 12.0
        print("AVISO: la demanda media supera 100.000, que no puede ser MW en Espana (~28.000). "
              "Se divide entre 12 (hipotesis: suma de 12 lecturas de 5 min por hora). Confirmalo con tu script de descarga.")
    if esc:
        df[cd] = df[cd] / esc
    malas = df[cd] < 0.4 * df[cd].median()      # horas con lecturas incompletas
    if malas.any():
        print(f"AVISO: {int(malas.sum())} horas con demanda anormalmente baja (lecturas incompletas): se excluyen.")
        df.loc[malas, cd] = np.nan
    print("Unidades: deben ser MW (demanda ~20.000-40.000; solar 0-20.000; eolica 0-20.000). Valores reales:")
    print(df[[cd, cs, cw]].describe().loc[["mean", "min", "max"]].round(0).to_string())
    df["R"] = df[cd] - df[cs] - df[cw]
    df["anio"] = df["datetime"].dt.year
    df["mes"] = df["datetime"].dt.month

    curvas, filas_c = {}, []
    for (y, m), g in df.groupby(["anio", "mes"]):
        if len(g) < 200:
            continue
        xs, ys = curva(g["R"].to_numpy(), g["real"].to_numpy())
        curvas[(y, m)] = (xs, ys)
        pend = (ys[-1] - ys[0]) / ((xs[-1] - xs[0]) / 1000.0)
        filas_c.append(dict(anio=y, mes=m, R_min=xs[0], R_max=xs[-1], pendiente_media_eur_mwh_por_GW=pend))
    pd.DataFrame(filas_c).to_csv(os.path.join(DATA, f"fase7d_curvas{suf}.csv"), index=False)
    pm = pd.DataFrame(filas_c)["pendiente_media_eur_mwh_por_GW"]
    print("=" * 96)
    print(f"FASE 7d: EFECTO DE LA FLOTA SOBRE EL PRECIO | {bat.nombre} (1 MW) | prevision perfecta (cota superior)")
    print(f"Pendiente media de la curva precio-demanda residual: {pm.mean():.1f} EUR/MWh por GW "
          f"(min {pm.min():.1f}, max {pm.max():.1f}) [{len(curvas)} curvas mes-año]")
    print("=" * 96)

    dias = dias_completos(df, ["real", "R"])[::a.dias_paso]
    grp = {k: g.sort_values("hora") for k, g in df[df["fecha"].isin(set(dias))].groupby("fecha")}
    e_util = (bat.soc_max - bat.soc_min) * bat.energia_mwh

    filas = []
    for K in a.flotas:
        ing, spr, cic = [], [], []
        for dia in dias:
            g = grp[dia]
            key = (g["anio"].iloc[0], g["mes"].iloc[0])
            real, R = g["real"].to_numpy(), g["R"].to_numpy()
            if K == 0 or key not in curvas:
                pr = real.copy()
                c, d, _ = resolver(bat, pr, max_ciclos_dia=tope)
            else:
                xs, ys = curvas[key]
                base = evalua(xs, ys, R)
                neto = np.zeros(24)
                for it in range(a.iter):
                    pr = real + evalua(xs, ys, R + K * neto) - base
                    c, d, _ = resolver(bat, pr, max_ciclos_dia=tope)
                    neto = 0.5 * neto + 0.5 * (c - d)
                pr = real + evalua(xs, ys, R + K * (c - d)) - base
            ing.append(liquidar(c, d, pr))
            spr.append(pr.max() - pr.min())
            cic.append(d.sum() / e_util)
        filas.append(dict(flota_MW=K, ingreso_dia_por_MW=np.mean(ing), spread_medio=np.mean(spr),
                          ciclos_dia=np.mean(cic)))
        print(f"  flota {K:7.0f} MW | ingreso {np.mean(ing):7.1f} EUR/dia por MW | spread medio diario {np.mean(spr):6.1f} EUR/MWh "
              f"| ciclos {np.mean(cic):.2f}/dia", flush=True)
    res = pd.DataFrame(filas)
    base_i = res.loc[res.flota_MW == res.flota_MW.min(), "ingreso_dia_por_MW"].iloc[0]
    res["ingreso_relativo_pct"] = 100 * res["ingreso_dia_por_MW"] / base_i
    res.to_csv(os.path.join(DATA, f"fase7d_efecto_precio{suf}.csv"), index=False)
    print("\nRESUMEN")
    print(res.round(2).to_string(index=False))
    print("\nOJO: la curva precio-demanda residual mezcla efectos (gas, hidraulica, interconexion) y no es causal; "
          "sirve para ordenar magnitudes: cuanto potencia haria falta para reducir a la mitad el ingreso por MW.")
    print("Ficheros: data/fase7d_efecto_precio.csv, fase7d_curvas.csv")


if __name__ == "__main__":
    main()
