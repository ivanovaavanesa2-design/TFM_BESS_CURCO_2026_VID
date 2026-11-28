"""

FASE 3: horizonte deslizante de 48 horas.

MOTIVO (limitacion detectada en las fases 1 y 2): el optimizador diario trata cada dia por
separado y le obliga a acabar al 50 %. Asi no puede, por ejemplo, dejar la bateria cargada
para la madrugada del dia siguiente si ese dia empieza caro.

COMO FUNCIONA: cada dia D se optimizan 48 h (D y D+1) y solo se APLICAN las 24 h de D.
El nivel de carga con que acaba D es el de partida de D+1 (la bateria arrastra su estado, no
se reinicia al 50 %). Al final de las 48 h se exige un nivel >= 50 % (criterio propio).
El tope de ciclos se aplica a cada dia por separado.

QUE PRECIOS SE USAN PARA D+1 (hay que elegir, y es importante):
  - 'persistencia': el precio de la misma hora hace 7 dias (conocido de verdad en la vispera:
                    no hay fuga de informacion). OPCION POR DEFECTO.
  - 'modelo'      : la prediccion del modelo para D+1. OJO: esa prediccion se hizo con
                    informacion hasta D, que a la hora de decidir D aun no existe, asi que
                    es un resultado OPTIMISTA (cota superior).
  - 'perfecta'    : el precio real de D+1 (cota superior de lo que da conocer D+1).
Para D se usa siempre la prediccion del modelo, como en las fases 1 y 2.

COMPARACION (mismos dias, misma bateria, mismo tope de ciclos):
  diario_modelo        : fase 1/2, cada dia por separado (24 h, acaba al 50 %)
  rolling_persistencia : 48 h con D+1 por persistencia semanal   <- el resultado honesto
  rolling_modelo       : 48 h con D+1 del modelo                  <- cota optimista
  rolling_perfecta     : 48 h con D+1 real                        <- cota superior
Solo se comparan los dias en que existe el precio de hace 7 dias para D+1 (como la fase 1).

Uso : py src\fase3_horizonte_deslizante.py                       (LFP, 4 h, 2023, con tope de ciclos)
      py src\fase3_horizonte_deslizante.py --sin_tope            (sin limite de ciclos, como la fase 1)
      py src\fase3_horizonte_deslizante.py --modo secundario     (DoD 60 %, fase 2b)
Sale: data/fase3_resultados_diarios.csv
"""
import argparse
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from fase0_parametros_bateria import crear_bateria  # noqa: E402
from bess_lp import resolver, liquidar  # noqa: E402

DATA = os.path.join(BASE_DIR, "..", "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tecnologia", default="LFP")
    ap.add_argument("--anio", type=int, default=2023)
    ap.add_argument("--duracion", type=float, default=4)
    ap.add_argument("--modo", default="primario", choices=["primario", "secundario"])
    ap.add_argument("--sin_tope", action="store_true", help="no limitar los ciclos al dia")
    a = ap.parse_args()

    bat = crear_bateria(a.tecnologia, 1.0, a.duracion, a.anio, a.modo)
    tope = None if a.sin_tope else bat.tope_ciclos_dia
    df = pd.read_csv(os.path.join(DATA, "optimizador_entrada.csv"), parse_dates=["datetime"])
    df["fecha"] = pd.to_datetime(df["fecha"]).dt.date
    por_dia = {f: g.sort_values("hora") for f, g in df.groupby("fecha")}
    completos = [f for f, g in por_dia.items() if len(g) == 24]
    dias = sorted(f for f in completos if por_dia[f]["periodo"].iloc[0] == "test")
    real = {f: por_dia[f]["precio_real"].to_numpy() for f in completos}
    pred = {f: por_dia[f]["precio_pred"].to_numpy() for f in completos}
    un_dia = dt.timedelta(days=1)

    print("=" * 84)
    print("FASE 3: HORIZONTE DESLIZANTE DE 48 H")
    print("=" * 84)
    print(f"Bateria: {bat.nombre} | tope de ciclos: {'sin tope' if tope is None else f'{tope:.2f} al dia'} | "
          f"{len(dias)} dias de test")

    fuente_d2 = {"persistencia": lambda d2: real.get(d2 - 7 * un_dia),
                 "modelo": lambda d2: pred.get(d2),
                 "perfecta": lambda d2: real.get(d2)}
    soc = {k: bat.soc_inicial * bat.energia_mwh for k in fuente_d2}   # estado arrastrado por variante
    filas = []
    for i, d in enumerate(dias):
        fila = dict(fecha=d)
        # base: 24 h, cada dia por separado (fase 1/2)
        c, dd, _ = resolver(bat, pred[d], max_ciclos_dia=tope)
        fila["perfecta"] = liquidar(*resolver(bat, real[d], max_ciclos_dia=tope)[:2], real[d])
        fila["diario_modelo"] = liquidar(c, dd, real[d])
        d2 = d + un_dia
        hay_d2 = d2 in pred
        ref = real.get(d2 - 7 * un_dia) if hay_d2 else None
        fila["con_referencia"] = bool(hay_d2 and ref is not None)
        for k, f in fuente_d2.items():
            seg = f(d2) if hay_d2 else None
            if seg is None:      # sin dato para D+1: se usa la prediccion (solo para mantener la cadena)
                seg = pred.get(d2)
            precio = pred[d] if seg is None else np.concatenate([pred[d], seg])
            c48, d48, s48 = resolver(bat, precio, soc0=soc[k], soc_fin_min=bat.soc_inicial * bat.energia_mwh,
                                     max_ciclos_dia=tope, bloque=24)
            fila["rolling_" + k] = liquidar(c48[:24], d48[:24], real[d])
            soc[k] = s48[23]                         # se arrastra el nivel de carga
            if k == "persistencia":
                fila["soc_fin_dia"] = s48[23] / bat.energia_mwh
        filas.append(fila)
        if (i + 1) % 20 == 0:
            print(f"  ... {i + 1}/{len(dias)} dias")

    res = pd.DataFrame(filas)
    res.to_csv(os.path.join(DATA, "fase3_resultados_diarios.csv"), index=False)
    r = res[res["con_referencia"]]
    cols = ["perfecta", "diario_modelo", "rolling_persistencia", "rolling_modelo", "rolling_perfecta"]
    print(f"\nRESULTADOS en los {len(r)} dias con referencia semanal (EUR/dia por MWh, liquidado al precio real)")
    print("-" * 84)
    m = r[cols].mean()
    for k in cols:
        print(f"  {k:22s}: {m[k]:8.2f}   ({m[k] / m['perfecta']:6.1%} de la prevision perfecta diaria)")
    print("\nMEJORA DEL HORIZONTE DE 48 H FRENTE AL DIARIO (EUR/dia):")
    for k in ["rolling_persistencia", "rolling_modelo", "rolling_perfecta"]:
        dif = r[k] - r["diario_modelo"]
        t = dif.mean() / (dif.std(ddof=1) / np.sqrt(len(dif))) if dif.std(ddof=1) > 0 else np.nan
        print(f"  {k:22s}: {dif.mean():+6.2f} EUR/dia | mejor en {np.mean(dif > 0):4.0%} de los dias | "
              f"t = {t:5.2f}")
    print(f"\nNivel de carga medio al acabar el dia (rolling_persistencia): {r['soc_fin_dia'].mean():.0%} "
          f"(el diario siempre acaba al {bat.soc_inicial:.0%})")
    print("\nNOTA: 'rolling_modelo' y 'rolling_perfecta' son cotas optimistas (ver cabecera).")
    print("El resultado a citar es 'rolling_persistencia'.")


if __name__ == "__main__":
    main()
