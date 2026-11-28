"""

ESCENARIOS. Para decidir el dia D se usan los errores (real - prediccion) de los N dias
completos ANTERIORES a D (N = 30 por defecto; solo informacion disponible en la vispera).
Cada dia anterior aporta un vector de 24 errores y se mantiene entero (asi se conserva la
correlacion entre horas). Escenario s: precio_pred[D] + error[dia s].
  - Si hay filas de validacion en el fichero de entrada (fase 0), estas se usan como historia.
  - Si no las hay, los primeros dias del test no tienen historia suficiente y se saltan
    (se necesitan al menos --min_hist dias, 14 por defecto). Se avisa de cuantos dias se evaluan.

METODOS (todos decididos con informacion de la vispera y liquidados al precio real):
  determinista          : decide con la prediccion (fase 1/2)
  estocastico lam=0     : neutro al riesgo: maximiza el ingreso MEDIO de los escenarios.
                          Como el ingreso es lineal en el precio y la decision se toma antes de
                          conocerlo, equivale a decidir con (prediccion + error medio): solo
                          corrige el sesgo del modelo. Se incluye para comprobarlo.
  CVaR (lam, alpha)     : maximiza (1-lam)*ingreso medio + lam*CVaR_alpha del ingreso
                          (Rockafellar y Uryasev, 2000): protege contra los peores escenarios.
  robusto (gamma)       : prediccion con una desviacion posible delta[h] (desviacion tipica del
                          error de esa hora) y un presupuesto de gamma horas que pueden
                          desviarse a la vez (Bertsimas y Sim, 2004).
  perfecta              : referencia (precio real).

METRICAS por metodo: ingreso medio, desviacion tipica entre dias, percentil 5, media del 5 %
de peores dias (CVaR del 95 %) y peor dia, y la diferencia media con el determinista.

Uso : py src\fase4_incertidumbre.py                       (LFP, 4 h, 2023, con tope de ciclos)
      py src\fase4_incertidumbre.py --sin_tope
Sale: data/fase4_resultados_diarios.csv, data/fase4_resumen.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from fase0_parametros_bateria import crear_bateria  # noqa: E402
from bess_lp import resolver, liquidar  # noqa: E402

DATA = os.path.join(BASE_DIR, "..", "data")
LAMBDAS = [0.0, 0.25, 0.5, 1.0]     # peso del CVaR (0 = neutro al riesgo)
ALPHA = 0.90                        # nivel del CVaR
GAMMAS = [2, 4, 8, 12]              # presupuesto de la optimizacion robusta (horas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tecnologia", default="LFP")
    ap.add_argument("--anio", type=int, default=2023)
    ap.add_argument("--duracion", type=float, default=4)
    ap.add_argument("--modo", default="primario", choices=["primario", "secundario"])
    ap.add_argument("--sin_tope", action="store_true")
    ap.add_argument("--ventana", type=int, default=30, help="dias previos con los que se hacen los escenarios")
    ap.add_argument("--min_hist", type=int, default=14, help="minimo de dias de historia para evaluar un dia")
    a = ap.parse_args()

    bat = crear_bateria(a.tecnologia, 1.0, a.duracion, a.anio, a.modo)
    tope = None if a.sin_tope else bat.tope_ciclos_dia
    df = pd.read_csv(os.path.join(DATA, "optimizador_entrada.csv"), parse_dates=["datetime"])
    df["fecha"] = pd.to_datetime(df["fecha"]).dt.date
    por_dia = {f: g.sort_values("hora") for f, g in df.groupby("fecha")}
    completos = sorted(f for f, g in por_dia.items() if len(g) == 24)
    real = {f: por_dia[f]["precio_real"].to_numpy() for f in completos}
    pred = {f: por_dia[f]["precio_pred"].to_numpy() for f in completos}
    err = {f: real[f] - pred[f] for f in completos}
    es_test = {f: por_dia[f]["periodo"].iloc[0] == "test" for f in completos}
    tiene_val = any(not v for v in es_test.values())

    dias = []
    for f in completos:
        if not es_test[f]:
            continue
        previos = [g for g in completos if g < f][-a.ventana:]
        if len(previos) >= a.min_hist:
            dias.append((f, previos))
    n_test = sum(es_test.values())
    print("=" * 92)
    print("FASE 4: INCERTIDUMBRE DEL PRECIO (escenarios, CVaR, robusto)")
    print("=" * 92)
    print(f"Bateria: {bat.nombre} | tope de ciclos: {'sin tope' if tope is None else f'{tope:.2f} al dia'}")
    print(f"Filas de validacion en la entrada: {'si' if tiene_val else 'NO'} | "
          f"dias de test evaluados: {len(dias)} de {n_test} "
          f"(historia de {a.min_hist}-{a.ventana} dias previos)")
    if not tiene_val:
        print("  [aviso] sin validacion no hay historia para los primeros dias del test; "
              "exporta tambien la validacion (fase 0) para evaluar los 111 dias.")

    metodos = ["perfecta", "determinista"] + [f"cvar lam={l:g}" for l in LAMBDAS] + [f"robusto gamma={g}" for g in GAMMAS]
    filas = []
    for i, (d, previos) in enumerate(dias):
        E = np.array([err[p] for p in previos])          # S x 24 errores historicos
        esc = pred[d][None, :] + E                       # escenarios de precio
        delta = E.std(axis=0, ddof=1)                    # desviacion tipica por hora
        fila = dict(fecha=d, n_escenarios=len(previos))
        fila["perfecta"] = liquidar(*resolver(bat, real[d], max_ciclos_dia=tope)[:2], real[d])
        fila["determinista"] = liquidar(*resolver(bat, pred[d], max_ciclos_dia=tope)[:2], real[d])
        for l in LAMBDAS:
            c, dd, _ = resolver(bat, pred[d], max_ciclos_dia=tope, escenarios=esc, lam=l, alpha=ALPHA)
            fila[f"cvar lam={l:g}"] = liquidar(c, dd, real[d])
        for g in GAMMAS:
            c, dd, _ = resolver(bat, pred[d], max_ciclos_dia=tope, delta=delta, gamma=g)
            fila[f"robusto gamma={g}"] = liquidar(c, dd, real[d])
        filas.append(fila)
        if (i + 1) % 20 == 0:
            print(f"  ... {i + 1}/{len(dias)} dias")
    res = pd.DataFrame(filas)
    res.to_csv(os.path.join(DATA, "fase4_resultados_diarios.csv"), index=False)

    out = []
    for m in metodos:
        x = res[m].to_numpy()
        dif = x - res["determinista"].to_numpy()
        peores = np.sort(x)[: max(1, int(np.ceil(0.05 * len(x))))]
        se = dif.std(ddof=1) / np.sqrt(len(dif)) if m != "determinista" and dif.std(ddof=1) > 0 else np.nan
        out.append(dict(metodo=m, media=x.mean(), desv=x.std(ddof=1), p5=np.percentile(x, 5),
                        media_peores_5pct=peores.mean(), peor_dia=x.min(),
                        captura=x.mean() / res["perfecta"].mean(),
                        dif_vs_determinista=dif.mean(), t=dif.mean() / se if se == se else np.nan))
    tab = pd.DataFrame(out)
    tab.to_csv(os.path.join(DATA, "fase4_resumen.csv"), index=False)
    print(f"\nRESULTADOS ({len(res)} dias; EUR/dia por MWh, liquidado al precio real)")
    print("-" * 92)
    print(tab.round(2).to_string(index=False))
    print("\nLECTURA: 'dif_vs_determinista' y 't' comparan cada metodo con el determinista (mismos dias).")
    print("'media_peores_5pct' es el ingreso medio del 5 % de los peores dias (riesgo de cola).")
    print("cvar lam=0 debe parecerse a 'determinista con sesgo corregido' (ver cabecera).")


if __name__ == "__main__":
    main()
