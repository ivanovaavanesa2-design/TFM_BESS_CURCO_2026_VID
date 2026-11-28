"""
fase0_test_alineacion.py
------------------------
Comprueba si la columna 'datetime' del dataset esta en la MISMA hora para el
precio OMIE y para las variables de ESIOS (demanda, eolica, solar).
Si hay un desfase de 1-2 h (tipico: una fuente en UTC y otra en hora local),
las metricas y el optimizador de bateria quedarian sesgados.

"""
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUTA = os.path.join(BASE_DIR, "..", "data", "dataset_final.csv")

df = pd.read_csv(RUTA)
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)
df["hour"] = df["datetime"].dt.hour
df["month"] = df["datetime"].dt.month
df["Residual_load"] = df["Demand"] - df["Wind"] - df["Solar"]

print("=" * 60)
print("TEST 1. Horas por dia (detecta cambios de hora / duplicados)")
print("=" * 60)
por_dia = df.groupby(df["datetime"].dt.date).size()
print(por_dia.value_counts().sort_index().to_string())
print("Dias con 23 h (cambio de marzo en hora local):", int((por_dia == 23).sum()))
print("Dias con 25 h:", int((por_dia == 25).sum()))
print("Lectura: si TODOS los dias completos tienen 24 h, la serie esta en UTC o ya")
print("estaba homogeneizada. Si hay dias de 23, esta en hora local (y los de 25 se")
print("pierden con drop_duplicates en features).")

verano = df[df["month"].isin([6, 7, 8, 9])]

print("\n" + "=" * 60)
print("TEST 2. Hora del maximo de SOLAR en verano (jun-sep)")
print("=" * 60)
perfil_solar = verano.groupby("hour")["Solar"].mean()
h_solar = int(perfil_solar.idxmax())
print(f"Hora del maximo solar en el dataset: {h_solar}:00")
print("Referencia: en Espana en verano el maximo solar cae sobre las 13:00-15:00")
print("hora local (CEST). Si sale 11-13 -> la columna esta en UTC.")

print("\n" + "=" * 60)
print("TEST 3. Hora del MINIMO de precio en verano")
print("=" * 60)
perfil_precio = verano.groupby("hour")["Price"].mean()
h_pmin = int(perfil_precio.idxmin())
print(f"Hora del precio medio minimo: {h_pmin}:00")
print("Debe coincidir (+-1 h) con la hora del maximo solar. Si el precio es minimo")
print("1-2 h DESPUES que el solar, hay desfase entre OMIE y ESIOS.")

print("\n" + "=" * 60)
print("TEST 4. Correlacion Precio vs carga residual desplazando k horas")
print("=" * 60)
res = {}
for k in range(-3, 4):
    res[k] = df["Price"].corr(df["Residual_load"].shift(k))
for k, v in res.items():
    print(f"  k={k:+d}h  corr={v:.4f}")
k_best = max(res, key=res.get)
print(f"\nDesplazamiento con mayor correlacion: k={k_best:+d} h")
print("Lectura: lo correcto es k=0. Si sale +-1 o +-2 hay desalineacion y hay que")
print("corregirla antes de seguir (reentrenar SARIMAX/XGBoost).")

print("\n" + "=" * 60)
print("VEREDICTO")
print("=" * 60)
dif = abs(h_pmin - h_solar)
if k_best == 0 and dif <= 1:
    print("OK: no se observa desalineacion.")
else:
    print("POSIBLE DESALINEACION: revisa download_omie.py (hora 1-24 -> 0-23) y la")
    print("zona horaria de ESIOS (parametro time_trunc / geo_ids y conversion a")
    print("Europe/Madrid o UTC) y homogeneiza todas las fuentes al mismo huso.")