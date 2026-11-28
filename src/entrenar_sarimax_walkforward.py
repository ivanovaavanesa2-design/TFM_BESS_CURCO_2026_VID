"""


Ajusta un SARIMAX(p,d,q)x(P,D,Q,24) sobre el precio, capturando SOLO
la estacionalidad diaria (24h). La estacionalidad semanal (168h) y
todo lo demas (gas, renovables, calendario...) se lo dejamos al
XGBoost del siguiente paso, que trabajara sobre el RESIDUO de este
modelo. Meter 115 variables en un SARIMAX seria inviable de ajustar;
aqui solo usamos 2-3 exogenas clave.

METODOLOGIA WALK-FORWARD (respeta la restriccion day-ahead):
En vez de ajustar el modelo una vez y usarlo tal cual, se simula el
uso real: para cada dia D, se genera la prediccion de sus 24 horas
usando solo informacion conocida hasta el dia D-1, y DESPUES se
incorporan al modelo las observaciones reales de D (ya conocidas)
antes de pasar a predecir D+1. Esto se hace de forma eficiente con
.append(..., refit=False), que actualiza el estado del modelo sin
reestimar los parametros (rapido), evitando tener que reentrenar
el SARIMAX miles de veces.

"""

import os
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(BASE_DIR, "..", "data", "dataset_model_final.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "..", "data", "dataset_model_final_sarimax.csv")

# Exogenas MINIMAS para el SARIMAX (no las 115 features completas)
EXOG_COLS = ["Residual_load_forecast", "Gas_price_lag24", "CO2_price_lag24"]

BURN_IN_DIAS = 90          # dias iniciales para el primer ajuste del modelo
ORDEN = (2, 0, 2)          # (p, d, q) no estacional
ORDEN_ESTACIONAL = (1, 0, 1, 24)  # (P, D, Q, s) estacionalidad diaria

print("=" * 60)
print("SARIMAX WALK-FORWARD (paso 1 de 2)")
print("=" * 60)

# 1. CARGA


df = pd.read_csv(INPUT_PATH)
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

for col in EXOG_COLS:
    df[col] = df[col].ffill().fillna(0)

print(f"Dataset: {df.shape}")
print(f"Rango  : {df['datetime'].min()} -> {df['datetime'].max()}")

y = df["Price"].values
X = df[EXOG_COLS].values
fechas = df["datetime"]
dias_unicos = df["datetime"].dt.date.unique()

n_burn_in = BURN_IN_DIAS * 24
print(f"\nBurn-in: {BURN_IN_DIAS} dias ({n_burn_in} horas) para el primer ajuste")

# 2. PRIMER AJSTE (burn-in)

print("\nAjustando SARIMAX inicial (puede tardar varios minutos)...")

modelo = SARIMAX(
    y[:n_burn_in],
    exog=X[:n_burn_in],
    order=ORDEN,
    seasonal_order=ORDEN_ESTACIONAL,
    enforce_stationarity=False,
    enforce_invertibility=False,
)
resultado = modelo.fit(disp=False)
print("Ajuste inicial completado.")
print(resultado.summary().tables[1])

# 3. WALK-FORWARD: predecir cada dia, luego incorporar sus datos reales

predicciones = np.full(len(y), np.nan)
predicciones[:n_burn_in] = resultado.fittedvalues  # in-sample del burn-in

puntero = n_burn_in
dias_restantes = dias_unicos[BURN_IN_DIAS:]

print(f"\nProcesando {len(dias_restantes)} dias en modo walk-forward...")

for i, dia in enumerate(dias_restantes):
    idx_dia = df.index[df["datetime"].dt.date == dia].tolist()
    if len(idx_dia) == 0:
        continue

    n_horas = len(idx_dia)
    exog_dia = X[idx_dia]

    # Prediccion de las horas de este dia, SOLO con info hasta ayer
    forecast = resultado.get_forecast(steps=n_horas, exog=exog_dia)
    predicciones[idx_dia] = forecast.predicted_mean

    # Ahora que el dia ya "paso", incorporamos sus datos REALES al
    # modelo (sin reajustar parametros, solo actualizando el estado)
    resultado = resultado.append(y[idx_dia], exog=exog_dia, refit=False)

    if (i + 1) % 60 == 0:
        print(f"  Procesados {i + 1}/{len(dias_restantes)} dias...")

print("Walk-forward completado.")

# 4. RESIDUO Y GUARDADO


df["Price_sarimax_pred"] = predicciones
df["Price_residual_target"] = df["Price"] - df["Price_sarimax_pred"]

nulos = df["Price_sarimax_pred"].isna().sum()
print(f"\nNulos en Price_sarimax_pred: {nulos}")

print("\nEjemplo de resultado (ultimas filas):")
print(df[["datetime", "Price", "Price_sarimax_pred", "Price_residual_target"]].tail(10))

df.to_csv(OUTPUT_PATH, index=False)
print(f"\nGuardado: {OUTPUT_PATH}")
print(f"Filas: {df.shape[0]} | Columnas: {df.shape[1]}")