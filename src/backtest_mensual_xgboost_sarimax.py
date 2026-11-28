# -*- coding: utf-8 -*-
"""Backtest de 12 meses del modelo hibrido SARIMAX + XGBoost(residuo)
"""
import os
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE_DIR, "..", "data")
INPUT_PATH = os.path.join(DATA, "dataset_model_final_sarimax.csv")


TEST_INICIO = pd.Timestamp("2025-10-01 00:00:00")   # primer mes de test
DIAS_VALIDACION = 31


df = pd.read_csv(INPUT_PATH)
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)
df = df.dropna(subset=["Price_sarimax_pred", "Price_residual_target"]).reset_index(drop=True)

DROP_COLS = ["datetime", "Price", "date", "Price_sarimax_pred", "Price_residual_target"]
feature_cols = [c for c in df.columns if c not in DROP_COLS]
df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)

# referencia: mismo precio de hace 7 dias (persistencia semanal)
serie = df.set_index("datetime")["Price"]
df["naive_168"] = df["datetime"].map(serie.shift(168, freq="h"))

fin = df["datetime"].max()
meses = pd.date_range(TEST_INICIO, fin, freq="MS")
partes, info = [], []

for ini in meses:
    fin_mes = min(ini + pd.offsets.MonthBegin(1) - pd.Timedelta(hours=1), fin)
    val_ini = ini - pd.Timedelta(days=DIAS_VALIDACION)
    train = df[df["datetime"] < val_ini]
    val = df[(df["datetime"] >= val_ini) & (df["datetime"] < ini)]
    test = df[(df["datetime"] >= ini) & (df["datetime"] <= fin_mes)]
    if len(test) == 0 or len(train) < 24 * 180:
        continue
    modelo = XGBRegressor(
        objective="reg:squarederror", n_estimators=4000, learning_rate=0.025,
        max_depth=7, min_child_weight=5, subsample=0.85, colsample_bytree=0.85,
        reg_alpha=0.05, reg_lambda=1.5, random_state=42, n_jobs=-1,
        early_stopping_rounds=100, eval_metric="rmse")
    modelo.fit(train[feature_cols], train["Price_residual_target"],
               eval_set=[(val[feature_cols], val["Price_residual_target"])], verbose=False)
    pred = test["Price_sarimax_pred"].values + modelo.predict(test[feature_cols])
    r = pd.DataFrame({"datetime": test["datetime"].values, "real": test["Price"].values,
                      "pred": pred, "sarimax": test["Price_sarimax_pred"].values,
                      "naive_168": test["naive_168"].values})
    partes.append(r)
    mae = (r.real - r.pred).abs().mean()
    print(f"{ini:%Y-%m}: horas={len(test)} train={len(train)} iter={modelo.best_iteration} MAE={mae:.2f}")

res = pd.concat(partes, ignore_index=True)
res["mes"] = res["datetime"].dt.to_period("M").astype(str)
res.to_csv(os.path.join(DATA, "backtest_predicciones.csv"), index=False)

def met(g):
    g = g.dropna(subset=["naive_168"])
    e = (g.real - g.pred).abs()
    return pd.Series({
        "horas": len(g),
        "precio_medio": g.real.mean(),
        "MAE_modelo": e.mean(),
        "MAE_sarimax": (g.real - g.sarimax).abs().mean(),
        "MAE_persist_semanal": (g.real - g.naive_168).abs().mean(),
        "RMSE_modelo": np.sqrt(((g.real - g.pred) ** 2).mean()),
        "R2": 1 - ((g.real - g.pred) ** 2).sum() / ((g.real - g.real.mean()) ** 2).sum(),
    })

m = res.groupby("mes").apply(met)
m["MAE_pct_precio_medio"] = 100 * m.MAE_modelo / m.precio_medio
m["MASE_vs_persist"] = m.MAE_modelo / m.MAE_persist_semanal
m.round(3).to_csv(os.path.join(DATA, "backtest_metricas_mensuales.csv"))

t = met(res)
t["MAE_pct_precio_medio"] = 100 * t.MAE_modelo / t.precio_medio
t["MASE_vs_persist"] = t.MAE_modelo / t.MAE_persist_semanal
t.round(3).to_frame("valor").to_csv(os.path.join(DATA, "backtest_resumen.csv"))
print("\nPOR MES\n", m.round(2).to_string())
print("\nTOTAL\n", t.round(3).to_string())
