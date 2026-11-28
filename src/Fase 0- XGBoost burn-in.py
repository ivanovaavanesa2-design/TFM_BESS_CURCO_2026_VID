import os
import pandas as pd
import numpy as np

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(BASE_DIR, "..", "data", "dataset_model_final_sarimax.csv")
PLOT_PATH = os.path.join(BASE_DIR, "..", "data", "xgboost_sarimax_hibrido.png")
PRED_PATH = os.path.join(BASE_DIR, "..", "data", "xgboost_predictions_sarimax_hibrido.csv")
IMPORTANCE_PATH = os.path.join(BASE_DIR, "..", "data", "xgboost_feature_importance_sarimax_hibrido.csv")

print("=" * 60)
print("MODELO HIBRIDO: SARIMAX + XGBOOST SOBRE EL RESIDUO")
print("=" * 60)


df = pd.read_csv(INPUT_PATH)
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

# Quitar filas sin prediccion SARIMAX (el burn-in inicial)
df = df.dropna(subset=["Price_sarimax_pred", "Price_residual_target"]).reset_index(drop=True)

# CAMBIO FASE 0: quitar el burn-in (los primeros dias, donde la prediccion SARIMAX
# es "in-sample" y por tanto demasiado buena) del entrenamiento del XGBoost.
N_BURN_IN_DIAS = 90   # mismo valor que en entrenar_sarimax_walkforward.py
df = df[df["datetime"] >= df["datetime"].min() + pd.Timedelta(days=N_BURN_IN_DIAS)].reset_index(drop=True)
print(f"Filas tras quitar burn-in: {df.shape}")

# ============================================================
# TRAIN / VAL / TEST -> misma ventana que el modelo de referencia
# ============================================================

TRAIN_END = pd.Timestamp("2026-04-30 23:00:00")
VAL_START = pd.Timestamp("2026-05-01 00:00:00")
VAL_END = pd.Timestamp("2026-05-31 23:00:00")
TEST_START = pd.Timestamp("2026-06-01 00:00:00")

train = df[df["datetime"] <= TRAIN_END].copy()
val = df[(df["datetime"] >= VAL_START) & (df["datetime"] <= VAL_END)].copy()
test = df[df["datetime"] >= TEST_START].copy()

print(f"\nTRAIN : {len(train):,} | VAL: {len(val):,} | TEST: {len(test):,}")

# ============================================================
# FEATURES: el objetivo ahora es el RESIDUO, no el precio
# (se excluyen Price, Price_sarimax_pred y el propio residuo de X)
# ============================================================

DROP_COLS = [
    "datetime", "Price", "date",
    "Price_sarimax_pred", "Price_residual_target",
]
feature_cols = [c for c in df.columns if c not in DROP_COLS]

X_train, y_train = train[feature_cols], train["Price_residual_target"]
X_val, y_val = val[feature_cols], val["Price_residual_target"]
X_test = test[feature_cols]

for X in (X_train, X_val, X_test):
    X.replace([np.inf, -np.inf], np.nan, inplace=True)

print(f"Features: {len(feature_cols)}")
print(f"NaN train: {X_train.isna().sum().sum()} | NaN val: {X_val.isna().sum().sum()} | NaN test: {X_test.isna().sum().sum()}")

# ============================================================
# MODELO (mismos hiperparametros que el de referencia)
# ============================================================

model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=4000,
    learning_rate=0.025,
    max_depth=7,
    min_child_weight=5,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.05,
    reg_lambda=1.5,
    random_state=42,
    n_jobs=-1,
    early_stopping_rounds=100,
    eval_metric="rmse",
)

print("\nEntrenando XGBoost sobre el residuo...")
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)
print(f"Mejor iteracion: {model.best_iteration}")

# CAMBIO FASE 0: guardar tambien las predicciones de VALIDACION (se usaran en la
# fase 4 para construir escenarios con los errores historicos).
pred_val = val["Price_sarimax_pred"].values + model.predict(X_val)
pd.DataFrame({"datetime": val["datetime"].values,
              "real": val["Price"].values,
              "pred": pred_val}).to_csv(
    os.path.join(BASE_DIR, "..", "data", "xgboost_predictions_val_hibrido.csv"), index=False)

# ============================================================
# PREDICCION FINAL = SARIMAX + XGBoost(residuo)
# ============================================================

pred_residuo = model.predict(X_test)
pred_final = test["Price_sarimax_pred"].values + pred_residuo
y_test_real = test["Price"].values

mae = mean_absolute_error(y_test_real, pred_final)
rmse = np.sqrt(mean_squared_error(y_test_real, pred_final))
r2 = r2_score(y_test_real, pred_final)

print("\n" + "=" * 60)
print("RESULTADOS DEL MODELO HIBRIDO (test junio-sep 2026)")
print("=" * 60)
print(f"MAE  : {mae:.2f} €/MWh   (comparar contra 23.43 / 23.35 del XGBoost solo)")
print(f"RMSE : {rmse:.2f} €/MWh")
print(f"R2   : {r2:.4f}")

# Referencia: que tal lo haria el SARIMAX el solo, sin XGBoost encima
mae_sarimax_solo = mean_absolute_error(y_test_real, test["Price_sarimax_pred"].values)
print(f"\nMAE del SARIMAX solo (sin XGBoost): {mae_sarimax_solo:.2f} €/MWh")

# ============================================================
# SPREAD Y MAE x MES
# ============================================================

results = pd.DataFrame({
    "datetime": test["datetime"].values,
    "real": y_test_real,
    "pred": pred_final,
})
results["abs_error"] = (results["real"] - results["pred"]).abs()
results["date"] = results["datetime"].dt.date
results["month"] = results["datetime"].dt.month

print("\nMAE por mes:")
print(results.groupby("month")["abs_error"].mean().round(2))

spread = results.groupby("date").agg(
    real_max=("real", "max"), real_min=("real", "min"),
    pred_max=("pred", "max"), pred_min=("pred", "min"),
)
spread["real_spread"] = spread["real_max"] - spread["real_min"]
spread["pred_spread"] = spread["pred_max"] - spread["pred_min"]
print(f"\nSpread real medio    : {spread['real_spread'].mean():.2f} €/MWh")
print(f"Spread predicho medio: {spread['pred_spread'].mean():.2f} €/MWh")

results.to_csv(PRED_PATH, index=False)



importance = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

importance.to_csv(IMPORTANCE_PATH, index=False)
print("\nTOP 15 FEATURES (prediciendo el residuo del SARIMAX):")
print(importance.head(15).to_string(index=False))


plt.figure(figsize=(16, 6))
plt.plot(results["datetime"], results["real"], label="Real", linewidth=1)
plt.plot(results["datetime"], results["pred"], label="Predicho (SARIMAX+XGBoost)", linewidth=1)
plt.title("Modelo híbrido SARIMAX + XGBoost(residuo) — Real vs Predicho")
plt.xlabel("Fecha")
plt.ylabel("Precio (€/MWh)")
plt.xticks(rotation=45)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150)
print(f"\nGráfica guardada: {PLOT_PATH}")
print(f"Predicciones guardadas: {PRED_PATH}")