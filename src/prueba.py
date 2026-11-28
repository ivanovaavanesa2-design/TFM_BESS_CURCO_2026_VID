import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")

archivos = {
    "Sin GARCH (v9_recent)": "xgboost_predictions_v9_recent.csv",
    "Con GARCH": "xgboost_predictions_garch.csv",
}

print("=" * 60)
print("COMPARATIVA DE SPREAD: CON VS SIN FEATURE GARCH")
print("=" * 60)

for nombre, archivo in archivos.items():
    path = os.path.join(DATA_DIR, archivo)

    if not os.path.exists(path):
        print(f"\n[AVISO] No encontrado: {archivo}")
        continue

    df = pd.read_csv(path, parse_dates=["datetime"])
    df["date"] = df["datetime"].dt.date

    spread = df.groupby("date").agg(
        real_max=("real", "max"), real_min=("real", "min"),
        pred_max=("pred", "max"), pred_min=("pred", "min"),
    )
    spread["real_spread"] = spread["real_max"] - spread["real_min"]
    spread["pred_spread"] = spread["pred_max"] - spread["pred_min"]

    print(f"\n--- {nombre} ---")
    print(f"Rango temporal : {df['datetime'].min()} -> {df['datetime'].max()}")
    print(f"Dias           : {len(spread)}")
    print(f"Spread real medio    : {spread['real_spread'].mean():.2f} €/MWh")
    print(f"Spread predicho medio: {spread['pred_spread'].mean():.2f} €/MWh")
    print(f"% del spread real capturado: {(spread['pred_spread'].mean() / spread['real_spread'].mean()) * 100:.1f}%")