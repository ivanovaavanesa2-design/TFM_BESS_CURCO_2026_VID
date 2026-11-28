"""
fase0_patch_hibrido_y_exportar.py
---------------------------------
PARTE A (cambios a hacer en train_xgboost_sarimax_hibrido.py) y
PARTE B (este script, que prepara las entradas del optimizador).

PARTE A - cambios en train_xgboost_sarimax_hibrido.py
  1) Quitar el burn-in del entrenamiento: justo despues de
         df = df.dropna(subset=["Price_sarimax_pred", "Price_residual_target"]).reset_index(drop=True)
     anadir:
         N_BURN_IN_DIAS = 90   # el mismo que en entrenar_sarimax_walkforward.py
         df = df[df["datetime"] >= df["datetime"].min() + pd.Timedelta(days=N_BURN_IN_DIAS)].reset_index(drop=True)
     (Comprueba en el log que las filas de train bajan de ~28.748.)
  2) Guardar tambien las predicciones de VALIDACION (se usaran en la fase 4 para
     construir los escenarios de error). Despues de entrenar, anadir:
         pred_val = val["Price_sarimax_pred"].values + model.predict(X_val)
         pd.DataFrame({"datetime": val["datetime"].values,
                       "real": val["Price"].values,
                       "pred": pred_val}).to_csv(
             os.path.join(BASE_DIR, "..", "data", "xgboost_predictions_val_hibrido.csv"), index=False)
     Nota: la validacion se uso para el early stopping, asi que sus errores son
     algo mas optimistas que los del test. Hay que decirlo en la memoria.

PARTE B - ejecutar este script tras reentrenar:
    py src\fase0_patch_hibrido_y_exportar.py
Genera data/optimizador_entrada.csv con columnas
    datetime, fecha, hora, precio_real, precio_pred, periodo (val|test)
"""
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(BASE_DIR, "..", "data")

test = pd.read_csv(os.path.join(D, "xgboost_predictions_sarimax_hibrido.csv"), parse_dates=["datetime"])
test["periodo"] = "test"
ruta_val = os.path.join(D, "xgboost_predictions_val_hibrido.csv")
partes = [test]
if os.path.exists(ruta_val):
    val = pd.read_csv(ruta_val, parse_dates=["datetime"])
    val["periodo"] = "val"
    partes.insert(0, val)
else:
    print("[AVISO] No existe la prediccion de validacion; hara falta para la fase 4.")

df = pd.concat(partes, ignore_index=True).sort_values("datetime")
df = df[["datetime", "real", "pred", "periodo"]].rename(
    columns={"real": "precio_real", "pred": "precio_pred"})
df["fecha"] = df["datetime"].dt.date
df["hora"] = df["datetime"].dt.hour

# Control: cada dia debe tener 24 horas para que el optimizador diario funcione
n = df.groupby("fecha").size()
incompletos = n[n != 24]
print(f"Dias: {len(n)} | dias con != 24 h: {len(incompletos)}")
if len(incompletos):
    print(incompletos.to_string())
    print("Estos dias (cambios de hora o huecos) hay que tratarlos o excluirlos.")

df.to_csv(os.path.join(D, "optimizador_entrada.csv"), index=False)
print("Guardado data/optimizador_entrada.csv", df.shape)