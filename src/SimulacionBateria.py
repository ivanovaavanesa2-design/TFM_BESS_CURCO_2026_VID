import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PRED_PATH = os.path.join(BASE_DIR, "..", "data", "xgboost_predictions_sarimax_hibrido.csv")
RESULT_PATH = os.path.join(BASE_DIR, "..", "data", "simulacion_bateria_resultado_hibrido.csv")

print("=" * 60)
print("SIMULACION ECONOMICA: OPTIMIZADOR DE BATERIA SIMPLE")
print("=" * 60)

HORAS_CARGA = 4          # cuantas horas al dia se carga (las mas baratas)
HORAS_DESCARGA = 4        # cuantas horas al dia se descarga (las mas caras)
EFICIENCIA_ROUNDTRIP = 0.85  # perdidas de carga+descarga (tipico Li-ion: 85-90%)
CAPACIDAD_MWH = 1.0       # 1 MWh de referencia, escala linealmente

print(f"\nParametros: {HORAS_CARGA}h carga / {HORAS_DESCARGA}h descarga por dia, "
      f"eficiencia {EFICIENCIA_ROUNDTRIP:.0%}, capacidad {CAPACIDAD_MWH} MWh")


df = pd.read_csv(PRED_PATH, parse_dates=["datetime"])
df["date"] = df["datetime"].dt.date

print(f"\nFilas: {len(df):,}  ({df['datetime'].min()} -> {df['datetime'].max()})")


def beneficio_diario(grupo, columna_decision, columna_precio_real="real"):
    """
    Para un dia (24 horas), elige las N horas mas baratas SEGUN
    columna_decision para cargar, y las N mas caras para descargar.
    El beneficio se calcula siempre con el precio REAL (asi es como
    se liquidaria en el mercado), aunque la decision de que horas usar
    se tome con la prediccion (o con el precio real, para el oraculo).
    """
    g = grupo.sort_values(columna_decision)

    horas_carga = g.head(HORAS_CARGA)
    horas_descarga = g.tail(HORAS_DESCARGA)

    coste_carga = horas_carga[columna_precio_real].sum() * (CAPACIDAD_MWH / HORAS_CARGA)
    ingreso_descarga = (
        horas_descarga[columna_precio_real].sum()
        * (CAPACIDAD_MWH / HORAS_DESCARGA)
        * EFICIENCIA_ROUNDTRIP
    )

    return ingreso_descarga - coste_carga




beneficio_oraculo = df.groupby("date").apply(
    lambda g: beneficio_diario(g, columna_decision="real")
)


beneficio_modelo = df.groupby("date").apply(
    lambda g: beneficio_diario(g, columna_decision="pred")
)


HORAS_CARGA_FIJAS = [2, 3, 4, 5]
HORAS_DESCARGA_FIJAS = [19, 20, 21, 22]

df["hour"] = df["datetime"].dt.hour


def beneficio_diario_ingenuo(grupo):
    horas_carga = grupo[grupo["hour"].isin(HORAS_CARGA_FIJAS)]
    horas_descarga = grupo[grupo["hour"].isin(HORAS_DESCARGA_FIJAS)]

    if len(horas_carga) == 0 or len(horas_descarga) == 0:
        return np.nan

    coste_carga = horas_carga["real"].sum() * (CAPACIDAD_MWH / len(horas_carga))
    ingreso_descarga = (
        horas_descarga["real"].sum()
        * (CAPACIDAD_MWH / len(horas_descarga))
        * EFICIENCIA_ROUNDTRIP
    )
    return ingreso_descarga - coste_carga


beneficio_ingenuo = df.groupby("date").apply(beneficio_diario_ingenuo)


resumen = pd.DataFrame({
    "oraculo_perfecto": beneficio_oraculo,
    "modelo": beneficio_modelo,
    "ingenua_fija": beneficio_ingenuo,
}).dropna()

total_oraculo = resumen["oraculo_perfecto"].sum()
total_modelo = resumen["modelo"].sum()
total_ingenua = resumen["ingenua_fija"].sum()

pct_captura_modelo = (total_modelo / total_oraculo) * 100
pct_captura_ingenua = (total_ingenua / total_oraculo) * 100

print("\n" + "=" * 60)
print(f"RESULTADOS ({len(resumen)} dias, capacidad {CAPACIDAD_MWH} MWh)")
print("=" * 60)

print(f"\nBeneficio total con ORACULO PERFECTO : {total_oraculo:>10,.2f} €")
print(f"Beneficio total con MODELO            : {total_modelo:>10,.2f} €"
      f"   -> captura el {pct_captura_modelo:.1f}% del oraculo")
print(f"Beneficio total con ESTRATEGIA INGENUA: {total_ingenua:>10,.2f} €"
      f"   -> captura el {pct_captura_ingenua:.1f}% del oraculo")

print(f"\nBeneficio medio diario:")
print(f"  Oraculo  : {resumen['oraculo_perfecto'].mean():.2f} €/dia")
print(f"  Modelo   : {resumen['modelo'].mean():.2f} €/dia")
print(f"  Ingenua  : {resumen['ingenua_fija'].mean():.2f} €/dia")


resumen_reset = resumen.reset_index()
resumen_reset["date"] = pd.to_datetime(resumen_reset["date"])
resumen_reset["month"] = resumen_reset["date"].dt.month

print("\nCaptura del modelo respecto al oraculo, por mes:")
por_mes = resumen_reset.groupby("month").agg(
    oraculo=("oraculo_perfecto", "sum"),
    modelo=("modelo", "sum"),
)
por_mes["captura_pct"] = (por_mes["modelo"] / por_mes["oraculo"]) * 100
print(por_mes.round(2))


resumen.to_csv(RESULT_PATH)
print(f"\nResultado diario guardado: {RESULT_PATH}")