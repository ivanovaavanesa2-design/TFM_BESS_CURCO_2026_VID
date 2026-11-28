import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")


dataset = pd.read_csv(os.path.join(DATA_DIR, "dataset_final.csv"))
dataset["datetime"] = pd.to_datetime(dataset["datetime"], utc=True)

print("Base dataset_final.csv:", dataset.shape)



fuentes_horarias = {
    "Hydro": "Hydro.csv",
    "Wind_forecast": "Wind_forecast.csv",
    "Demand_forecast": "Demand_forecast.csv",
    "Solar_forecast": "Solar_forecast.csv",
}

for nombre, archivo in fuentes_horarias.items():
    path = os.path.join(DATA_DIR, archivo)

    if not os.path.exists(path):
        print(f"[AVISO] No encontrado: {archivo} -> se omite esta fuente")
        continue

    df = pd.read_csv(path)

    # Nos quedamos solo con datetime_utc y value, igual que ya haces
    # con las fuentes originales -> asegura alineacion correcta con
    # el 'datetime' en UTC del dataset base.
    df = df[["datetime_utc", "value"]].rename(
        columns={"datetime_utc": "datetime", "value": nombre}
    )
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.drop_duplicates(subset="datetime")

    filas_antes = len(dataset)
    dataset = pd.merge(dataset, df, on="datetime", how="left")
    print(f"{nombre}: {df.shape[0]} filas fuente | "
          f"nulos tras merge: {dataset[nombre].isna().sum()}")


fuentes_diarias = {
    "CO2_price": "CO2_price.csv",
    "Gas_price": "Gas_price.csv",
}

for nombre, archivo in fuentes_diarias.items():
    path = os.path.join(DATA_DIR, archivo)

    if not os.path.exists(path):
        print(f"[AVISO] No encontrado: {archivo} -> se omite esta fuente")
        continue

    df = pd.read_csv(path, parse_dates=["date"])

    # Reindexar a TODOS los dias naturales del rango (no solo dias de
    # cotizacion) y hacer ffill -> fines de semana/festivos de mercado
    # se quedan con el ultimo precio de cierre conocido, que es lo
    # correcto (el precio "sigue siendo ese" hasta la siguiente sesion).
    rango_diario = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(rango_diario)
    df.index.name = "date"
    df[nombre] = df[nombre].ffill()
    df = df.reset_index()

    # Expandir de diario a horario: cada dia se repite en sus 24 horas.
    # Usamos la FECHA (sin hora) del dataset horario para el merge.
    dataset["_date_only"] = dataset["datetime"].dt.date
    df["_date_only"] = df["date"].dt.date

    dataset = pd.merge(
        dataset,
        df[["_date_only", nombre]],
        on="_date_only",
        how="left"
    )
    dataset = dataset.drop(columns=["_date_only"])

    print(f"{nombre}: expandido a horario | nulos tras merge: {dataset[nombre].isna().sum()}")



output_path = os.path.join(DATA_DIR, "dataset_final_v2.csv")
dataset.to_csv(output_path, index=False)

print("\ndataset_final_v2 creado")
print(dataset.shape)
print("Columnas:", list(dataset.columns))