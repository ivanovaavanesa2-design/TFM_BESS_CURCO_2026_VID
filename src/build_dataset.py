import pandas as pd

files = {
    "Demand": "data/Demand.csv",
    "Nuclear": "data/Nuclear.csv",
    "CCGT": "data/CCGT.csv",
    "Wind": "data/Wind.csv",
    "Solar": "data/Solar.csv"
}

dfs = []

for nombre, archivo in files.items():

    print(f"Cargando {nombre}...")

    df = pd.read_csv(archivo)

    df = df[["datetime", "value"]]

    df.rename(
        columns={"value": nombre},
        inplace=True
    )

    dfs.append(df)

dataset = dfs[0]

for df in dfs[1:]:

    dataset = pd.merge(
        dataset,
        df,
        on="datetime",
        how="outer"
    )

print("Limpiando datos...")
dataset["datetime"] = pd.to_datetime(
    dataset["datetime"],
    utc=True,
    errors="coerce"
)

dataset = dataset.dropna(
    subset=["datetime"]
)

dataset = dataset.sort_values(
    "datetime"
)

dataset = dataset.drop_duplicates()

dataset = dataset.fillna(0)

print("Creando variables temporales...")

dataset["hour"] = (
    dataset["datetime"]
    .dt.hour
)

dataset["day_of_week"] = (
    dataset["datetime"]
    .dt.dayofweek
)

dataset["month"] = (
    dataset["datetime"]
    .dt.month
)

dataset["is_weekend"] = (
    dataset["day_of_week"] >= 5
).astype(int)

dataset.to_csv(
    "data/dataset_master.csv",
    index=False
)

print("\nDataset creado correctamente")
print("Filas:", len(dataset))
print("Columnas:", len(dataset.columns))