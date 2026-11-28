import pandas as pd
import numpy as np



df = pd.read_csv(
    "data/Weather_raw.csv"
)



df["fecha"] = pd.to_datetime(
    df["fecha"]
)



numeric_cols = [
    "tmed",
    "tmin",
    "tmax",
    "velmedia",
    "racha",
    "prec",
    "hrMedia",
    "hrMax",
    "hrMin"
]

for col in numeric_cols:

    if col in df.columns:

        df[col] = (
            df[col]
            .astype(str)
            .str.replace(",", ".", regex=False)
        )

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )



def hora_decimal(x):

    if pd.isna(x):
        return np.nan

    x = str(x)

    if x == "Varias":
        return np.nan

    try:

        h, m = x.split(":")

        return int(h) + int(m) / 60

    except:

        return np.nan


hour_cols = [
    "horatmin",
    "horatmax",
    "horaHrMin",
    "horaHrMax"
]

for col in hour_cols:

    if col in df.columns:

        df[col] = df[col].apply(
            hora_decimal
        )


weather_es = (
    df.groupby("fecha")
    .agg({
        "tmed": "mean",
        "tmin": "mean",
        "tmax": "mean",

        "horatmin": "mean",
        "horatmax": "mean",

        "velmedia": "mean",
        "racha": "mean",

        "hrMedia": "mean",
        "hrMin": "mean",
        "hrMax": "mean",

        "horaHrMin": "mean",
        "horaHrMax": "mean",

        "prec": "mean"
    })
    .reset_index()
)


weather_es.columns = [

    "date",

    "Temp_mean_ES",
    "Temp_min_ES",
    "Temp_max_ES",

    "Hour_temp_min_ES",
    "Hour_temp_max_ES",

    "Wind_mean_ES",
    "Wind_racha_ES",

    "Humidity_mean_ES",
    "Humidity_min_ES",
    "Humidity_max_ES",

    "Hour_humidity_min_ES",
    "Hour_humidity_max_ES",

    "Rain_ES"
]


weather_es.to_csv(
    "data/Weather_ES.csv",
    index=False
)

print()
print("Weather_ES creado")
print(weather_es.shape)

print()
print(weather_es.head())