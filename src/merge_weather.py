import pandas as pd



energy = pd.read_csv(
    "data/dataset_model.csv"
)

weather = pd.read_csv(
    "data/Weather_ES.csv"
)



energy["datetime"] = pd.to_datetime(
    energy["datetime"]
)

energy["date"] = (
    energy["datetime"]
    .dt.date
)

weather["date"] = pd.to_datetime(
    weather["date"]
).dt.date



df = pd.merge(
    energy,
    weather,
    on="date",
    how="left"
)



df = df.dropna()



df.to_csv(
    "data/dataset_weather.csv",
    index=False
)

print(df.shape)
print(df.isna().sum().sum())