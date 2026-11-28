import pandas as pd

price = pd.read_csv("data/Price.csv")

price["datetime"] = pd.to_datetime(
    price["datetime"],
    utc=True
)

price = price.sort_values("datetime")

price["delta"] = price["datetime"].diff()

gaps = price[
    (price["delta"].notna())
    &
    (price["delta"] != pd.Timedelta(hours=1))
]

print(gaps[["datetime", "delta"]])