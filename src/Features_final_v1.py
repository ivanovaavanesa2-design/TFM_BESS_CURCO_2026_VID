import os
import numpy as np
import pandas as pd

from pandas.tseries.holiday import AbstractHolidayCalendar, Holiday
from pandas.tseries.offsets import Day




BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_PATH = os.path.join(BASE_DIR, "..", "data", "dataset_final_v2.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "..", "data", "dataset_model_final.csv")

CCGT_EFFICIENCY = 0.55
CO2_EMISSION_FACTOR = 0.202

N_SEMANAS_DAYTYPE = 4  # para la media suavizada por tipo de dia (bloque nuevo)



print("=" * 60)
print("FEATURE ENGINEERING FINAL")
print("=" * 60)

df = pd.read_csv(INPUT_PATH)

print(f"Dataset original: {df.shape}")



# 2. DATETIME

df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None)
df = df.sort_values("datetime")
df = df.drop_duplicates(subset="datetime")
df = df.set_index("datetime")



# 3. REINDEXADO HORARIO

full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq="h")
df = df.reindex(full_index)
df.index.name = "datetime"

print(f"Rango temporal: {df.index.min()} -> {df.index.max()}")
print(f"Filas después de reindex: {len(df):,}")


# 4. INTERPOLACIÓN DE VARIABLES EXÓGENAS

interpolate_cols = [
    "Demand", "Nuclear", "CCGT", "Wind", "Solar", "Hydro",
    "Wind_forecast", "Demand_forecast", "Solar_forecast",
    "Gas_price", "CO2_price"
]

for col in interpolate_cols:
    if col in df.columns:
        df[col] = df[col].interpolate(method="time", limit=3, limit_direction="both")

# IMPORTANTE: Price NUNCA SE INTERPOLA


# 5. CALENDARIO

df["hour"] = df.index.hour
df["day_of_week"] = df.index.dayofweek
df["month"] = df.index.month
df["day_of_month"] = df.index.day
df["weekofyear"] = df.index.isocalendar().week.astype(int)
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)


# 6. FESTIVOS ESPAÑA

class SpainHolidayCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("Año Nuevo", month=1, day=1),
        Holiday("Día del Trabajo", month=5, day=1),
        Holiday("Asunción", month=8, day=15),
        Holiday("Fiesta Nacional", month=10, day=12),
        Holiday("Todos los Santos", month=11, day=1),
        Holiday("Constitución", month=12, day=6),
        Holiday("Inmaculada", month=12, day=8),
        Holiday("Navidad", month=12, day=25),
    ]


calendar = SpainHolidayCalendar()
holidays = calendar.holidays(start=df.index.min(), end=df.index.max())
holiday_dates = set(holidays.normalize())

df["date"] = df.index.normalize()
df["is_holiday"] = df["date"].isin(holiday_dates).astype(int)
df["is_day_before_holiday"] = (df["date"] + Day(1)).isin(holiday_dates).astype(int)
df["is_day_after_holiday"] = (df["date"] - Day(1)).isin(holiday_dates).astype(int)


# 7. VARIABLES CÍCLICAS

df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

df["week_sin"] = np.sin(2 * np.pi * df["weekofyear"] / 52)
df["week_cos"] = np.cos(2 * np.pi * df["weekofyear"] / 52)


# 8. FORECASTS DAY-AHEAD

df["Residual_load_forecast"] = df["Demand_forecast"] - df["Wind_forecast"] - df["Solar_forecast"]
df["Renewable_forecast"] = df["Wind_forecast"] + df["Solar_forecast"]

df["Wind_share_forecast"] = df["Wind_forecast"] / df["Demand_forecast"].replace(0, np.nan)
df["Solar_share_forecast"] = df["Solar_forecast"] / df["Demand_forecast"].replace(0, np.nan)
df["Renewable_share_forecast"] = df["Renewable_forecast"] / df["Demand_forecast"].replace(0, np.nan)


df["high_renewable_season"] = df["month"].isin([4, 5, 6, 7, 8, 9]).astype(int)

df["Renewable_share_x_season"] = df["Renewable_share_forecast"] * df["high_renewable_season"]
df["Solar_share_x_month"] = df["Solar_share_forecast"] * df["month"]
df["Wind_share_x_month"] = df["Wind_share_forecast"] * df["month"]



df["is_summer_peak"] = df["month"].isin([6, 7, 8, 9]).astype(int)
df["Residual_load_x_summer_peak"] = df["Residual_load_forecast"] * df["is_summer_peak"]
df["is_weekend_x_summer_peak"] = df["is_weekend"] * df["is_summer_peak"]




df["Residual_load_forecast_change_1h"] = df["Residual_load_forecast"] - df["Residual_load_forecast"].shift(1)
df["Residual_load_forecast_change_3h"] = df["Residual_load_forecast"] - df["Residual_load_forecast"].shift(3)
df["Residual_load_forecast_change_6h"] = df["Residual_load_forecast"] - df["Residual_load_forecast"].shift(6)



daily_residual = df["Residual_load_forecast"].groupby(df.index.normalize()).transform("mean")
daily_residual_min = df["Residual_load_forecast"].groupby(df.index.normalize()).transform("min")
daily_residual_max = df["Residual_load_forecast"].groupby(df.index.normalize()).transform("max")

df["Residual_load_forecast_mean_day"] = daily_residual
df["Residual_load_forecast_min_day"] = daily_residual_min
df["Residual_load_forecast_max_day"] = daily_residual_max
df["Residual_load_forecast_range_day"] = daily_residual_max - daily_residual_min

df["Residual_load_vs_day_mean"] = df["Residual_load_forecast"] - df["Residual_load_forecast_mean_day"]
df["Residual_load_vs_day_min"] = df["Residual_load_forecast"] - df["Residual_load_forecast_min_day"]
df["Residual_load_vs_day_max"] = df["Residual_load_forecast_max_day"] - df["Residual_load_forecast"]



df["Wind_forecast_change_1h"] = df["Wind_forecast"] - df["Wind_forecast"].shift(1)
df["Solar_forecast_change_1h"] = df["Solar_forecast"] - df["Solar_forecast"].shift(1)
df["Renewable_forecast_change_1h"] = df["Renewable_forecast"] - df["Renewable_forecast"].shift(1)
df["Solar_forecast_change_3h"] = df["Solar_forecast"] - df["Solar_forecast"].shift(3)


# 12. PRICE LAGS


price_lags = [24, 48, 72, 96, 120, 144, 168, 336]

for lag in price_lags:
    df[f"Price_lag{lag}"] = df["Price"].shift(lag)



df["Price_same_daytype_mean"] = (
    df.groupby(["day_of_week", "hour"])["Price"]
    .transform(lambda s: s.shift(1).rolling(N_SEMANAS_DAYTYPE, min_periods=1).mean())
)

df["Price_same_daytype_std"] = (
    df.groupby(["day_of_week", "hour"])["Price"]
    .transform(lambda s: s.shift(1).rolling(N_SEMANAS_DAYTYPE, min_periods=1).std())
)

price_24 = df["Price"].shift(24)

df["Price_yesterday_mean"] = price_24.rolling(24).mean()
df["Price_yesterday_std"] = price_24.rolling(24).std()
df["Price_yesterday_min"] = price_24.rolling(24).min()
df["Price_yesterday_max"] = price_24.rolling(24).max()
df["Price_yesterday_range"] = df["Price_yesterday_max"] - df["Price_yesterday_min"]



morning_mask = (df.index.hour >= 6) & (df.index.hour <= 10)
midday_mask = (df.index.hour >= 11) & (df.index.hour <= 16)
evening_mask = (df.index.hour >= 18) & (df.index.hour <= 22)

price_yesterday = df["Price"].shift(24)


def daily_stat_for_hours(series, hour_mask, statistic="mean"):
    temp = series.where(hour_mask)
    grouped = temp.groupby(temp.index.normalize())

    if statistic == "mean":
        return grouped.transform("mean")
    elif statistic == "max":
        return grouped.transform("max")
    elif statistic == "min":
        return grouped.transform("min")
    else:
        raise ValueError("Statistic no soportada")


df["Price_yesterday_morning_mean"] = daily_stat_for_hours(price_yesterday, morning_mask, "mean")
df["Price_yesterday_midday_mean"] = daily_stat_for_hours(price_yesterday, midday_mask, "mean")
df["Price_yesterday_evening_mean"] = daily_stat_for_hours(price_yesterday, evening_mask, "mean")
df["Price_yesterday_morning_max"] = daily_stat_for_hours(price_yesterday, morning_mask, "max")
df["Price_yesterday_midday_min"] = daily_stat_for_hours(price_yesterday, midday_mask, "min")
df["Price_yesterday_evening_max"] = daily_stat_for_hours(price_yesterday, evening_mask, "max")

price_shifted = df["Price"].shift(24)

df["Price_ma24"] = price_shifted.rolling(24).mean()
df["Price_ma48"] = price_shifted.rolling(48).mean()
df["Price_ma72"] = price_shifted.rolling(72).mean()
df["Price_ma168"] = price_shifted.rolling(168).mean()

df["Price_std24"] = price_shifted.rolling(24).std()
df["Price_std168"] = price_shifted.rolling(168).std()

df["Price_min24"] = price_shifted.rolling(24).min()
df["Price_max24"] = price_shifted.rolling(24).max()
df["Price_range24"] = df["Price_max24"] - df["Price_min24"]


df["Price_trend_ratio_24_168"] = (
    df["Price_lag24"] / df["Price_ma168"].replace(0, np.nan)
)

df["Price_trend_ratio_ma24_ma168"] = (
    df["Price_ma24"] / df["Price_ma168"].replace(0, np.nan)
)


df["Price_yesterday_high_hours"] = (
    (price_yesterday > 100).groupby(price_yesterday.index.normalize()).transform("sum")
)
df["Price_yesterday_very_high_hours"] = (
    (price_yesterday > 150).groupby(price_yesterday.index.normalize()).transform("sum")
)
df["Price_yesterday_negative_hours"] = (
    (price_yesterday < 0).groupby(price_yesterday.index.normalize()).transform("sum")
)


for col in ["Demand", "Wind", "Solar"]:
    if col in df.columns:
        for lag in [24, 48, 168]:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)



for lag in [24, 48, 168]:
    df[f"Hydro_lag{lag}"] = df["Hydro"].shift(lag)



# 19. NUCLEAR

for lag in [24, 48, 168]:
    df[f"Nuclear_lag{lag}"] = df["Nuclear"].shift(lag)


for lag in [24, 48, 168]:
    df[f"CCGT_lag{lag}"] = df["CCGT"].shift(lag)


df["Residual_load_actual"] = df["Demand"] - df["Wind"] - df["Solar"]

for lag in [24, 48, 168]:
    df[f"Residual_load_lag{lag}"] = df["Residual_load_actual"].shift(lag)


df["Wind_ramp_24"] = df["Wind"].shift(24) - df["Wind"].shift(48)
df["Wind_ramp_168"] = df["Wind"].shift(168) - df["Wind"].shift(336)
df["Solar_ramp_24"] = df["Solar"].shift(24) - df["Solar"].shift(48)
df["Solar_ramp_168"] = df["Solar"].shift(168) - df["Solar"].shift(336)



for lag in [24, 48]:
    df[f"Gas_price_lag{lag}"] = df["Gas_price"].shift(lag)
    df[f"CO2_price_lag{lag}"] = df["CO2_price"].shift(lag)

# Tendencia relativa del gas: ¿esta el gas mas caro que su propia media
# reciente? Igual logica que Price_trend_ratio, mismo motivo.
df["Gas_trend_ratio"] = (
    df["Gas_price_lag24"] / df["Gas_price_lag24"].rolling(168, min_periods=24).mean()
)


df["CCGT_marginal_cost"] = (
    df["Gas_price_lag24"] / CCGT_EFFICIENCY
    + df["CO2_price_lag24"] * CO2_EMISSION_FACTOR / CCGT_EFFICIENCY
)


df["Residual_load_x_hour"] = df["Residual_load_forecast"] * df["hour"]
df["Residual_load_x_weekend"] = df["Residual_load_forecast"] * df["is_weekend"]
df["Solar_x_hour"] = df["Solar_forecast"] * df["hour"]


# Eliminamos columnas que podrian introducir informacion no
# disponible para la prediccion day-ahead.

drop_raw = [
    "Demand", "Nuclear", "CCGT", "Wind", "Solar", "Hydro",
    "Gas_price", "CO2_price", "Residual_load_actual",
]

for col in drop_raw:
    if col in df.columns:
        df.drop(columns=col, inplace=True)


# Se conserva para analisis, XGBoost la eliminara despues.

df["date"] = df.index.date



df = df.iloc[360:].copy()


df = df.dropna(subset=["Price"])


print("\n" + "=" * 60)
print("RESULTADO FEATURE ENGINEERING FINAL")
print("=" * 60)

print(f"Filas: {len(df):,}")
print(f"Columnas: {len(df.columns):,}")
print(f"Rango: {df.index.min()} -> {df.index.max()}")
print(f"NaN totales: {df.isna().sum().sum():,}")



df = df.reset_index()
df.to_csv(OUTPUT_PATH, index=False)

print("\nArchivo generado:")
print(OUTPUT_PATH)
print("\nFIN FEATURE ENGINEERING FINAL")