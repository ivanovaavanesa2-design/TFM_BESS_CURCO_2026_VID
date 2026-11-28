import requests
import pandas as pd
from datetime import datetime, timedelta

START_DATE = datetime(2023, 1, 1)
END_DATE = datetime.today() - timedelta(days=1)  # hasta ayer

all_rows = []

fecha = START_DATE

while fecha <= END_DATE:

    fecha_str = fecha.strftime("%Y%m%d")

    url = (
        "https://www.omie.es/es/file-download"
        f"?parents=marginalpdbc"
        f"&filename=marginalpdbc_{fecha_str}.1"
    )

    print("Descargando", fecha_str)

    try:
        response = requests.get(url, timeout=30)

        if response.status_code != 200:
            print("  -> fallo HTTP", response.status_code)
            fecha += timedelta(days=1)
            continue

        contenido = response.text.splitlines()

        filas_dia = []

        for linea in contenido:

            if (
                linea.startswith("MARGINAL")
                or linea.startswith("*")
                or not linea.strip()
            ):
                continue

            partes = linea.split(";")

            year = int(partes[0])
            month = int(partes[1])
            day = int(partes[2])
            period = int(partes[3])
            price = float(partes[4])

            filas_dia.append((year, month, day, period, price))

        if not filas_dia:
            print("  -> fichero vacio o formato inesperado")
            fecha += timedelta(days=1)
            continue

        max_period = max(p[3] for p in filas_dia)
        periods_por_hora = max(1, round(max_period / 24))

        for year, month, day, period, price in filas_dia:
            hour = (period - 1) // periods_por_hora

            # proteccion por si algun period se sale de 0-23 por datos sucios
            if not (0 <= hour <= 23):
                continue

            dt = datetime(year, month, day) + timedelta(hours=hour)
            all_rows.append([dt, price])

    except Exception as e:
        print("Error:", e)

    fecha += timedelta(days=1)

df = pd.DataFrame(all_rows, columns=["datetime", "Price"])


df = df.groupby("datetime").Price.mean().reset_index()

df = df.sort_values("datetime").reset_index(drop=True)

df.to_csv("data/Price.csv", index=False)

print(df.shape)
print("Price.csv creado")

df["date"] = df["datetime"].dt.date
horas_por_dia = df.groupby("date").size()
dias_incompletos = horas_por_dia[horas_por_dia < 24]
print(f"\nDias con menos de 24 horas: {len(dias_incompletos)}")
if len(dias_incompletos) > 0:
    print(dias_incompletos.head(10))