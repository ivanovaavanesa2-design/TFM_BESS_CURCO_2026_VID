
import requests
import pandas as pd
from datetime import datetime
from dateutil.relativedelta import relativedelta
import time

API_KEY = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJpdmFub3ZhYXZhbmVzYTJAZ21haWwuY29tIiwianRpIjoiZjAwYmZlZWItZjg1Ni00NWQxLWI3Y2EtNGViMDZkMjlhYWUyIiwiZXhwIjoxNzk4NjI4NjAxLCJpc3MiOiJBRU1FVCIsImlhdCI6MTc4OTk4ODYwMSwidXNlcklkIjoiZjAwYmZlZWItZjg1Ni00NWQxLWI3Y2EtNGViMDZkMjlhYWUyIiwicm9sZSI6IiJ9.jfIhVWK5Mnn3Tu8JUCVXWahk_9Ap8nlx8raqm4kZIyE"


STATIONS = {
    "Madrid": "3195",
    "Valencia": "8414A",
    "Sevilla": "5783",
    "Bilbao": "1082",
    "Coruna": "1387E",
    "Caceres": "3469"
}

START = datetime(2023, 1, 1)
END = datetime(2026, 9, 20)

dfs = []

for city, station in STATIONS.items():

    print(f"\n{'='*50}")
    print(city)
    print(f"{'='*50}")

    current = START

    while current < END:

        next_date = current + relativedelta(months=3)

        if next_date > END:
            next_date = END

        ini = current.strftime("%Y-%m-%d")
        fin = next_date.strftime("%Y-%m-%d")

        print(f"{ini} -> {fin}")

        try:

            url = (
                "https://opendata.aemet.es/opendata/api/"
                f"valores/climatologicos/diarios/datos/"
                f"fechaini/{ini}T00:00:00UTC/"
                f"fechafin/{fin}T23:59:59UTC/"
                f"estacion/{station}/"
                f"?api_key={API_KEY}"
            )

            r = requests.get(
                url,
                timeout=120
            )

            respuesta = r.json()

            if "datos" not in respuesta:

                print("ERROR API")
                print(respuesta)

                current = next_date
                continue

            datos_url = respuesta["datos"]

            datos = None

            for intento in range(3):

                try:

                    print(
                        f"Descargando datos (intento {intento+1})"
                    )

                    datos = requests.get(
                        datos_url,
                        timeout=120
                    ).json()

                    break

                except Exception as e:

                    print(
                        f"Fallo intento {intento+1}"
                    )

                    print(e)

                    time.sleep(10)

            if datos is None:

                print(
                    "No se pudo descargar el bloque"
                )

                current = next_date
                continue

            df = pd.DataFrame(datos)

            df["station"] = city

            dfs.append(df)

            print(
                f"OK - filas: {len(df)}"
            )

        except Exception as e:

            print(
                f"Error en {city}"
            )

            print(e)

        current = next_date

        time.sleep(2)

# =========================================
# UNIR
# =========================================

if len(dfs) > 0:

    weather = pd.concat(
        dfs,
        ignore_index=True
    )

    weather.to_csv(
        "data/Weather_raw.csv",
        index=False
    )

    print()
    print("===================================")
    print("Weather_raw.csv creado")
    print(weather.shape)
    print("===================================")

else:

    print("No se descargó ningún dato")