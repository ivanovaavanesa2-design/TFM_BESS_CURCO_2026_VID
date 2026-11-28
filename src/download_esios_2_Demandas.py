import requests
import pandas as pd

TOKEN = "ecee3e3633d4f8a68c13352a3868f4623e74b0c85fd272b0be931824628f3e34"


headers = {
    "Accept": "application/json",
    "Content-Type": "application/json",
    "x-api-key": TOKEN
}


#   546   -> Generacion T.Real hidraulica
#   541   -> Prevision de la produccion eolica peninsular
#   544   -> Demanda prevista
#   10034 -> Generacion prevista Solar
INDICADORES = {
    546: "Hydro",
    541: "Wind_forecast",
    544: "Demand_forecast",
    10034: "Solar_forecast",
}

YEARS = [
    ("2023-01-01T00:00", "2023-12-31T23:59"),
    ("2024-01-01T00:00", "2024-12-31T23:59"),
    ("2025-01-01T00:00", "2025-12-31T23:59"),
    ("2026-01-01T00:00", "2026-09-20T23:59")
]

for indicador, nombre in INDICADORES.items():

    print(f"\nDescargando {nombre}...")

    all_data = []

    for start_date, end_date in YEARS:

        print(f"Año {start_date[:4]}")

        url = (
            f"https://api.esios.ree.es/indicators/{indicador}"
            f"?start_date={start_date}"
            f"&end_date={end_date}"
            f"&time_trunc=hour"
        )

        response = requests.get(url, headers=headers)

        print("Status:", response.status_code)

        if response.status_code != 200:
            print(f"Error en {nombre} - {start_date[:4]}")
            continue

        data = response.json()

        df_year = pd.DataFrame(
            data["indicator"]["values"]
        )

        all_data.append(df_year)

    if len(all_data) == 0:
        print(f"No se descargaron datos para {nombre}")
        continue

    df = pd.concat(all_data, ignore_index=True)

    df.to_csv(
        rf"C:\Users\IVANOVADENCHEVAVANES\OneDrive - NATURGY\Escritorio\TFM_BATERIAS\data\{nombre}.csv",
        index=False
    )

    print(f"{nombre}.csv guardado")
    print(f"Registros: {len(df)}")

print("\nProceso terminado")