
"""
buscar_indicadores_esios.py
-----------------------------
Busca en el catalogo oficial de indicadores de ESIOS los que contengan
palabras clave relacionadas con PREVISION (no generacion real), para
confirmar el ID exacto antes de descargar nada.

Necesitas un token de ESIOS (gratuito, se pide en https://api.esios.ree.es/).
"""

import requests

TOKEN = "ecee3e3633d4f8a68c13352a3868f4623e74b0c85fd272b0be931824628f3e34"
HEADERS = {
    "Accept": "application/json; application/vnd.esios-api-v1+json",
    "Content-Type": "application/json",
    "x-api-key": TOKEN,
}

PALABRAS_CLAVE = [
    "previsión demanda",
    "prevista",
    "previsión eólica",
    "previsión fotovoltaica",
    "previsión solar",
    "producción prevista",
]


def listar_todos_los_indicadores():
    url = "https://api.esios.ree.es/indicators"
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    return response.json()["indicators"]


def main():
    indicadores = listar_todos_los_indicadores()
    print(f"Total de indicadores en el catalogo: {len(indicadores)}\n")

    for palabra in PALABRAS_CLAVE:
        print(f"--- Coincidencias para: '{palabra}' ---")
        coincidencias = [
            ind for ind in indicadores
            if palabra.lower() in ind["name"].lower()
        ]
        if not coincidencias:
            print("  (sin resultados)")
        for ind in coincidencias:
            print(f"  ID {ind['id']:>6}  ->  {ind['name']}")
        print()


if __name__ == "__main__":
    main()