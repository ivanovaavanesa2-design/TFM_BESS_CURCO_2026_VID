import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")


def limpiar_investing_csv(path_entrada, nombre_columna_valor, path_salida):
    """
    Limpia un CSV exportado de Investing.com (formato: Fecha, Ultimo, Apertura,
    Maximo, Minimo, Vol., % var.) con decimales en coma y orden descendente.

    Devuelve un CSV diario con columnas: date, <nombre_columna_valor>
    """
    # dtype=str en TODO: evitamos que el parametro thousands de pandas
    # se aplique tambien a la columna de fecha y le quite los puntos
    # (bug conocido: "18.09.2026" -> "18092026" si se deja que pandas
    # infiera tipos con thousands="." activo a nivel de fichero).
    df = pd.read_csv(path_entrada, dtype=str)

    df = df.rename(columns={df.columns[0]: "Fecha", df.columns[1]: "raw_value"})

    df["Fecha"] = pd.to_datetime(df["Fecha"], format="%d.%m.%Y")

    # "raw_value" ya deberia venir numerico gracias a thousands="." y decimal=",",
    # pero por si acaso se cuela algun string, forzamos conversion:
    df["raw_value"] = (
        df["raw_value"].astype(str)
        .str.replace(".", "", regex=False)   # quita separador de miles si quedo
        .str.replace(",", ".", regex=False)  # coma decimal -> punto decimal
        .astype(float)
    )

    df = df[["Fecha", "raw_value"]].rename(
        columns={"Fecha": "date", "raw_value": nombre_columna_valor}
    )

    # Investing.com viene de mas reciente a mas antiguo -> reordenar ascendente
    df = df.sort_values("date").reset_index(drop=True)

    # Quitar duplicados de fecha si los hubiera
    df = df.drop_duplicates(subset="date")

    df.to_csv(path_salida, index=False)

    print(f"{path_salida}")
    print(f"  Filas: {len(df)}")
    print(f"  Rango: {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"  Huecos de dias (fines de semana/festivos sin cotizacion, es normal): "
          f"revisa si el rango de dias es mucho menor que los dias naturales del periodo.")


if __name__ == "__main__":
    limpiar_investing_csv(
        path_entrada=os.path.join(DATA_DIR, "CO2_raw.csv"),   # el csv tal cual lo exportaste
        nombre_columna_valor="CO2_price",
        path_salida=os.path.join(DATA_DIR, "CO2_price.csv")
    )

    # Gas TTF, mismo formato de Investing.com que el CO2
    limpiar_investing_csv(
        path_entrada=os.path.join(DATA_DIR, "Gas_raw.csv"),
        nombre_columna_valor="Gas_price",
        path_salida=os.path.join(DATA_DIR, "Gas_price.csv")
    )