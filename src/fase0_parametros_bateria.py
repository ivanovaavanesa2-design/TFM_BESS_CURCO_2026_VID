"""
fase0_parametros_bateria.py
---------------------------
Parametros de las baterias en UN solo sitio, con TRAZABILIDAD de cada uno.

FUENTE DE LOS DATOS TECNICOS Y DE COSTE (todo lo que hay en DATOS_PNNL):
  Pacific Northwest National Laboratory (PNNL), "Energy Storage Cost and Performance
  Database" (ESGC Cost & Performance Database v.2024), herramienta web de la
  Grid Energy Storage Technology Cost and Performance Assessment.
  Se consulto el 7-oct-2026 con: Power = 10 MW, Estimate type = Point,
  Year = 2023 y 2030. Las capturas de pantalla originales estan en la carpeta
  datos_fuente/ y se incluyen como anexo en la memoria.
  Todos los valores de DATOS_PNNL estan TRANSCRITOS de esas capturas.
  Nota de la fuente: "Cycle Life represents available cycles until remaining energy
  is equivalent to DOD (%)" y "Warranty costs are assumed to occur annually starting
  four years after Storage Block procurement".

Cada parametro tiene un ESTADO en TRAZABILIDAD:
  VERIFICADO      : transcrito de una captura de la fuente o cita literal.
  PENDIENTE       : hay que comprobarlo (p. ej. tipo de cambio del BCE).
  CRITERIO PROPIO : decision del autor; en la memoria debe decirse que es hipotesis propia.

"""
import os
from dataclasses import dataclass

# -------------------------------------------------------------------------
# TIPO DE CAMBIO. Los datos del PNNL estan en USD de 2023 (estimaciones 2023 y 2030).
# Media anual 2023 del tipo de referencia del BCE: ~1,0813 USD por EUR.
# ESTADO: PENDIENTE (comprobar en el Statistical Data Warehouse del BCE,
# serie EXR.A.USD.EUR.SP00.A, anio 2023). No se actualiza por inflacion.
# -------------------------------------------------------------------------
USD_POR_EUR = 1.0813
EUR_POR_USD = 1.0 / USD_POR_EUR

DURACIONES_DISPONIBLES = [2, 4, 6, 8, 10]   # columnas de la fuente que se usan

# -------------------------------------------------------------------------
# DATOS TRANSCRITOS DE LAS CAPTURAS (10 MW). Listas en el orden de DURACIONES_DISPONIBLES.
#   capex_usd_kwh : "Total Installed Cost ($/kWh)"
#   om_usd_kw_anio: "Fixed O&M ($/kW-year)"
#   garantia_usd_kwh_anio: "Warranty ($/kWh)"  (anual, desde el anio 4)
#   reciclaje_usd_kwh: "Recycling ($/kWh)"  (coste de desmantelamiento, una vez)
#   rte, vida_anios, dod, ciclos: "RTE", "Calendar Life", "Primary DOD", "Cycle Life at Primary DOD"
# None = no aparece en la captura.
# -------------------------------------------------------------------------
DATOS_PNNL = {
    ("LFP", 2023): dict(
        capex_usd_kwh=[452.22, 404.66, 391.80, 383.82, 379.32],
        om_usd_kw_anio=[2.79, 4.59, 6.37, 8.12, 9.87],
        garantia_usd_kwh_anio=[0, 0, 0, 0, 0],
        reciclaje_usd_kwh=[2.65] * 5,
        rte=[0.83] * 5, vida_anios=16, dod=[0.80] * 5, ciclos=[2400] * 5, dod_sec=0.6, ciclos_sec=8000),
    ("LFP", 2030): dict(
        capex_usd_kwh=[360.43, 317.52, 305.54, 298.09, 294.59],
        om_usd_kw_anio=[2.37, 3.89, 5.40, 6.90, 8.38],
        garantia_usd_kwh_anio=[0, 0, 0, 0, 0],
        reciclaje_usd_kwh=[0.0] * 5,
        rte=[0.85] * 5, vida_anios=16, dod=[0.80] * 5, ciclos=[2640] * 5, dod_sec=0.6, ciclos_sec=8800),
    ("NMC", 2023): dict(
        capex_usd_kwh=[492.79, 444.52, 431.32, 423.12, 418.50],
        om_usd_kw_anio=[3.06, 5.11, 7.14, 9.15, 11.16],
        garantia_usd_kwh_anio=[3.12, 3.08, 3.05, 3.03, 3.02],
        reciclaje_usd_kwh=[None] * 5,          # la captura de NMC no muestra reciclaje -> se toma 0
        rte=[0.83] * 5, vida_anios=13, dod=[0.80] * 5, ciclos=[1520] * 5, dod_sec=0.6, ciclos_sec=5573),
    ("NMC", 2030): dict(
        capex_usd_kwh=[413.10, 369.18, 356.47, 348.95, 344.75],
        om_usd_kw_anio=[2.60, 4.34, 6.06, 7.77, 9.47],
        garantia_usd_kwh_anio=[2.05, 2.01, 2.00, 1.99, 1.98],
        reciclaje_usd_kwh=[None] * 5,          # la captura de NMC no muestra reciclaje -> se toma 0
        rte=[0.85] * 5, vida_anios=13, dod=[0.80] * 5, ciclos=[1672] * 5, dod_sec=0.6, ciclos_sec=6130),
    ("Flujo (vanadio)", 2023): dict(
        capex_usd_kwh=[1013.20, 718.98, 638.11, 548.64, 504.72],
        om_usd_kw_anio=[4.85, 6.67, 8.47, 10.27, 12.82],
        garantia_usd_kwh_anio=[2.46, 1.84, 1.64, 1.53, 1.47],
        reciclaje_usd_kwh=[52.75, 36.50, 31.79, 28.37, 26.74],
        rte=[0.65] * 5, vida_anios=12, dod=[0.80] * 5, ciclos=[5250] * 5),
    ("Flujo (vanadio)", 2030): dict(
        capex_usd_kwh=[906.28, 641.44, 570.25, 488.82, 452.78],
        om_usd_kw_anio=[4.49, 6.03, 7.56, 9.09, 10.63],
        garantia_usd_kwh_anio=[1.90, 1.42, 1.26, 1.18, 1.14],
        reciclaje_usd_kwh=[45.32, 31.38, 26.74, 24.42, 23.02],
        rte=[0.65] * 5, vida_anios=12, dod=[0.80] * 5, ciclos=[5250] * 5),
    ("Plomo-acido", 2023): dict(
        capex_usd_kwh=[514.08, 458.16, 438.32, 427.96, 422.82],
        om_usd_kw_anio=[2.80, 4.46, 6.10, 7.71, 9.32],
        garantia_usd_kwh_anio=[0, 0, 0, 0, 0],
        reciclaje_usd_kwh=[35.80, 27.18, 24.34, 22.91, 22.04],
        rte=[0.77, 0.77, 0.78, 0.79, 0.79], vida_anios=14,
        dod=[0.58, 0.68, 0.75, 0.78, 0.80], ciclos=[3603, 2368, 2130, 1988, 1985]),
    ("Plomo-acido", 2030): dict(
        capex_usd_kwh=[467.17, 409.48, 391.88, 382.48, 376.46],
        om_usd_kw_anio=[2.80, 4.46, 6.10, 7.71, 9.32],
        garantia_usd_kwh_anio=[0, 0, 0, 0, 0],
        reciclaje_usd_kwh=[23.38, 17.26, 15.18, 14.17, 13.55],
        rte=[0.77, 0.77, 0.78, 0.79, 0.79], vida_anios=14,
        dod=[0.58, 0.68, 0.75, 0.78, 0.80], ciclos=[3603, 2368, 2130, 1988, 1985]),
}
TECNOLOGIAS_ESTUDIO = ["LFP", "NMC", "Flujo (vanadio)", "Plomo-acido"]


@dataclass(frozen=True)
class Bateria:
    nombre: str
    energia_mwh: float          # capacidad nominal E_max
    potencia_mw: float          # potencia maxima de carga = descarga
    eta_carga: float
    eta_descarga: float
    soc_min: float              # CRITERIO PROPIO: ventana centrada en el 50 % con ancho = DoD de la fuente
    soc_max: float
    soc_inicial: float = 0.50   # CRITERIO PROPIO
    capex_eur_kwh: float = 0.0
    om_eur_kw_anio: float = 0.0
    garantia_eur_kwh_anio: float = 0.0
    reciclaje_eur_kwh: float = 0.0
    ciclos_vida: int = 0        # ciclos de vida al DoD primario
    vida_calendario_anios: int = 10
    dod_referencia: float = 0.80
    anio_datos: int = 2023

    @property
    def eta_roundtrip(self) -> float:
        return self.eta_carga * self.eta_descarga

    @property
    def duracion_h(self) -> float:
        return self.energia_mwh / self.potencia_mw

    @property
    def tope_ciclos_dia(self) -> float:
        """Presupuesto diario de ciclos = ciclos de vida / (vida de calendario x 365). CRITERIO PROPIO."""
        return self.ciclos_vida / (self.vida_calendario_anios * 365.0)

    def costes_dia(self) -> dict:
        """Costes diarios (EUR/dia) de toda la bateria, repartidos linealmente en la vida de calendario
        (CRITERIO PROPIO, sin tasa de descuento). Garantia: anual desde el anio 4 (nota de la fuente)."""
        dias = self.vida_calendario_anios * 365.0
        kwh = self.energia_mwh * 1000.0
        kw = self.potencia_mw * 1000.0
        anios_garantia = max(self.vida_calendario_anios - 3, 0)
        capital = self.capex_eur_kwh * kwh / dias
        om = self.om_eur_kw_anio * kw / 365.0
        garantia = self.garantia_eur_kwh_anio * kwh * anios_garantia / dias
        reciclaje = self.reciclaje_eur_kwh * kwh / dias
        return dict(capital=capital, om=om, garantia=garantia, reciclaje=reciclaje,
                    total=capital + om + garantia + reciclaje)

    @property
    def coste_degradacion_eur_mwh(self) -> float:
        """Coste por MWh movido si la vida se agotase por ciclos: CAPEX/(2*DoD*N).
        Solo referencia (la Fase 2 usa tope de ciclos + coste de calendario). CRITERIO PROPIO,
        en la linea del coste de ciclo de Xu et al. (2018)."""
        if self.ciclos_vida <= 0:
            return 0.0
        capex_total = self.capex_eur_kwh * 1000.0 * self.energia_mwh
        return capex_total / (2.0 * self.energia_mwh * self.dod_referencia * self.ciclos_vida)


def _una_via(eta_rt):
    """Reparte el rendimiento de ida y vuelta a partes iguales (CRITERIO PROPIO)."""
    return eta_rt ** 0.5


def crear_bateria(tecnologia: str, energia_mwh: float = 1.0, duracion_h: float = 4.0,
                  anio: int = 2023, modo: str = "primario") -> Bateria:
    """Crea una bateria con datos del PNNL para la duracion pedida (2, 4, 6, 8 o 10 h) y el anio
    (2023 o 2030). Los costes de la fuente son para 10 MW; se usan por kWh / por kW."""
    clave = (tecnologia, anio)
    if clave not in DATOS_PNNL:
        raise KeyError(f"No hay datos de {tecnologia} para {anio} (ver DATOS_PNNL).")
    if duracion_h not in DURACIONES_DISPONIBLES:
        raise ValueError(f"Duracion {duracion_h} h no disponible; usa {DURACIONES_DISPONIBLES}.")
    d = DATOS_PNNL[clave]
    i = DURACIONES_DISPONIBLES.index(duracion_h)
    dod = d["dod"][i]
    ciclos = d["ciclos"][i]
    if modo == "secundario":     # ciclado mas superficial: DoD secundario de la fuente y sus ciclos
        if "dod_sec" not in d:
            raise KeyError(f"{tecnologia} {anio}: la fuente no da DoD secundario.")
        dod, ciclos = d["dod_sec"], d["ciclos_sec"]
    elif modo != "primario":
        raise ValueError("modo debe ser 'primario' o 'secundario'")
    rte = d["rte"][i]
    rec = d["reciclaje_usd_kwh"][i] or 0.0
    return Bateria(
        nombre=f"{tecnologia} {duracion_h:g}h {anio}" + (" [DoD sec.]" if modo == "secundario" else ""),
        energia_mwh=energia_mwh, potencia_mw=energia_mwh / duracion_h,
        eta_carga=_una_via(rte), eta_descarga=_una_via(rte),
        soc_min=0.5 - dod / 2.0, soc_max=0.5 + dod / 2.0,
        capex_eur_kwh=d["capex_usd_kwh"][i] * EUR_POR_USD,
        om_eur_kw_anio=d["om_usd_kw_anio"][i] * EUR_POR_USD,
        garantia_eur_kwh_anio=d["garantia_usd_kwh_anio"][i] * EUR_POR_USD,
        reciclaje_eur_kwh=rec * EUR_POR_USD,
        ciclos_vida=ciclos, vida_calendario_anios=d["vida_anios"],
        dod_referencia=dod, anio_datos=anio,
    )


# -------------------------------------------------------------------------
# TABLA DE TRAZABILIDAD: de donde sale cada decision del optimizador
# -------------------------------------------------------------------------
_F = "PNNL, Energy Storage Cost and Performance Database (ESGC v.2024), 10 MW, Point, captura del 7-oct-2026"
TRAZABILIDAD = [
 # (elemento, valor, origen, estado)
 ("Coste instalado total (LFP, NMC, vanadio, plomo-acido)", "USD/kWh por duracion, 2023 y 2030", _F + " (fila Total Installed Cost)", "VERIFICADO (transcrito de captura)"),
 ("O&M fijo", "USD/kW-anio por duracion", _F + " (fila Fixed O&M)", "VERIFICADO (transcrito de captura)"),
 ("Garantia (NMC, vanadio)", "USD/kWh-anio, desde el anio 4", _F + " (fila Warranty y nota)", "VERIFICADO (transcrito de captura)"),
 ("Reciclaje / desmantelamiento", "USD/kWh", _F + " (fila Recycling). NMC no lo muestra: se toma 0", "VERIFICADO (transcrito de captura)"),
 ("Rendimiento ida y vuelta (RTE)", "LFP 83 % (85 % en 2030); NMC 83 % (85 % en 2030); vanadio 65 %; plomo 77-80 %", _F + " (fila RTE)", "VERIFICADO (transcrito de captura)"),
 ("Vida de calendario", "LFP 16; NMC 13; vanadio 12; plomo 14 anios", _F + " (fila Calendar Life)", "VERIFICADO (transcrito de captura)"),
 ("Profundidad de descarga y ciclos de vida", "LFP 2.400 (2.640 en 2030); NMC 1.520 (1.672 en 2030); vanadio 5.250; plomo 1.985-3.603", _F + " (Primary DOD y Cycle Life at Primary DOD)", "VERIFICADO (transcrito de captura)"),
 ("Tipo de cambio USD/EUR", "1,0813 USD por EUR (media 2023)", "Banco Central Europeo, tipo de referencia, media anual 2023", "PENDIENTE: comprobar en el BCE"),
 ("Los USD de la fuente son de 2023 y no se actualizan por inflacion", "-", "Supuesto del autor", "CRITERIO PROPIO"),
 ("Ventana de nivel de carga", "centrada en el 50 %, ancho = DoD primario de la fuente (80 % -> 10-90 %)", "Decision propia; usa el DoD al que la fuente da los ciclos", "CRITERIO PROPIO"),
 ("Nivel de carga inicial y final del dia", "50 %, acabar como se empezo", "Decision propia (evita usar energia no comprada)", "CRITERIO PROPIO"),
 ("Reparto del rendimiento", "eta_carga = eta_descarga = raiz(RTE)", "Simplificacion propia habitual", "CRITERIO PROPIO"),
 ("Operador precio-aceptante", "la bateria no mueve el precio", "Supuesto de partida", "CRITERIO PROPIO (citar literatura de arbitraje si se encuentra)"),
 ("Decision diaria con precios previstos y liquidacion al precio real", "horizonte de 24 h", "Estructura del mercado diario (capitulo de mercado de la memoria)", "Definido por el mercado"),
 ("Una variable binaria por hora (no cargar y descargar a la vez)", "solo si hay precios negativos", "Decision propia: sin ella el optimizador 'quemaria' energia con precios negativos", "CRITERIO PROPIO"),
 ("Tope de ciclos diario", "ciclos de vida / (vida x 365)", "Decision propia; simplifica el coste de desgaste por ciclo de Xu et al. (2018)", "CRITERIO PROPIO"),
 ("Reparto lineal de costes en la vida de calendario", "coste / (vida x 365), sin tasa de descuento", "Decision propia", "CRITERIO PROPIO"),
 ("DoD secundario (LFP y NMC: 60 %, con 8.000/8.800 y 5.573/6.130 ciclos)", "modo 'secundario' de la Fase 2b", "PNNL (2024), filas Secondary DOD y Cycle Life at Secondary DOD", "VERIFICADO (transcrito de captura)"),
 ("Interpretacion del DoD y los ciclos de la fuente", "ciclar al DoD indicado hasta que la energia restante baje a ese DoD", "Nota de la fuente: 'Cycle Life represents available cycles until remaining energy is equivalent to DOD (%)'", "INTERPRETACION PROPIA (comprobar con la documentacion del PNNL)"),
 ("Previsor de referencia 'persistencia semanal'", "precio de la misma hora hace 7 dias", "Lago et al. (2021), seccion 5.4.2 (naive semanal)", "VERIFICADO (cita literal)"),
 ("Prevision perfecta como techo", "decide con el precio real", "Concepto estandar de 'perfect foresight'", "[CITAR una referencia]"),
 ("Solver y modelado", "HiGHS y Pyomo", "Huangfu y Hall (2018); Hart et al. (2011)", "Referencias existentes; datos bibliograficos PENDIENTES de contrastar"),
]


def guardar_trazabilidad(ruta=None):
    import csv
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    os.makedirs(base, exist_ok=True)
    ruta = ruta or os.path.join(base, "trazabilidad_parametros.csv")
    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Elemento", "Valor", "Origen", "Estado"])
        w.writerows(TRAZABILIDAD)
    # transcripcion completa de las capturas, para poder revisarla contra las imagenes
    ruta2 = os.path.join(base, "pnnl_transcripcion.csv")
    with open(ruta2, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["tecnologia", "anio", "duracion_h", "capex_usd_kwh", "om_usd_kw_anio",
                    "garantia_usd_kwh_anio", "reciclaje_usd_kwh", "rte", "vida_anios", "dod", "ciclos"])
        for (t, a), d in DATOS_PNNL.items():
            for i, h in enumerate(DURACIONES_DISPONIBLES):
                w.writerow([t, a, h, d["capex_usd_kwh"][i], d["om_usd_kw_anio"][i],
                            d["garantia_usd_kwh_anio"][i], d["reciclaje_usd_kwh"][i], d["rte"][i],
                            d["vida_anios"], d["dod"][i], d["ciclos"][i]])
    return ruta, ruta2


if __name__ == "__main__":
    print(f"USD por EUR (BCE 2023, PENDIENTE de contrastar): {USD_POR_EUR}\n")
    for (t, a) in DATOS_PNNL:
        b = crear_bateria(t, duracion_h=4, anio=a)
        c = b.costes_dia()
        print(f"{b.nombre:26s} RTE={b.eta_roundtrip:.2f} capex={b.capex_eur_kwh:4.0f} EUR/kWh "
              f"ciclos={b.ciclos_vida} vida={b.vida_calendario_anios} a | tope {b.tope_ciclos_dia:.2f} ciclos/dia | "
              f"coste/dia (1 MWh): capital {c['capital']:.1f} + O&M {c['om']:.1f} + garantia {c['garantia']:.1f} "
              f"+ reciclaje {c['reciclaje']:.1f} = {c['total']:.1f}")
    try:
        r1, r2 = guardar_trazabilidad()
        print("\nGuardado:", os.path.abspath(r1), "y", os.path.abspath(r2))
    except Exception as e:
        print("No se pudo guardar:", e)
