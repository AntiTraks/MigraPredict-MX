from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"

# Catálogo de entidades de SEGOB (orden de códigos 1 a 32).
ESTADOS = [
    "Aguascalientes", "Baja California", "Baja California Sur",
    "Campeche", "Coahuila", "Colima", "Chiapas", "Chihuahua",
    "Ciudad de México", "Durango", "Guanajuato", "Guerrero",
    "Hidalgo", "Jalisco", "México", "Michoacán", "Morelos",
    "Nayarit", "Nuevo León", "Oaxaca", "Puebla", "Querétaro",
    "Quintana Roo", "San Luis Potosí", "Sinaloa", "Sonora",
    "Tabasco", "Tamaulipas", "Tlaxcala", "Veracruz", "Yucatán",
    "Zacatecas"
]
CATALOGO = dict(enumerate(ESTADOS, 1))
TIPOS = {1: "presentados", 2: "canalizados"}
CLAVES = ["anio", "mes", "entidad", "tipo_evento"]

partes = []

# 2021-2023: contar eventos del año de inicio de cada archivo.
for anio in range(2021, 2024):
    df = pd.read_csv(
        DATA / f"BD_PerSitIrreg_{anio}.csv",
        usecols=["A_ENT", "M_ENT", "ENT_D", "PAM"],
        encoding="utf-8-sig"
    )
    df = df[df["A_ENT"] == anio].copy()
    df["entidad"] = df["ENT_D"].map(CATALOGO)
    df["tipo_evento"] = df["PAM"].map(TIPOS)
    df = df.rename(columns={"A_ENT": "anio", "M_ENT": "mes"})
    assert not df[CLAVES].isna().any().any(), "Códigos desconocidos"
    assert df["mes"].between(1, 12).all()
    grupos = df.groupby(CLAVES).size()
    indice = pd.MultiIndex.from_product(
        [[anio], range(1, 13), ESTADOS, list(TIPOS.values())],
        names=CLAVES
    )
    # Combinaciones sin eventos en los microdatos del año.
    partes.append(grupos.reindex(indice, fill_value=0)
                  .rename("eventos").reset_index())

# 2024: sumar registros municipales por entidad.
df = pd.read_csv(DATA / "c31a.csv", encoding="utf-8-sig")
df["anio"] = pd.to_datetime(df["fecha"]).dt.year
partes.append(df.groupby(CLAVES, as_index=False)["eventos"].sum())

# 2025 y 2026: extraer los dos tipos de evento de cada mes.
for archivo, anio, meses in [
    ("cuadro3.1_.xlsx", 2025, 12),
    ("cuadro_3.1.xlsx", 2026, 9)
]:
    hoja = pd.read_excel(DATA / archivo, header=None)
    assert str(anio) in str(hoja.iloc[1, 1])
    filas = hoja.iloc[10:42]
    assert set(filas.iloc[:, 1]) == set(ESTADOS)
    for mes in range(1, meses + 1):
        # Julio de 2025 está rotulado Junio; se usa la posición mensual.
        col = 2 + (mes - 1) * 3
        for desplazamiento, tipo in enumerate(TIPOS.values()):
            j = col + desplazamiento
            assert str(hoja.iloc[5, j]).lower() == tipo
            eventos = pd.to_numeric(filas.iloc[:, j].replace("-", 0), errors="raise")
            assert eventos.sum() == hoja.iloc[8, j], "Total no coincide"
            partes.append(pd.DataFrame({
                "anio": anio, "mes": mes,
                "entidad": filas.iloc[:, 1].to_numpy(),
                "tipo_evento": tipo, "eventos": eventos.to_numpy()
            }))

# Validación final y exportación.
base = pd.concat(partes, ignore_index=True)
assert not base.isna().any().any(), "Hay datos faltantes"
assert not base.duplicated(CLAVES).any(), "Hay claves duplicadas"
assert base["eventos"].ge(0).all() and (base["eventos"] % 1 == 0).all()
base[["anio", "mes", "eventos"]] = base[["anio", "mes", "eventos"]].astype(int)
base = base.sort_values(CLAVES).reset_index(drop=True)
assert len(base) == 4416
salida = DATA / "migracion_historica.csv"
base.to_csv(salida, index=False, encoding="utf-8-sig")
print("MIGRAPREDICT MX - BASE HISTORICA")
print(base.groupby("anio")["eventos"].agg(["size", "sum"]).to_string())
print(f"Filas finales: {len(base):,}")
print(f"Entidades: {base['entidad'].nunique()}")
print(f"Archivo generado: {salida.name}")