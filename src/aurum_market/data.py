"""Carga, validación y saneamiento de los datos del catálogo."""

import json
import uuid
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"
CATALOGO_COMPLETO = DATOS / "catalogo_productos.csv.gz"
CONSULTAS_DESARROLLO = DATOS / "consultas_desarrollo.csv"
MANIFEST = DATOS / "manifest.json"

# Contrato de IDs del manifiesto: record_id = UUIDv5(product_id, NAMESPACE).
NAMESPACE = uuid.UUID("34ef9344-7a3f-5eb2-b30b-aceff745758d")

COLUMNAS = [
    "record_id", "product_id", "title", "brand", "color",
    "locale", "text", "catalog_version", "active",
]
OBLIGATORIAS = ["record_id", "product_id", "title", "text"]  # nunca vacías
OPCIONALES = ["brand", "color", "locale"]  # vacío = información ausente -> None


def recuento_esperado():
    """Número de productos que declara el manifiesto."""
    with open(MANIFEST, encoding="utf-8") as f:
        return json.load(f)["counts"]["catalog_records"]


def cargar_catalogo(ruta=CATALOGO_COMPLETO, esperados=None):
    """Lee el catálogo, valida IDs y sanea valores ausentes.

    Política de ausentes: un valor vacío (tras quitar espacios) es información
    ausente y se guarda como None. La cadena literal "nan" NO se convierte; solo
    se avisa si aparece.
    """
    # dtype=str y keep_default_na=False: no se inventan NaN ni se interpreta "nan".
    df = pd.read_csv(ruta, dtype=str, keep_default_na=False)

    faltan = [c for c in COLUMNAS if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas en el catálogo: {faltan}")
    df = df[COLUMNAS].copy()
    for columna in COLUMNAS:
        df[columna] = df[columna].str.strip()

    # Recuento: por defecto, el del manifiesto (solo para el catálogo completo).
    if esperados is None and Path(ruta) == CATALOGO_COMPLETO:
        esperados = recuento_esperado()
    if esperados is not None and len(df) != esperados:
        raise ValueError(f"Se esperaban {esperados} productos y hay {len(df)}")

    # Campos obligatorios no vacíos.
    for columna in OBLIGATORIAS:
        vacios = int((df[columna] == "").sum())
        if vacios:
            raise ValueError(f"'{columna}' tiene {vacios} valores vacíos")

    # IDs únicos.
    for columna in ("record_id", "product_id"):
        repetidos = int(df[columna].duplicated().sum())
        if repetidos:
            raise ValueError(f"'{columna}' tiene {repetidos} valores repetidos")

    # Contrato de IDs: record_id debe ser el UUIDv5 del product_id.
    esperado = df["product_id"].map(lambda p: str(uuid.uuid5(NAMESPACE, p)))
    incorrectos = int((esperado != df["record_id"]).sum())
    if incorrectos:
        raise ValueError(f"{incorrectos} record_id no cumplen UUIDv5(product_id)")

    # active: solo True/False. catalog_version: entero.
    if not df["active"].isin(["True", "False"]).all():
        raise ValueError("'active' contiene valores distintos de True/False")
    df["active"] = df["active"] == "True"
    df["catalog_version"] = df["catalog_version"].astype(int)

    # Saneamiento: metadatos opcionales vacíos -> None.
    for columna in OPCIONALES:
        df[columna] = df[columna].where(df[columna] != "", None)

    # Aviso (sin transformar) si aparece la cadena literal "nan".
    literales = int((df[OPCIONALES + ["title", "text"]] == "nan").sum().sum())
    if literales:
        print(f"AVISO: {literales} valores son la cadena literal 'nan' (no se convierten)")

    return df.reset_index(drop=True)


def cargar_consultas(ruta=CONSULTAS_DESARROLLO):
    """Lee un CSV de consultas (query_id/evaluation_id, query_text, ...)."""
    consultas = pd.read_csv(ruta, dtype=str, keep_default_na=False)
    if (consultas["query_text"].str.strip() == "").any():
        raise ValueError("Hay consultas vacías")
    return consultas
