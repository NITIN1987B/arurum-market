"""Lectura de config.toml y .env, y comprobación contra el servidor."""

import os
import tomllib

from aurum_market import storage
from aurum_market.data import RAIZ

CONFIG = RAIZ / "config.toml"
ENV = RAIZ / ".env"


def cargar(ruta=CONFIG):
    """Lee config.toml."""
    with open(ruta, "rb") as f:
        return tomllib.load(f)


def cargar_env(ruta=ENV):
    """Carga variables de .env (KEY=VALUE) sin pisar las que ya existen en el entorno."""
    if not ruta.exists():
        return
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if linea and not linea.startswith("#") and "=" in linea:
            clave, valor = linea.split("=", 1)
            os.environ.setdefault(clave.strip(), valor.strip().strip("'\""))


def esperada_desde_config(cfg):
    """Configuración de colección que declara config.toml."""
    q = cfg["qdrant"]
    return {
        "dimension": cfg["embeddings"]["dimension"], "distancia": q["distancia"],
        "hnsw_m": q["hnsw_m"], "hnsw_ef_construct": q["hnsw_ef_construct"],
        "indexing_threshold_kb": q["indexing_threshold_kb"],
        "full_scan_threshold_kb": q["full_scan_threshold_kb"],
    }


def verificar_coleccion(cliente, cfg, nombre=None):
    """Diferencias entre config.toml y la configuración efectiva del servidor (vacío si coinciden)."""
    nombre = nombre or cfg["qdrant"]["coleccion"]
    return storage.diferencias(cliente, nombre, esperada_desde_config(cfg))
