"""Generación y caché de embeddings con multilingual-e5-small."""

import hashlib
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from aurum_market.data import RAIZ

MODELO = "intfloat/multilingual-e5-small"
PREFIJO_PASAJE = "passage: "  # prefijos que exige E5
PREFIJO_CONSULTA = "query: "
DIMENSION = 384
BATCH_SIZE = 32
CACHE_CATALOGO = RAIZ / ".cache" / "catalogo_e5_small.npz"  # ignorada por Git


def cargar_modelo():
    """Carga el modelo en CUDA y, si no hay GPU, en CPU."""
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo de embeddings: {dispositivo}")
    return SentenceTransformer(MODELO, device=dispositivo)


def codificar_pasajes(modelo, textos):
    """Embeddings normalizados de textos de catálogo (prefijo 'passage: ')."""
    return modelo.encode(
        [PREFIJO_PASAJE + t for t in textos],
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def codificar_consultas(modelo, consultas):
    """Embeddings normalizados de consultas (prefijo 'query: ')."""
    return modelo.encode(
        [PREFIJO_CONSULTA + c for c in consultas],
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def huella_textos(textos):
    """Huella de los textos tal como se codifican (con prefijo y modelo)."""
    contenido = "\0".join([MODELO, PREFIJO_PASAJE, *textos])
    return hashlib.sha256(contenido.encode("utf-8")).hexdigest()


def validar_embeddings(matriz, n_esperado):
    """Comprueba forma, tipo, ausencia de NaN/inf y normas. Devuelve estadísticas."""
    if matriz.shape != (n_esperado, DIMENSION):
        raise ValueError(f"Forma {matriz.shape}, esperada {(n_esperado, DIMENSION)}")
    if matriz.dtype != np.float32:
        raise ValueError(f"dtype {matriz.dtype}, esperado float32")
    if not np.isfinite(matriz).all():
        raise ValueError("La matriz contiene NaN o infinitos")
    normas = np.linalg.norm(matriz, axis=1)
    if not np.allclose(normas, 1.0, atol=1e-3):
        raise ValueError(f"Normas fuera de 1±1e-3: {normas.min()}..{normas.max()}")
    return {"forma": list(matriz.shape), "norma_min": float(normas.min()), "norma_max": float(normas.max())}


def obtener_embeddings(catalogo, modelo=None, ruta=CACHE_CATALOGO, solo_cache=False):
    """Devuelve (embeddings, info). Usa la caché solo si es válida; si no, regenera.

    La caché guarda el modelo, los record_id y la huella de los textos, y se
    valida contra el catálogo actual antes de usarla. Con solo_cache=True (o sin
    modelo) nunca regenera: si la caché no es válida lanza un error.
    """
    solo_cache = solo_cache or modelo is None
    record_ids = catalogo["record_id"].to_numpy(dtype=str)
    textos = catalogo["text"].tolist()
    huella = huella_textos(textos)

    if ruta.exists():
        with np.load(ruta) as datos:
            motivo = None
            if str(datos["modelo"]) != MODELO:
                motivo = "modelo distinto"
            elif modelo is not None and int(datos["max_seq_length"]) != modelo.max_seq_length:
                motivo = "longitud máxima de secuencia distinta"
            elif not np.array_equal(datos["record_ids"], record_ids):
                motivo = "record_id distintos"
            elif str(datos["huella"]) != huella:
                motivo = "textos distintos"
            else:
                matriz = datos["embeddings"]
                try:
                    validar_embeddings(matriz, len(catalogo))
                except ValueError as error:
                    motivo = str(error)
        if motivo is None:
            print(f"Caché válida: {ruta.relative_to(RAIZ)}")
            return matriz, {"origen": "cache", "segundos": 0.0}
        if solo_cache:
            raise RuntimeError(f"La caché no es válida ({motivo}) y solo_cache=True")
        print(f"Caché descartada ({motivo}); se regenera")
    elif solo_cache:
        raise RuntimeError(f"No existe la caché {ruta.relative_to(RAIZ)} y solo_cache=True")

    inicio = time.perf_counter()
    matriz = np.ascontiguousarray(codificar_pasajes(modelo, textos), dtype=np.float32)
    segundos = time.perf_counter() - inicio
    validar_embeddings(matriz, len(catalogo))

    ruta.parent.mkdir(exist_ok=True)
    np.savez(
        ruta, embeddings=matriz, record_ids=record_ids, huella=huella,
        modelo=MODELO, max_seq_length=modelo.max_seq_length,
    )
    print(f"Caché guardada: {ruta.relative_to(RAIZ)}")
    return matriz, {"origen": "generada", "segundos": segundos}
