"""Detección de altas duplicadas: candidatos de Qdrant + reglas de decisión."""

import re
import unicodedata

from aurum_market import search

TOP_CANDIDATOS = 5

# Reglas comparadas: qué condiciones se añaden a "score >= umbral".
REGLAS = {
    "solo_similitud": {"marca": False, "lexica": False},
    "similitud_marca": {"marca": True, "lexica": False},
    "similitud_lexica": {"marca": False, "lexica": True},
    "similitud_marca_lexica": {"marca": True, "lexica": True},
}


def _normalizar(texto):
    """Minúsculas, sin tildes y solo letras y números."""
    sin_tildes = unicodedata.normalize("NFKD", texto or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", sin_tildes.lower()).strip()


def similitud_lexica(titulo_a, titulo_b):
    """Jaccard entre los conjuntos de palabras de dos títulos (0 a 1)."""
    a, b = set(_normalizar(titulo_a).split()), set(_normalizar(titulo_b).split())
    return len(a & b) / len(a | b) if a | b else 0.0


def marca_compatible(marca_alta, marca_candidato):
    """False solo si ambas marcas existen y son distintas.

    Una marca ausente en cualquiera de los dos lados no penaliza (es neutral).
    """
    if not _normalizar(marca_alta) or not _normalizar(marca_candidato):
        return True
    return _normalizar(marca_alta) == _normalizar(marca_candidato)


def buscar_candidatos(cliente, vector, alta, k=TOP_CANDIDATOS, **opciones):
    """Los k productos más parecidos según Qdrant, con las señales de cada regla.

    'alta' necesita las claves 'title' y 'brand'. Solo se lee el catálogo: la alta
    no se inserta.
    """
    candidatos = search.buscar_vector(cliente, vector, top_k=k, **opciones)
    for c in candidatos:
        c["lexica"] = similitud_lexica(alta["title"], c["title"])
        c["marca_compatible"] = marca_compatible(alta["brand"], c["brand"])
    return candidatos


def decidir(candidatos, regla, umbral, umbral_lexico=0.0):
    """Aplica una regla y devuelve (es_duplicado, product_id, score).

    Recorre los candidatos por score descendente y toma el primero que cumple todas
    las condiciones de la regla. Si ninguno las cumple, la predicción es negativa
    (product_id None) y el score devuelto es el del primer candidato.
    """
    condiciones = REGLAS[regla]
    for c in candidatos:
        if c["score"] < umbral:
            continue
        if condiciones["marca"] and not c["marca_compatible"]:
            continue
        if condiciones["lexica"] and c["lexica"] < umbral_lexico:
            continue
        return True, c["product_id"], c["score"]
    return False, None, candidatos[0]["score"] if candidatos else None


def metricas(casos, decisiones):
    """TP/FP/TN/FN, precision, recall, F1 y acierto del product_id candidato."""
    tp = fp = tn = fn = ids_correctos = 0
    for caso, (predicho, product_id, _) in zip(casos, decisiones):
        if predicho and caso["es_duplicado"]:
            tp += 1
            ids_correctos += product_id == caso["referencia"]
        elif predicho:
            fp += 1
        elif caso["es_duplicado"]:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "acierto_product_id": ids_correctos / (tp + fn) if tp + fn else 0.0,
        "product_id_correctos": ids_correctos,
    }


def calibrar(casos, regla, umbrales_lexicos=(0.2, 0.3, 0.4)):
    """Elige los umbrales de una regla usando solo los casos recibidos (desarrollo).

    Orden de preferencia: F1, acierto del product_id y, a igualdad, el umbral más
    alejado de los scores de los casos (margen), para no quedar pegado a un caso.
    """
    scores = sorted({c["score"] for caso in casos for c in caso["candidatos"]})
    # Umbrales candidatos: puntos medios entre scores consecutivos y los extremos.
    umbrales = [(a + b) / 2 for a, b in zip(scores, scores[1:])] + [scores[0] - 1e-3, scores[-1] + 1e-3]
    lexicos = umbrales_lexicos if REGLAS[regla]["lexica"] else (0.0,)

    mejor = None
    for t_lex in lexicos:
        for t in umbrales:
            decisiones = [decidir(caso["candidatos"], regla, t, t_lex) for caso in casos]
            m = metricas(casos, decisiones)
            primeros = [caso["candidatos"][0] for caso in casos]
            margen_vec = min(abs(p["score"] - t) for p in primeros)
            margen_lex = min(abs(p["lexica"] - t_lex) for p in primeros) if t_lex else 0.0
            clave = (m["f1"], m["acierto_product_id"], margen_vec, margen_lex)
            if mejor is None or clave > mejor["clave"]:
                mejor = {"clave": clave, "umbral": t, "umbral_lexico": t_lex, "metricas": m,
                         "margen_vectorial": margen_vec, "decisiones": decisiones}
    return mejor
