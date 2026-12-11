"""Crea la colección, ingesta dos veces el catálogo y verifica recuento e indexación."""

import json
from pathlib import Path

from aurum_market import data, embeddings, ingest, storage

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "resultados" / "07_qdrant_ingesta.json"

catalogo = data.cargar_catalogo()
matriz, info_emb = embeddings.obtener_embeddings(catalogo, solo_cache=True)  # no regenera
cliente = storage.conectar()

creada = storage.asegurar_coleccion(cliente)
storage.asegurar_indice_marca(cliente)
print(f"Colección {storage.COLECCION}: {'creada' if creada else 'ya existía'}")

# Dos ingestas seguidas: ambas deben dejar exactamente len(catalogo) puntos.
ingestas = []
for numero in (1, 2):
    resumen = ingest.ingestar(cliente, catalogo, matriz)
    resumen["recuento_exacto"] = ingest.verificar_recuento(cliente, len(catalogo))
    ingestas.append(resumen)
    print(f"Ingesta {numero}: {resumen}")

final = storage.esperar_indexacion(cliente)
producto_sin_marca = ingest.verificar_payload_nulo(cliente, catalogo)
print("\nEstado final:", json.dumps(final))
print(f"Payload nulo correcto (product_id {producto_sin_marca}: brand=None)")

resultado = {
    "coleccion": storage.COLECCION,
    "coleccion_creada_en_esta_ejecucion": creada,
    "embeddings": info_emb,
    "ingestas": ingestas,
    "estado_final": final,
    "lote": ingest.LOTE,
}
SALIDA.parent.mkdir(exist_ok=True)
with open(SALIDA, "w", encoding="utf-8") as f:
    json.dump(resultado, f, ensure_ascii=False, indent=2)
print(f"Guardado en {SALIDA.relative_to(RAIZ)}")
