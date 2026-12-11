"""Primer experimento: embeddings con multilingual-e5-small en GPU."""

import numpy as np
from sentence_transformers import SentenceTransformer

# E5 requiere el prefijo "passage: " en los textos de documentos.
TEXTOS = [
    "passage: Zapatillas Nike negras para correr",
    "passage: Calzado deportivo Nike para running",
    "passage: Cafetera eléctrica de acero inoxidable",
]

np.set_printoptions(precision=4, suppress=True)

# Si CUDA no está disponible, la carga falla (no se usa la CPU en silencio).
modelo = SentenceTransformer("intfloat/multilingual-e5-small", device="cuda")
print("Dispositivo:", modelo.device)

# normalize_embeddings=True deja cada vector con norma 1.
embeddings = modelo.encode(TEXTOS, normalize_embeddings=True)

print("Dimensiones (textos, dimensión):", embeddings.shape)

for texto, vector in zip(TEXTOS, embeddings):
    print(f"\n{texto}")
    print("  primeros 5 valores:", vector[:5])
    print(f"  norma: {np.linalg.norm(vector):.4f}")

# Con vectores normalizados, el producto escalar es la similitud coseno.
print("\nMatriz de similitud coseno:")
print(embeddings @ embeddings.T)
