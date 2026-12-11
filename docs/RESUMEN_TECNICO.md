# Resumen técnico para el informe (Aurum Market)

Fuente de todas las cifras: `resultados/metricas_desarrollo.json` y `resultados/0*_*.json`.
Entorno: Python 3.12.3, WSL2, 12 CPUs, RTX 2060, torch 2.15 (CUDA), faiss-cpu 1.16.1 (1 hilo), Qdrant 1.20.3 (Docker, REST), qdrant-client 1.20.1.

## 1. Sistema

- **Datos**: 15.000 productos, validados contra `manifest.json` (IDs UUIDv5 de `product_id`, sin duplicados). 658 marcas y 5.609 colores ausentes → `null` en el payload. Todos `active`.
- **Texto codificado**: solo la columna `text`. Prefijos E5: `passage: ` (catálogo, altas), `query: ` (consultas). Embeddings normalizados (norma ≈ 1) → coseno = producto escalar; el score de Qdrant (Cosine) es una **similitud** (mayor = mejor), el de FAISS IndexFlatIP también.
- **Modelo**: `intfloat/multilingual-e5-small`, 384 dim, batch 32, caché validada por IDs, hash de textos, modelo y longitud máxima.
- **Colección** `aurum_products`: Cosine, HNSW m=16, ef_construct=100, `full_scan_threshold`=10 KB, `indexing_threshold`=1000 KB, índice keyword en `brand`. ID del punto = `record_id`. Ingesta en lotes de 256 con `wait=True` (59 lotes).
- **Búsqueda**: `hnsw_ef`=128, top-k=10; el filtro de marca es nativo (`query_points`), no posterior.
- **Persistencia**: volumen Docker; verificado tras reinicio.

## 2. Métricas de desarrollo (8 consultas, catálogo completo, `hnsw_ef=128`)

Definiciones: nDCG con ganancia lineal (E=3, S=2, C=1, I=0) y descuento 1/log2(i+1); Recall@10 y MRR@10 consideran relevantes **E y S**; denominador de Recall = total de E+S de la consulta; productos sin juicio = relevancia 0.

| Configuración | nDCG@10 | Recall@10 | MRR@10 | ANN@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| FAISS Flat (exacto) | 0,5333 | 0,2051 | 0,7125 | 1,000 | 0,94 | 1,04 |
| Qdrant exacta | 0,5333 | 0,2051 | 0,7125 | 1,000 | 3,02 | 3,49 |
| Qdrant hnsw_ef=32 | 0,5352 | 0,2051 | 0,7188 | 0,962 | 2,34 | 3,20 |
| Qdrant hnsw_ef=64 | 0,5333 | 0,2051 | 0,7125 | 0,988 | 3,09 | 3,65 |
| **Qdrant hnsw_ef=128 (final)** | **0,5333** | **0,2051** | **0,7125** | **1,000** | **2,68** | **3,30** |
| Qdrant hnsw_ef=256 | 0,5333 | 0,2051 | 0,7125 | 1,000 | 3,15 | 3,66 |

- Sensibilidad: `judged@10` = 0,55 (el 45 % de los 10 primeros no tiene juicio); nDCG condensado (solo juzgados) = 0,593; techo medio de Recall = 0,519.
- ANN@10 frente a `hnsw_ef` (colección final, grafo activo): ef=1 → 0,825; 4 → 0,825; 16 → 0,95; 32 → 0,962; 64 → 0,988; 128 y 256 → 1,0.
- FAISS HNSWFlat (M=16, efC=100, experimento 05, 8 consultas): ANN@10 0,8375 (ef=10), 0,875 (ef=32 y 64); p50 0,02–0,09 ms (en proceso, no comparable con Qdrant por HTTP).
- Por consulta (Flat), nDCG@10: 13357 0,628 · 18868 0,315 · 28703 0,836 · 31224 0,437 · 33633 0,0 · 38249 0,149 · 43240 0,902 · 61533 1,0.
- Latencias: 3 rondas de calentamiento y 200 búsquedas individuales por configuración; Qdrant incluye HTTP local; no incluye codificar la consulta. Describen esta ejecución, no un ranking entre motores.
- Los números de latencia varían unas décimas entre ejecuciones; las métricas de ranking no.

## 2b. Comparación de representaciones (experimento 12)

Mismo modelo (e5-small), prefijos, normalización y FAISS Flat; 15.000 productos y 8 consultas de desarrollo. `text` reutiliza los embeddings originales; `title` se genera nuevo (`resultados/12_representaciones.json`).

| Representación | nDCG@10 | Recall@10 | MRR@10 | judged@10 | nDCG condensado | Generación (CUDA) |
|---|---|---|---|---|---|---|
| **`text`** (título + marca + color + características; final) | **0,5333** | **0,2051** | **0,7125** | 0,55 | 0,593 | 72,83 s (medición anterior, no repetida) |
| solo `title` | 0,4395 | 0,1625 | 0,6250 | 0,45 | 0,468 | 13,6 s (esta ejecución) |

- `title` empeora las tres métricas (nDCG −0,094) y la mejora de tiempo (≈5×) no la compensa: la generación es una operación única de unos minutos.
- nDCG por consulta (text → title): 13357 0,628→0,444 · 18868 0,315→0,312 · 28703 0,836→0,761 · 31224 0,437→0,229 · 33633 0→0 · 38249 0,149→0 · 43240 0,902→0,834 · 61533 1,0→0,936. Ninguna consulta mejora. Solape medio del top 10: 0,48.
- Diferencias relevantes: en 13357 («base tapizada 160x200 sin patas») `text` recupera bases tapizadas juzgadas S, mientras `title` mete tubos de goteo y cortinas que solo coinciden en «sin»; en 31224 («cámaras bridge baratas») `text` conserva una cámara bridge E y `title` acaba en cámaras espía y de marcha atrás. En 38249 `title` cae a 0: pierde el único E (estantería sin taladro) que `text` tenía. La marca y las características aportan contexto de categoría que el título solo no lleva.
- Cautela: los dos rankings devuelven muchos productos sin juicio (judged@10 0,45–0,55), así que parte de la diferencia puede ser cobertura de juicios; el nDCG condensado (solo juzgados) también favorece a `text` (0,593 frente a 0,468).
- **Decisión: se mantiene `text`**, elegida solo con desarrollo. No cambian `config.toml`, la colección ni los entregables; no se usaron etiquetas ciegas.

## 3. Filtros, duplicados y eventos

- **Filtros**: 4/4 consultas (Einhell, Apple, NIKE, SAMSUNG) devuelven 10 resultados de la marca. Revisión de excluidos: un único producto con marca vacía y «samsung» en el título (un cable en el puesto exacto 3725) → no es un fallo demostrado.
- **Duplicados** (regla `solo_similitud`, umbral 0,912363, calibrado solo con `altas_desarrollo.csv`): TP 7, FP 0, TN 7, FN 0, P=R=F1=1,0; 7/7 `product_id` correctos. Duplicados reales 0,9319–0,9908; no duplicados 0,8758–0,8927. Las 4 reglas probadas empatan; se elige la más simple. Candidatos: top-5 de Qdrant. Marca ausente no penaliza.
  - Coste de errores: FP bloquea una publicación legítima (coste de revisión y fricción con el vendedor); FN publica un duplicado (ensucia el catálogo y la búsqueda). Con solo 14 casos y negativos sintéticos sin «casi duplicados», no hay evidencia de FP/FN reales.
- **Eventos** (24: 8 altas, 8 actualizaciones, 8 bajas, por `sequence`): ejecutados dos veces sobre `aurum_products_eventos`; estado, payloads y vectores idénticos al esperado y entre pasadas; referencia intacta (15.000). Visibilidad (por ID / por búsqueda): actualización 3,6 / 7,1 ms; baja 2,1 / 3,6 ms; alta 2,6 / 5,4 ms, a la primera lectura (`wait=True`).
- **Ingesta idempotente**: dos ingestas completas → 15.000; primera 3,2 s, segunda 10,8 s.

## 4. Entregables ciegos

- `resultados_busqueda.csv`: 12 consultas × 10 IDs únicos y válidos (120 filas). `resultados_duplicados.csv`: 14 filas, 7 predichos positivos, todos con candidato. Validados por `evaluation.validar_*`. No se calcula ninguna métrica ciega.
- Reproducibilidad: dos ejecuciones de `evaluar` sin reingestar dan el mismo hash (`58a1b64a…`, `c919e562…`). Tras aplicar la configuración final, el top 10 coincide al 100 % con el de la configuración anterior. El grafo HNSW no es determinista al reconstruirse, por lo que otra ingesta podría cambiar un resultado límite.
- Los CSV se generan contra el catálogo original, no tras los eventos: 6 de los 7 duplicados positivos apuntan a productos que el flujo de eventos elimina.

## 5. Decisiones y justificación

1. **Texto = columna `text`** (mejor que solo `title`: nDCG 0,533 frente a 0,440) y prefijos E5: exigidos por el modelo; embeddings normalizados para que coseno y producto escalar coincidan.
2. **Qdrant con SDK nativo** (REST, local, sin costes cloud): filtros con índice de payload, persistencia y operaciones administrativas.
3. **HNSW m=16, ef_construct=100**: valores clásicos, contrastados con FAISS en el catálogo completo.
4. **`full_scan_threshold`=10 KB** (decisión clave): con el valor por defecto (10.000 KB) los segmentos de este catálogo se buscaban de forma exacta y `hnsw_ef` no tenía efecto (ANN@10 = 1,0 siempre). Con 10 KB se usa el grafo y la fidelidad depende de `ef`. La configuración inicial se entregó con exacta por segmento; se unificó después sin recalibrar con la evaluación ciega y las salidas ciegas no cambiaron.
5. **`hnsw_ef`=128**: menor ef con ANN@10 = 1,0 en desarrollo (candidatos 32/64/128/256), elegido por calidad, sin mirar latencia; la diferencia de latencia con ef=64 es de décimas de ms.
6. **`indexing_threshold`=1000 KB**: 0 desactivaría HNSW; el valor por defecto dejaría segmentos sin indexar.
7. **Umbral de duplicados**: separador del score del primer candidato en desarrollo; regla más simple entre empatadas.
8. **Eventos en colección independiente**: la referencia queda intacta para la evaluación.
9. **Seguridad**: borrado solo por comando explícito, con `--confirmar`, prefijo `aurum_`, y protección adicional de la referencia; sin credenciales.
10. **Baseline exacto** FAISS Flat como oráculo (ANN y atribución).

## 6. Atribución de fallos (con evidencia)

| Origen | Consulta | Evidencia |
|---|---|---|
| Índice | 38249 | FAISS HNSW (efSearch=64) da ANN@10 = 0,2: pierde 8 vecinos que Flat sí recupera; se recupera con ef=256 (`06_diagnostico_38249.json`). |
| Índice | todas (ef=1) | Qdrant con ef=1: ANN@10 = 0,825, 14 vecinos exactos perdidos (p. ej. rank exacto 5, 4 y 9 en 13357, 28703, 31224); con ef=128 no se pierde ninguno. |
| Representación | 18868 «botines marrones mujer tacón medio» | El oráculo exacto pone en el puesto 5 un botín plateado de tacón bajo (juicio I) por encima de 6 productos E (p. ej. botines chelsea marrones, puesto 6). El índice no interviene. |
| Representación | 38249 | Los 4 primeros del oráculo exacto no tienen juicio y son semánticamente ajenos (libro de cocina, disco, «Máscaras sin nombre», vinilo): coinciden en la palabra «sin»; el primer E aparece en el puesto 5. |
| Datos | 33633 | `judged@10` = 0: ninguno de los 10 primeros tiene juicio y el primer E está en el puesto 368; los títulos tratan del tema (disfraces), así que la métrica 0 refleja cobertura de juicios, no solo calidad. |
| Filtros | FILTER-004 | Sin fallo demostrado (ver §3). |

Persistencia/consistencia: no se observó ningún caso (todas las lecturas visibles al primer intento).

## 7. Limitaciones

- Solo 8 consultas de desarrollo y 14 altas: las métricas y el umbral son estimaciones; Recall@10 tiene techo bajo (0,519 de media) porque hay más de 10 relevantes por consulta.
- **Comparación de representación acotada**: solo se contrastaron `text` y `title` con un único modelo; no se probaron otros modelos (p. ej. e5-base) ni quitar prefijos.
- Baseline léxico propio (BM25) no implementado; el baseline es el exacto Flat.
- Los productos sin juicio cuentan como no relevantes, lo que penaliza resultados quizá correctos (judged@10 = 0,55).
- Negativos de duplicados sintéticos: sin casos difíciles.
- Latencias de una sola máquina y un solo cliente, REST local; no extrapolables.
- El grafo HNSW no es determinista entre reconstrucciones; ANN a ef bajos varía unas centésimas entre ingestas.
- Los CSV ciegos no reflejan el estado tras los 24 eventos.
- Crecimiento del catálogo: con segmentos mayores, `indexing_threshold` y `hnsw_ef` habrá que recalibrarlos; cuantización o más réplicas no se han probado.

## 8. Contraste con el enunciado

| Requisito | Estado |
|---|---|
| Baseline léxico o exacto | Cumplido (exacto Flat) |
| Texto, saneado de ausentes, relación métrica/normalización/score | Cumplido |
| ≥ 2 configuraciones relevantes | Cumplido (`text` frente a `title`, experimento 12; además índice y reglas) |
| Persistencia, metadatos, reconstrucción desde cero | Cumplido (`ingesta`; colección de pruebas e2e) |
| Esquema, dimensión, métrica, IDs, nulos | Cumplido |
| Ingesta por lotes idempotente; recuento e indexación verificados | Cumplido |
| Interfaz común, top_k, filtro en BD, vacío/sin resultados/no disponible | Cumplido (`search.py`, tests) |
| Eventos ordenados, idempotentes, visibilidad por ID y búsqueda | Cumplido |
| Regla de duplicados con candidatos de la BD y umbral de desarrollo | Cumplido |
| Limpieza limitada y desactivada por defecto; sin credenciales | Cumplido |
| nDCG/Recall/MRR, ANN, latencias p50/p95, filtros, duplicados, mutaciones | Cumplido |
| ≥ 3 fallos atribuidos | Cumplido (5, incluyendo representación, índice y datos) |
| README, `.env.example`, configuración, pruebas mínimas | Cumplido |
| `resultados_*.csv`, `metricas_desarrollo.json`, diagrama, configuración | Cumplido (`README.md`, `config.toml`) |
| Métricas con un único comando | Cumplido (`aurum evaluar`) |
| Informe PDF (≤ 10 páginas) | Pendiente (a propósito) |
