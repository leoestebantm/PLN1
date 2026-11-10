# Procesamiento de Lenguaje Natural I: Desafíos

Resolución de los desafíos de la materia **Procesamiento de Lenguaje Natural I** de la Especialización en Inteligencia Artificial (CEIA, FIUBA).

| Desafío | Tema | Notebook |
|---|---|---|
| 1 | Vectorización de texto, similaridad de documentos y clasificación con Naïve Bayes (dataset 20 Newsgroups) | [Desafio_1.ipynb](Desafio_1.ipynb) |
| 2 | Embeddings propios con Gensim (Word2Vec) entrenados sobre *The Adventures of Sherlock Holmes* | [Desafio_2.ipynb](Desafio_2.ipynb) |

## Resultados principales

**Desafío 1**
- Similaridad coseno sobre TF-IDF: 13 de los 25 documentos más similares (5 por cada uno de los 5 documentos elegidos) son de la misma clase. Funciona bien con vocabulario específico (nombres propios, términos técnicos) y falla con documentos cortos, palabras vacías o etiquetas que no reflejan el contenido.
- Clasificador por prototipos (vecino más cercano): F1-score macro de 0.505.
- Mejor Naïve Bayes: `TfidfVectorizer()` + `ComplementNB(alpha=0.3)`, con F1-score macro de **0.700** (el modelo base daba 0.585).
- Similaridad entre palabras con la matriz término-documento: para que los vecinos sean interpretables hay que filtrar términos raros (`min_df`) y stopwords.

**Desafío 2**
- Corpus: el libro *The Adventures of Sherlock Holmes* (Project Gutenberg), unas 106 mil palabras.
- Hiperparámetros elegidos midiendo qué tan juntos quedan grupos de palabras conocidos: CBOW, `window=5`, `vector_size=100`, 50 épocas.
- El modelo agrupa números y unidades, familia, apariencia física, tiempo, partes de la casa, cuerpo y personajes del libro. Las analogías funcionan en parte: 3 de 6 aciertan en el primer lugar.

## Cómo ejecutarlos

Los notebooks se ejecutaron localmente con Python 3.10 y ya incluyen las salidas. Necesitan `numpy`, `scikit-learn`, `pandas` y `matplotlib`. El Desafío 2 instala `gensim` si no está disponible y descarga el libro de Project Gutenberg en la primera ejecución.
