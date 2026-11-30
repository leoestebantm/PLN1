# Procesamiento de Lenguaje Natural I: Desafíos

Resolución de los desafíos de la materia **Procesamiento de Lenguaje Natural I** de la Especialización en Inteligencia Artificial (CEIA, FIUBA).

| Desafío | Tema | Notebook |
|---|---|---|
| 1 | Vectorización de texto, similaridad de documentos y clasificación con Naïve Bayes (dataset 20 Newsgroups) | [Desafio_1.ipynb](Desafio_1.ipynb) |
| 2 | Embeddings propios con Gensim (Word2Vec) entrenados sobre *The Adventures of Sherlock Holmes* | [Desafio_2.ipynb](Desafio_2.ipynb) |
| 3 | Modelo de lenguaje por caracteres con redes recurrentes (SimpleRNN, LSTM, GRU) sobre *La vuelta al mundo en 80 días*; generación con greedy y beam search | [Desafio_3.ipynb](Desafio_3.ipynb) |
| 4 | Traductor inglés → español seq2seq con LSTM: réplica de la clase, datos ampliados y número de unidades | [Desafio_4.ipynb](Desafio_4.ipynb) |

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

**Desafío 3**
- Corpus: *La vuelta al mundo en 80 días* de Julio Verne (Textos.info), 390 mil caracteres y un vocabulario de 64 caracteres. Se quitaron los saltos de línea del HTML y el pie de página del sitio.
- Se corrigieron tres problemas de la plantilla:
  - el armado de las secuencias de validación;
  - un desfase de índices en el callback de perplejidad;
  - el sorteo con reposición del beam search estocástico.
- Perplejidad de validación con 200 unidades y 40 épocas: **GRU 3.88**, LSTM 4.45, SimpleRNN 4.49. La GRU converge más rápido y con menos parámetros que la LSTM. La SimpleRNN se estanca. La LSTM seguía mejorando en la época 40.
- Generación: greedy cae en bucles y beam search produce diálogos plausibles pero repetitivos. Con la temperatura se regula el compromiso entre coherencia y diversidad.

**Desafío 4**
- Réplica del traductor de la clase con resultados equivalentes: accuracy de validación 0.340, contra 0.335 en la clase.
- Se pasó de 10 mil a 30 mil pares: el largo máximo de las secuencias sube a 34/43 palabras y hay el triple de oraciones largas.
- Se evaluó con BLEU sobre un conjunto de prueba común de 1000 oraciones, sin oraciones en inglés repetidas del entrenamiento.
- Ampliar los datos multiplica por 2.6 el BLEU-4 (0.040 → 0.105, con 256 unidades).
- Número de unidades con 30 mil pares: 128 da BLEU-4 0.062, **256 da 0.105** y 512 da 0.093. Con 512 unidades el modelo sobreajusta antes y es 1.6 veces más lento por época que con 256.
- Beam search (3 haces) mejora poco: el BLEU-4 pasa de 0.105 a 0.112.
- El traductor resuelve bien las oraciones cortas y frecuentes. Falla en las palabras raras, las expresiones idiomáticas y las oraciones largas, porque no tiene atención.

## Cómo ejecutarlos

Los notebooks se ejecutaron localmente con Python 3.10 y ya incluyen las salidas. Necesitan `numpy`, `scikit-learn`, `pandas` y `matplotlib`. El Desafío 2 instala `gensim` si no está disponible y descarga el libro de Project Gutenberg en la primera ejecución.

Los Desafíos 3 y 4 necesitan además TensorFlow, `scipy` y `nltk` (para BLEU). Se entrenaron en CPU con TensorFlow 2.21. Tiempos aproximados con los dos notebooks corriendo a la vez:
- Desafío 3: unas 5.5 horas.
- Desafío 4: unas 5.6 horas.

Los notebooks descargan el libro, el dataset spa-eng y los embeddings GloVe al ejecutarse. Los modelos entrenados no se suben al repositorio (ver `.gitignore`).
