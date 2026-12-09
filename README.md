# Mini LLM en español

Un modelo de lenguaje tipo GPT construido desde cero, con fines de aprendizaje, y entrenado con 67 novelas españolas de 1870 a 1920 del Proyecto Gutenberg.

Solo se usa PyTorch. Las piezas propias de un LLM se escriben a mano: la limpieza de datos, el tokenizador BPE, el Transformer, el entrenamiento y la generación de texto. Cada etapa tiene un documento en `docs/` con los resultados, las decisiones tomadas y los conceptos que explica.

**Explicación visual de cada etapa:** https://jasef21.github.io/mini-llm-espanol/

## Ejemplo

Texto inicial: «La Regenta miró por la ventana». El resto lo escribió el modelo (temperatura 0,8, top-p 0,95, semilla 2):

> La Regenta miró por la ventana como un muerto.
>
> —¿Qué habéis hecho?—preguntó el Magistral a su amiga.

El modelo aprendió el estilo y los personajes de las novelas, pero no las copia: solo el 3 % de las secuencias de 8 tokens que genera aparece tal cual en el corpus. Tampoco responde preguntas, porque es un modelo base y solo continúa texto (ver [etapa 6](docs/etapa-06.md)).

## Resultados

| Modelo | Perplejidad en validación |
|---|---|
| Al azar (4 096 tokens) | 4 096 |
| Bigramas | 105 |
| Transformer de 6 bloques, entrenamiento corto | 49 |
| **Transformer de 6 bloques, entrenamiento largo** | **29** |

La perplejidad indica entre cuántos tokens duda el modelo, en promedio, al predecir el siguiente. Cuanto más baja, mejor.

El modelo final tiene 12,3 millones de parámetros, 6 bloques, 6 cabezas de atención, embeddings de 384 dimensiones y un contexto de 256 tokens. Se entrenó en 19 minutos en una laptop con una RTX 4050 de 6 GB.

## Etapas

| Etapa | Qué se hace | Documento |
|---|---|---|
| 1. Datos | Descarga, limpieza y división del corpus (33,9 millones de caracteres) | [etapa-01](docs/etapa-01.md) |
| 2. Tokenizador | Tokenizador por caracteres y BPE de 4 096 tokens escrito desde cero | [etapa-02](docs/etapa-02.md) |
| 3. Modelo base | Bigramas por conteo y como red neuronal | [etapa-03](docs/etapa-03.md) |
| 4. Transformer | Construcción y medición pieza por pieza: atención, MLP, residuales, normalización | [etapa-04](docs/etapa-04.md) |
| 5. Entrenamiento | Entrenamiento largo en GPU con puntos de control | [etapa-05](docs/etapa-05.md) |
| 6. Generación | Temperatura, top-k, top-p, memorización y caché KV | [etapa-06](docs/etapa-06.md) |
| 7. Publicación | README, licencia y repositorio público | este README |
| 8. Demo y API | Pesos en safetensors, página web con Gradio y API | [etapa-08](docs/etapa-08.md) |
| 9. Sitio | Explicación visual de cada etapa, publicada en GitHub Pages | [etapa-09](docs/etapa-09.md) |

## Cómo reproducirlo

Requisitos: Python 3.12 y una GPU NVIDIA con soporte de CUDA 12.8. Los comandos están escritos para Windows (PowerShell).

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Los scripts se ejecutan en orden. Los textos, el tokenizador y los modelos se guardan en `data/`, que no forma parte del repositorio.

```powershell
# 1. Datos (descarga 67 libros con una pausa de 3 segundos entre cada uno)
.venv\Scripts\python.exe src\01_descargar.py
.venv\Scripts\python.exe src\02_limpiar.py
.venv\Scripts\python.exe src\03_explorar_y_dividir.py

# 2. Tokenizador
.venv\Scripts\python.exe src\04_tokenizador_caracteres.py
.venv\Scripts\python.exe src\05_tokenizador_bpe.py

# 3. Bigramas
.venv\Scripts\python.exe src\06_bigramas_conteo.py
.venv\Scripts\python.exe src\07_bigramas_red.py

# 4. Transformer pieza por pieza
.venv\Scripts\python.exe src\08_transformer_paso_a_paso.py

# 5. Entrenamiento (el modelo de 6 bloques es el que se usa después)
.venv\Scripts\python.exe src\09_entrenar.py --nombre e1 --capas 1
.venv\Scripts\python.exe src\09_entrenar.py --nombre g6 --capas 6
.venv\Scripts\python.exe src\10_analizar_entrenamiento.py

# 6. Generación
.venv\Scripts\python.exe src\11_generacion.py
```

Para escribir con el modelo entrenado:

```powershell
.venv\Scripts\python.exe src\12_escribir.py "Era una noche" --temperatura 0.8 --muestras 2
```

Opciones: `--tokens`, `--temperatura`, `--top_p`, `--top_k`, `--muestras` y `--semilla`.

Para usarlo desde el navegador o como API:

```powershell
.venv\Scripts\python.exe src\13_exportar_pesos.py
.venv\Scripts\python.exe demo\app.py
```

La demo queda en http://127.0.0.1:7860. `demo\cliente_api.py` muestra cómo llamarla desde otro programa.

## Estructura

```
src/
  01 a 03   descarga, limpieza y división del corpus
  04 a 05   tokenizadores
  06 a 08   bigramas y Transformer paso a paso
  09 a 10   entrenamiento y análisis
  11 a 12   generación de texto
  13        exportación de pesos para la demo
  14        datos para el sitio web
  datos.py, tokenizador.py, modelo.py   piezas reutilizables
demo/       página web con Gradio y ejemplo de uso de la API
docs/       un documento por etapa, con gráficos
web/        sitio que explica el proyecto (GitHub Pages)
```

## Datos y licencia

Los textos provienen del [Proyecto Gutenberg](https://www.gutenberg.org/) y son de dominio público en Estados Unidos. No se incluyen en el repositorio: `src/01_descargar.py` los descarga directamente.

El código se publica con licencia MIT (ver [LICENSE](LICENSE)).
