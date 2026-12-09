# Mini LLM en español

Un modelo de lenguaje tipo GPT construido desde cero con PyTorch y entrenado en una laptop con 67 novelas españolas de 1870 a 1920 del Proyecto Gutenberg. Es un proyecto de aprendizaje: no usa librerías de alto nivel como Hugging Face Transformers y cada decisión se mide.

**[Ver la explicación visual de cada etapa](https://jasef21.github.io/mini-llm-espanol/)**

[![Portada del sitio: el modelo escribe un texto token por token](docs/img/sitio-portada.jpg)](https://jasef21.github.io/mini-llm-espanol/)

## En resumen

- **Modelo:** Transformer de 6 bloques, 12,3 millones de parámetros, contexto de 256 tokens.
- **Resultado:** perplejidad 29 en texto que nunca vio (al azar sería 4 096).
- **Entrenamiento:** 19 minutos en una laptop con una RTX 4050 de 6 GB.
- **Uso:** demo web y API con Gradio; escribe 200 tokens en 1,6 s en CPU.
- **Publicación:** sitio en GitHub Pages que se actualiza solo con cada push (GitHub Actions).

**Construido desde cero:** limpieza del corpus, tokenizador BPE de 4 096 tokens, Transformer (atención con varias cabezas, MLP, conexiones residuales y normalización), ciclo de entrenamiento con precisión mixta y puntos de control, y generación con temperatura, top-k, top-p y caché KV.

**Tecnologías:** Python 3.12, PyTorch, Gradio, safetensors, GitHub Actions y GitHub Pages.

Cada etapa tiene un documento en `docs/` con los resultados, las decisiones tomadas y los conceptos que explica.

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

![Pérdida en validación durante el entrenamiento: el modelo de 6 bloques termina por debajo del de 1 bloque](docs/img/sitio-entrenamiento.png)

Arquitectura del modelo final: 6 bloques, 6 cabezas de atención, embeddings de 384 dimensiones y un contexto de 256 tokens.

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

En el sitio, las etapas 1 a 8 se pueden explorar. Por ejemplo, el mapa de atención muestra a qué palabras anteriores mira el modelo para predecir la siguiente:

![Mapa de atención sobre la frase «La señora entró en la casa y, al ver el desorden, ella»](docs/img/sitio-atencion.png)

## Cómo reproducirlo

Requisitos: Python 3.12 y una GPU NVIDIA con soporte de CUDA 12.8. Los comandos están escritos para Windows (PowerShell). En una RTX 4050, lo que más tarda es el entrenamiento: 19 minutos el modelo de 6 bloques, 6 minutos el de 1 bloque y unos 7 minutos los experimentos de la etapa 4.

```powershell
git clone https://github.com/Jasef21/mini-llm-espanol.git
cd mini-llm-espanol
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

## Limitaciones

- **Es un modelo base.** Solo continúa texto parecido al que leyó; no responde preguntas ni sigue instrucciones ([etapa 6](docs/etapa-06.md)).
- **Tiene pocos datos.** Unos 9 millones de tokens de entrenamiento, 0,7 por parámetro, cuando la regla práctica de DeepMind (2022) sugiere unos 20. Con más texto, el mismo modelo seguiría mejorando ([etapa 5](docs/etapa-05.md)).
- **Escribe como en 1870-1920.** Su vocabulario y estilo son los de las novelas del corpus.
- **Aprende patrones, no hechos.** Combina personajes y datos de forma verosímil pero a veces falsa ([etapa 5](docs/etapa-05.md)).
- **Mira 256 tokens hacia atrás.** Más allá de ese punto, la caché KV ya no ahorra cálculo ([etapa 6](docs/etapa-06.md)).

## Ideas para continuar

- Entrenar con más texto en español para reducir la limitación de datos.
- Ajustarlo con ejemplos de instrucción y respuesta para que pase de continuar texto a responder.
- Cambiar la forma de codificar la posición para que la caché siga sirviendo en textos largos.
- Publicar los pesos entrenados para probar la demo sin entrenar.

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

## Autor

Jasef Huachambe · [LinkedIn](https://www.linkedin.com/in/jasef-huachambe/) · [GitHub](https://github.com/Jasef21)

## Datos y licencia

Los textos provienen del [Proyecto Gutenberg](https://www.gutenberg.org/) y son de dominio público en Estados Unidos. No se incluyen en el repositorio: `src/01_descargar.py` los descarga directamente.

El código se publica con licencia MIT (ver [LICENSE](LICENSE)).
