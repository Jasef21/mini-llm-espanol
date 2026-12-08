# Etapa 8: Demo web y API

## Objetivo

Pasar de un modelo que se usa desde la consola a un servicio que se puede usar desde el navegador o desde otro programa. A este paso se le llama **despliegue** o **inferencia**: usar el modelo ya entrenado, sin seguir entrenándolo.

## Cómo se reproduce

```powershell
.venv\Scripts\python.exe src\13_exportar_pesos.py
.venv\Scripts\python.exe demo\app.py
```

La demo queda abierta en http://127.0.0.1:7860. Con la demo abierta, en otra terminal:

```powershell
.venv\Scripts\python.exe demo\cliente_api.py
```

## 1. Pesos para usar el modelo, no para entrenarlo

`src/13_exportar_pesos.py` convierte el punto de control de la etapa 5 en los archivos que necesita la demo, en `data/publicar/`:

| Archivo | Tamaño | Contenido |
|---|---|---|
| `mejor.pt` (etapa 5) | 148 MB | Pesos y estado del optimizador |
| `model.safetensors` | 49 MB | Solo los pesos |
| `config.json` | menos de 1 KB | Tamaño del modelo: capas, cabezas, contexto |
| `tokenizador_bpe.json` | 173 KB | Tokenizador de la etapa 2 |

- **El estado del optimizador ocupa el doble que el modelo.** AdamW guarda dos números por cada parámetro, y solo sirven para seguir entrenando.
- **Formato safetensors.** Un archivo `.pt` puede ejecutar código al abrirse, porque usa el formato `pickle` de Python. Un `.safetensors` solo contiene números. Por eso es el estándar para compartir modelos.
- **Los pesos compartidos se guardan una sola vez.** La capa de salida usa la misma matriz que los embeddings de token, y el formato lo respeta.
- Se comprobó que el modelo recargado da exactamente las mismas predicciones que el original.

## 2. La demo web

`demo/app.py` usa **Gradio**, una librería de Python para crear páginas web de modelos de IA en pocas líneas.

- Tiene un cuadro para el inicio del texto, un botón y cuatro ejemplos de inicio.
- En "Opciones" se ajustan los tokens, la temperatura, el top-p y la semilla, cada uno con una explicación breve.
- Tiene límites para proteger el servicio: 1 000 caracteres de entrada y 300 tokens de salida.

## 3. La API

Gradio publica cada función de la demo como un punto de una API, con su documentación automática (enlace "Usar vía API" al pie de la página). Se probó de dos formas:

- **Con la librería `gradio_client`** (`demo/cliente_api.py`): con la misma semilla, dos llamadas devuelven el mismo texto.
- **Con una llamada HTTP directa**, como la haría un programa en cualquier lenguaje:

```powershell
$cuerpo = '{"data":["Era una noche",20,0,0.95,1]}'
$r = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:7860/gradio_api/call/escribir -ContentType 'application/json' -Body $cuerpo
(Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:7860/gradio_api/call/escribir/$($r.event_id)").Content
```

Los datos van en orden: texto, tokens, temperatura, top-p y semilla. Con temperatura 0 devolvió la misma frase que la decodificación codiciosa de la etapa 6 ("Era una noche de verano, y la gente de la casa de la calle de la Marina…"). Eso confirma que la demo usa el mismo modelo.

La llamada se hace en dos pasos. El primero entrega un número de pedido (`event_id`) y el segundo recoge el resultado. Así el servidor puede atender pedidos largos o en cola sin dejar la conexión esperando.

## 4. ¿Hace falta GPU para usarlo?

No. En CPU, limitado a 2 núcleos como un servidor pequeño, el modelo escribe 200 tokens en 1,6 segundos. Entrenar necesitó la GPU; usarlo, no. Con modelos de miles de millones de parámetros la situación cambia, y servirlos es uno de los costos principales de un LLM.

## Conceptos de esta etapa

- **Inferencia:** usar un modelo ya entrenado para obtener respuestas.
- **Punto de control frente a pesos de inferencia:** el primero sirve para seguir entrenando; los segundos, para usar el modelo.
- **safetensors:** formato seguro para guardar pesos.
- **API:** una forma de que otro programa use el modelo enviando datos y recibiendo la respuesta.

## Por qué importa fuera de este proyecto

- **Un modelo solo aporta valor cuando alguien lo puede usar.** En una empresa, el trabajo no termina al entrenar: hay que empaquetarlo, ponerle límites y exponerlo por una API que otros sistemas consuman.
- **Nunca abras un `.pt` o `.pkl` de origen desconocido.** Puede ejecutar código en tu equipo. Usa safetensors cuando descargues modelos.
- **El costo de un LLM está en servirlo.** Un modelo pequeño corre en CPU; uno grande necesita GPU todo el tiempo que esté disponible.

## Preguntas para ponerte a prueba

1. ¿Por qué `mejor.pt` pesa tres veces más que `model.safetensors` si el modelo es el mismo?
2. ¿Qué riesgo tiene cargar un archivo `.pt` descargado de internet?
3. Si otro equipo quiere usar el modelo desde un programa en Java, ¿qué parte de esta etapa le sirve?
4. ¿Por qué la API devuelve primero un número de pedido y no el texto directamente?
