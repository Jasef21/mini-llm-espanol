# Etapa 6: La generación de texto

## Objetivo

Entender cómo se elige cada token al generar texto. El modelo no escribe: en cada paso entrega probabilidades para los 4 096 tokens, y una regla aparte decide cuál usar. A esa regla se le llama **estrategia de decodificación**. Es lo que se ajusta con parámetros como la **temperatura** o el **top-p** en ChatGPT o en la API de Claude.

Todos los experimentos usan el mejor modelo de la etapa 5 (6 bloques, perplejidad 29), sin volver a entrenar.

## Cómo se reproduce

```powershell
.venv\Scripts\python.exe src\11_generacion.py
.venv\Scripts\python.exe src\12_escribir.py "La Regenta miró por la ventana" --temperatura 0.8 --muestras 2
```

Opciones de `12_escribir.py`: `--tokens`, `--temperatura`, `--top_p`, `--top_k`, `--muestras`, `--semilla`. Con la misma semilla sale el mismo texto; si se cambia, sale otro.

## 1. Las probabilidades por dentro

Después de "Era una noche oscura y", estos son los tokens que el modelo considera más probables:

![Probabilidades según la temperatura](probabilidades_temperatura.png)

Con temperatura 1,0 (las probabilidades tal como salen del modelo), el favorito es `" triste"`, con apenas un 3,8 %, y los 10 primeros suman solo un 18 %. El modelo no "sabe" cómo sigue la frase. Ve muchas continuaciones razonables y reparte la probabilidad entre todas.

La **temperatura** divide los puntajes antes de convertirlos en probabilidades:

- **Temperatura 0,5:** el favorito sube a 22 % y los 10 primeros suman 62 %. El modelo se vuelve más conservador.
- **Temperatura 1,5:** el favorito baja a 1,3 % y los 10 primeros suman 8 %. Cualquier token puede salir.

## 2. Elegir siempre el más probable

Con temperatura 0 (decodificación **codiciosa**), el texto cae en un bucle:

> Era una noche de verano, y la gente de la casa de la calle de la Marina, que se llamaba la atención de los señores de la Marina, era la de la de la Marina.
>
> —¿Qué es eso?—preguntó el señor de la Marina.
>
> —¿Qué es eso?—preguntó el señor de la Marina.
>
> —¿Qué es eso?
>
> —Que no.
>
> —¿Y qué es eso?
>
> —Que no.

Cuando el modelo escribe algo, eso pasa a ser parte del texto que lee en el paso siguiente, y la repetición se vuelve cada vez más probable. Por eso los chatbots no eligen siempre el token más probable.

## 3. La temperatura

Mismo inicio ("Era una noche") y misma semilla:

| Temperatura | Texto |
|---|---|
| 0,3 | Era una noche de verano, y en la calle de la Marina, cuando se retiraba a la bodega, se sentaba en un banco de madera, y en el fondo de la calle, en el fondo de un patio... |
| 0,7 | Era una noche, y la lluvia en la obscuridad le producía una impresión fantástica. Neleta se había acercado a ella; se lanzaba una mirada de asombro. —¿Qué haces ahí?—le preguntó Vidal. |
| 1,0 | Era una noche, y la lluvia en la república se obligaba a acusarlas. La cocina era grande, larga, con algunas banderillas, cejas y servilones. |
| 1,5 | Era una noche peor señalYo. Despuésyer sonrialose yo sin mirar hacia aquel acostumbradamente obscura va pareeza. |

- **0,3:** correcto pero monótono, con tendencia a repetir ("en el fondo de la calle, en el fondo de un patio").
- **0,7:** el mejor equilibrio. Aparecen personajes de "Cañas y barro" (Neleta) y un diálogo bien armado.
- **1,0:** más variado, pero con frases sin sentido ("la lluvia en la república").
- **1,5:** se desarma y deja de formar palabras.

## 4. Top-k y top-p

Con temperatura 1,0 y misma semilla, empezando por "Don Fermín se acercó a la ventana":

- **Muestreo puro:** inventa palabras ("largomente", "aperador").
- **Top-k 50** (solo los 50 tokens más probables): frases más correctas, aunque con alguna rareza ("una mesa de mesa de cana").
- **Top-p 0,9** (solo los tokens más probables hasta sumar el 90 %): texto más limpio, con diálogo y acción.

> Y don Fermín bajó los ojos y vio a la enferma en las mejillas un chorro menudo.

Los dos filtros descartan los tokens muy improbables, que son los que más arruinan un texto cuando salen por mala suerte. Top-p se adapta mejor a cada caso: si el modelo está seguro, deja pocas opciones; si duda, deja muchas.

## 5. ¿El modelo copia las novelas?

Se generaron 20 textos de 200 tokens (temperatura 0,8, top-p 0,95) y se buscaron secuencias de 8 tokens, unas 5 palabras, idénticas a alguna parte del corpus de entrenamiento.

| Texto | Secuencias de 8 tokens que aparecen tal cual en el corpus |
|---|---|
| Generado por el modelo | 3,0 % |
| Real de validación (de las mismas novelas, nunca visto) | 0,8 % |

- El modelo repite frases del corpus un poco más que un texto humano del mismo estilo, pero el 97 % de lo que escribe es una combinación nueva.
- El tramo copiado más largo tiene 12 tokens y es una fórmula de diálogo muy común: `—¿Y por qué? —Porque no`.
- En 4 de las 20 muestras no hubo ninguna coincidencia de 8 tokens.

**Conclusión:** el modelo no reproduce pasajes de las novelas. Aprendió el estilo y las fórmulas frecuentes. Con modelos más grandes, o con textos que se repiten mucho en los datos, la memorización textual sí ocurre. Por eso es un tema central en el debate sobre derechos de autor y LLM.

## 6. Modelo base frente a asistente

Se le escribió: `Pregunta: ¿Cuál es la capital de España?` y `Respuesta:`.

> Respuesta:
>
> —Es la guerra.
>
> Al final de las fuerzas que le profesaba su madre, continuó:
>
> —Es, es un crimen.

No responde: convierte la pregunta en una escena de novela. Es un **modelo base** y solo sabe continuar texto parecido al que leyó. Además, en el corpus no hay preguntas de geografía.

Un **asistente** como Claude es un modelo base al que después se le aplican dos entrenamientos más:

1. **Ajuste con instrucciones:** se entrena con miles de ejemplos de conversaciones del tipo "pregunta del usuario → buena respuesta".
2. **Ajuste con preferencias humanas:** personas comparan respuestas y el modelo aprende a preferir las mejor valoradas.

Este proyecto no incluye esos pasos, pero esto es lo que le falta a nuestro modelo para ser un chatbot.

## 7. Caché KV

Sin caché, para escribir cada token nuevo el modelo vuelve a procesar todo el texto anterior. Con **caché KV**, guarda las claves y valores de la atención que ya calculó y solo procesa el token nuevo. Se verificó que con y sin caché el texto generado es idéntico (400 tokens, eligiendo siempre el más probable).

Velocidad generando 230 tokens (mejor de 3 intentos):

| Textos a la vez | Sin caché | Con caché | Mejora |
|---|---|---|---|
| 1 | 142 tokens/s | 161 tokens/s | 1,1 veces |
| 32 | 2 964 tokens/s | 4 639 tokens/s | 1,6 veces |

**Lectura honesta:** en nuestro modelo la caché casi no acelera cuando se escribe un solo texto. El modelo es tan pequeño que la GPU pasa más tiempo organizando cada operación que calculando, y eso no lo reduce la caché. Cuando hay más cálculo, por ejemplo 32 textos a la vez, la ventaja aparece. En modelos con miles de millones de parámetros y textos de miles de tokens, la caché es indispensable: sin ella, responder sería muchas veces más lento.

**Una limitación de nuestra versión:** el modelo solo conoce posiciones hasta la 255. Cuando el texto llena las 256 posiciones, la caché se descarta y hay que recalcular la ventana completa en cada paso, así que más allá de ese punto la caché ya no ahorra nada. Los modelos modernos usan otras formas de codificar la posición que permiten deslizar la ventana sin recalcular.

## Conceptos de esta etapa

- **Decodificación:** la regla para elegir el siguiente token a partir de las probabilidades.
- **Decodificación codiciosa:** elegir siempre el más probable. Tiende a los bucles.
- **Temperatura:** concentra (baja) o reparte (alta) las probabilidades.
- **Top-k / top-p:** descartan los tokens improbables antes de elegir.
- **Semilla:** fija el azar. Con la misma semilla y los mismos parámetros sale el mismo texto.
- **Modelo base / asistente:** el primero continúa texto; el segundo fue entrenado además para conversar.
- **Caché KV:** guardar lo ya calculado para no repetirlo al generar.

## Por qué importa fuera de este proyecto

- **Para extraer datos o clasificar documentos conviene una temperatura baja (0 a 0,3).** Se busca la respuesta más probable y repetible. **Para redactar o proponer ideas conviene una media (0,7 a 1,0).** Por encima de 1 el texto se degrada rápido.
- **Un chatbot puede responder distinto a la misma pregunta** porque la elección del token tiene una parte de azar. Si un proceso necesita respuestas siempre iguales, hay que bajar la temperatura y, si el servicio lo permite, fijar la semilla.
- **Generar es más lento y más caro que leer.** El texto que envías se procesa de una sola vez, en paralelo. La respuesta se escribe token por token, y cada uno depende del anterior. Por eso las APIs suelen cobrar más por los tokens que generan que por los que reciben.
- **Un modelo que "sabe" no es lo mismo que un modelo que "responde".** La conversación es un entrenamiento aparte.

## Preguntas para ponerte a prueba

1. ¿Por qué la decodificación codiciosa termina repitiendo la misma frase?
2. Si necesitas que un modelo clasifique 1 000 facturas siempre de la misma manera, ¿qué temperatura usarías y por qué?
3. ¿En qué se diferencian top-k y top-p? ¿Cuál se adapta mejor cuando el modelo está muy seguro?
4. ¿Cómo comprobarías si un modelo copia textualmente sus datos de entrenamiento?
5. ¿Qué le falta a nuestro modelo para responder "Madrid" a la pregunta sobre la capital de España?
