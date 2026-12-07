# Etapa 3: El modelo base (bigramas)

## Objetivo

Entender la mecánica central de todo LLM: **predecir el siguiente token**, y cómo se **entrena** una red neuronal para hacerlo. Se usa el modelo más simple posible, uno que solo mira el último token, para que nada distraiga del proceso. En la etapa 4 se cambia solo el modelo; todo lo demás se mantiene.

## Resultado

| Modelo | Pérdida en validación | Perplejidad |
|---|---|---|
| Al azar (referencia) | 8,318 | 4 096 |
| Bigramas por conteo | 4,633 | 103 |
| Bigramas como red neuronal | 4,657 | 105 |

La red neuronal, que empezó sin saber nada, llegó prácticamente al mismo resultado que contar directamente. Eso confirma que el ciclo de entrenamiento funciona.

![Curva de aprendizaje](curva_bigramas.png)

Texto generado por la red (empezando con "Era"):

> Era noche han repuesto. Y yo mismo viento áunos erransis. «có y el alma los tiempos beroso al la tierra desconocern, donde está la pensión; ese hombre más allá! ¿No se desbas, ¿Era ya que podía volver a labio.

Cada par de tokens vecinos tiene sentido ("la tierra", "ese hombre", "podía volver"), pero la frase completa no. El modelo solo recuerda un token hacia atrás.

## Cómo se reproduce

```powershell
.venv\Scripts\python.exe src\06_bigramas_conteo.py
.venv\Scripts\python.exe src\07_bigramas_red.py
```

`src/datos.py` carga el corpus tokenizado y arma los lotes. Lo usarán también las etapas siguientes.

## Qué se hizo y por qué

### 1. Bigramas por conteo

Se contó, en los 9 millones de tokens de entrenamiento, qué token viene después de cuál. De las 16,8 millones de combinaciones posibles (4 096 × 4 096) solo aparecieron 673 mil. Lo que aprendió es razonable:

- Después de `" de"`: `" la"` (13 %), `" los"` (5 %), `" su"` (5 %).
- Después de `" la"`: `" casa"`, `" cabeza"`, `" calle"`, `" puerta"`.
- Después de `"¿"`: `"Y"` (15 %), `"Qué"` (14 %).

**Suavizado:** a cada casilla se le suma un valor pequeño. Sin eso, un par que nunca apareció en entrenamiento tendría probabilidad cero, y si aparece en validación la pérdida sería infinita.

### 2. La misma idea como red neuronal

El modelo es una tabla de 4 096 × 4 096 números (16,8 millones de **parámetros**) que empieza en cero. Con todo en cero reparte la probabilidad por igual entre los 4 096 tokens, y su pérdida inicial es exactamente ln(4 096) = 8,318, como se ve en el paso 0.

### 3. El ciclo de entrenamiento

Se repite 6 000 veces:

1. **Lote:** se toman 32 trozos de 64 tokens al azar. Cada trozo da 64 ejercicios de "adivina el siguiente".
2. **Predicción y pérdida:** el modelo da probabilidades y se mide la **entropía cruzada**, el promedio de −log(probabilidad que le dio al token correcto).
3. **Gradiente:** PyTorch calcula hacia dónde mover cada parámetro para bajar la pérdida (`perdida.backward()`).
4. **Paso del optimizador:** AdamW mueve los parámetros un poco en esa dirección.

**Tasa de aprendizaje decreciente:** el tamaño de cada paso empieza en 0,05 y baja poco a poco (curva coseno). Pasos grandes al inicio para avanzar rápido y pasos pequeños al final para afinar. Con 3 000 pasos y tasa fija, la primera prueba llegó a 4,740. Con 6 000 pasos y tasa decreciente llegó a 4,657, casi igual al conteo.

### 4. Medir

- **Pérdida:** qué tan equivocado está el modelo. Menor es mejor.
- **Perplejidad:** e elevado a la pérdida. Se lee como "el modelo duda, en promedio, entre N tokens". Pasó de dudar entre 4 096 a dudar entre 105.
- **Curva de aprendizaje:** baja muy rápido al inicio y luego se aplana. Las líneas de entrenamiento y validación van casi juntas: el modelo no está memorizando. Con un modelo tan simple no hay sobreajuste visible.

### 5. CPU contra GPU

Con el mismo modelo, el procesador hizo unos 11 pasos por segundo y la GPU unos 97, es decir, 9 veces más rápido. La ventaja es moderada porque el modelo es muy simple. Con el Transformer de la etapa 4 la diferencia crece mucho.

**Lo que se corrigió en el camino:** la primera versión armaba los lotes con un bucle de Python. Se cambió por una sola operación de PyTorch (`src/datos.py`). Es la forma correcta de trabajar con tensores: evitar bucles y operar sobre todo el bloque a la vez.

## Conceptos de esta etapa

- **Modelo de lenguaje:** algo que da la probabilidad del siguiente token dado el texto anterior.
- **Parámetros:** los números que el modelo ajusta al entrenar.
- **Hiperparámetros:** las decisiones que tomamos nosotros (tamaño de lote, pasos, tasa de aprendizaje).
- **Logits y softmax:** los puntajes del modelo y la función que los convierte en probabilidades.
- **Entropía cruzada:** la pérdida estándar para predecir el siguiente token.
- **Gradiente y retropropagación:** cómo se calcula hacia dónde mover cada parámetro.
- **Optimizador (AdamW):** el algoritmo que mueve los parámetros.
- **Tasa de aprendizaje:** el tamaño de cada ajuste.
- **Perplejidad:** entre cuántos tokens "duda" el modelo.
- **Época:** una pasada completa por el corpus. Este entrenamiento vio 12,3 millones de tokens, 1,4 veces el corpus.

## Por qué importa fuera de este proyecto

- **Más parámetros no es más inteligencia.** Este modelo tiene 16,8 millones de parámetros y escribe mal. Muchos modelos más pequeños escriben bien porque su arquitectura sí aprovecha el contexto. Al leer anuncios de "un modelo de X mil millones de parámetros", la cifra sola no dice cuán bueno es.
- **Todo LLM se entrena con este mismo ciclo.** GPT, Llama y Claude usan lote, pérdida, gradiente y paso, a una escala enormemente mayor.

## Preguntas para ponerte a prueba

1. ¿Por qué la pérdida inicial es exactamente 8,318?
2. ¿Qué significa que la perplejidad sea 105?
3. ¿Por qué hace falta el suavizado en el modelo por conteo y no en la red neuronal?
4. ¿Qué indicaría que la curva de validación empezara a subir mientras la de entrenamiento sigue bajando?
5. Si este modelo tiene 16,8 millones de parámetros, ¿por qué no puede escribir una frase coherente?
