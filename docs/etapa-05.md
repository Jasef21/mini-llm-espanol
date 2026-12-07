# Etapa 5: El entrenamiento largo

## Objetivo

Entrenar en serio el Transformer de la etapa 4 y responder la pregunta que quedó abierta: con más entrenamiento, ¿el modelo de 6 bloques justifica su costo frente al de 1 bloque? También vigilar el **sobreajuste** y quedarse con el mejor modelo.

## Resultado

Ambos modelos entrenaron 10 000 pasos: 82 millones de tokens, unas 9 pasadas por el corpus.

| Modelo | Mejor pérdida val | Perplejidad | En el paso | Velocidad | Memoria GPU | Tiempo aprox. |
|---|---|---|---|---|---|---|
| 1 bloque (3,4 M parámetros) | 3,616 | 37 | 9 250 | 258 mil tokens/s | 0,7 GB | 6 min |
| 6 bloques (12,3 M parámetros) | **3,381** | **29** | 10 000 | 77 mil tokens/s | 1,4 GB | 19 min |

Evolución de la perplejidad en validación a lo largo del proyecto:

| Modelo | Perplejidad |
|---|---|
| Al azar | 4 096 |
| Bigramas (etapa 3) | 105 |
| Transformer, entrenamiento corto (etapa 4) | 49 |
| **Transformer, entrenamiento largo (etapa 5)** | **29** |

![Curvas de entrenamiento](curva_entrenamiento.png)

## Cómo se reproduce

```powershell
.venv\Scripts\python.exe src\09_entrenar.py --nombre e1 --capas 1
.venv\Scripts\python.exe src\09_entrenar.py --nombre g6 --capas 6
.venv\Scripts\python.exe src\10_analizar_entrenamiento.py
```

Si un entrenamiento se corta, se retoma agregando `--retomar`. Los modelos quedan en `data/modelos/<nombre>/` (`mejor.pt`, `ultimo.pt` y `registro.json`). No se suben al repositorio por su tamaño.

## Lo que mostró el entrenamiento

### 1. Con más entrenamiento, los 6 bloques sí valen la pena

En la etapa 4, con 1 500 pasos, el modelo de 6 bloques apenas superaba al de 1 bloque (3,90 contra 3,93). Con 10 000 pasos la diferencia es clara: 3,38 contra 3,62, es decir, perplejidad 29 contra 37.

El modelo de 1 bloque se estancó cerca de 3,62 desde el paso 8 000. El de 6 bloques seguía mejorando al final. Los modelos más grandes aprenden más lento al principio, pero llegan más lejos. El costo es 3,4 veces más tiempo de entrenamiento.

### 2. El sobreajuste empezó, pero no llegó a dañar

Lo esperado era que, con 9 pasadas por el corpus, la validación empezara a subir. No ocurrió:

- **6 bloques:** la validación siguió bajando hasta el último paso. El mejor modelo es el del final.
- **1 bloque:** la validación se aplanó. El mejor valor (3,616) está en el paso 9 250 y los siguientes oscilan entre 3,62 y 3,63. Esa variación es del tamaño del ruido de la medición, así que no es una señal clara de sobreajuste.

Lo que sí se ve es la **brecha** entre las dos curvas del modelo de 6 bloques. Al inicio iban juntas y al final hay 0,22 de diferencia (3,17 en entrenamiento contra 3,38 en validación). El modelo ya predice mejor el texto que vio que el que no vio: es la primera señal de memorización. El dropout y el decaimiento de pesos la mantuvieron bajo control. Con más pasos, la validación terminaría subiendo.

### 3. Cómo evolucionó el texto

Todas las muestras usan el mismo inicio ("Era una noche") y la misma semilla:

**Paso 0**, sin entrenar: palabras sueltas sin relación.
> Era una nocheamos sientoYo quedaba escalera8 sonri podido Torgadasentamentevol oblig caballos acostumb...

**Paso 250:** aparecen la puntuación y los diálogos.
> Era una noche, y se quedaba a la cabeza, contorgino y de la nueva razón en un vabo, a las personas que se llediera.
>
> —dijo el padre.

**Paso 2 000:** frases con sentido local y personajes del corpus.
> Era una noche en el convento. Después se vio muy lejos de la casa; pero ahora, en una hora vago, no se sabía qué se iba a comeder.

**Paso 6 000:** escenas reconocibles de "La Regenta".
> Era una noche, y se quedaba por la calle del Banco, obligado a venir a la sacristía, a esperarle a tomar el brazo a la plazuela... Ana y Álvaro, sin que se mirase, y volvieron al gabinete de doña Quintanar...

**Paso 10 000:** prosa fluida y con atmósfera.
> Era una noche, y la lluvia en la obscuridad le producía una profundidad cada vez más vago.
>
> Estaba despierto, tenía la lancha, pero el silencio era grande, y en el fondo de la noche brillaban como altísimos recuerdos.

El paso 6 000 muestra que el modelo aprendió personajes de las novelas (Ana Ozores, Álvaro Mesía y los Quintanar son de "La Regenta"), pero los combina mal: escribe "doña Quintanar" cuando en la novela es "don Víctor Quintanar". Esa mezcla de algo aprendido con un detalle falso es una alucinación en pequeño.

### 4. La atención todavía no conecta "ella" con "señora"

Con la frase "La señora entró en la casa y, al ver el desorden, ella", la cabeza que más mira a "señora" desde "ella" (capa 2, cabeza 3) le da apenas un 14 %, repartido con "La" (17 %) y el propio "ella" (14 %). El modelo mira un poco hacia "La señora", pero no hay una cabeza dedicada a resolver a quién se refiere un pronombre. Para un modelo de este tamaño y con tan pocos datos es esperable. En los modelos grandes sí aparecen cabezas especializadas en eso.

### 5. Velocidad

El modelo de 6 bloques procesó entre 57 y 85 mil tokens por segundo. Las bajadas coinciden con momentos en que la laptop se calentaba o la PC estaba en uso. Usó solo 1,4 GB de los 6 GB de la GPU, así que hay margen para un modelo más grande o lotes más grandes.

## Cuánto costó, en perspectiva

- **Cómputo:** entrenar cuesta unas 6 operaciones por parámetro y por token. Nuestro modelo de 6 bloques usó 6 × 12,3 M × 82 M ≈ 6 × 10¹⁵ operaciones. GPT-3 (2020) usó unas 3 × 10²³, unas **50 millones de veces más**.
- **Datos:** tenemos 0,7 tokens de entrenamiento por parámetro. La regla práctica publicada por DeepMind en 2022 sugiere unos 20. Nuestro modelo está limitado por los datos, no por la GPU: con más texto, el mismo modelo seguiría mejorando.

## Técnicas de esta etapa

- **Puntos de control:** `mejor.pt` se guarda cada vez que la validación mejora y `ultimo.pt` cada 1 000 pasos. Se probó cortar el entrenamiento en el paso 500 y retomarlo: continuó en el paso 501 y llegó al 1 000 sin perder nada.
- **Parada temprana:** quedarse con el modelo de menor pérdida en validación y no con el último.
- **Dropout (10 %):** apagar neuronas al azar en cada paso para que el modelo no dependa de ninguna en particular.
- **Decaimiento de pesos solo en matrices:** no se aplica a sesgos ni a la normalización, que solo ajustan escalas.
- **Corpus en la GPU:** los 9 millones de tokens (72 MB) se cargan una sola vez en la tarjeta para armar los lotes ahí.

## Conceptos de esta etapa

- **Sobreajuste y brecha de generalización:** la distancia entre el error con el texto visto y con el no visto.
- **Época:** una pasada completa por el corpus. Aquí fueron 9.
- **Regularización:** técnicas contra el sobreajuste (dropout, decaimiento de pesos, parada temprana).
- **Punto de control:** copia guardada del modelo durante el entrenamiento.
- **Presupuesto de cómputo:** cuántas operaciones cuesta entrenar un modelo (≈ 6 × parámetros × tokens).

## Por qué importa fuera de este proyecto

- **Un modelo más grande necesita más entrenamiento para mostrar su ventaja.** Comparar modelos con poco entrenamiento lleva a conclusiones equivocadas, como casi pasó en la etapa 4.
- **Los datos son el cuello de botella.** Nuestro modelo mejoraría más con más texto que con una GPU más potente. Es la misma razón por la que las empresas de IA compiten por conseguir datos.
- **Las alucinaciones nacen de cómo se entrena.** El modelo aprendió que "Quintanar" va con "Ana" y "Álvaro", pero no que es "don" y no "doña". Aprende patrones, no hechos.

## Preguntas para ponerte a prueba

1. En la etapa 4 el modelo de 6 bloques casi empataba con el de 1. ¿Por qué ahora gana con claridad?
2. ¿Qué indica la brecha de 0,22 entre entrenamiento y validación en el modelo de 6 bloques?
3. ¿Por qué se guarda "el mejor" modelo además de "el último"?
4. Si duplicáramos el corpus, ¿qué esperarías que pase con la pérdida de validación? ¿Y si duplicáramos solo los parámetros?
5. El modelo escribió "doña Quintanar". ¿Qué tiene esto en común con las alucinaciones de los modelos comerciales?
