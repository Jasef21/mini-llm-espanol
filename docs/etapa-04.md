# Etapa 4: El Transformer

## Objetivo

Construir la arquitectura que usan GPT, Claude, Llama y Gemini, y medir cuánto aporta cada pieza. Su idea central es la **atención**: para predecir el siguiente token, el modelo puede mirar todo el texto anterior y decidir qué partes le sirven.

El ciclo de entrenamiento de la etapa 3 no cambia. Solo cambia el modelo.

## Resultado

Siete variantes, cada una con una pieza más, entrenadas en las mismas condiciones: 1 500 pasos, lotes de 32 trozos de 256 tokens, misma semilla.

| Variante | Parámetros | Pérdida val | Perplejidad | Tiempo |
|---|---|---|---|---|
| A. Solo embeddings | 1,6 M | 6,041 | 420 | 22 s |
| B. + posición + promedio de anteriores | 1,7 M | 5,997 | 402 | 23 s |
| C. Atención, 1 cabeza | 2,3 M | 5,519 | 249 | 32 s |
| D. Atención, 6 cabezas | 2,3 M | 5,210 | 183 | 29 s |
| E. 1 bloque completo (+ MLP + normalización) | 3,4 M | 3,934 | 51 | 42 s |
| F. 6 bloques sin residuales ni normalización | 12,3 M | 6,683 | 799 | 111 s |
| G. 6 bloques completos | 12,3 M | **3,899** | **49** | 157 s |

Referencia de la etapa 3: modelo de bigramas, pérdida 4,657 y perplejidad 105, con 16,8 M de parámetros.

![Curvas por variante](curva_transformer_piezas.png)

Texto generado por G (empezando con "Era"):

> Era esto la calzada de los holganzos, el abuelo soñó el niño, que le llama muy rico.
>
> Freya había entrado a su frase modestamente, y contestó alejamente:
>
> «No estámos en la parte de mayor endiuntaciones».
>
> El marquesito dijo con ira:
>
> «Lo digo; vemos en el comedor, y que ni mucho más perdida lo tomará el fuego. Este saine mi cabeza».

Comparado con los bigramas, ya arma frases con sujeto y verbo, abre y cierra comillas, introduce diálogos ("El marquesito dijo con ira:") y separa párrafos. Todavía inventa palabras ("holganzos", "endiuntaciones") y el sentido general no se sostiene.

## Cómo se reproduce

```powershell
.venv\Scripts\python.exe src\08_transformer_paso_a_paso.py
```

El modelo está en `src/modelo.py`. Lo usarán las etapas 5 y 6.

## Las piezas y lo que mostró cada experimento

### Embeddings de token (A)

Cada token pasa a ser un vector de 384 números. Solo con esto, el modelo predice a partir del último token, como los bigramas.

**Por qué A sale peor que los bigramas de la etapa 3 (6,04 contra 4,66):** en el Transformer, la tabla que convierte token en vector es la misma que convierte vector en puntaje (**pesos compartidos**, como en GPT-2). Sin capas en medio, eso obliga a que el puntaje de "a seguido de b" sea igual al de "b seguido de a", y el modelo no puede distinguir el orden. Además entrenó 1 500 pasos con una tasa de aprendizaje 50 veces menor. A no es un competidor real: es el punto de partida de la escalera.

### Posición y promedio de anteriores (B)

Se suma un vector de posición y cada token toma el promedio de los anteriores. Mejora muy poco (6,04 a 6,00), porque trata a todas las palabras anteriores por igual, sean importantes o no.

### Atención (C y D)

Cada token decide cuánto mirar a cada palabra anterior, comparando su **consulta** con la **clave** de cada palabra y mezclando sus **valores**. La **máscara causal** impide mirar el futuro.

- Con 1 cabeza, la pérdida baja de 6,00 a 5,52.
- Con 6 cabezas y los mismos parámetros, baja a 5,21. Varias atenciones pequeñas en paralelo rinden más que una grande, porque cada una puede fijarse en algo distinto.

### MLP y normalización (E)

Se agrega la red que procesa lo que la atención recogió, y la normalización. Es el salto más grande de toda la tabla: de 5,21 a 3,93. Con un solo bloque y 3,4 millones de parámetros ya supera con holgura a los bigramas, que tenían 16,8 millones.

### Conexiones residuales: sin ellas no hay aprendizaje (F)

Con 6 bloques pero sin residuales ni normalización, el modelo **no aprende**. Su pérdida se queda clavada en 6,68 durante todo el entrenamiento: la línea roja plana del gráfico. Tiene los mismos 12,3 millones de parámetros que G. Es la demostración más clara de que la arquitectura importa más que el tamaño.

El motivo: sin el "camino directo" de la conexión residual (`x = x + f(x)`), la señal y el gradiente tienen que atravesar 12 capas seguidas, se degradan en el camino y las primeras capas casi no reciben corrección.

### Apilar bloques (G)

Con 6 bloques completos se llega a la mejor pérdida (3,90), pero solo un poco mejor que con 1 bloque (3,93), y cuesta casi 4 veces más tiempo.

**Lectura honesta:** con 1 500 pasos, el modelo grande no alcanza a aprovechar su capacidad. Los modelos más profundos necesitan más entrenamiento para despegarse. La etapa 5, con un entrenamiento mucho más largo, dirá si las 6 capas valen la pena.

## A qué mira la atención

Frase: "La señora entró en la casa y, al ver el desorden, ella". Para el último token (`" ella"`), en la última capa:

| Cabeza | Lo que más mira |
|---|---|
| 1 | `,` 40 %, `" ella"` 29 %, `,` 21 % |
| 2 | `" ella"` 34 %, `,` 31 %, `" al"` 19 % |
| 3 | `"den"` 17 %, `"La"` 12 %, `" ver"` 12 % |
| 4 | `" ella"` 38 %, `,` 28 %, `,` 16 % |
| 5 | `" entró"` 51 %, `"den"` 16 %, `" ella"` 16 % |
| 6 | `" ella"` 91 % |

Las cabezas se especializaron: unas miran la puntuación, una mira el verbo principal ("entró") y otra se mira casi solo a sí misma. Con este entrenamiento corto, ninguna conecta claramente "ella" con "señora". Volveremos a mirarlo con el modelo de la etapa 5.

## Técnicas de entrenamiento agregadas

- **Calentamiento:** la tasa de aprendizaje sube de 0 al máximo en los primeros 100 pasos. Al inicio los gradientes son erráticos y un paso grande puede desordenar el modelo.
- **Precisión mixta (bfloat16):** la GPU calcula con números de 16 bits en vez de 32. Es más rápido y usa menos memoria.
- **Recorte del gradiente:** si un lote produce un gradiente enorme, se achica antes de aplicarlo.
- **Decaimiento de pesos:** empuja suavemente los parámetros hacia cero para que el modelo no dependa de valores extremos.

## Verificaciones hechas antes de entrenar

- La atención escrita a mano (`atencion_manual`) y la optimizada de PyTorch dan el mismo resultado (diferencia máxima 0,000002).
- Cambiar el token 100 de un texto no altera las predicciones de los tokens 0 a 99: el modelo no puede mirar el futuro.
- La pérdida inicial es cercana a ln(4 096) = 8,32: el modelo empieza sin saber nada.

## Conceptos de esta etapa

- **Embedding:** representación de un token como vector de números.
- **Atención:** mecanismo para mirar el texto anterior y elegir qué parte usar. Funciona con **consulta, clave y valor**.
- **Máscara causal:** impide mirar tokens futuros.
- **Atención multicabeza:** varias atenciones en paralelo que se especializan.
- **MLP:** red que procesa cada token después de la atención.
- **Conexión residual:** `x = x + f(x)`, el camino directo que permite apilar muchas capas.
- **Normalización:** mantiene los números en un rango estable entre capas.
- **Bloque:** atención + MLP + residuales + normalización. Un Transformer es una pila de bloques.
- **Ventana de contexto:** cuántos tokens puede mirar el modelo hacia atrás. El nuestro, 256 (unas 150 palabras).

## Por qué importa fuera de este proyecto

- **GPT y Claude tienen esta misma estructura:** embeddings, bloques de atención y MLP con residuales, y una capa de salida. La diferencia es de escala: decenas o cientos de bloques, miles de millones de parámetros y billones de tokens de entrenamiento.
- **La ventana de contexto es cara.** En la atención cada token se compara con todos los anteriores. Duplicar el texto multiplica por cuatro ese trabajo. Por eso leer documentos muy largos tiene un costo alto.
- **El modelo escribe lo probable, no lo verdadero.** "El marquesito dijo con ira" suena a novela, pero no existe ningún marquesito. Esa misma propiedad, a mayor escala, es lo que se llama **alucinación**.

## Preguntas para ponerte a prueba

1. ¿Por qué la variante B (promedio) apenas mejora y la C (atención) mejora bastante más?
2. ¿Qué pasaría si quitáramos la máscara causal durante el entrenamiento?
3. D y C tienen los mismos parámetros. ¿Por qué D es mejor?
4. F y G tienen casi los mismos parámetros. ¿Por qué F no aprende nada?
5. Si E (1 bloque) y G (6 bloques) quedaron casi iguales, ¿qué tendría que pasar en la etapa 5 para que G justifique su costo?
