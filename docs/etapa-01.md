# Etapa 1: Los datos

## Objetivo

Armar el **corpus**, es decir, el conjunto de textos del que aprenderá el modelo. Un LLM no sabe nada al inicio: todo lo que llegue a escribir lo aprende de este texto.

## Resultado

| Dato | Valor |
|---|---|
| Libros | 67 novelas y libros de cuentos de 11 autores españoles (1870-1920 aprox.) |
| Caracteres | 33,9 millones |
| Palabras | 5,8 millones |
| Palabras distintas | 145 mil (sin distinguir mayúsculas ni signos de puntuación) |
| Caracteres distintos | 124 |
| Entrenamiento | 30,9 millones de caracteres (91,1 %) |
| Validación | 3,0 millones de caracteres (8,9 %) |

Archivos generados (no se suben al repositorio; se regeneran con los scripts):

- `data/raw/`: libros tal como se descargaron, más `indice.csv`.
- `data/clean/`: libros limpios.
- `data/train.txt` y `data/val.txt`: texto final dividido.
- `data/estadisticas.json`: números de la exploración.

## Cómo se reproduce

```powershell
.venv\Scripts\python.exe src\01_descargar.py
.venv\Scripts\python.exe src\02_limpiar.py
.venv\Scripts\python.exe src\03_explorar_y_dividir.py
```

## Qué se hizo y por qué

### 1. Elegir los libros

Fuente: Proyecto Gutenberg, biblioteca digital de obras sin derechos de autor vigentes. Del catálogo (79 769 obras, 887 en español) se eligieron obras narrativas de una misma época.

**Por qué una sola época y un solo género:** un modelo pequeño tiene poca capacidad. Si mezcla estilos muy distintos (poesía, teatro, español del siglo XVII), aprende un poco de cada uno y no domina ninguno.

Decisiones tomadas:

- Se excluyó a Cervantes porque su ortografía de 1605 ("dixo", "fermosa") es otra forma de escribir.
- Cuando un libro existía en varias versiones (tomo 1, tomo 2 y completo), se tomó solo la completa para no tener **datos duplicados**. Un texto repetido hace que el modelo lo memorice en lugar de aprender patrones generales.
- Se excluyó "El sombrero de tres picos": era una edición escolar donde casi dos tercios del archivo eran notas y vocabulario en inglés.

### 2. Descargar

Script: `src/01_descargar.py`. Descarga cada libro con 3 segundos de pausa, reintenta si falla y salta los libros ya descargados.

**Por qué con un script:** cualquiera puede repetir el proceso y obtener los mismos datos (**reproducibilidad**). En proyectos de IA es la única forma de saber con qué datos se entrenó un modelo.

### 3. Limpiar

Script: `src/02_limpiar.py`. Pasó de 35,5 a 33,9 millones de caracteres (se quitó un 4,5 %).

Se quitó: avisos de licencia de Gutenberg, créditos de digitalización, notas del transcriptor y del editor, marcas de imagen, notas al pie, índices, portadas, catálogos de la editorial, fe de erratas, etiquetas que quedaron de la versión HTML (`<sc>`, `<small>`), marcas de poema (`/*`, `*/`), separadores y números de capítulo. Se unificaron símbolos (`--` pasa a `—`, `“ ”` pasa a `« »`) y se unieron las líneas de cada párrafo.

También se pasó a la ortografía actual lo que se escribía distinto antes de 1911. Los libros mezclaban ambas formas: "á" (preposición) aparecía 53 mil veces frente a 84 mil de "a", y "fué" 3 mil veces frente a 2,7 mil de "fue". Solo se cambiaron casos sin ambigüedad: "á", "é", "ó", "ú" como palabra sola y los monosílabos "fué", "fuí", "dió", "vió", "dí", "ví" y "pié". Palabras como "está" o "café" no se tocan.

**Por qué:** si el corpus tiene dos formas de escribir la misma palabra, el modelo las aprende como palabras distintas. Para un modelo pequeño eso es capacidad desperdiciada. A este tipo de cambio se le llama **normalización**.

**Por qué:** el modelo imita todo lo que ve. Si dejamos el aviso de licencia en inglés, aprenderá a escribirlo.

**Lo que salió mal y se corrigió en el camino:**

- Una regla buscaba "Traducción de", pero en el original la frase venía partida en dos líneas y no se detectaba. Se corrigió buscando sobre el párrafo ya unido.
- Frases como "es propiedad" o "un volumen" sirven para detectar portadas, pero también pueden aparecer en una novela. Por eso esas reglas solo se aplican a párrafos cortos (menos de 300 caracteres).

**Lo que queda:** limpiar con reglas nunca es perfecto. Al inicio y al final de los libros quedan unos 33 mil caracteres sospechosos (0,1 % del corpus), sobre todo nombres de imprentas y títulos sueltos. Se decidió dejarlos: perseguir cada caso cuesta más de lo que aporta.

### 4. Explorar

Script: `src/03_explorar_y_dividir.py`.

- El espacio es el carácter más frecuente (16,9 %), seguido de `a` y `e` (cerca del 10 % cada una).
- Hay 124 caracteres distintos. 26 aparecen menos de 50 veces. Casi todos son letras de palabras en francés, italiano, latín o alemán ("maître d'hôtel", "dies iræ", "Tanhäuser"), que se dejaron porque son texto real. Esto importa en la etapa 2: cada carácter distinto es una "letra" más que el modelo debe aprender.
- Pérez Galdós aporta el 29 % del texto. El modelo se parecerá más a él que al resto.
- Quedan otras grafías de época que no se normalizaron porque cambiarlas exige revisar caso por caso, por ejemplo tildes en palabras de dos sílabas.

### 5. Dividir en entrenamiento y validación

De cada libro, el primer 90 % de sus párrafos va a entrenamiento y el último 10 % a validación. La proporción final es 91,1 / 8,9 porque se corta por párrafos, no por caracteres, y los párrafos finales de algunos libros son más cortos.

**Por qué existe la validación:** es un examen con preguntas que el modelo no practicó. Si le va bien con el texto que vio y mal con el que no vio, está memorizando. A eso se le llama **sobreajuste**.

**Por qué el final de cada libro y no párrafos al azar:** párrafos vecinos se parecen mucho. Mezclarlos al azar dejaría en el examen párrafos "casi vistos", y el resultado parecería mejor de lo que es. A esto se le llama **filtración de datos**.

## Conceptos de esta etapa

- **Corpus:** el conjunto de textos de entrenamiento.
- **Datos duplicados:** texto repetido que lleva al modelo a memorizar.
- **Normalización:** llevar a una sola forma lo que significa lo mismo (símbolos, ortografía).
- **Reproducibilidad:** poder regenerar los datos con un script.
- **Sobreajuste:** el modelo memoriza en vez de aprender.
- **Filtración de datos:** el examen contiene información que el modelo ya vio.
- **Escala:** nuestro corpus tiene unos 6 millones de palabras. GPT-3 (2020) se entrenó con unos 300 mil millones de tokens, decenas de miles de veces más. Esa diferencia explica gran parte de lo que nuestro modelo podrá y no podrá hacer.

## Preguntas para ponerte a prueba

1. ¿Por qué no conviene mezclar poesía, teatro y novela en el corpus de un modelo pequeño?
2. Si un libro aparece dos veces en el corpus, ¿qué efecto tiene en el modelo?
3. ¿Por qué la validación se toma del final de cada libro y no con párrafos al azar?
4. Si el error del modelo baja en entrenamiento y sube en validación, ¿qué está pasando?
5. ¿Por qué los datos no se suben al repositorio y el código sí?
