# Etapa 2: El tokenizador

## Objetivo

Construir la pieza que traduce entre texto y números. Un modelo de lenguaje solo procesa números: el **tokenizador** convierte el texto en una lista de números (**tokens**) y, cuando el modelo responde, convierte esos números de vuelta en texto. La lista de todos los tokens posibles es el **vocabulario**.

## Resultado

| | Por caracteres | BPE |
|---|---|---|
| Vocabulario | 123 tokens | 4 096 tokens |
| Corpus completo | 33,9 millones de tokens | 10,0 millones de tokens |
| Tokens por palabra | 5,80 | 1,71 |

BPE produce 3,4 veces menos tokens para el mismo texto.

Archivos generados (no se suben al repositorio; se regeneran con los scripts):

- `data/tokenizador_bpe.json`: vocabulario y lista de uniones aprendidas.
- `data/train.bin`: 9 078 302 tokens de entrenamiento.
- `data/val.bin`: 893 493 tokens de validación.

## Cómo se reproduce

```powershell
.venv\Scripts\python.exe src\04_tokenizador_caracteres.py
.venv\Scripts\python.exe src\05_tokenizador_bpe.py
```

El código de los tokenizadores está en `src/tokenizador.py`. Lo usarán también el entrenamiento y la generación de texto.

## Qué se hizo y por qué

### 1. Tokenizador por caracteres

Cada carácter distinto es un token. Es la versión más simple posible y sirve como punto de comparación.

```
"—¿Qué dices, Fortunata?"  ->  23 caracteres  ->  23 tokens
```

El problema es la longitud. Cada palabra ocupa casi 6 tokens, y el modelo tiene que aprender a juntar letras antes de aprender palabras o ideas.

**Token "desconocido":** el vocabulario reserva el número 0 para caracteres que no aparecieron al entrenar. En la validación aparecieron 2 (`Ü` e `ì`). El tokenizador no falla, los marca como desconocidos. Todos los tokenizadores reales tienen algún mecanismo para esto.

### 2. Tokenizador BPE

BPE (codificación por pares) es la familia de métodos que usan GPT, Llama y Claude. Se entrena así:

1. Se empieza con un token por carácter.
2. Se cuenta qué par de tokens vecinos aparece más veces.
3. Ese par se une en un token nuevo.
4. Se repite hasta llegar al tamaño de vocabulario deseado (4 096).

Las primeras uniones que aprendió nuestro BPE muestran lo más frecuente del español: `" " + "d" -> " d"`, luego `" d" + "e" -> " de"`, `"q" + "ue" -> "que"`, `" l" + "a" -> " la"`. Las últimas ya son palabras completas o casi: `" resolución"`, `" inteligencia"`. El token más largo es `" inmediatamente"`.

Así parte frases reales (`|` separa tokens):

```
— | ¿ | Qué |  di | ces | , |  Fortunata | ?
El |  f | erro | car | ri | l |  atraves | aba |  la |  si | erra |  con |  est | ré | pito | .
```

Las palabras frecuentes ("Fortunata", "noche", "nadie") son un solo token. Las menos frecuentes quedan partidas en trozos ("ferrocarril" se parte en 5).

**Decisiones de diseño:**

- **Pre-tokenización:** antes de BPE el texto se corta en palabras (con su espacio inicial), números y signos. Las uniones nunca cruzan esos cortes. Así no se crean tokens absurdos que mezclan el final de una palabra, una coma y el inicio de otra. GPT-2 usa la misma idea.
- **Entrenar solo con `train.txt`:** la validación no puede influir en nada del proceso, tampoco en el tokenizador.
- **4 096 tokens:** un vocabulario más grande acorta los textos, pero hace más pesado el modelo, porque cada token tiene sus propios parámetros. Además, 4 096 cabe en enteros de 16 bits, lo que reduce a la mitad el tamaño de los archivos `.bin`.
- **Truco de velocidad:** en vez de recorrer 31 millones de caracteres en cada paso, se cuenta cuántas veces aparece cada palabra y las uniones se hacen sobre esa lista. El resultado es idéntico y el entrenamiento tarda unos 20 segundos.

**Lo que salió mal y se corrigió:** la primera versión de la pre-tokenización ignoraba el carácter `_` (8 casos en el corpus). Se detectó porque la prueba `decodificar(codificar(texto)) == texto` falló. Esa prueba es la regla de oro de cualquier tokenizador y conviene correrla siempre sobre el texto completo, no solo con ejemplos.

### 3. Corpus convertido a números

`train.bin` y `val.bin` guardan los tokens como enteros de 16 bits. Durante el entrenamiento el modelo pedirá millones de fragmentos de texto, y leer números ya preparados es mucho más rápido que tokenizar en cada paso.

## Conceptos de esta etapa

- **Token:** la unidad mínima que procesa el modelo. Puede ser un carácter, un trozo de palabra o una palabra entera.
- **Vocabulario:** la lista de todos los tokens que conoce el tokenizador.
- **BPE:** método que construye el vocabulario uniendo los pares más frecuentes.
- **Token desconocido:** lo que se usa para algo que no se vio al entrenar.
- **Compresión:** BPE es, en el fondo, una forma de comprimir texto según lo que más se repite.

## Por qué importa fuera de este proyecto

- **Los LLM se equivocan contando letras.** Si a un modelo le preguntas cuántas "r" tiene "ferrocarril", no ve las letras: ve `f | erro | car | ri | l`. Tiene que haber aprendido de memoria qué letras hay dentro de cada token.
- **Las APIs cobran por token, no por palabra.** Nuestro tokenizador usa 1,71 tokens por palabra en español. Los tokenizadores comerciales se entrenan con mucho inglés, por eso un texto en español suele ocupar más tokens que el mismo texto en inglés y cuesta más.
- **El límite de contexto se mide en tokens.** Cuando un modelo dice aceptar "200 mil tokens", la cantidad de páginas depende del idioma y del tokenizador.

## Preguntas para ponerte a prueba

1. ¿Por qué un tokenizador por caracteres hace más difícil el trabajo del modelo, aunque su vocabulario sea más pequeño?
2. En BPE, ¿por qué las primeras uniones son cosas como `" d"` y `"que"`?
3. ¿Qué pasaría si entrenáramos el tokenizador también con `val.txt`?
4. ¿Por qué "Fortunata" es un solo token y "ferrocarril" se parte en cinco?
5. Si duplicamos el tamaño del vocabulario, ¿qué ganamos y qué perdemos?
