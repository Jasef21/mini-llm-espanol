"""
Etapa 1, paso 3: limpiar los libros descargados.

Qué hace
    Lee cada libro de data/raw/, deja solo el texto de la obra y lo guarda en
    data/clean/<id>.txt. Al final muestra cuánto texto se quitó de cada libro.

Por qué
    El modelo aprende TODO lo que ve. Si dejamos los avisos de Gutenberg, las
    marcas de imagen o las notas del transcriptor, el modelo aprenderá a
    escribirlos. Limpiar es decidir qué queremos que el modelo imite.

Reglas (en el orden en que se aplican)
    1. Recortar entre las marcas "*** START OF" y "*** END OF" de Gutenberg.
    2. Quitar marcas de imagen: [Ilustración], [imagen decorativa], {imagen}.
    3. Quitar llamadas a notas al pie ([29], [*]) y los párrafos de esas notas.
    4. Unificar símbolos que significan lo mismo: "--" pasa a "—" y las comillas
       inglesas “ ” pasan a « ».
    5. Unir las líneas de cada párrafo. Gutenberg corta las líneas cada ~70
       caracteres por formato, no por significado.
    6. Quitar párrafos que no son de la obra: créditos de digitalización, notas
       del transcriptor, fe de erratas, índices, portadas y catálogos de la
       editorial, separadores (* * *), números de capítulo sueltos y párrafos
       escritos solo en mayúsculas (títulos, "FIN").
    7. Quitar marcas de formato: _cursiva_, =negrita= y #negrita# quedan como
       texto normal. Va al final porque una marca puede abarcar dos líneas.
    8. Pasar a la ortografía actual los casos seguros de la ortografía anterior
       a 1911: "á", "é", "ó", "ú" como palabra sola y monosílabos como "fué",
       "dió" o "vió". Así el modelo no aprende dos formas de la misma palabra.

Uso
    .venv\\Scripts\\python.exe src\\02_limpiar.py
"""

import csv
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_RAW = RAIZ / "data" / "raw"
CARPETA_CLEAN = RAIZ / "data" / "clean"

# --- Patrones de párrafos que se eliminan completos (regla 6) -----------------

# Créditos de digitalización (en inglés) y notas del transcriptor. Estas frases
# no aparecen en una novela española, así que se aplican a cualquier párrafo.
NO_ES_OBRA = re.compile(
    r"produced by|prepared by|pgdp\.net|internet archive|distributed proofreading|this file was"
    r"|^note:|the source material|http|www\."
    r"|transcripción|transcriptor|dominio público"
    r"|biblioteca digital",
    re.IGNORECASE,
)
# Notas del transcriptor sin la palabra "transcriptor", portadas y catálogos de la
# editorial. Frases como "es propiedad" o "un volumen" SÍ pueden aparecer en una
# novela, por eso este patrón solo se aplica a párrafos cortos (ver CORTO).
NOTA_O_PORTADA = re.compile(
    r"ortografía del original|han sido corregidos|han sido eliminadas|son denotadas"
    r"|errores corregidos|no se usan al principio"
    r"|derechos reservados|es propiedad|un volumen|un vol\.|\|\||; ídem\.|segunda edición"
    # Entradas de catálogo: "XIII. V. Blasco Ibáñez.—La cencerrada."
    r"|^[IVXLC]+\.\s.{1,60}?\.—",
    re.IGNORECASE,
)
CORTO = 300  # caracteres
# Pistas de catálogo editorial y página de créditos. Un párrafo corto con una
# pista, o cualquier párrafo con tres o más, se considera catálogo.
PISTA_CATALOGO = re.compile(
    r"pesetas|ptas\.|traducida al|traducción (de|del|francesa|inglesa)|edición de |un tomo"
    r"|\d\.ª edici|primera edición|nueva edición|printed in|depósito legal|isbn|editado por"
    r"|portada de|obras del mismo autor|obras publicadas|en prensa|los pedidos"
    r"|imprenta|imp\. de|librería de|librería general|editores|editorial|traducción|traducida"
    r"|dos tomos|edición ilustrada|edición inglesa",
    re.IGNORECASE,
)
# Párrafo sin ninguna minúscula: títulos, portadas, "FIN", "NOTAS:", nombres de
# capítulo en mayúsculas. Son cortos y no aportan prosa al modelo.
SIN_MINUSCULAS = re.compile(r"^[^a-záéíóúüñ]+$")
# Viñetas de las notas del transcriptor ("  * En el texto, las cursivas ...").
VINETA = re.compile(r"^\s*\*\s+\S")
# Fe de erratas: "texto original=> texto corregido {pg 297}".
ERRATA = re.compile(r"=>|→|\{pg \d+\}")
# Separadores de escena: "* * *" o "*       *       *".
SEPARADOR = re.compile(r"^[\s*]+$")
# Números de capítulo sueltos: "XVII", "-I-", "IV.", "CAPÍTULO IV", "3".
NUMERO_CAPITULO = re.compile(
    r"^\s*(cap[íi]tulo\s+)?-?\s*([IVXLC]+|\d+)\s*\.?-?\s*$", re.IGNORECASE
)
# Título del índice.
TITULO_INDICE = re.compile(r"^\s*(índice|indice)\.?\s*$", re.IGNORECASE)
# Línea típica de un índice: corta y empieza con número romano/arábigo
# o termina en número de página.
LINEA_INDICE = re.compile(r"^\s*(([IVXLC]+|\d+)\s*[.\-—]|.{0,70}\s\d+\s*$|páginas\.?$)", re.IGNORECASE)


def recortar_gutenberg(texto: str) -> str:
    """Regla 1: deja solo lo que está entre las marcas de inicio y fin."""
    inicio = texto.index("\n", texto.index("*** START OF"))
    fin = texto.index("*** END OF")
    texto = texto[inicio:fin]
    # Algunos archivos antiguos repiten el cierre en una línea propia antes de la marca.
    cierre = re.search(r"(?i)end of (the )?project gutenberg", texto)
    return texto[: cierre.start()] if cierre else texto


def limpiar_marcas(texto: str) -> str:
    """Reglas 2 a 4: limpieza dentro del texto, antes de armar los párrafos."""
    # Regla 2. Caso especial: letra capital dibujada, "[imagen: L]AS" -> "LAS".
    texto = re.sub(r"\[imagen: ([A-ZÁÉÍÓÚÑ])\]", r"\1", texto)
    texto = re.sub(r"[\[{]\s*(imagen|ilustraci|illustration)[^\]}]*[\]}]", "", texto, flags=re.IGNORECASE)

    # Regla 3. Párrafos de notas al pie (empiezan con [1], [*] o [A]) y luego sus llamadas.
    texto = re.sub(r"(?m)^[ \t]*\[(\d+|\*+|[A-Z])\].*(\n(?![ \t]*\n).*)*", "", texto)
    texto = re.sub(r"\[(\d+|\*+|[A-Z])\]", "", texto)
    # Letras agregadas por el editor entre corchetes: "u[r]ces" -> "urces".
    texto = re.sub(r"\[([a-záéíóúñ]{1,3})\]", r"\1", texto)
    # Notas del editor dentro del texto: "[Nota 1: «el» en el original]".
    texto = re.sub(r"\[Nota \d+:[^\]]*\]", "", texto)
    # Etiquetas que quedaron de la versión HTML: "<sc>Embozado</sc>", "</small>".
    texto = re.sub(r"</?(sc|small)/?>", "", texto)
    # Marcas de inicio y fin de poema de Gutenberg: "/*" y "*/".
    texto = re.sub(r"/\*|\*/", "", texto)

    # Regla 4. Símbolos equivalentes.
    texto = texto.replace("--", "—")
    for viejo, nuevo in {"“": "«", "”": "»", "\x93": "«", "\x94": "»", "’": "'", "\x92": "'"}.items():
        texto = texto.replace(viejo, nuevo)
    return texto


def a_parrafos(texto: str) -> list[str]:
    """Regla 5: separa por líneas en blanco y une las líneas de cada párrafo."""
    parrafos = []
    for bloque in re.split(r"\n\s*\n", texto):
        lineas = [l for l in bloque.split("\n") if l.strip()]
        if lineas:
            parrafos.append(lineas)  # se guardan las líneas para la regla 6
    return parrafos


def filtrar_parrafos(parrafos: list[list[str]]) -> list[str]:
    """Regla 6: descarta párrafos que no son parte de la obra."""
    salida = []
    en_indice = False
    for lineas in parrafos:
        bloque = "\n".join(lineas)

        if TITULO_INDICE.match(bloque):
            en_indice = True
            continue
        if en_indice:
            # Seguimos dentro del índice mientras todas las líneas lo parezcan.
            if all(LINEA_INDICE.match(l) for l in lineas):
                continue
            en_indice = False

        # Unir las líneas en una sola y normalizar espacios. Las frases se buscan
        # en el párrafo unido, porque una frase como "Traducción de" puede venir
        # partida en dos líneas en el original.
        parrafo = re.sub(r"\s+", " ", " ".join(l.strip() for l in lineas)).strip()

        if NO_ES_OBRA.search(parrafo) or ERRATA.search(parrafo):
            continue
        if len(parrafo) < CORTO and NOTA_O_PORTADA.search(parrafo):
            continue
        pistas = len(PISTA_CATALOGO.findall(parrafo))
        if pistas >= 3 or (pistas >= 1 and len(parrafo) < CORTO):
            continue
        if VINETA.match(lineas[0]) or SEPARADOR.match(parrafo) or NUMERO_CAPITULO.match(parrafo):
            continue
        if SIN_MINUSCULAS.match(parrafo):
            continue

        parrafo = modernizar(quitar_formato(parrafo))
        if parrafo:
            salida.append(parrafo)
    return salida


def quitar_formato(parrafo: str) -> str:
    """Regla 7: marcas de formato. Se aplica con el párrafo ya unido, porque una
    cursiva o negrita puede empezar en una línea y terminar en la siguiente."""
    parrafo = re.sub(r"_([^_]+?)_", r"\1", parrafo)       # _cursiva_
    parrafo = re.sub(r"=([^=]+?)=", r"\1", parrafo)       # =negrita=
    parrafo = re.sub(r"#([^#]+?)#", r"\1", parrafo)       # #negrita#
    parrafo = re.sub(r"\^\{([^}]*)\}", r"\1", parrafo)    # superíndice R^{***}
    parrafo = re.sub(r"\{\s*", "", parrafo)                # llaves tipográficas "{ 1."
    return parrafo.replace("^", "")


# Regla 8. Palabras con tilde en la ortografía anterior a 1911 que hoy se escriben
# sin ella. Solo se incluyen casos sin ambigüedad: ninguna de estas formas con
# tilde existe en el español actual.
ORTOGRAFIA_ACTUAL = {
    "á": "a", "é": "e", "ó": "o", "ú": "u",
    "fué": "fue", "fuí": "fui", "dió": "dio", "vió": "vio", "dí": "di", "ví": "vi", "pié": "pie",
}
# Se agregan las versiones con mayúscula inicial ("Á las tres" -> "A las tres")
# y todo en mayúsculas ("¡FUÉ SATANÁS!" -> "¡FUE SATANÁS!").
for _antigua, _actual in list(ORTOGRAFIA_ACTUAL.items()):
    ORTOGRAFIA_ACTUAL[_antigua.capitalize()] = _actual.capitalize()
    ORTOGRAFIA_ACTUAL[_antigua.upper()] = _actual.upper()
# Palabra completa: no puede tener letras pegadas antes ni después
# (así "está", "café" o "Dios" no se tocan).
LETRA = "a-zA-ZáéíóúüñÁÉÍÓÚÜÑ"
PALABRA_ANTIGUA = re.compile(
    rf"(?<![{LETRA}])(" + "|".join(sorted(ORTOGRAFIA_ACTUAL, key=len, reverse=True)) + rf")(?![{LETRA}])"
)


def modernizar(parrafo: str) -> str:
    """Regla 8: ortografía actual en los casos seguros."""
    return PALABRA_ANTIGUA.sub(lambda m: ORTOGRAFIA_ACTUAL[m.group(1)], parrafo)


def limpiar(texto: str) -> str:
    texto = recortar_gutenberg(texto)
    texto = limpiar_marcas(texto)
    parrafos = filtrar_parrafos(a_parrafos(texto))
    # Un párrafo por línea, separados por una línea en blanco.
    return "\n\n".join(parrafos) + "\n"


def main() -> None:
    CARPETA_CLEAN.mkdir(parents=True, exist_ok=True)
    indice = list(csv.DictReader(open(CARPETA_RAW / "indice.csv", encoding="utf-8")))
    total_antes = total_despues = 0

    for libro in indice:
        crudo = (CARPETA_RAW / f"{libro['id']}.txt").read_text(encoding="utf-8")
        limpio = limpiar(crudo)
        (CARPETA_CLEAN / f"{libro['id']}.txt").write_text(limpio, encoding="utf-8")
        total_antes += len(crudo)
        total_despues += len(limpio)
        quitado = 100 * (1 - len(limpio) / len(crudo))
        print(f"{libro['id']:>6}  {len(limpio)/1024:6.0f} KB  -{quitado:4.1f}%  {libro['titulo']}")

    print(f"\nTotal: {total_antes/1e6:.1f} M caracteres -> {total_despues/1e6:.1f} M caracteres")


if __name__ == "__main__":
    main()
