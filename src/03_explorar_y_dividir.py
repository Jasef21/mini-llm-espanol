"""
Etapa 1, pasos 4 y 5: explorar el corpus limpio y dividirlo en entrenamiento y validación.

Qué hace
    1. Cuenta caracteres, palabras y párrafos, y qué caracteres distintos aparecen.
    2. Divide cada libro: el primer 90 % de sus párrafos va a entrenamiento y el
       último 10 % a validación.
    3. Guarda data/train.txt, data/val.txt y data/estadisticas.json.

Por qué dividir libro por libro
    Si separáramos libros enteros (por ejemplo, 7 libros solo para validación),
    el examen dependería de qué autores quedaron de cada lado. Tomando el final
    de cada libro, la validación tiene un poco de todos los autores, y aun así el
    modelo nunca ve esos párrafos durante el entrenamiento.

Por qué el final y no párrafos al azar
    Párrafos vecinos se parecen mucho (mismos personajes, misma escena). Si los
    mezcláramos al azar, la validación tendría párrafos "casi vistos" y el examen
    sería más fácil de lo que parece. Un bloque continuo evita esa filtración.

Uso
    .venv\\Scripts\\python.exe src\\03_explorar_y_dividir.py
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_RAW = RAIZ / "data" / "raw"
CARPETA_CLEAN = RAIZ / "data" / "clean"
CARPETA_DATA = RAIZ / "data"

PROPORCION_VALIDACION = 0.10


def main() -> None:
    indice = list(csv.DictReader(open(CARPETA_RAW / "indice.csv", encoding="utf-8")))
    train, val = [], []
    por_autor = Counter()

    for libro in indice:
        texto = (CARPETA_CLEAN / f"{libro['id']}.txt").read_text(encoding="utf-8")
        parrafos = texto.strip().split("\n\n")
        corte = int(len(parrafos) * (1 - PROPORCION_VALIDACION))
        train.extend(parrafos[:corte])
        val.extend(parrafos[corte:])
        por_autor[libro["autor"]] += len(texto)

    texto_train = "\n\n".join(train) + "\n"
    texto_val = "\n\n".join(val) + "\n"
    (CARPETA_DATA / "train.txt").write_text(texto_train, encoding="utf-8")
    (CARPETA_DATA / "val.txt").write_text(texto_val, encoding="utf-8")

    # --- Exploración ---------------------------------------------------------
    todo = texto_train + texto_val
    caracteres = Counter(todo)
    palabras = todo.split()

    estadisticas = {
        "libros": len(indice),
        "caracteres": len(todo),
        "palabras": len(palabras),
        "palabras_distintas": len(set(p.lower().strip(".,;:¡!¿?«»—()\"'") for p in palabras)),
        "parrafos": len(train) + len(val),
        "caracteres_train": len(texto_train),
        "caracteres_val": len(texto_val),
        "caracteres_distintos": len(caracteres),
        "caracteres_mas_frecuentes": caracteres.most_common(20),
        "caracteres_raros_menos_de_50": sorted(
            [(c, n) for c, n in caracteres.items() if n < 50], key=lambda x: x[1]
        ),
        "caracteres_por_autor": por_autor.most_common(),
    }
    (CARPETA_DATA / "estadisticas.json").write_text(
        json.dumps(estadisticas, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # --- Resumen en pantalla -------------------------------------------------
    e = estadisticas
    print(f"Libros:               {e['libros']}")
    print(f"Caracteres:           {e['caracteres']:,}")
    print(f"Palabras:             {e['palabras']:,}")
    print(f"Palabras distintas:   {e['palabras_distintas']:,}")
    print(f"Párrafos:             {e['parrafos']:,}")
    print(f"Entrenamiento:        {e['caracteres_train']:,} caracteres ({100*e['caracteres_train']/e['caracteres']:.1f} %)")
    print(f"Validación:           {e['caracteres_val']:,} caracteres ({100*e['caracteres_val']/e['caracteres']:.1f} %)")
    print(f"Caracteres distintos: {e['caracteres_distintos']}")
    print("\nCaracteres más frecuentes:")
    for c, n in e["caracteres_mas_frecuentes"]:
        print(f"   {repr(c):6} {n:>10,}  ({100*n/e['caracteres']:.2f} %)")
    print(f"\nCaracteres raros (menos de 50 apariciones): {len(e['caracteres_raros_menos_de_50'])}")
    print("   " + " ".join(c for c, _ in e["caracteres_raros_menos_de_50"]))
    print("\nPeso de cada autor en el corpus:")
    for autor, n in e["caracteres_por_autor"]:
        print(f"   {autor:16} {100*n/e['caracteres']:5.1f} %")


if __name__ == "__main__":
    main()
