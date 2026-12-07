"""
Etapa 2, pasos 2 a 5: entrenar el tokenizador BPE, compararlo con el de
caracteres y convertir el corpus completo a números.

Qué hace
    1. Entrena BPE con data/train.txt hasta un vocabulario de 4 096 tokens.
       (Solo con entrenamiento: la validación no puede influir en nada.)
    2. Guarda el tokenizador en data/tokenizador_bpe.json.
    3. Muestra las primeras uniones aprendidas y cómo parte frases reales.
    4. Compara la cantidad de tokens contra el tokenizador por caracteres.
    5. Codifica train y val y los guarda como data/train.bin y data/val.bin
       (números enteros de 16 bits, listos para el entrenamiento).

Por qué 4 096 tokens
    Vocabulario más grande = textos más cortos, pero un modelo más pesado: cada
    token tiene sus propios parámetros. 4 096 es un punto medio razonable para
    un corpus de ~6 millones de palabras y una GPU de 6 GB. Además cabe en
    16 bits (máximo 65 535), lo que reduce a la mitad el tamaño de los .bin.

Uso
    .venv\\Scripts\\python.exe src\\05_tokenizador_bpe.py
"""

import sys
import time
from pathlib import Path

import numpy as np

from tokenizador import TokenizadorBPE, TokenizadorCaracteres

sys.stdout.reconfigure(encoding="utf-8")
DATA = Path(__file__).resolve().parent.parent / "data"
TAMANO_VOCABULARIO = 4096

FRASES = [
    "—¿Qué dices, Fortunata?",
    "Se puso el sol. Tras el breve crepúsculo vino tranquila y oscura la noche.",
    "El ferrocarril atravesaba la sierra con estrépito.",
    "Desapareció inesperadamente, sin despedirse de nadie.",
]


def main() -> None:
    train = (DATA / "train.txt").read_text(encoding="utf-8")
    val = (DATA / "val.txt").read_text(encoding="utf-8")

    # --- 1 y 2. Entrenar y guardar --------------------------------------------
    print(f"Entrenando BPE hasta {TAMANO_VOCABULARIO} tokens...")
    inicio = time.time()
    bpe = TokenizadorBPE()
    bpe.entrenar(train, TAMANO_VOCABULARIO)
    print(f"Listo en {time.time() - inicio:.0f} s. Vocabulario: {len(bpe)} tokens, {len(bpe.uniones)} uniones.\n")
    bpe.guardar(DATA / "tokenizador_bpe.json")

    # --- 3. Qué aprendió --------------------------------------------------------
    print("Primeras 25 uniones (las más frecuentes del corpus):")
    for k, (a, b) in enumerate(bpe.uniones[:25], start=1):
        print(f"   {k:2}. {a!r} + {b!r} -> {a + b!r}")

    print("\nÚltimas 10 uniones (las menos frecuentes que alcanzaron a entrar):")
    for a, b in bpe.uniones[-10:]:
        print(f"   {a!r} + {b!r} -> {a + b!r}")

    largos = sorted(bpe.vocabulario, key=len, reverse=True)[:15]
    print(f"\nTokens más largos: {largos}")

    print("\nCómo parte frases reales:")
    for frase in FRASES:
        trozos = bpe.trocear(frase)
        print(f"   {len(frase):3} caracteres -> {len(trozos):2} tokens: {' | '.join(trozos)}")

    # --- 4. Comparación ---------------------------------------------------------
    print("\nCodificando validación...")
    ids_val = bpe.codificar(val)
    # Los caracteres que nunca aparecieron en entrenamiento salen como "desconocido"
    # (id 0). Fuera de esos, el texto debe volver exacto.
    conocidos = set(bpe.vocabulario)
    esperado = "".join(c if c in conocidos else bpe.DESCONOCIDO for c in val)
    assert bpe.decodificar(ids_val) == esperado, "decodificar(codificar(val)) no devolvió val"
    print(f"   decodificar(codificar(val)) == val  ✓  ({ids_val.count(0)} caracteres desconocidos)")

    print("Codificando entrenamiento...")
    inicio = time.time()
    ids_train = bpe.codificar(train)
    assert bpe.decodificar(ids_train) == train, "decodificar(codificar(train)) no devolvió train"
    print(f"   listo en {time.time() - inicio:.0f} s. decodificar(codificar(train)) == train  ✓")

    car = TokenizadorCaracteres(train)
    palabras = len(train.split()) + len(val.split())
    total_bpe = len(ids_train) + len(ids_val)
    total_car = len(train) + len(val)
    print("\nComparación sobre el corpus completo:")
    print(f"   {'':22}{'caracteres':>14}{'BPE':>14}")
    print(f"   {'vocabulario':22}{len(car):>14,}{len(bpe):>14,}")
    print(f"   {'tokens totales':22}{total_car:>14,}{total_bpe:>14,}")
    print(f"   {'tokens por palabra':22}{total_car / palabras:>14.2f}{total_bpe / palabras:>14.2f}")
    print(f"   BPE produce {total_car / total_bpe:.1f} veces menos tokens que el tokenizador por caracteres.")

    # --- 5. Guardar el corpus como números --------------------------------------
    np.array(ids_train, dtype=np.uint16).tofile(DATA / "train.bin")
    np.array(ids_val, dtype=np.uint16).tofile(DATA / "val.bin")
    print(f"\nGuardados: train.bin ({len(ids_train):,} tokens) y val.bin ({len(ids_val):,} tokens)")


if __name__ == "__main__":
    main()
