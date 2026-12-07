"""
Etapa 2, paso 1: tokenizador por caracteres.

Qué hace
    Arma el vocabulario con los caracteres de data/train.txt, muestra ejemplos de
    codificación y decodificación, y mide cuántos tokens tendría el corpus.

Por qué empezar aquí
    Es el tokenizador más simple posible: un carácter = un token. Sirve para ver
    la idea completa antes de pasar a BPE, y como punto de comparación.

Uso
    .venv\\Scripts\\python.exe src\\04_tokenizador_caracteres.py
"""

import sys
from pathlib import Path

from tokenizador import TokenizadorCaracteres

sys.stdout.reconfigure(encoding="utf-8")
DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    train = (DATA / "train.txt").read_text(encoding="utf-8")
    val = (DATA / "val.txt").read_text(encoding="utf-8")
    tok = TokenizadorCaracteres(train)

    print(f"Tamaño del vocabulario: {len(tok)} tokens (incluye el token 0, 'desconocido')\n")
    print("Primeros tokens del vocabulario:")
    print("   " + "  ".join(f"{i}:{c!r}" for i, c in enumerate(tok.vocabulario[:40])))

    frase = "—¿Qué dices, Fortunata?"
    ids = tok.codificar(frase)
    print(f"\nEjemplo")
    print(f"   texto:        {frase}")
    print(f"   codificado:   {ids}")
    print(f"   decodificado: {tok.decodificar(ids)}")
    print(f"   {len(frase)} caracteres -> {len(ids)} tokens")

    # Comprobación de la regla de oro sobre todo el texto de validación.
    ids_val = tok.codificar(val)
    desconocidos = ids_val.count(0)
    print(f"\nValidación: {len(ids_val):,} tokens, {desconocidos} caracteres desconocidos")
    if desconocidos:
        raros = sorted({c for c in val if c not in tok.a_id})
        print(f"   caracteres que no estaban en entrenamiento: {raros}")
    else:
        assert tok.decodificar(ids_val) == val, "decodificar(codificar(x)) no devolvió x"
        print("   decodificar(codificar(val)) == val  ✓")

    print(f"\nTamaño del corpus en tokens de carácter: {len(train) + len(val):,}")


if __name__ == "__main__":
    main()
