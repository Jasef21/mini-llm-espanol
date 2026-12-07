"""
Etapa 3, paso 1: modelo de bigramas por conteo (sin red neuronal).

Qué hace
    Cuenta, en todo el texto de entrenamiento, qué token viene después de cuál.
    Convierte esos conteos en probabilidades, mide qué tan bien predice el texto
    de validación y genera un texto de ejemplo.

Por qué
    Muestra que un "modelo de lenguaje" es, en el fondo, una tabla de
    probabilidades: P(siguiente token | token actual). Además da una cifra de
    referencia para la versión con red neuronal (script 07).

Uso
    .venv\\Scripts\\python.exe src\\06_bigramas_conteo.py
"""

import math
import sys

import numpy as np
import torch

from datos import DATA, cargar_tokens
from tokenizador import TokenizadorBPE

sys.stdout.reconfigure(encoding="utf-8")
torch.manual_seed(1337)  # semilla fija: el texto generado sale igual cada vez


def perdida_promedio(probabilidades: torch.Tensor, tokens: torch.Tensor) -> float:
    """
    Pérdida = promedio de -log(probabilidad que el modelo le dio al token correcto).
    Si el modelo le da probabilidad 1 al correcto, la pérdida es 0.
    Si le da 1/4096 (adivinar al azar), la pérdida es ln(4096) = 8,32.
    """
    actual, siguiente = tokens[:-1], tokens[1:]
    return -torch.log(probabilidades[actual, siguiente]).mean().item()


def main() -> None:
    bpe = TokenizadorBPE.cargar(DATA / "tokenizador_bpe.json")
    V = len(bpe)
    train, val = cargar_tokens("train"), cargar_tokens("val")

    # --- Contar --------------------------------------------------------------
    # Truco: el par (a, b) se convierte en un solo número a*V + b, y bincount
    # cuenta todos los pares de una vez.
    pares = train[:-1] * V + train[1:]
    conteos = torch.bincount(pares, minlength=V * V).reshape(V, V).float()
    print(f"Pares contados: {len(pares):,}")
    print(f"Combinaciones posibles: {V * V:,}; combinaciones vistas al menos una vez: {(conteos > 0).sum().item():,}")

    # --- De conteos a probabilidades -------------------------------------------
    # Suavizado: se suma un pequeño valor a cada casilla. Sin esto, un par que
    # nunca apareció en entrenamiento tendría probabilidad 0, y si aparece en
    # validación la pérdida sería infinita (log(0)).
    suavizado = 0.1
    probabilidades = (conteos + suavizado) / (conteos + suavizado).sum(dim=1, keepdim=True)

    # --- Qué aprendió --------------------------------------------------------
    for palabra in [" de", " la", "—¿"]:
        ids = bpe.codificar(palabra)
        fila = probabilidades[ids[-1]]
        top = torch.topk(fila, 8)
        siguientes = ", ".join(f"{bpe.vocabulario[i]!r} {p:.1%}" for p, i in zip(top.values.tolist(), top.indices.tolist()))
        print(f"\nDespués de {bpe.vocabulario[ids[-1]]!r} suele venir: {siguientes}")

    # --- Medir -------------------------------------------------------------------
    azar = math.log(V)
    p_train = perdida_promedio(probabilidades, train)
    p_val = perdida_promedio(probabilidades, val)
    print(f"\n{'':24}{'pérdida':>10}{'perplejidad':>14}")
    print(f"{'Al azar (referencia)':24}{azar:>10.3f}{math.exp(azar):>14.0f}")
    print(f"{'Entrenamiento':24}{p_train:>10.3f}{math.exp(p_train):>14.0f}")
    print(f"{'Validación':24}{p_val:>10.3f}{math.exp(p_val):>14.0f}")
    print("Perplejidad = 'el modelo duda, en promedio, entre N tokens'.")

    # --- Generar texto -------------------------------------------------------------
    # Se parte de un token y se elige el siguiente al azar según las
    # probabilidades de la tabla. Se repite 120 veces.
    actual = bpe.codificar("Era")[-1]
    generados = [actual]
    for _ in range(120):
        actual = torch.multinomial(probabilidades[actual], 1).item()
        generados.append(actual)
    print("\nTexto generado:\n")
    print(bpe.decodificar(generados))

    np.save(DATA / "bigramas_conteo_perdidas.npy", np.array([p_train, p_val]))


if __name__ == "__main__":
    main()
