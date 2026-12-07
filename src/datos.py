"""
Carga del corpus ya tokenizado (etapa 2) y armado de lotes para entrenar.
Lo usan la etapa 3 (bigramas), la etapa 4 (Transformer) y la etapa 5.
"""

from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parent.parent / "data"


def cargar_tokens(nombre: str) -> torch.Tensor:
    """Lee data/<nombre>.bin (enteros de 16 bits) y lo devuelve como tensor de PyTorch."""
    ids = np.fromfile(DATA / f"{nombre}.bin", dtype=np.uint16)
    return torch.from_numpy(ids.astype(np.int64))


def obtener_lote(tokens: torch.Tensor, tamano_lote: int, contexto: int, dispositivo: str):
    """
    Toma `tamano_lote` trozos al azar del corpus, cada uno de `contexto` tokens.

    x = los tokens que ve el modelo
    y = los mismos trozos corridos una posición: el token que debería predecir

        texto:  [" Se", " puso", " el", " sol", "."]
        x:      [" Se", " puso", " el", " sol"]
        y:      [" puso", " el", " sol", "."]

    En cada posición de x, la respuesta correcta está en la misma posición de y.
    Así un solo trozo de 64 tokens da 64 ejercicios de "adivina el siguiente".
    """
    inicios = torch.randint(len(tokens) - contexto - 1, (tamano_lote, 1))
    # Todas las posiciones de todos los trozos en una sola operación, sin bucles
    # de Python: inicios (lote x 1) + [0, 1, ..., contexto-1] -> (lote x contexto).
    posiciones = inicios + torch.arange(contexto)
    x = tokens[posiciones]
    y = tokens[posiciones + 1]
    return x.to(dispositivo, non_blocking=True), y.to(dispositivo, non_blocking=True)
