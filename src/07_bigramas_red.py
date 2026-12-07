"""
Etapa 3, pasos 2 a 5: el modelo de bigramas como red neuronal entrenada en GPU.

Qué hace
    1. Define el modelo: una tabla de 4 096 x 4 096 números (parámetros) que
       empieza en cero y se ajusta entrenando.
    2. Compara la velocidad de entrenamiento en procesador (CPU) y en GPU.
    3. Entrena con el ciclo clásico: lote -> predicción -> pérdida -> gradiente -> paso.
    4. Mide la pérdida en entrenamiento y validación, y dibuja la curva.
    5. Genera texto.

Por qué
    El modelo es tan simple que sabemos de antemano a qué resultado debería
    llegar: al mismo del conteo (script 06). Si lo logra, confirmamos que el ciclo
    de entrenamiento funciona, y en la etapa 4 solo cambiaremos el modelo.

Uso
    .venv\\Scripts\\python.exe src\\07_bigramas_red.py
"""

import math
import sys
import time

import matplotlib
matplotlib.use("Agg")  # dibuja a archivo, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from datos import DATA, cargar_tokens, obtener_lote
from tokenizador import TokenizadorBPE

sys.stdout.reconfigure(encoding="utf-8")
torch.manual_seed(1337)

DOCS = DATA.parent / "docs"

# --- Hiperparámetros ------------------------------------------------------------
# "Hiperparámetros" son las decisiones que tomamos nosotros (el modelo no las aprende).
TAMANO_LOTE = 32       # trozos de texto por paso
CONTEXTO = 64          # tokens por trozo (este modelo solo usa 1, pero así el lote rinde 64 ejercicios)
PASOS = 6000           # cuántas veces se repite el ciclo de entrenamiento
TASA_APRENDIZAJE = 0.05  # qué tan grande es cada ajuste de los parámetros (al inicio)
# La tasa de aprendizaje baja poco a poco hasta casi cero al final (curva coseno).
# Al principio conviene dar pasos grandes para avanzar rápido; al final, pasos
# pequeños para afinar sin que el ruido de cada lote mueva demasiado los parámetros.
EVALUAR_CADA = 250     # cada cuántos pasos medimos la pérdida
LOTES_EVALUACION = 40  # cuántos lotes promediamos al medir (una sola medida es ruidosa)


class ModeloBigramas(nn.Module):
    """
    El modelo completo es una tabla: fila = token actual, columna = token siguiente.
    El valor de cada casilla es un "puntaje" (logit). Con softmax, los puntajes
    de una fila se convierten en probabilidades que suman 1.
    """

    def __init__(self, tamano_vocabulario: int):
        super().__init__()
        self.tabla = nn.Embedding(tamano_vocabulario, tamano_vocabulario)
        # Todo en cero: al inicio el modelo da la misma probabilidad a los 4 096
        # tokens. Su pérdida inicial debe ser exactamente ln(4096) = 8,318.
        nn.init.zeros_(self.tabla.weight)

    def forward(self, x, y=None):
        logits = self.tabla(x)  # forma: (lote, contexto, vocabulario)
        perdida = None
        if y is not None:
            # Entropía cruzada: promedio de -log(probabilidad del token correcto).
            # Es la misma pérdida que calculamos a mano en el script 06.
            perdida = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        return logits, perdida

    @torch.no_grad()
    def generar(self, ids, cantidad):
        for _ in range(cantidad):
            logits, _ = self(ids[:, -1:])                     # solo mira el último token
            probabilidades = F.softmax(logits[:, -1], dim=-1)
            siguiente = torch.multinomial(probabilidades, 1)  # elegir al azar según las probabilidades
            ids = torch.cat([ids, siguiente], dim=1)
        return ids


@torch.no_grad()
def evaluar(modelo, train, val, dispositivo):
    """Promedia la pérdida sobre varios lotes de entrenamiento y de validación."""
    modelo.eval()
    resultado = {}
    for nombre, tokens in [("train", train), ("val", val)]:
        perdidas = [modelo(*obtener_lote(tokens, TAMANO_LOTE, CONTEXTO, dispositivo))[1].item()
                    for _ in range(LOTES_EVALUACION)]
        resultado[nombre] = sum(perdidas) / len(perdidas)
    modelo.train()
    return resultado


def medir_velocidad(train, V, dispositivo, pasos=30):
    """Cuántos pasos de entrenamiento por segundo logra cada dispositivo."""
    modelo = ModeloBigramas(V).to(dispositivo)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=TASA_APRENDIZAJE)
    for k in range(pasos + 5):
        if k == 5:  # los primeros pasos son de "calentamiento" y no se cuentan
            if dispositivo == "cuda":
                torch.cuda.synchronize()
            inicio = time.time()
        _, perdida = modelo(*obtener_lote(train, TAMANO_LOTE, CONTEXTO, dispositivo))
        optimizador.zero_grad()
        perdida.backward()
        optimizador.step()
    if dispositivo == "cuda":
        torch.cuda.synchronize()
    return pasos / (time.time() - inicio)


def main() -> None:
    bpe = TokenizadorBPE.cargar(DATA / "tokenizador_bpe.json")
    V = len(bpe)
    train, val = cargar_tokens("train"), cargar_tokens("val")
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

    # --- 1. El modelo -----------------------------------------------------------
    modelo = ModeloBigramas(V).to(dispositivo)
    n_parametros = sum(p.numel() for p in modelo.parameters())
    print(f"Parámetros del modelo: {n_parametros:,}")

    # --- 2. CPU contra GPU ----------------------------------------------------------
    if dispositivo == "cuda":
        cpu = medir_velocidad(train, V, "cpu")
        gpu = medir_velocidad(train, V, "cuda")
        print(f"Velocidad: CPU {cpu:.1f} pasos/s, GPU {gpu:.1f} pasos/s -> la GPU es {gpu / cpu:.0f} veces más rápida")

    # --- 3. Entrenamiento ---------------------------------------------------------
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=TASA_APRENDIZAJE)
    programa = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=PASOS, eta_min=TASA_APRENDIZAJE / 50)
    historia = {"paso": [], "train": [], "val": []}
    inicio = time.time()
    for paso in range(PASOS + 1):
        if paso % EVALUAR_CADA == 0:
            p = evaluar(modelo, train, val, dispositivo)
            historia["paso"].append(paso)
            historia["train"].append(p["train"])
            historia["val"].append(p["val"])
            print(f"paso {paso:5} | pérdida train {p['train']:.3f} | val {p['val']:.3f} | {time.time() - inicio:5.1f} s")
        if paso == PASOS:
            break

        x, y = obtener_lote(train, TAMANO_LOTE, CONTEXTO, dispositivo)  # 1. lote
        _, perdida = modelo(x, y)                                     # 2. predicción y pérdida
        optimizador.zero_grad()                                       #    (borrar gradientes del paso anterior)
        perdida.backward()                                            # 3. gradiente
        optimizador.step()                                            # 4. paso del optimizador
        programa.step()                                               #    (bajar la tasa de aprendizaje)

    tokens_vistos = PASOS * TAMANO_LOTE * CONTEXTO
    print(f"\nTokens vistos: {tokens_vistos:,} ({tokens_vistos / len(train):.1f} veces el corpus de entrenamiento)")

    # --- 4. Comparar con el conteo y dibujar la curva -------------------------------
    conteo_train, conteo_val = np.load(DATA / "bigramas_conteo_perdidas.npy")
    final = historia["val"][-1]
    print(f"\nPérdida de validación: red {final:.3f} (perplejidad {math.exp(final):.0f}) "
          f"| conteo {conteo_val:.3f} (perplejidad {math.exp(conteo_val):.0f})")

    plt.figure(figsize=(8, 4.5))
    plt.plot(historia["paso"], historia["train"], label="Entrenamiento", color="#1f5f8b", linewidth=2)
    plt.plot(historia["paso"], historia["val"], label="Validación", color="#e07b39", linewidth=2)
    plt.axhline(conteo_val, color="#555555", linestyle="--", linewidth=1, label="Conteo (validación)")
    plt.axhline(math.log(V), color="#aaaaaa", linestyle=":", linewidth=1, label="Al azar")
    plt.xlabel("Paso de entrenamiento")
    plt.ylabel("Pérdida (menor es mejor)")
    plt.title("Modelo de bigramas: curva de aprendizaje")
    plt.legend(frameon=False)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(DOCS / "curva_bigramas.png", dpi=120)
    print(f"Curva guardada en docs/curva_bigramas.png")

    # --- 5. Generar texto -------------------------------------------------------
    inicio_texto = torch.tensor([bpe.codificar("Era")], device=dispositivo)
    salida = modelo.generar(inicio_texto, 120)
    print("\nTexto generado:\n")
    print(bpe.decodificar(salida[0].tolist()))


if __name__ == "__main__":
    main()
