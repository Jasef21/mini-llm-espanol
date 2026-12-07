"""
Etapa 5: análisis de los entrenamientos largos.

Qué hace
    1. Compara los modelos de 1 y 6 bloques: mejor pérdida, en qué paso, sobreajuste.
    2. Dibuja las curvas de entrenamiento y validación con el mejor punto marcado.
    3. Muestra cómo evolucionó el texto del modelo de 6 bloques durante el entrenamiento.
    4. Revisa a qué mira la atención en la frase de prueba de la etapa 4.
    5. Estima cuántas operaciones hizo la GPU y lo compara con un modelo grande.

Uso
    .venv\\Scripts\\python.exe src\\10_analizar_entrenamiento.py
"""

import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from datos import DATA
from modelo import Configuracion, MiniGPT
from tokenizador import TokenizadorBPE

sys.stdout.reconfigure(encoding="utf-8")
DOCS = DATA.parent / "docs"
MODELOS = {"e1": "1 bloque (3,4 M parámetros)", "g6": "6 bloques (12,3 M parámetros)"}
TOKENS_TRAIN = 9_078_302


def cargar_modelo(nombre):
    punto = torch.load(DATA / "modelos" / nombre / "mejor.pt", map_location="cuda", weights_only=False)
    modelo = MiniGPT(Configuracion(**punto["configuracion"])).cuda()
    modelo.load_state_dict(punto["modelo"])
    return modelo.eval()


def main() -> None:
    registros = {n: json.loads((DATA / "modelos" / n / "registro.json").read_text(encoding="utf-8")) for n in MODELOS}
    tokens_por_paso = registros["g6"]["hiperparametros"]["TAMANO_LOTE"] * registros["g6"]["hiperparametros"]["CONTEXTO"]

    # --- 1. Tabla --------------------------------------------------------------
    print(f"{'Modelo':32}{'mejor val':>10}{'perplej.':>10}{'en paso':>9}{'pasadas':>9}{'val final':>11}{'train final':>13}")
    for n, r in registros.items():
        i = r["paso"].index(r["mejor_paso"])
        print(f"{MODELOS[n]:32}{r['mejor_val']:>10.3f}{math.exp(r['mejor_val']):>10.0f}{r['mejor_paso']:>9,}"
              f"{r['mejor_paso'] * tokens_por_paso / TOKENS_TRAIN:>9.1f}{r['val'][-1]:>11.3f}{r['train'][-1]:>13.3f}")
    for n, r in registros.items():
        velocidad = [v for v in r["tokens_por_segundo"] if v > 0]
        print(f"{MODELOS[n]}: {sum(velocidad) / len(velocidad) / 1000:.0f} mil tokens/s, memoria máxima {r['memoria_gb']:.2f} GB")

    # --- 2. Curvas -------------------------------------------------------------
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for eje, (n, r) in zip(ejes, registros.items()):
        pasadas = [p * tokens_por_paso / TOKENS_TRAIN for p in r["paso"]]
        eje.plot(pasadas[1:], r["train"][1:], label="Entrenamiento", color="#1f5f8b", linewidth=2)
        eje.plot(pasadas[1:], r["val"][1:], label="Validación", color="#e07b39", linewidth=2)
        mejor_x = r["mejor_paso"] * tokens_por_paso / TOKENS_TRAIN
        eje.scatter([mejor_x], [r["mejor_val"]], color="#c0392b", zorder=5, s=40)
        eje.annotate(f"mejor: {r['mejor_val']:.3f}", (mejor_x, r["mejor_val"]),
                     textcoords="offset points", xytext=(0, -18), ha="center", fontsize=9, color="#c0392b")
        eje.set_title(MODELOS[n])
        eje.set_xlabel("Pasadas por el corpus de entrenamiento (épocas)")
        eje.grid(alpha=0.2)
    ejes[0].set_ylabel("Pérdida (menor es mejor)")
    ejes[0].legend(frameon=False)
    fig.suptitle("Entrenamiento largo: 10 000 pasos")
    fig.tight_layout()
    fig.savefig(DOCS / "curva_entrenamiento.png", dpi=120)
    print("\nCurvas guardadas en docs/curva_entrenamiento.png")

    # --- 3. Evolución del texto -------------------------------------------------
    print("\nEvolución del texto del modelo de 6 bloques (misma semilla en cada muestra):")
    for paso, texto in registros["g6"]["muestras"].items():
        print(f"\n[paso {int(paso):,}]\n{texto}")

    # --- 4. Atención -------------------------------------------------------------
    bpe = TokenizadorBPE.cargar(DATA / "tokenizador_bpe.json")
    modelo = cargar_modelo("g6")
    frase = "La señora entró en la casa y, al ver el desorden, ella"
    ids = torch.tensor([bpe.codificar(frase)], device="cuda")
    trozos = [bpe.vocabulario[i] for i in ids[0].tolist()]
    with torch.no_grad():
        modelo(ids, guardar_pesos=True)
    objetivo = trozos.index(" señora")
    print(f"\nAtención desde ' ella' hacia ' señora' (posición {objetivo}), por capa y cabeza:")
    mejor = (0, None, None)
    for c, bloque in enumerate(modelo.bloques):
        fila = bloque.mezcla.ultimos_pesos[0, :, -1, objetivo].tolist()
        print(f"   capa {c + 1}: " + "  ".join(f"{p:4.0%}" for p in fila))
        for h, p in enumerate(fila):
            if p > mejor[0]:
                mejor = (p, c, h)
    p, c, h = mejor
    pesos = modelo.bloques[c].mezcla.ultimos_pesos[0, h, -1]
    top = torch.topk(pesos, 4)
    detalle = ", ".join(f"{trozos[i]!r} {w:.0%}" for w, i in zip(top.values.tolist(), top.indices.tolist()))
    print(f"Cabeza que más mira a 'señora': capa {c + 1}, cabeza {h + 1} -> {detalle}")

    # --- 5. Cómputo --------------------------------------------------------------
    # Regla práctica: entrenar cuesta ~6 operaciones por parámetro por token.
    tokens = registros["g6"]["paso"][-1] * tokens_por_paso
    operaciones = 6 * registros["g6"]["parametros"] * tokens
    gpt3 = 3.14e23  # cifra publicada en el artículo de GPT-3 (2020)
    print(f"\nCómputo del modelo de 6 bloques: 6 x {registros['g6']['parametros']/1e6:.1f} M parámetros x "
          f"{tokens/1e6:.0f} M tokens = {operaciones:.1e} operaciones")
    print(f"GPT-3 usó ~{gpt3:.1e}: unas {gpt3 / operaciones:,.0f} veces más.")
    print(f"Tokens por parámetro: tenemos {TOKENS_TRAIN / registros['g6']['parametros']:.1f} "
          f"(la regla práctica sugiere ~20).")


if __name__ == "__main__":
    main()
