"""
Etapa 4: armar el Transformer pieza por pieza y medir cuánto aporta cada una.

Qué hace
    Entrena 7 variantes del modelo, cada una con una pieza más que la anterior,
    con exactamente las mismas condiciones (mismos pasos, lotes y semilla).
    Al final muestra una tabla comparativa, dibuja las curvas, muestra a qué
    palabras "mira" la atención y genera texto con el modelo completo.

    A. Solo embeddings de token (equivale al modelo de bigramas)
    B. + posición + promedio de los tokens anteriores (1 capa)
    C. Promedio reemplazado por atención de 1 cabeza
    D. Atención de 6 cabezas
    E. 1 bloque completo: + MLP + normalización
    F. 6 bloques SIN conexiones residuales ni normalización
    G. 6 bloques completos (el modelo final)

    Son entrenamientos cortos para comparar. El entrenamiento serio es la etapa 5.

Uso
    .venv\\Scripts\\python.exe src\\08_transformer_paso_a_paso.py
"""

import json
import math
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from datos import DATA, cargar_tokens, obtener_lote
from modelo import Configuracion, MiniGPT
from tokenizador import TokenizadorBPE

sys.stdout.reconfigure(encoding="utf-8")
DOCS = DATA.parent / "docs"
DISPOSITIVO = "cuda"

# --- Hiperparámetros comunes a todos los experimentos ------------------------
TAMANO_LOTE = 32
CONTEXTO = 256
PASOS = 1500
TASA_MAX = 1e-3          # tasa de aprendizaje máxima
CALENTAMIENTO = 100      # pasos iniciales en los que la tasa sube de 0 a TASA_MAX
EVALUAR_CADA = 250
LOTES_EVALUACION = 20

VARIANTES = {
    "A. Solo embeddings (≈ bigramas)":
        dict(n_capas=0, usar_posicion=False, usar_norma=False),
    "B. + posición + promedio":
        dict(n_capas=1, mezcla="promedio", usar_mlp=False, usar_norma=False),
    "C. Atención, 1 cabeza":
        dict(n_capas=1, n_cabezas=1, usar_mlp=False, usar_norma=False),
    "D. Atención, 6 cabezas":
        dict(n_capas=1, n_cabezas=6, usar_mlp=False, usar_norma=False),
    "E. 1 bloque completo (+ MLP + norma)":
        dict(n_capas=1),
    "F. 6 bloques sin residual ni norma":
        dict(n_capas=6, usar_residual=False, usar_norma=False),
    "G. 6 bloques completos":
        dict(n_capas=6),
}


def tasa_aprendizaje(paso: int) -> float:
    """Sube en línea recta durante el calentamiento y luego baja en curva coseno hasta el 10 %."""
    if paso < CALENTAMIENTO:
        return TASA_MAX * (paso + 1) / CALENTAMIENTO
    avance = (paso - CALENTAMIENTO) / (PASOS - CALENTAMIENTO)
    return TASA_MAX * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * avance)))


@torch.no_grad()
def evaluar(modelo, tokens):
    modelo.eval()
    perdidas = []
    for _ in range(LOTES_EVALUACION):
        x, y = obtener_lote(tokens, TAMANO_LOTE, CONTEXTO, DISPOSITIVO)
        with torch.autocast(DISPOSITIVO, dtype=torch.bfloat16):
            perdidas.append(modelo(x, y)[1].item())
    modelo.train()
    return sum(perdidas) / len(perdidas)


def entrenar(nombre, ajustes, train, val):
    torch.manual_seed(1337)  # misma semilla: mismos lotes y mismo punto de partida para todos
    cfg = Configuracion(contexto=CONTEXTO, **ajustes)
    modelo = MiniGPT(cfg).to(DISPOSITIVO)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=TASA_MAX, weight_decay=0.1)
    historia = {"paso": [], "val": []}
    print(f"\n{nombre}  ({modelo.n_parametros():,} parámetros)")

    inicio = time.time()
    for paso in range(PASOS + 1):
        if paso % EVALUAR_CADA == 0:
            historia["paso"].append(paso)
            historia["val"].append(evaluar(modelo, val))
            print(f"   paso {paso:5} | val {historia['val'][-1]:.3f} | {time.time() - inicio:5.0f} s")
        if paso == PASOS:
            break
        for grupo in optimizador.param_groups:
            grupo["lr"] = tasa_aprendizaje(paso)
        x, y = obtener_lote(train, TAMANO_LOTE, CONTEXTO, DISPOSITIVO)
        # Precisión mixta (bfloat16): la GPU hace las cuentas con números de 16 bits,
        # que es más rápido y usa menos memoria, sin perder calidad apreciable.
        with torch.autocast(DISPOSITIVO, dtype=torch.bfloat16):
            _, perdida = modelo(x, y)
        optimizador.zero_grad(set_to_none=True)
        perdida.backward()
        # Recorte del gradiente: si en un paso el gradiente sale enorme, se achica.
        # Evita que un lote raro "patee" el modelo lejos de lo aprendido.
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        optimizador.step()

    resultado = {
        "parametros": modelo.n_parametros(),
        "train": evaluar(modelo, train),
        "val": historia["val"][-1],
        "segundos": time.time() - inicio,
        "historia": historia,
    }
    return modelo, resultado


def mostrar_atencion(modelo, bpe):
    """A qué tokens anteriores mira cada cabeza de la última capa, desde el último token."""
    frase = "La señora entró en la casa y, al ver el desorden, ella"
    ids = torch.tensor([bpe.codificar(frase)], device=DISPOSITIVO)
    trozos = [bpe.vocabulario[i] for i in ids[0].tolist()]
    modelo.eval()
    with torch.no_grad():
        modelo(ids, guardar_pesos=True)
    pesos = modelo.bloques[-1].mezcla.ultimos_pesos[0, :, -1, :]  # (cabezas, T): fila del último token
    print(f"\nFrase: {frase}")
    print(f"Tokens: {' | '.join(trozos)}")
    print(f"A qué mira el último token ({trozos[-1]!r}) en la última capa, por cabeza (3 más fuertes):")
    for h, fila in enumerate(pesos):
        top = torch.topk(fila, 3)
        detalle = ", ".join(f"{trozos[i]!r} {p:.0%}" for p, i in zip(top.values.tolist(), top.indices.tolist()))
        print(f"   cabeza {h + 1}: {detalle}")


def main() -> None:
    bpe = TokenizadorBPE.cargar(DATA / "tokenizador_bpe.json")
    train, val = cargar_tokens("train"), cargar_tokens("val")
    print(f"Cada experimento: {PASOS} pasos x {TAMANO_LOTE} trozos x {CONTEXTO} tokens = "
          f"{PASOS * TAMANO_LOTE * CONTEXTO / len(train):.1f} veces el corpus de entrenamiento")

    resultados, modelo_final = {}, None
    for nombre, ajustes in VARIANTES.items():
        modelo, resultados[nombre] = entrenar(nombre, ajustes, train, val)
        if nombre.startswith("G"):
            modelo_final = modelo
        else:
            del modelo
            torch.cuda.empty_cache()

    # --- Tabla ---------------------------------------------------------------
    print(f"\n{'Variante':40}{'parámetros':>13}{'train':>8}{'val':>8}{'perplej.':>10}{'tiempo':>9}")
    for nombre, r in resultados.items():
        print(f"{nombre:40}{r['parametros']:>13,}{r['train']:>8.3f}{r['val']:>8.3f}"
              f"{math.exp(r['val']):>10.0f}{r['segundos']:>8.0f}s")
    (DATA / "experimentos_etapa4.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")

    # --- Curvas --------------------------------------------------------------
    plt.figure(figsize=(9, 5))
    colores = ["#9e9e9e", "#c49a6c", "#7fb3d5", "#2e86c1", "#1b4f72", "#c0392b", "#27ae60"]
    for (nombre, r), color in zip(resultados.items(), colores):
        h = r["historia"]
        plt.plot(h["paso"][1:], h["val"][1:], label=nombre, color=color, linewidth=2)
    plt.xlabel("Paso de entrenamiento")
    plt.ylabel("Pérdida en validación (menor es mejor)")
    plt.title("Transformer pieza por pieza: lo que aporta cada una")
    plt.legend(frameon=False, fontsize=9)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(DOCS / "curva_transformer_piezas.png", dpi=120)
    print("\nCurvas guardadas en docs/curva_transformer_piezas.png")

    # --- Atención y texto del modelo completo ------------------------------------
    mostrar_atencion(modelo_final, bpe)
    torch.manual_seed(42)
    inicio = torch.tensor([bpe.codificar("Era")], device=DISPOSITIVO)
    with torch.autocast(DISPOSITIVO, dtype=torch.bfloat16):
        salida = modelo_final.generar(inicio, 150)
    print("\nTexto generado por G (6 bloques completos):\n")
    print(bpe.decodificar(salida[0].tolist()))


if __name__ == "__main__":
    main()
