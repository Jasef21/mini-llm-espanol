"""
Etapa 6: cómo se elige cada token al generar texto.

Qué hace (con el mejor modelo de 6 bloques de la etapa 5)
    1. Muestra las probabilidades del siguiente token y cómo las cambia la temperatura.
    2. Genera con decodificación codiciosa (siempre el más probable).
    3. Genera el mismo inicio con distintas temperaturas.
    4. Compara muestreo puro, top-k y top-p.
    5. Mide si el modelo copia fragmentos textuales del corpus.
    6. Prueba un formato de pregunta y respuesta (modelo base frente a asistente).
    7. Mide cuánto acelera la caché KV.
    Guarda las cifras en data/etapa6.json y el gráfico en docs/probabilidades_temperatura.png.

Uso
    .venv\\Scripts\\python.exe src\\11_generacion.py
"""

import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from datos import DATA, cargar_tokens
from modelo import Configuracion, MiniGPT
from tokenizador import TokenizadorBPE

sys.stdout.reconfigure(encoding="utf-8")
DOCS = DATA.parent / "docs"
resultados = {}


def cargar_modelo():
    punto = torch.load(DATA / "modelos" / "g6" / "mejor.pt", map_location="cuda", weights_only=False)
    modelo = MiniGPT(Configuracion(**punto["configuracion"])).cuda()
    modelo.load_state_dict(punto["modelo"])
    return modelo.eval()


def generar(modelo, bpe, texto, cantidad, semilla=7, **opciones):
    torch.manual_seed(semilla)
    ids = torch.tensor([bpe.codificar(texto)], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        salida = modelo.generar(ids, cantidad, **opciones)
    return bpe.decodificar(salida[0].tolist())


def titulo(texto):
    print(f"\n{'=' * 78}\n{texto}\n{'=' * 78}")


def main() -> None:
    bpe = TokenizadorBPE.cargar(DATA / "tokenizador_bpe.json")
    modelo = cargar_modelo()

    # --- 1. Probabilidades y temperatura ---------------------------------------
    titulo("1. Probabilidades del siguiente token")
    inicio = "Era una noche oscura y"
    ids = torch.tensor([bpe.codificar(inicio)], device="cuda")
    with torch.no_grad():
        logits = modelo(ids)[0][0, -1].float()
    temperaturas = [0.5, 1.0, 1.5]
    top = torch.topk(F.softmax(logits, -1), 10).indices
    etiquetas = [repr(bpe.vocabulario[i])[1:-1] for i in top.tolist()]
    print(f"Inicio: {inicio!r}")
    tabla = {}
    for t in temperaturas:
        p = F.softmax(logits / t, -1)
        tabla[t] = p[top].tolist()
        print(f"   temperatura {t}: top 10 suman {p[top].sum():.0%} | " +
              ", ".join(f"{e!r} {v:.1%}" for e, v in zip(etiquetas[:5], tabla[t][:5])))
    resultados["probabilidades"] = {"inicio": inicio, "tokens": etiquetas,
                                    "por_temperatura": {str(t): v for t, v in tabla.items()}}

    fig, eje = plt.subplots(figsize=(10, 4.8))
    ancho = 0.27
    colores = {0.5: "#1b4f72", 1.0: "#2e86c1", 1.5: "#aed6f1"}
    for k, t in enumerate(temperaturas):
        eje.bar(np.arange(10) + (k - 1) * ancho, [v * 100 for v in tabla[t]], ancho,
                label=f"temperatura {t}", color=colores[t])
    eje.set_xticks(np.arange(10), [e.replace(" ", "·") for e in etiquetas], rotation=0)
    eje.set_ylabel("Probabilidad (%)")
    eje.set_title(f"Siguiente token después de «{inicio}» (· = espacio)")
    eje.legend(frameon=False)
    eje.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(DOCS / "probabilidades_temperatura.png", dpi=120)

    # --- 2. Codiciosa --------------------------------------------------------------
    titulo("2. Decodificación codiciosa (siempre el más probable)")
    texto = generar(modelo, bpe, "Era una noche", 150, temperatura=0)
    print(texto)
    resultados["codiciosa"] = texto

    # --- 3. Temperaturas -----------------------------------------------------------
    titulo("3. Mismo inicio, distintas temperaturas (misma semilla)")
    resultados["temperaturas"] = {}
    for t in [0.3, 0.7, 1.0, 1.5]:
        texto = generar(modelo, bpe, "Era una noche", 70, temperatura=t)
        resultados["temperaturas"][str(t)] = texto
        print(f"\n[temperatura {t}]\n{texto}")

    # --- 4. Top-k y top-p ------------------------------------------------------------
    titulo("4. Muestreo puro, top-k y top-p (temperatura 1,0, misma semilla)")
    resultados["filtros"] = {}
    for nombre, opciones in [("puro", {}), ("top-k 50", {"top_k": 50}), ("top-p 0,9", {"top_p": 0.9})]:
        texto = generar(modelo, bpe, "Don Fermín se acercó a la ventana", 70, semilla=3, temperatura=1.0, **opciones)
        resultados["filtros"][nombre] = texto
        print(f"\n[{nombre}]\n{texto}")

    # --- 5. ¿Copia el corpus? -------------------------------------------------------
    titulo("5. ¿El modelo copia fragmentos del corpus?")
    N = 8  # se buscan secuencias de 8 tokens (unas 5 palabras) idénticas al corpus
    train = cargar_tokens("train").numpy().astype(np.uint64)

    def huellas(t):
        # Una "huella" numérica por cada secuencia de N tokens seguidos.
        h = np.zeros(len(t) - N + 1, dtype=np.uint64)
        for j in range(N):
            h = h * np.uint64(4099) + t[j:len(t) - N + 1 + j]
        return h

    corpus = np.unique(huellas(train))

    def analizar(tokens):
        presentes = np.isin(huellas(np.array(tokens, dtype=np.uint64)), corpus, assume_unique=False)
        # Tramo copiado más largo: secuencias de N seguidas presentes en el corpus.
        mas_largo, actual, fin = 0, 0, 0
        for k, si in enumerate(presentes):
            actual = actual + 1 if si else 0
            if actual > mas_largo:
                mas_largo, fin = actual, k
        largo_tokens = mas_largo + N - 1 if mas_largo else 0
        return presentes.mean(), largo_tokens, tokens[fin - mas_largo + 1: fin + N] if mas_largo else []

    muestras, porcentajes, largos = 20, [], []
    peor = (0, [])
    for s in range(muestras):
        torch.manual_seed(100 + s)
        ids = torch.tensor([bpe.codificar("Era")], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            salida = modelo.generar(ids, 200, temperatura=0.8, top_p=0.95)[0].tolist()
        pct, largo, tramo = analizar(salida)
        porcentajes.append(pct); largos.append(largo)
        if largo > peor[0]:
            peor = (largo, tramo)
    val = cargar_tokens("val").numpy()
    pct_val = np.mean([analizar(val[i:i + 200].tolist())[0] for i in range(0, 200 * 50, 200)])
    print(f"Texto generado ({muestras} muestras de 200 tokens): {np.mean(porcentajes):.1%} de las secuencias de {N} tokens "
          f"aparecen tal cual en el corpus")
    print(f"Referencia, texto real de validación (nunca visto): {pct_val:.1%}")
    print(f"Tramo copiado más largo: {peor[0]} tokens -> {bpe.decodificar(peor[1])!r}")
    print(f"Tramo más largo por muestra: {sorted(largos)}")
    resultados["memorizacion"] = {"pct_generado": float(np.mean(porcentajes)), "pct_validacion": float(pct_val),
                                  "tramo_mas_largo_tokens": int(peor[0]), "tramo_mas_largo": bpe.decodificar(peor[1]),
                                  "largos_por_muestra": [int(x) for x in largos]}

    # --- 6. Modelo base frente a asistente -------------------------------------------
    titulo("6. Pregunta y respuesta")
    pregunta = "Pregunta: ¿Cuál es la capital de España?\n\nRespuesta:"
    resultados["pregunta"] = {}
    for s in [1, 2]:
        texto = generar(modelo, bpe, pregunta, 60, semilla=s, temperatura=0.7, top_p=0.95)
        resultados["pregunta"][str(s)] = texto
        print(f"\n[intento {s}]\n{texto}")

    # --- 7. Caché KV ------------------------------------------------------------------
    titulo("7. Velocidad de generación con y sin caché KV")
    # Se generan 230 tokens (cabe en el contexto de 256, donde la caché se aprovecha
    # entera) y se toma el mejor de 3 intentos para reducir el ruido de la medición.
    # Se prueba con 1 texto y con 32 textos a la vez.
    resultados["cache"] = {}
    cantidad = 230
    for lote in [1, 32]:
        ids = torch.randint(0, 4096, (lote, 10), device="cuda")
        velocidad = {}
        for usar in [False, True]:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                modelo.generar(ids, 30, usar_cache=usar)  # calentamiento
                tiempos = []
                for _ in range(3):
                    torch.cuda.synchronize(); t0 = time.time()
                    modelo.generar(ids, cantidad, usar_cache=usar)
                    torch.cuda.synchronize(); tiempos.append(time.time() - t0)
            velocidad[usar] = cantidad * lote / min(tiempos)
        resultados["cache"][str(lote)] = {"sin": velocidad[False], "con": velocidad[True]}
        print(f"{lote:2} texto(s) a la vez: sin caché {velocidad[False]:6.0f} tokens/s | "
              f"con caché {velocidad[True]:6.0f} tokens/s -> {velocidad[True] / velocidad[False]:.1f} veces")

    (DATA / "etapa6.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nGráfico guardado en docs/probabilidades_temperatura.png")


if __name__ == "__main__":
    main()
