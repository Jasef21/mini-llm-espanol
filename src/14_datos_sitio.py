"""
Etapa 9: reúne los datos reales del proyecto para el sitio web (web/).

El sitio no ejecuta el modelo. Todo lo que muestra (cifras, curvas, tokens,
probabilidades, atención) se calcula aquí una sola vez y se guarda en
web/datos.js. Así el sitio funciona en cualquier navegador sin servidor.

Necesita los archivos de data/ de las etapas 1 a 6.

Uso
    .venv\\Scripts\\python.exe src\\14_datos_sitio.py
"""

import csv
import importlib
import json
import math
import re
import sys

import numpy as np
import torch

from datos import DATA, cargar_tokens
from modelo import Configuracion, MiniGPT
from tokenizador import TokenizadorBPE, TokenizadorCaracteres

sys.stdout.reconfigure(encoding="utf-8")
WEB = DATA.parent / "web"
limpieza = importlib.import_module("02_limpiar")


def leer_json(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


def r3(x):
    return round(float(x), 3)


# --- Etapa 1: datos ------------------------------------------------------------

def etapa1():
    est = leer_json(DATA / "estadisticas.json")
    indice = list(csv.DictReader(open(DATA / "raw" / "indice.csv", encoding="utf-8")))

    # Ejemplo de limpieza: un párrafo real que tenga diálogo con "--" y la
    # preposición antigua "á", partido en varias líneas como en el original.
    ejemplo = None
    for libro in indice:
        crudo = (DATA / "raw" / f"{libro['id']}.txt").read_text(encoding="utf-8")
        cuerpo = limpieza.recortar_gutenberg(crudo)
        for bloque in re.split(r"\n\s*\n", cuerpo):
            lineas = bloque.strip().split("\n")
            if ("--" in bloque and re.search(r"(?<!\w)á(?!\w)", bloque) and 3 <= len(lineas) <= 6
                    and 180 <= len(bloque) <= 420 and "[" not in bloque and "_" not in bloque):
                limpio = limpieza.filtrar_parrafos(limpieza.a_parrafos(limpieza.limpiar_marcas(bloque)))
                if limpio:
                    # Versión marcada: cada «á» antigua se reemplaza por un símbolo que la
                    # limpieza no toca, para que el sitio resalte dónde quedó la «a».
                    marcado = re.sub(r"(?<![a-záéíóúñ])á(?![a-záéíóúñ])", "", bloque, flags=re.IGNORECASE)
                    marcado = limpieza.filtrar_parrafos(limpieza.a_parrafos(limpieza.limpiar_marcas(marcado)))[0]
                    ejemplo = {"autor": libro["autor"], "titulo": libro["titulo"], "antes": bloque.strip(),
                               "despues": limpio[0], "despues_marcado": marcado}
                    break
        if ejemplo:
            break

    # Tamaño antes y después de limpiar, sumando todos los libros.
    antes = sum(len((DATA / "raw" / f"{l['id']}.txt").read_text(encoding="utf-8")) for l in indice)
    despues = sum(len((DATA / "clean" / f"{l['id']}.txt").read_text(encoding="utf-8")) for l in indice)

    return {
        "libros": est["libros"], "caracteres": est["caracteres"], "palabras": est["palabras"],
        "palabras_distintas": est["palabras_distintas"], "caracteres_distintos": est["caracteres_distintos"],
        "train": est["caracteres_train"], "val": est["caracteres_val"],
        "por_autor": est["caracteres_por_autor"],
        "antes_limpieza": antes, "despues_limpieza": despues,
        "ejemplo_limpieza": ejemplo,
    }


# --- Etapa 2: tokenizador --------------------------------------------------------

def animacion_bpe(bpe, palabra):
    """Estados de una palabra mientras se aplican las uniones, en el orden aprendido."""
    simbolos = list(palabra)
    estados = [{"piezas": simbolos[:], "union": None}]
    while len(simbolos) > 1:
        candidatos = [(bpe.rango.get(p, 1 << 30), k) for k, p in enumerate(zip(simbolos, simbolos[1:]))]
        rango, k = min(candidatos)
        if rango == 1 << 30:
            break
        simbolos[k:k + 2] = [simbolos[k] + simbolos[k + 1]]
        estados.append({"piezas": simbolos[:], "union": rango + 1})
    return estados


def etapa2(bpe):
    train = (DATA / "train.txt").read_text(encoding="utf-8")
    car = TokenizadorCaracteres(train)
    frases = [
        "—¿Qué dices, Fortunata?",
        "La Regenta miró por la ventana.",
        "Era una noche oscura y tempestuosa.",
        "El modelo aprende a predecir el siguiente token.",
        "Inmediatamente comprendió la situación.",
    ]
    ejemplos = []
    for f in frases:
        ejemplos.append({"texto": f, "caracteres": list(f),
                         "bpe": bpe.trocear(f), "ids": bpe.codificar(f)})
    palabras = [" inteligencia", " inmediatamente", " Fortunata", " desorden"]
    return {
        "vocab_caracteres": len(car), "vocab_bpe": len(bpe),
        "tokens_train": int(len(cargar_tokens("train"))), "tokens_val": int(len(cargar_tokens("val"))),
        "tokens_por_palabra_caracteres": 5.80, "tokens_por_palabra_bpe": 1.71,
        "ejemplos": ejemplos,
        "primeras_uniones": ["".join(u) for u in bpe.uniones[:12]],
        "ultimas_uniones": ["".join(u) for u in bpe.uniones[-8:]],
        "animaciones": {p: animacion_bpe(bpe, p) for p in palabras},
    }


# --- Etapa 3: bigramas ------------------------------------------------------------

def etapa3(bpe):
    tokens = cargar_tokens("train").numpy()
    previos, siguientes = tokens[:-1], tokens[1:]
    tablas = {}
    for anterior in [" de", " la", "¿", " dijo"]:
        i = bpe.a_id[anterior]
        conteo = np.bincount(siguientes[previos == i], minlength=len(bpe))
        total = conteo.sum()
        top = np.argsort(-conteo)[:8]
        tablas[anterior] = {"total": int(total),
                            "siguientes": [[bpe.vocabulario[t], r3(conteo[t] / total)] for t in top]}
    return {
        "perdida_azar": r3(math.log(4096)), "perdida_conteo": 4.633, "perdida_red": 4.657,
        "perplejidad_conteo": 103, "perplejidad_red": 105,
        "pares_posibles": 4096 * 4096, "pares_vistos": int(np.unique(previos.astype(np.int64) * 4096 + siguientes).size),
        "tablas": tablas,
        "texto": ("Era noche han repuesto. Y yo mismo viento áunos erransis. «có y el alma los tiempos beroso "
                  "al la tierra desconocern, donde está la pensión; ese hombre más allá! ¿No se desbas, ¿Era ya "
                  "que podía volver a labio."),
    }


# --- Etapa 4: Transformer -----------------------------------------------------------

def cargar_modelo(dispositivo):
    punto = torch.load(DATA / "modelos" / "g6" / "mejor.pt", map_location=dispositivo, weights_only=False)
    modelo = MiniGPT(Configuracion(**punto["configuracion"])).to(dispositivo)
    modelo.load_state_dict(punto["modelo"])
    return modelo.eval()


def etapa4(bpe, modelo, dispositivo):
    exp = leer_json(DATA / "experimentos_etapa4.json")
    variantes = []
    for nombre, r in exp.items():
        variantes.append({"nombre": nombre, "parametros": r["parametros"], "val": r3(r["val"]),
                          "perplejidad": round(math.exp(r["val"])), "segundos": round(r["segundos"])})

    # Mapa de atención real del modelo final para una frase.
    frase = "La señora entró en la casa y, al ver el desorden, ella"
    ids = torch.tensor([bpe.codificar(frase)], device=dispositivo)
    trozos = [bpe.vocabulario[i] for i in ids[0].tolist()]
    with torch.no_grad():
        modelo(ids, guardar_pesos=True)
    capas = []
    for bloque in modelo.bloques:
        pesos = bloque.mezcla.ultimos_pesos[0]  # (cabezas, T, T)
        capas.append([[[r3(v) for v in fila] for fila in cabeza.tolist()] for cabeza in pesos])
    objetivo = trozos.index(" señora")
    mejor = max(((capas[c][h][-1][objetivo], c, h) for c in range(len(capas)) for h in range(len(capas[c]))))
    return {"variantes": variantes, "atencion": {"frase": frase, "tokens": trozos, "capas": capas,
                                                "mejor": {"valor": mejor[0], "capa": mejor[1], "cabeza": mejor[2]}}}


# --- Etapa 5: entrenamiento ------------------------------------------------------------

def etapa5():
    salida = {}
    for nombre in ["e1", "g6"]:
        r = leer_json(DATA / "modelos" / nombre / "registro.json")
        velocidad = [v for v in r["tokens_por_segundo"] if v > 0]
        salida[nombre] = {
            "paso": r["paso"], "train": [r3(x) for x in r["train"]], "val": [r3(x) for x in r["val"]],
            "mejor_paso": r["mejor_paso"], "mejor_val": r3(r["mejor_val"]),
            "parametros": r["parametros"], "memoria_gb": round(r["memoria_gb"], 2),
            "tokens_por_segundo": round(sum(velocidad) / len(velocidad)),
            "muestras": r["muestras"] if nombre == "g6" else None,
        }
    salida["minutos"] = {"e1": 6, "g6": 19}
    return salida


# --- Etapa 6: generación -------------------------------------------------------------

def etapa6(bpe, modelo, dispositivo):
    e6 = leer_json(DATA / "etapa6.json")
    inicio = e6["probabilidades"]["inicio"]
    ids = torch.tensor([bpe.codificar(inicio)], device=dispositivo)
    with torch.no_grad():
        logits = modelo(ids)[0][0, -1].float().cpu()
    top = torch.topk(logits, 12).indices.tolist()
    return {
        "inicio": inicio,
        "logits": [round(float(x), 3) for x in logits.tolist()],
        "top": [[i, bpe.vocabulario[i]] for i in top],
        "codiciosa": e6["codiciosa"], "temperaturas": e6["temperaturas"], "filtros": e6["filtros"],
        "memorizacion": e6["memorizacion"], "pregunta": e6["pregunta"], "cache": e6["cache"],
    }


def main() -> None:
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    bpe = TokenizadorBPE.cargar(DATA / "tokenizador_bpe.json")
    modelo = cargar_modelo(dispositivo)
    # Portada: un texto real del modelo (etapa 6, temperatura 0,7) partido en tokens.
    # Se corta en el último punto para no terminar a mitad de frase.
    portada = bpe.trocear(leer_json(DATA / "etapa6.json")["temperaturas"]["0.7"])
    ultimo_punto = max(i for i, t in enumerate(portada) if t.endswith("."))
    datos = {
        "portada": {"tokens": portada[:ultimo_punto + 1], "parametros": modelo.n_parametros()},
        "etapa1": etapa1(),
        "etapa2": etapa2(bpe),
        "etapa3": etapa3(bpe),
        "etapa4": etapa4(bpe, modelo, dispositivo),
        "etapa5": etapa5(),
        "etapa6": etapa6(bpe, modelo, dispositivo),
        "etapa8": {"pt_mb": 147.9, "safetensors_mb": 49.3, "cpu_segundos_200": 1.6},
    }
    WEB.mkdir(exist_ok=True)
    texto = json.dumps(datos, ensure_ascii=False, separators=(",", ":"))
    (WEB / "datos.js").write_text("// Generado por src/14_datos_sitio.py. No editar a mano.\n"
                                  f"window.DATOS = {texto};\n", encoding="utf-8")
    print(f"web/datos.js: {len(texto) / 1024:.0f} KB")
    e1 = datos["etapa1"]
    print("Ejemplo de limpieza:", e1["ejemplo_limpieza"]["titulo"] if e1["ejemplo_limpieza"] else "no encontrado")
    print(f"Limpieza: {e1['antes_limpieza']:,} -> {e1['despues_limpieza']:,} caracteres")
    print("Atención más alta a ' señora':", datos["etapa4"]["atencion"]["mejor"])
    print("Bigramas:", {k: v["siguientes"][:3] for k, v in datos["etapa3"]["tablas"].items()})


if __name__ == "__main__":
    main()
