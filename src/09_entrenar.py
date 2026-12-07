"""
Etapa 5: entrenamiento largo del Transformer, con puntos de control.

Qué hace
    Entrena un modelo durante muchos pasos y, mientras tanto:
      - mide la pérdida en entrenamiento y validación cada EVALUAR_CADA pasos;
      - guarda "mejor.pt" cada vez que la validación mejora (parada temprana);
      - guarda "ultimo.pt" cada GUARDAR_CADA pasos, para poder retomar si se corta;
      - genera una frase de muestra en algunos pasos, para ver cómo evoluciona;
      - registra velocidad (tokens por segundo) y memoria de la GPU.
    Todo queda en data/modelos/<nombre>/.

Uso
    .venv\\Scripts\\python.exe src\\09_entrenar.py --nombre g6 --capas 6
    .venv\\Scripts\\python.exe src\\09_entrenar.py --nombre e1 --capas 1
    Para retomar un entrenamiento cortado, agregar --retomar.
"""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict

import torch

from datos import DATA, cargar_tokens, obtener_lote
from modelo import Configuracion, MiniGPT
from tokenizador import TokenizadorBPE

sys.stdout.reconfigure(encoding="utf-8")
DISPOSITIVO = "cuda"

# --- Hiperparámetros -----------------------------------------------------------
TAMANO_LOTE = 32
CONTEXTO = 256
PASOS = 10_000           # 10 000 x 32 x 256 = 82 millones de tokens (~9 pasadas por el corpus)
TASA_MAX = 1e-3
TASA_MIN = 1e-4
CALENTAMIENTO = 200
DROPOUT = 0.1            # 10 % de neuronas apagadas al azar en cada paso
DECAIMIENTO = 0.1        # decaimiento de pesos
EVALUAR_CADA = 250
LOTES_EVALUACION = 40
GUARDAR_CADA = 1000
PASOS_MUESTRA = {0, 100, 250, 500, 1000, 2000, 4000, 6000, 8000, 10_000}
INICIO_MUESTRA = "Era una noche"


def tasa_aprendizaje(paso: int) -> float:
    if paso < CALENTAMIENTO:
        return TASA_MAX * (paso + 1) / CALENTAMIENTO
    avance = min(1.0, (paso - CALENTAMIENTO) / (PASOS - CALENTAMIENTO))
    return TASA_MIN + (TASA_MAX - TASA_MIN) * 0.5 * (1 + math.cos(math.pi * avance))


def crear_optimizador(modelo):
    """
    El decaimiento de pesos se aplica solo a las matrices (pesos de capas lineales y
    embeddings). No se aplica a sesgos ni a la normalización: son pocos números que
    solo ajustan escalas, y empujarlos hacia cero no tiene sentido.
    """
    con = [p for p in modelo.parameters() if p.dim() >= 2]
    sin = [p for p in modelo.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": con, "weight_decay": DECAIMIENTO},
                              {"params": sin, "weight_decay": 0.0}],
                             lr=TASA_MAX, betas=(0.9, 0.95), fused=True)


@torch.no_grad()
def evaluar(modelo, tokens):
    modelo.eval()
    total = 0.0
    for _ in range(LOTES_EVALUACION):
        x, y = obtener_lote(tokens, TAMANO_LOTE, CONTEXTO, DISPOSITIVO)
        with torch.autocast(DISPOSITIVO, dtype=torch.bfloat16):
            total += modelo(x, y)[1].item()
    modelo.train()
    return total / LOTES_EVALUACION


@torch.no_grad()
def muestra(modelo, bpe):
    modelo.eval()
    estado = torch.random.get_rng_state(), torch.cuda.get_rng_state()
    torch.manual_seed(7)  # misma semilla en cada muestra: así se comparan entre sí
    ids = torch.tensor([bpe.codificar(INICIO_MUESTRA)], device=DISPOSITIVO)
    with torch.autocast(DISPOSITIVO, dtype=torch.bfloat16):
        texto = bpe.decodificar(modelo.generar(ids, 60, temperatura=0.8)[0].tolist())
    torch.random.set_rng_state(estado[0]); torch.cuda.set_rng_state(estado[1])  # no alterar los lotes
    modelo.train()
    return texto


def guardar(ruta, modelo, optimizador, paso, registro):
    torch.save({"modelo": modelo.state_dict(), "optimizador": optimizador.state_dict(),
                "paso": paso, "configuracion": asdict(modelo.cfg), "registro": registro}, ruta)


def main() -> None:
    argumentos = argparse.ArgumentParser()
    argumentos.add_argument("--nombre", required=True)
    argumentos.add_argument("--capas", type=int, default=6)
    argumentos.add_argument("--retomar", action="store_true")
    a = argumentos.parse_args()

    carpeta = DATA / "modelos" / a.nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    bpe = TokenizadorBPE.cargar(DATA / "tokenizador_bpe.json")
    # El corpus completo cabe en la GPU (9 M de tokens ≈ 72 MB): armar lotes ahí es más rápido.
    train = cargar_tokens("train").to(DISPOSITIVO)
    val = cargar_tokens("val").to(DISPOSITIVO)

    torch.manual_seed(1337)
    cfg = Configuracion(contexto=CONTEXTO, n_capas=a.capas, dropout=DROPOUT)
    modelo = MiniGPT(cfg).to(DISPOSITIVO)
    optimizador = crear_optimizador(modelo)
    registro = {"paso": [], "train": [], "val": [], "tasa": [], "muestras": {},
                "tokens_por_segundo": [], "mejor_paso": None, "mejor_val": float("inf"),
                "parametros": modelo.n_parametros(),
                "hiperparametros": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str))}}
    paso_inicial = 0

    if a.retomar and (carpeta / "ultimo.pt").exists():
        punto = torch.load(carpeta / "ultimo.pt", map_location=DISPOSITIVO, weights_only=False)
        modelo.load_state_dict(punto["modelo"])
        optimizador.load_state_dict(punto["optimizador"])
        registro, paso_inicial = punto["registro"], punto["paso"] + 1
        print(f"Retomando desde el paso {paso_inicial}")

    tokens_por_paso = TAMANO_LOTE * CONTEXTO
    print(f"Modelo '{a.nombre}': {cfg.n_capas} bloques, {modelo.n_parametros():,} parámetros")
    print(f"Plan: {PASOS:,} pasos = {PASOS * tokens_por_paso / 1e6:.0f} M tokens "
          f"= {PASOS * tokens_por_paso / len(train):.1f} pasadas por el corpus\n")

    torch.cuda.reset_peak_memory_stats()
    t_tramo, pasos_tramo = time.time(), 0
    for paso in range(paso_inicial, PASOS + 1):
        # --- Medir, guardar y mostrar ------------------------------------------
        if paso % EVALUAR_CADA == 0:
            p_train, p_val = evaluar(modelo, train), evaluar(modelo, val)
            velocidad = pasos_tramo * tokens_por_paso / (time.time() - t_tramo) if pasos_tramo else 0
            registro["paso"].append(paso); registro["train"].append(p_train); registro["val"].append(p_val)
            registro["tasa"].append(tasa_aprendizaje(paso)); registro["tokens_por_segundo"].append(velocidad)
            marca = ""
            if p_val < registro["mejor_val"]:
                registro["mejor_val"], registro["mejor_paso"] = p_val, paso
                guardar(carpeta / "mejor.pt", modelo, optimizador, paso, registro)
                marca = "  <- mejor, guardado"
            print(f"paso {paso:6,} | train {p_train:.3f} | val {p_val:.3f} | "
                  f"{velocidad / 1000:5.1f} mil tokens/s | tasa {tasa_aprendizaje(paso):.1e}{marca}")
            t_tramo, pasos_tramo = time.time(), 0
        if paso in PASOS_MUESTRA:
            registro["muestras"][str(paso)] = muestra(modelo, bpe)
            print(f"   muestra: {registro['muestras'][str(paso)][:160]!r}")
        if paso % GUARDAR_CADA == 0 and paso > 0:
            guardar(carpeta / "ultimo.pt", modelo, optimizador, paso, registro)
        if paso == PASOS:
            break

        # --- Un paso de entrenamiento --------------------------------------------
        for grupo in optimizador.param_groups:
            grupo["lr"] = tasa_aprendizaje(paso)
        x, y = obtener_lote(train, TAMANO_LOTE, CONTEXTO, DISPOSITIVO)
        with torch.autocast(DISPOSITIVO, dtype=torch.bfloat16):
            _, perdida = modelo(x, y)
        optimizador.zero_grad(set_to_none=True)
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        optimizador.step()
        pasos_tramo += 1

    registro["memoria_gb"] = torch.cuda.max_memory_allocated() / 1024**3
    guardar(carpeta / "ultimo.pt", modelo, optimizador, PASOS, registro)
    (carpeta / "registro.json").write_text(json.dumps(registro, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nMejor validación: {registro['mejor_val']:.3f} en el paso {registro['mejor_paso']:,}"
          f" | memoria máxima de GPU: {registro['memoria_gb']:.2f} GB")


if __name__ == "__main__":
    main()
