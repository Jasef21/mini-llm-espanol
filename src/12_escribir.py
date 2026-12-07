"""
Etapa 6: escribir texto con el modelo entrenado, a gusto del usuario.

Uso
    .venv\\Scripts\\python.exe src\\12_escribir.py "La Regenta miró por la ventana"

Opciones
    --tokens 200         cuántos tokens escribir (unas 0,6 palabras por token)
    --temperatura 0.8    0 = siempre el más probable; más alto = más arriesgado
    --top_p 0.95         solo considerar los tokens que suman este porcentaje de probabilidad
    --top_k 50           solo considerar los k tokens más probables (sin límite si se omite)
    --muestras 1         cuántas versiones distintas escribir
    --semilla 1          misma semilla = mismo texto; cámbiala para obtener otro
    --modelo g6          carpeta del modelo dentro de data/modelos
"""

import argparse
import sys

import torch

from datos import DATA
from modelo import Configuracion, MiniGPT
from tokenizador import TokenizadorBPE

sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Continúa un texto con el Mini LLM.")
    p.add_argument("texto", nargs="?", default="Era una noche")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--temperatura", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--muestras", type=int, default=1)
    p.add_argument("--semilla", type=int, default=1)
    p.add_argument("--modelo", default="g6")
    a = p.parse_args()

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    punto = torch.load(DATA / "modelos" / a.modelo / "mejor.pt", map_location=dispositivo, weights_only=False)
    modelo = MiniGPT(Configuracion(**punto["configuracion"])).to(dispositivo)
    modelo.load_state_dict(punto["modelo"])
    modelo.eval()
    bpe = TokenizadorBPE.cargar(DATA / "tokenizador_bpe.json")

    ids = bpe.codificar(a.texto)
    if 0 in ids:
        print("Aviso: el texto tiene caracteres que el modelo no conoce; se reemplazan por 'desconocido'.\n")

    for n in range(a.muestras):
        torch.manual_seed(a.semilla + n)
        entrada = torch.tensor([ids], device=dispositivo)
        with torch.autocast(dispositivo, dtype=torch.bfloat16, enabled=dispositivo == "cuda"):
            salida = modelo.generar(entrada, a.tokens, temperatura=a.temperatura, top_k=a.top_k,
                                    top_p=a.top_p if a.temperatura > 0 else None)
        if a.muestras > 1:
            print(f"--- versión {n + 1} ---")
        print(bpe.decodificar(salida[0].tolist()))
        print()


if __name__ == "__main__":
    main()
