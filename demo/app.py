"""
Etapa 8: demo web y API del Mini LLM, hecha con Gradio.

La misma aplicación se usa en dos lugares:
    - En la laptop, para probarla:  .venv\\Scripts\\python.exe demo\\app.py
      Lee el modelo de data/publicar/ (generado por src/13_exportar_pesos.py).
    - En Hugging Face Spaces, donde se publica. Ahí descarga el modelo del
      repositorio indicado en MODELO_REPO.

Gradio crea además una API automática: la función `escribir` se puede llamar
desde otro programa (ver demo/cliente_api.py).
"""

import json
import os
import sys
from pathlib import Path

import gradio as gr
import torch
from safetensors.torch import load_model

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))                 # en el Space, modelo.py está junto a app.py
sys.path.insert(0, str(AQUI.parent / "src"))  # en la laptop, está en src/

from modelo import Configuracion, MiniGPT   # noqa: E402
from tokenizador import TokenizadorBPE      # noqa: E402

# En un Space con ZeroGPU, la GPU se pide solo mientras se genera texto.
# Fuera de Hugging Face el paquete `spaces` no existe y el decorador no hace nada.
try:
    import spaces
    usar_gpu = spaces.GPU(duration=30)
except ImportError:
    def usar_gpu(funcion):
        return funcion

MODELO_REPO = os.environ.get("MODELO_REPO", "")
MAX_TOKENS = 300
MAX_CARACTERES = 1000


def ubicar_archivos() -> Path:
    local = AQUI.parent / "data" / "publicar"
    if (local / "model.safetensors").exists():
        return local
    if not MODELO_REPO:
        raise RuntimeError("No hay modelo local y no se indicó MODELO_REPO.")
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(MODELO_REPO, allow_patterns=["*.json", "*.safetensors"]))


carpeta = ubicar_archivos()
cfg = Configuracion(**json.loads((carpeta / "config.json").read_text(encoding="utf-8")))
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"
modelo = MiniGPT(cfg)
load_model(modelo, str(carpeta / "model.safetensors"))
modelo.to(DISPOSITIVO).eval()
bpe = TokenizadorBPE.cargar(carpeta / "tokenizador_bpe.json")


@usar_gpu
def escribir(texto: str, tokens: int = 150, temperatura: float = 0.8, top_p: float = 0.95,
             semilla: int = 0) -> str:
    """Continúa `texto` con el modelo. semilla = 0 elige una al azar."""
    texto = (texto or "").strip()[:MAX_CARACTERES]
    if not texto:
        return "Escribe el inicio de un texto."
    tokens = max(1, min(int(tokens), MAX_TOKENS))
    temperatura = max(0.0, min(float(temperatura), 2.0))
    top_p = max(0.05, min(float(top_p), 1.0))
    if int(semilla) != 0:
        torch.manual_seed(int(semilla))
    else:
        torch.seed()

    ids = torch.tensor([bpe.codificar(texto)], device=DISPOSITIVO)
    with torch.autocast(DISPOSITIVO, dtype=torch.bfloat16, enabled=DISPOSITIVO == "cuda"):
        salida = modelo.generar(ids, tokens, temperatura=temperatura,
                                top_p=top_p if temperatura > 0 else None)
    return bpe.decodificar(salida[0].tolist())


DESCRIPCION = """
# Mini LLM en español

Modelo de lenguaje tipo GPT construido desde cero con PyTorch y entrenado con 67 novelas
españolas de 1870 a 1920 (Proyecto Gutenberg). Tiene 12,3 millones de parámetros: unas
14 000 veces menos que GPT-3.

**Cómo usarlo:** escribe el inicio de un texto y el modelo lo continúa. Es un **modelo base**:
no responde preguntas ni sigue instrucciones, solo escribe en el estilo de las novelas que leyó.

Código y explicación de cada etapa: [github.com/Jasef21/mini-llm-espanol](https://github.com/Jasef21/mini-llm-espanol)
"""

AYUDA = """
**Temperatura:** baja (0,3) = texto seguro y repetitivo; alta (1,2) = más variado y con más errores.
Con 0 elige siempre la palabra más probable.
**Top-p:** descarta las palabras improbables; 0,95 deja las que suman el 95 % de la probabilidad.
**Semilla:** con el mismo número sale el mismo texto; con 0, uno distinto cada vez.
"""

with gr.Blocks(title="Mini LLM en español") as demo:
    gr.Markdown(DESCRIPCION)
    with gr.Row():
        with gr.Column():
            entrada = gr.Textbox(label="Inicio del texto", value="Era una noche", lines=3,
                                 max_length=MAX_CARACTERES)
            with gr.Accordion("Opciones", open=False):
                tokens = gr.Slider(10, MAX_TOKENS, value=150, step=10, label="Tokens a escribir")
                temperatura = gr.Slider(0, 1.5, value=0.8, step=0.05, label="Temperatura")
                top_p = gr.Slider(0.05, 1.0, value=0.95, step=0.05, label="Top-p")
                semilla = gr.Number(value=0, precision=0, label="Semilla (0 = al azar)")
                gr.Markdown(AYUDA)
            boton = gr.Button("Escribir", variant="primary")
        salida = gr.Textbox(label="Texto generado", lines=14)
    gr.Examples(
        examples=["Era una noche", "La Regenta miró por la ventana", "Don Fermín se acercó a la ventana",
                  "—¿Y usted qué piensa de todo esto?—preguntó"],
        inputs=entrada,
    )
    boton.click(escribir, [entrada, tokens, temperatura, top_p, semilla], salida, api_name="escribir")

if __name__ == "__main__":
    demo.launch()
