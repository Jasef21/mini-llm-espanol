"""
Etapa 8: exporta el modelo entrenado en el formato que se usa para publicarlo.

El punto de control de entrenamiento (mejor.pt) guarda los pesos y además el estado
del optimizador, que solo sirve para seguir entrenando. Para usar el modelo basta
con los pesos. Se guardan en formato safetensors, que solo contiene números: a
diferencia de un .pt, abrirlo no puede ejecutar código.

Salida en data/publicar/
    model.safetensors       pesos del modelo
    config.json             tamaño del modelo (capas, cabezas, contexto...)
    tokenizador_bpe.json    tokenizador de la etapa 2

Uso
    .venv\\Scripts\\python.exe src\\13_exportar_pesos.py
"""

import json
import shutil
import sys

import torch
from safetensors.torch import load_model, save_model

from datos import DATA
from modelo import Configuracion, MiniGPT

sys.stdout.reconfigure(encoding="utf-8")
SALIDA = DATA / "publicar"


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    origen = DATA / "modelos" / "g6" / "mejor.pt"
    punto = torch.load(origen, map_location="cpu", weights_only=False)
    cfg = Configuracion(**punto["configuracion"])
    cfg.dropout = 0.0  # el dropout solo se usa al entrenar
    modelo = MiniGPT(cfg)
    modelo.load_state_dict(punto["modelo"])
    modelo.eval()

    # save_model maneja los pesos compartidos (la capa de salida usa la misma
    # matriz que los embeddings de token) y guarda esa matriz una sola vez.
    save_model(modelo, str(SALIDA / "model.safetensors"))
    (SALIDA / "config.json").write_text(json.dumps(vars(cfg), indent=1), encoding="utf-8")
    shutil.copy(DATA / "tokenizador_bpe.json", SALIDA / "tokenizador_bpe.json")

    # Comprobación: el modelo recargado da exactamente las mismas predicciones.
    copia = MiniGPT(cfg)
    load_model(copia, str(SALIDA / "model.safetensors"))
    copia.eval()
    ids = torch.randint(0, cfg.tamano_vocabulario, (2, 64))
    with torch.no_grad():
        igual = torch.equal(modelo(ids)[0], copia(ids)[0])

    mb = lambda p: p.stat().st_size / 1e6
    print(f"Punto de control de entrenamiento: {mb(origen):6.1f} MB")
    print(f"Pesos para publicar:               {mb(SALIDA / 'model.safetensors'):6.1f} MB")
    print(f"Parámetros: {sum(p.numel() for p in modelo.parameters()):,}".replace(",", "."))
    print(f"Mismas predicciones tras recargar: {igual}")


if __name__ == "__main__":
    main()
