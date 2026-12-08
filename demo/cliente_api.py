"""
Etapa 8: ejemplo de cómo usar el Mini LLM como API desde otro programa.

Gradio publica cada función de la demo como un punto de la API. Este script
llama a la función `escribir` con la librería gradio_client.

Uso
    .venv\\Scripts\\python.exe demo\\cliente_api.py                          (demo local)
    .venv\\Scripts\\python.exe demo\\cliente_api.py usuario/nombre-del-space  (demo publicada)
"""

import sys

from gradio_client import Client

sys.stdout.reconfigure(encoding="utf-8")

destino = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860/"
cliente = Client(destino)
texto = cliente.predict(
    "Era una noche oscura y",  # inicio del texto
    80,                        # tokens a escribir
    0.8,                       # temperatura
    0.95,                      # top-p
    7,                         # semilla (0 = al azar)
    api_name="/escribir",
)
print(texto)
