"""
El Transformer del proyecto (arquitectura tipo GPT: solo decodificador).

Recorrido de un texto por el modelo:

    ids de tokens  (lote, T)
        │
        ├─ embedding de token     cada id -> vector de C números      (lote, T, C)
        ├─ + embedding de posición  "soy el token 1, 2, 3..."
        │
        ├─ bloque 1 ─┐
        ├─ bloque 2  │  cada bloque:  x = x + atención(norma(x))     <- mira tokens anteriores
        ├─ ...       │                x = x + MLP(norma(x))          <- procesa lo que recogió
        ├─ bloque N ─┘
        │
        ├─ norma final
        └─ capa de salida          vector -> 4 096 puntajes (logits), uno por token del vocabulario

Para la etapa 4, la configuración permite apagar piezas (posición, atención,
MLP, residuales, normalización) y así medir cuánto aporta cada una.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Configuracion:
    tamano_vocabulario: int = 4096
    contexto: int = 256        # máximo de tokens que el modelo puede mirar hacia atrás
    n_capas: int = 6           # bloques apilados
    n_cabezas: int = 6         # cabezas de atención por bloque
    n_embd: int = 384          # números por vector (C); debe ser divisible por n_cabezas
    dropout: float = 0.0       # apagar neuronas al azar al entrenar (contra el sobreajuste)
    # --- Interruptores para los experimentos de la etapa 4 ---
    usar_posicion: bool = True
    mezcla: str = "atencion"   # "ninguna" | "promedio" | "atencion"
    usar_mlp: bool = True
    usar_residual: bool = True
    usar_norma: bool = True
    atencion_rapida: bool = True  # usar la versión optimizada de PyTorch (misma matemática)


# =============================================================================
# Atención
# =============================================================================

def atencion_manual(q, k, v):
    """
    La atención escrita paso a paso. q, k, v: (lote, cabezas, T, tamaño_cabeza).

    1. Puntajes: cada consulta (q) se compara con cada clave (k) con un producto
       punto. Resultado: una tabla T x T de "cuánto le interesa al token i el token j".
    2. Se divide entre raíz(tamaño_cabeza) para que los puntajes no crezcan
       demasiado y el softmax no se vuelva extremo.
    3. Máscara causal: se borra (con -infinito) todo lo que está a la derecha de la
       diagonal. El token i solo puede mirar a los tokens 0..i, nunca al futuro.
    4. Softmax por fila: los puntajes se vuelven pesos que suman 1.
    5. Cada token recibe la mezcla de los valores (v) ponderada por esos pesos.
    """
    T, tamano_cabeza = q.size(-2), q.size(-1)
    puntajes = q @ k.transpose(-2, -1) / math.sqrt(tamano_cabeza)          # (lote, cabezas, T, T)
    futuro = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
    puntajes = puntajes.masked_fill(futuro, float("-inf"))
    pesos = F.softmax(puntajes, dim=-1)
    return pesos @ v, pesos                                                  # (lote, cabezas, T, tamaño_cabeza)


class AtencionMultiCabeza(nn.Module):
    def __init__(self, cfg: Configuracion):
        super().__init__()
        assert cfg.n_embd % cfg.n_cabezas == 0
        self.n_cabezas = cfg.n_cabezas
        self.rapida = cfg.atencion_rapida
        # Una sola capa lineal produce q, k y v para todas las cabezas a la vez.
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        # Después de atender, se mezclan las salidas de todas las cabezas.
        self.salida = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)
        self.ultimos_pesos = None  # se guardan solo si se piden, para poder visualizarlos

    def forward(self, x, guardar_pesos=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # Separar en cabezas: (B, T, C) -> (B, cabezas, T, C/cabezas)
        q, k, v = (t.view(B, T, self.n_cabezas, C // self.n_cabezas).transpose(1, 2) for t in (q, k, v))

        if self.rapida and not guardar_pesos:
            # Misma operación que atencion_manual, implementada por PyTorch de forma
            # más rápida y con menos memoria (no guarda la tabla T x T completa).
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y, pesos = atencion_manual(q, k, v)
            self.ultimos_pesos = pesos.detach() if guardar_pesos else None

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # volver a juntar las cabezas
        return self.dropout(self.salida(y))


class PromedioAnterior(nn.Module):
    """
    Experimento de la etapa 4: cada token toma el promedio simple de los tokens
    anteriores (y de sí mismo). Mira hacia atrás, pero trata a todos por igual.
    """

    def forward(self, x, guardar_pesos=False):
        T = x.size(1)
        pesos = torch.tril(torch.ones(T, T, device=x.device))
        pesos = pesos / pesos.sum(dim=1, keepdim=True)  # fila i: 1/(i+1) en las posiciones 0..i
        return pesos @ x


# =============================================================================
# Bloque
# =============================================================================

class MLP(nn.Module):
    """Red pequeña que procesa cada token por separado: expande a 4C, activa y vuelve a C."""

    def __init__(self, cfg: Configuracion):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),  # función no lineal: sin ella, apilar capas no añadiría capacidad
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.red(x)


class Bloque(nn.Module):
    def __init__(self, cfg: Configuracion):
        super().__init__()
        self.cfg = cfg
        norma = (lambda: nn.LayerNorm(cfg.n_embd)) if cfg.usar_norma else nn.Identity
        self.norma1, self.norma2 = norma(), norma()
        self.mezcla = {"atencion": lambda: AtencionMultiCabeza(cfg),
                       "promedio": PromedioAnterior,
                       "ninguna": lambda: None}[cfg.mezcla]()
        self.mlp = MLP(cfg) if cfg.usar_mlp else None

    def forward(self, x, guardar_pesos=False):
        # Conexión residual: x = x + f(x). La capa no reemplaza a x, le suma un
        # ajuste. Así la información original siempre tiene un "camino directo"
        # por todas las capas, y el gradiente también, lo que estabiliza el
        # entrenamiento de modelos profundos.
        if self.mezcla is not None:
            f = self.mezcla(self.norma1(x), guardar_pesos)
            x = x + f if self.cfg.usar_residual else f
        if self.mlp is not None:
            f = self.mlp(self.norma2(x))
            x = x + f if self.cfg.usar_residual else f
        return x


# =============================================================================
# Modelo completo
# =============================================================================

class MiniGPT(nn.Module):
    def __init__(self, cfg: Configuracion):
        super().__init__()
        self.cfg = cfg
        self.emb_token = nn.Embedding(cfg.tamano_vocabulario, cfg.n_embd)
        self.emb_posicion = nn.Embedding(cfg.contexto, cfg.n_embd) if cfg.usar_posicion else None
        self.dropout = nn.Dropout(cfg.dropout)
        self.bloques = nn.ModuleList([Bloque(cfg) for _ in range(cfg.n_capas)])
        self.norma_final = nn.LayerNorm(cfg.n_embd) if cfg.usar_norma else nn.Identity()
        self.cabeza = nn.Linear(cfg.n_embd, cfg.tamano_vocabulario, bias=False)
        # Pesos compartidos (como GPT-2): la tabla que convierte token -> vector es
        # la misma que convierte vector -> puntaje por token. Ahorra 1,6 millones
        # de parámetros y suele mejorar el resultado.
        self.cabeza.weight = self.emb_token.weight
        self.apply(self._inicializar)

    @staticmethod
    def _inicializar(m):
        # Valores iniciales pequeños y al azar (como GPT-2).
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def n_parametros(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, ids, objetivos=None, guardar_pesos=False):
        B, T = ids.shape
        assert T <= self.cfg.contexto, f"el texto ({T}) supera el contexto ({self.cfg.contexto})"
        x = self.emb_token(ids)                                          # (B, T, C)
        if self.emb_posicion is not None:
            x = x + self.emb_posicion(torch.arange(T, device=ids.device))  # suma la posición
        x = self.dropout(x)
        for bloque in self.bloques:
            x = bloque(x, guardar_pesos)
        logits = self.cabeza(self.norma_final(x))                        # (B, T, vocabulario)

        perdida = None
        if objetivos is not None:
            perdida = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), objetivos.view(-1))
        return logits, perdida

    @torch.no_grad()
    def generar(self, ids, cantidad, temperatura=1.0, top_k=None):
        """
        Escribe `cantidad` tokens nuevos, uno por vez.
        temperatura < 1: más conservador; > 1: más arriesgado (se explora en la etapa 6).
        top_k: elegir solo entre los k tokens más probables.
        """
        for _ in range(cantidad):
            ventana = ids[:, -self.cfg.contexto:]   # el modelo solo puede mirar `contexto` tokens
            logits, _ = self(ventana)
            logits = logits[:, -1, :].float() / temperatura
            if top_k is not None:
                umbral = torch.topk(logits, top_k).values[:, [-1]]
                logits[logits < umbral] = float("-inf")
            siguiente = torch.multinomial(F.softmax(logits, dim=-1), 1)
            ids = torch.cat([ids, siguiente], dim=1)
        return ids
