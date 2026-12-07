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

    def forward(self, x, guardar_pesos=False, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # Separar en cabezas: (B, T, C) -> (B, cabezas, T, C/cabezas)
        q, k, v = (t.view(B, T, self.n_cabezas, C // self.n_cabezas).transpose(1, 2) for t in (q, k, v))

        # Caché KV (solo al generar texto, etapa 6). Las claves y valores de los
        # tokens anteriores no cambian cuando llega un token nuevo, así que se
        # guardan y se reutilizan: el token nuevo solo calcula su propia q, k, v.
        hay_pasado = cache is not None and "k" in cache
        if hay_pasado:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        if cache is not None:
            cache["k"], cache["v"] = k, v

        if hay_pasado:
            # Un solo token nuevo que mira a todos los anteriores: no hay futuro
            # que ocultar, así que no hace falta máscara.
            assert T == 1, "con caché se agrega un token por vez"
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        elif self.rapida and not guardar_pesos:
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

    def forward(self, x, guardar_pesos=False, cache=None):
        # Conexión residual: x = x + f(x). La capa no reemplaza a x, le suma un
        # ajuste. Así la información original siempre tiene un "camino directo"
        # por todas las capas, y el gradiente también, lo que estabiliza el
        # entrenamiento de modelos profundos.
        if self.mezcla is not None:
            if cache is not None:
                f = self.mezcla(self.norma1(x), guardar_pesos, cache)
            else:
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

    def forward(self, ids, objetivos=None, guardar_pesos=False, caches=None, inicio=0):
        """
        caches e inicio solo se usan al generar con caché KV: `caches` tiene un
        diccionario por bloque e `inicio` es la posición del primer token de `ids`.
        """
        B, T = ids.shape
        assert inicio + T <= self.cfg.contexto, f"el texto ({inicio + T}) supera el contexto ({self.cfg.contexto})"
        x = self.emb_token(ids)                                          # (B, T, C)
        if self.emb_posicion is not None:
            posiciones = torch.arange(inicio, inicio + T, device=ids.device)
            x = x + self.emb_posicion(posiciones)                        # suma la posición
        x = self.dropout(x)
        for i, bloque in enumerate(self.bloques):
            x = bloque(x, guardar_pesos, None if caches is None else caches[i])
        logits = self.cabeza(self.norma_final(x))                        # (B, T, vocabulario)

        perdida = None
        if objetivos is not None:
            perdida = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), objetivos.view(-1))
        return logits, perdida

    @torch.no_grad()
    def generar(self, ids, cantidad, temperatura=1.0, top_k=None, top_p=None, usar_cache=True):
        """
        Escribe `cantidad` tokens nuevos, uno por vez. Ver `elegir_siguiente` para
        temperatura, top_k y top_p.

        Sin caché: en cada paso se vuelve a procesar todo el texto (hasta `contexto` tokens).
        Con caché: el texto inicial se procesa una vez y luego solo el token nuevo.
        Cuando el texto llena el contexto (256 tokens), la caché se descarta y se
        recalcula con los últimos 256 tokens, porque las posiciones no pueden pasar de 255.
        """
        caches, posicion = None, 0
        for _ in range(cantidad):
            if not usar_cache:
                logits, _ = self(ids[:, -self.cfg.contexto:])
            elif caches is None:
                ventana = ids[:, -self.cfg.contexto:]
                caches = [{} for _ in self.bloques]
                logits, _ = self(ventana, caches=caches)
                posicion = ventana.size(1)
            else:
                logits, _ = self(ids[:, -1:], caches=caches, inicio=posicion)
                posicion += 1
            siguiente = elegir_siguiente(logits[:, -1, :], temperatura, top_k, top_p)
            ids = torch.cat([ids, siguiente], dim=1)
            if posicion >= self.cfg.contexto:
                caches = None
        return ids


def elegir_siguiente(logits, temperatura=1.0, top_k=None, top_p=None):
    """
    Convierte los puntajes del último token en la elección del siguiente.

    temperatura = 0:  elegir siempre el más probable (decodificación codiciosa).
    temperatura < 1:  probabilidades más concentradas -> más conservador.
    temperatura > 1:  probabilidades más parejas -> más arriesgado.
    top_k:  solo se consideran los k tokens más probables.
    top_p:  solo se consideran los más probables hasta sumar p (por ejemplo 0,9 = 90 %).
    """
    logits = logits.float()
    if temperatura == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperatura
    if top_k is not None:
        umbral = torch.topk(logits, top_k).values[:, [-1]]
        logits = logits.masked_fill(logits < umbral, float("-inf"))
    if top_p is not None:
        orden = torch.sort(logits, descending=True)
        acumulada = F.softmax(orden.values, dim=-1).cumsum(dim=-1)
        # Se descarta un token si la probabilidad acumulada ANTES de él ya superaba p.
        descartar = acumulada - F.softmax(orden.values, dim=-1) > top_p
        descartados = orden.values.masked_fill(descartar, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, orden.indices, descartados)
    return torch.multinomial(F.softmax(logits, dim=-1), 1)
