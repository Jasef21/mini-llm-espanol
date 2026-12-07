"""
Tokenizadores del proyecto. Este módulo lo usan los scripts de la etapa 2 y lo
usarán el entrenamiento (etapa 5) y la generación de texto (etapa 6).

Un tokenizador hace dos cosas:
    codificar:    texto   -> lista de números (ids de tokens)
    decodificar:  números -> texto

La regla de oro: decodificar(codificar(texto)) debe devolver el texto original.
"""

import json
import re
from collections import Counter
from pathlib import Path


# =============================================================================
# 1. Tokenizador por caracteres
# =============================================================================

class TokenizadorCaracteres:
    """Cada carácter distinto del texto de entrenamiento es un token."""

    DESCONOCIDO = "\u0000"  # token reservado para caracteres que no vio al entrenar

    def __init__(self, texto_entrenamiento: str):
        caracteres = sorted(set(texto_entrenamiento))
        # El id 0 se reserva para "desconocido": si en otro texto aparece un
        # carácter que no estaba en el entrenamiento, no falla, lo marca.
        self.vocabulario = [self.DESCONOCIDO] + caracteres
        self.a_id = {c: i for i, c in enumerate(self.vocabulario)}

    def __len__(self) -> int:
        return len(self.vocabulario)

    def codificar(self, texto: str) -> list[int]:
        return [self.a_id.get(c, 0) for c in texto]

    def decodificar(self, ids: list[int]) -> str:
        return "".join(self.vocabulario[i] for i in ids)


# =============================================================================
# 2. Tokenizador BPE (Byte Pair Encoding, codificación por pares)
# =============================================================================

# Antes de aplicar BPE se corta el texto en "pre-tokens": palabras con el espacio
# que las precede, números y signos sueltos. Las uniones de BPE nunca cruzan estos
# cortes, así no se crean tokens absurdos como "a, l" (fin de palabra + coma +
# inicio de otra). Es la misma idea que usa GPT-2.
#   "—¿Qué dices?" -> ["—", "¿", "Qué", " dices", "?"]
# Partes del patrón: letras | números | cualquier otro signo (incluido "_") | espacios.
# Entre todas deben cubrir el 100 % del texto; si no, se perderían caracteres.
PRE_TOKEN = re.compile(r" ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)|\s+", re.UNICODE)


class TokenizadorBPE:
    """
    Entrenamiento:
        1. Empezar con un token por cada carácter.
        2. Contar todos los pares de tokens vecinos.
        3. Unir el par más frecuente en un token nuevo.
        4. Repetir hasta llegar al tamaño de vocabulario deseado.
    Codificar un texto nuevo = aplicar las mismas uniones, en el mismo orden.
    """

    def __init__(self):
        self.vocabulario: list[str] = []       # id -> texto del token
        self.uniones: list[tuple[str, str]] = []  # uniones aprendidas, en orden
        self.a_id: dict[str, int] = {}
        self._cache: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self.vocabulario)

    # --- Entrenamiento --------------------------------------------------------

    def entrenar(self, texto: str, tamano_vocabulario: int, cada: int = 500) -> None:
        # Truco de velocidad: en lugar de recorrer 30 millones de caracteres en
        # cada paso, contamos cuántas veces aparece cada pre-token y trabajamos
        # sobre esa lista (unos cientos de miles de elementos). El resultado es
        # idéntico porque las uniones nunca cruzan de un pre-token a otro.
        frecuencias = Counter(PRE_TOKEN.findall(texto))
        # Cada pre-token se guarda como lista de símbolos: " casa" -> [" ", "c", "a", "s", "a"]
        palabras = [[list(p), n] for p, n in frecuencias.items()]

        self.vocabulario = [self.DESCONOCIDO] + sorted(set(texto))
        self.uniones = []

        # Conteo inicial de pares y en qué palabras aparece cada par.
        pares = Counter()
        donde = {}
        for i, (simbolos, n) in enumerate(palabras):
            for par in zip(simbolos, simbolos[1:]):
                pares[par] += n
                donde.setdefault(par, set()).add(i)

        while len(self.vocabulario) < tamano_vocabulario and pares:
            mejor, veces = pares.most_common(1)[0]
            if veces < 2:
                break
            nuevo = mejor[0] + mejor[1]
            self.uniones.append(mejor)
            self.vocabulario.append(nuevo)

            # Solo se actualizan las palabras que contienen el par ganador.
            for i in donde.pop(mejor, set()):
                simbolos, n = palabras[i]
                # Restar los pares viejos de esta palabra...
                for par in zip(simbolos, simbolos[1:]):
                    pares[par] -= n
                # ...unir el par en toda la palabra...
                j, unidos = 0, []
                while j < len(simbolos):
                    if j < len(simbolos) - 1 and (simbolos[j], simbolos[j + 1]) == mejor:
                        unidos.append(nuevo)
                        j += 2
                    else:
                        unidos.append(simbolos[j])
                        j += 1
                palabras[i][0] = unidos
                # ...y sumar los pares nuevos.
                for par in zip(unidos, unidos[1:]):
                    pares[par] += n
                    donde.setdefault(par, set()).add(i)
            del pares[mejor]

            if cada and len(self.uniones) % cada == 0:
                print(f"   {len(self.vocabulario):5} tokens | última unión: {mejor[0]!r} + {mejor[1]!r} -> {nuevo!r} ({veces:,} veces)")

        self._preparar()

    # --- Uso -----------------------------------------------------------------

    DESCONOCIDO = "\u0000"

    def _preparar(self) -> None:
        self.a_id = {t: i for i, t in enumerate(self.vocabulario)}
        self.rango = {par: r for r, par in enumerate(self.uniones)}
        self._cache = {}

    def _codificar_pretoken(self, pre: str) -> list[int]:
        if pre in self._cache:
            return self._cache[pre]
        simbolos = list(pre)
        # Aplicar las uniones en el orden en que se aprendieron: en cada paso se
        # une el par presente que se aprendió primero.
        while len(simbolos) > 1:
            candidatos = [(self.rango.get(p, 1 << 30), k) for k, p in enumerate(zip(simbolos, simbolos[1:]))]
            rango, k = min(candidatos)
            if rango == 1 << 30:
                break
            simbolos[k:k + 2] = [simbolos[k] + simbolos[k + 1]]
        ids = [self.a_id.get(s, 0) for s in simbolos]
        if len(self._cache) < 500_000:
            self._cache[pre] = ids
        return ids

    def codificar(self, texto: str) -> list[int]:
        ids = []
        for pre in PRE_TOKEN.findall(texto):
            ids.extend(self._codificar_pretoken(pre))
        return ids

    def decodificar(self, ids: list[int]) -> str:
        return "".join(self.vocabulario[i] for i in ids)

    def trocear(self, texto: str) -> list[str]:
        """Muestra cómo queda partido un texto. Útil para aprender, no para entrenar."""
        return [self.vocabulario[i] for i in self.codificar(texto)]

    # --- Guardar y cargar -----------------------------------------------------

    def guardar(self, ruta: Path) -> None:
        datos = {"vocabulario": self.vocabulario, "uniones": self.uniones}
        Path(ruta).write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def cargar(cls, ruta: Path) -> "TokenizadorBPE":
        datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
        tok = cls()
        tok.vocabulario = datos["vocabulario"]
        tok.uniones = [tuple(u) for u in datos["uniones"]]
        tok._preparar()
        return tok
