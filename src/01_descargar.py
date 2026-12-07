"""
Etapa 1, paso 2: descargar los libros del Proyecto Gutenberg.

Qué hace
    Descarga en texto plano (UTF-8) cada libro de la lista LIBROS y lo guarda
    en data/raw/<id>.txt, sin modificarlo. La limpieza se hace después, en otro
    script, para poder repetirla sin volver a descargar.

Por qué así
    - Reproducible: cualquiera que ejecute este script obtiene los mismos datos.
    - Respetuoso: Gutenberg pide no saturar su servidor, así que esperamos unos
      segundos entre descargas.
    - Reanudable: si un libro ya está descargado, se salta. Si la conexión se
      corta a la mitad, basta con volver a ejecutar el script.

Uso
    .venv\\Scripts\\python.exe src\\01_descargar.py
"""

import csv
import time
import urllib.request
from pathlib import Path

# Carpetas del proyecto, calculadas a partir de la ubicación de este archivo.
RAIZ = Path(__file__).resolve().parent.parent
CARPETA_RAW = RAIZ / "data" / "raw"

# Plantilla de la URL de Gutenberg para la versión en texto plano UTF-8.
URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"

# Pausa entre descargas, en segundos.
PAUSA = 3

# Lista aprobada el 2026-12-06: 67 obras narrativas de autores españoles
# de fines del siglo XIX e inicios del XX. Formato: (id de Gutenberg, autor, título).
LIBROS = [
    # Benito Pérez Galdós
    (17013, "Pérez Galdós", "Fortunata y Jacinta"),
    (21831, "Pérez Galdós", "Misericordia"),
    (17340, "Pérez Galdós", "Marianela"),
    (52392, "Pérez Galdós", "Miau"),
    (66979, "Pérez Galdós", "Tristana"),
    (25956, "Pérez Galdós", "La desheredada"),
    (31464, "Pérez Galdós", "La de Bringas"),
    (31465, "Pérez Galdós", "Tormento"),
    (55563, "Pérez Galdós", "El amigo Manso"),
    (73322, "Pérez Galdós", "Nazarín"),
    (15206, "Pérez Galdós", "Torquemada en la hoguera"),
    (63412, "Pérez Galdós", "Lo prohibido"),
    (48093, "Pérez Galdós", "La familia de León Roch"),
    (11070, "Pérez Galdós", "La Fontana de Oro"),
    (16961, "Pérez Galdós", "Trafalgar"),
    (14311, "Pérez Galdós", "Bailén"),
    # Vicente Blasco Ibáñez
    (14944, "Blasco Ibáñez", "La barraca"),
    (57781, "Blasco Ibáñez", "Cañas y barro"),
    (16413, "Blasco Ibáñez", "Arroz y tartana"),
    (30122, "Blasco Ibáñez", "Entre naranjos"),
    (26983, "Blasco Ibáñez", "Sangre y arena"),
    (24536, "Blasco Ibáñez", "Los cuatro jinetes del Apocalipsis"),
    (23236, "Blasco Ibáñez", "Mare nostrum"),
    (16670, "Blasco Ibáñez", "La catedral"),
    (28927, "Blasco Ibáñez", "La bodega"),
    (66514, "Blasco Ibáñez", "Cuentos valencianos"),
    # Emilia Pardo Bazán
    (18005, "Pardo Bazán", "Los pazos de Ulloa"),
    (58059, "Pardo Bazán", "La madre naturaleza"),
    (17491, "Pardo Bazán", "La Tribuna"),
    (17406, "Pardo Bazán", "Un viaje de novios"),
    (52597, "Pardo Bazán", "Insolación y Morriña"),
    (55514, "Pardo Bazán", "Cuentos de amor"),
    (49756, "Pardo Bazán", "La Quimera"),
    # Juan Valera
    (17223, "Valera", "Pepita Jiménez"),
    (16484, "Valera", "Juanita la Larga"),
    (17338, "Valera", "Doña Luz"),
    (13210, "Valera", "El comendador Mendoza"),
    (52093, "Valera", "Las ilusiones del doctor Faustino, v.1"),
    (53436, "Valera", "Las ilusiones del doctor Faustino, v.2"),
    # Armando Palacio Valdés
    (31013, "Palacio Valdés", "La hermana San Sulpicio"),
    (32364, "Palacio Valdés", "Marta y María"),
    (30425, "Palacio Valdés", "El maestrante"),
    (24601, "Palacio Valdés", "El cuarto poder"),
    (40810, "Palacio Valdés", "Maximina"),
    (11529, "Palacio Valdés", "La espuma"),
    # Pío Baroja
    (43432, "Baroja", "La busca"),
    (43033, "Baroja", "Mala hierba"),
    (40544, "Baroja", "Aurora roja"),
    (60464, "Baroja", "El árbol de la ciencia"),
    (13264, "Baroja", "Zalacaín el aventurero"),
    (47057, "Baroja", "Las inquietudes de Shanti Andía"),
    # José María de Pereda
    (49388, "Pereda", "Sotileza"),
    (24127, "Pereda", "Peñas arriba"),
    (74981, "Pereda", "Pedro Sánchez"),
    (63922, "Pereda", "De tal palo, tal astilla"),
    # Miguel de Unamuno
    (49836, "Unamuno", "Niebla"),
    (44512, "Unamuno", "Abel Sánchez"),
    (44358, "Unamuno", "La tía Tula"),
    (55916, "Unamuno", "Tres novelas ejemplares y un prólogo"),
    # Leopoldo Alas, Clarín
    (17073, "Clarín", "La Regenta"),
    (17341, "Clarín", "Su único hijo"),
    (62361, "Clarín", "El Señor y los demás son cuentos"),
    # Pedro Antonio de Alarcón
    # "El sombrero de tres picos" (29506) se excluyó: es una edición escolar en la que
    # casi dos tercios del archivo son introducción, notas y vocabulario en inglés.
    (59154, "Alarcón", "El niño de la bola"),
    (67248, "Alarcón", "El clavo"),
    # Ramón del Valle-Inclán
    (42440, "Valle-Inclán", "Sonata de primavera"),
    (42424, "Valle-Inclán", "Sonata de estío"),
    (46182, "Valle-Inclán", "Sonata de otoño; Sonata de invierno"),
]


def descargar(id_libro: int, intentos: int = 4) -> bytes:
    """Descarga un libro. Si falla, reintenta esperando cada vez un poco más."""
    url = URL.format(id=id_libro)
    peticion = urllib.request.Request(url, headers={"User-Agent": "mini-llm-estudio/0.1"})
    for intento in range(1, intentos + 1):
        try:
            with urllib.request.urlopen(peticion, timeout=120) as respuesta:
                return respuesta.read()
        except Exception as error:
            if intento == intentos:
                raise
            espera = PAUSA * intento * 2
            print(f"   intento {intento} falló ({error}); reintento en {espera} s")
            time.sleep(espera)


def main() -> None:
    CARPETA_RAW.mkdir(parents=True, exist_ok=True)
    fallidos = []

    for n, (id_libro, autor, titulo) in enumerate(LIBROS, start=1):
        destino = CARPETA_RAW / f"{id_libro}.txt"
        if destino.exists() and destino.stat().st_size > 0:
            print(f"[{n:2}/{len(LIBROS)}] ya existe: {titulo}")
            continue
        try:
            contenido = descargar(id_libro)
            destino.write_bytes(contenido)
            print(f"[{n:2}/{len(LIBROS)}] {len(contenido) / 1024:7.0f} KB  {autor} - {titulo}")
        except Exception as error:
            print(f"[{n:2}/{len(LIBROS)}] FALLÓ {titulo}: {error}")
            fallidos.append(id_libro)
        time.sleep(PAUSA)

    # Índice de libros: sirve para saber qué archivo corresponde a qué obra.
    with open(CARPETA_RAW / "indice.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(["id", "autor", "titulo"])
        escritor.writerows(LIBROS)

    print(f"\nListo. Fallidos: {fallidos if fallidos else 'ninguno'}")


if __name__ == "__main__":
    main()
