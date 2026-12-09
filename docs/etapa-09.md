# Etapa 9: Sitio que explica el proyecto

## Objetivo

Explicar el proyecto a quien no va a leer el código: qué se hizo en cada etapa, por qué y qué resultado dio, con gráficos y elementos que se pueden mover. El sitio se publica en GitHub Pages y no ejecuta el modelo. Para usar el modelo hay que clonar el repositorio y seguir el README.

Sitio: https://jasef21.github.io/mini-llm-espanol/

## Cómo se reproduce

```powershell
.venv\Scripts\python.exe src\14_datos_sitio.py
.venv\Scripts\python.exe -m http.server 8765 --directory web
```

El primer comando necesita los archivos de `data/` de las etapas 1 a 6 y escribe `web/datos.js`. El segundo sirve el sitio en http://127.0.0.1:8765 para revisarlo antes de publicar.

## Cómo está hecho

| Archivo | Contenido |
|---|---|
| `web/index.html` | Textos y estructura de la portada, las 8 etapas y la sección "Probar". |
| `web/estilos.css` | Colores, tipografía y diseño en computadora y celular. |
| `web/sitio.js` | Gráficos, animaciones y elementos interactivos. |
| `web/datos.js` | Datos reales del proyecto, generados por `src/14_datos_sitio.py` (unos 90 KB). |
| `.github/workflows/pages.yml` | Publicación automática en GitHub Pages. |

El sitio completo pesa unos 185 KB y no usa librerías externas.

### 1. Datos calculados una sola vez

GitHub Pages solo entrega archivos: no ejecuta Python ni el modelo. Por eso `src/14_datos_sitio.py` usa el tokenizador, el corpus y el mejor modelo para calcular lo que muestra el sitio, y lo guarda en `web/datos.js`:

- Las estadísticas del corpus y un párrafo real antes y después de limpiarlo.
- Frases partidas por letras y con BPE, y los pasos con que BPE arma cuatro palabras.
- Las tablas de bigramas, los resultados de las siete variantes y los mapas de atención de las 6 capas y 6 cabezas.
- Las curvas de entrenamiento y las muestras de texto de cada momento.
- Los 4 096 puntajes del modelo después de «Era una noche oscura y». Con ellos el navegador recalcula las probabilidades cuando se mueve la temperatura, con la misma fórmula que usa el modelo.

Todas las cifras del sitio salen de ese archivo o de los documentos de cada etapa. Se comprobó que las probabilidades calculadas en el navegador coinciden con las de la etapa 6: con temperatura 1,0, el favorito («triste») tiene un 3,8 % y los 10 primeros suman un 18 %.

### 2. Publicación automática

El flujo de GitHub Actions se ejecuta cada vez que cambia algo en `web/` en la rama main. Sube la carpeta tal cual y GitHub la publica. No hay paso de compilación.

Para que funcione la primera vez, en el repositorio de GitHub hay que entrar a **Settings → Pages** y elegir **GitHub Actions** como fuente.

### 3. Decisiones de diseño

- **Paleta:** azul marino, blanco hielo, dorado y rojo anaranjado, tomados de las camisetas de local de Alianza Lima. El dorado y el rojo solo van en detalles pequeños. Los gráficos usan azul fuerte y celeste.
- **Colores comprobados:** el azul y el celeste de los gráficos se validaron para que se distingan también con daltonismo, en modo claro y oscuro. El celeste tiene poco contraste sobre blanco, por eso siempre va con su etiqueta escrita.
- **Modo oscuro:** el sitio sigue la preferencia del sistema de quien lo visita.
- **Movimiento con propósito:** las cifras cuentan, las barras crecen y el modelo escribe token por token en la portada. Si la persona tiene activada la opción de reducir movimiento en su equipo, todo se muestra quieto.
- **Sin saltos:** mientras el modelo escribe en la portada, el espacio del texto completo ya está reservado, así que la página no se mueve.
- **Accesibilidad:** cada gráfico tiene la opción "Ver como tabla", el foco del teclado es visible y los textos no dependen solo del color.
- **Celular:** se revisó a 375 px de ancho, sin desbordes horizontales.

## Lo que salió mal y se corrigió

- **El texto de la portada movía la página.** Para reservar el espacio se usa una copia invisible del texto completo. La primera versión no tenía «Era una noche» en negrita y la visible sí. La negrita ocupa más ancho, así que a veces una línea se partía distinto y la tarjeta crecía. Ahora las dos copias tienen el mismo formato.
- **Los navegadores guardaban archivos viejos.** Después de un cambio, el navegador podía seguir usando la versión anterior de `sitio.js` o `estilos.css`. Ahora `index.html` los pide con un número de versión (por ejemplo `sitio.js?v=17`), que se sube cada vez que cambian.
- **En celular la página era más ancha que la pantalla.** El panel con el texto original de la etapa 1 y los bloques de código estiraban su columna. Se corrigió con columnas que pueden achicarse (`minmax(0, 1fr)`) y desplazamiento horizontal dentro de cada panel.

## Conceptos de esta etapa

- **Sitio estático:** archivos HTML, CSS y JavaScript que se entregan tal cual, sin un programa que los genere en cada visita.
- **GitHub Pages:** servicio gratuito de GitHub para publicar sitios estáticos desde un repositorio.
- **GitHub Actions:** tareas automáticas que GitHub ejecuta cuando pasa algo en el repositorio, por ejemplo un push.
- **Softmax con temperatura:** la fórmula que convierte los puntajes del modelo en probabilidades. El sitio la aplica en el navegador.

## Por qué importa fuera de este proyecto

- **Mostrar el trabajo es parte del trabajo.** Un modelo que solo vive en una carpeta no lo evalúa nadie. Un sitio con resultados reales y verificables permite que otra persona entienda el proyecto en minutos.
- **No todo necesita un servidor.** Si los datos se pueden calcular antes, un sitio estático es gratis, rápido y no se cae.
- **Una visualización tiene que ser honesta.** Cada cifra del sitio sale de los datos del proyecto, y el sitio dice lo que no salió bien (la variante F, la atención que no conecta «ella» con «señora»).

## Preguntas para ponerte a prueba

1. ¿Por qué el sitio no puede ejecutar el modelo en GitHub Pages?
2. ¿Qué datos necesita el navegador para recalcular las probabilidades al mover la temperatura?
3. ¿Qué pasaría con el sitio si se vuelve a entrenar el modelo y no se ejecuta `14_datos_sitio.py`?
4. ¿Por qué se reserva el espacio del texto antes de que el modelo empiece a escribir?
