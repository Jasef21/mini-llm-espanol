// Mini LLM en español: lógica del sitio. Los datos vienen de datos.js
// (generado por src/14_datos_sitio.py). No se usan librerías externas.

"use strict";

const D = window.DATOS;
const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const reducirMovimiento = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// --- Formato de números en español ---------------------------------------------

function agrupar(n) {
  // Separador de miles con espacio fino, como en los documentos del proyecto: 4 096.
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, " ");
}

function numero(n, decimales = 0) {
  const [entero, frac] = Math.abs(n).toFixed(decimales).split(".");
  return (n < 0 ? "−" : "") + agrupar(entero) + (frac ? "," + frac : "");
}

function millones(n, decimales = 1) {
  return numero(n / 1e6, decimales) + " M";
}

function porcentaje(x, decimales = 1) {
  return numero(x * 100, decimales) + " %";
}

function escapar(texto) {
  return texto.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// --- Tooltip compartido ----------------------------------------------------------

const tooltip = $("tooltip");

function mostrarTooltip(evento, html) {
  tooltip.innerHTML = html;
  tooltip.classList.add("visible");
  const margen = 14;
  const ancho = tooltip.offsetWidth;
  const alto = tooltip.offsetHeight;
  let x = evento.clientX + margen;
  let y = evento.clientY + margen;
  if (x + ancho > window.innerWidth - 8) x = evento.clientX - ancho - margen;
  if (y + alto > window.innerHeight - 8) y = evento.clientY - alto - margen;
  tooltip.style.left = x + "px";
  tooltip.style.top = y + "px";
}

function ocultarTooltip() {
  tooltip.classList.remove("visible");
}

function nodo(tipo, atributos = {}, padre = null) {
  const n = document.createElementNS(SVG, tipo);
  for (const [k, v] of Object.entries(atributos)) n.setAttribute(k, v);
  if (padre) padre.appendChild(n);
  return n;
}

// Ruta de una barra horizontal con el extremo de datos redondeado (4 px) y la base recta.
function rutaBarraH(x, y, ancho, alto, r = 4) {
  r = Math.min(r, ancho, alto / 2);
  return `M${x},${y}H${x + ancho - r}Q${x + ancho},${y} ${x + ancho},${y + r}` +
         `V${y + alto - r}Q${x + ancho},${y + alto} ${x + ancho - r},${y + alto}H${x}Z`;
}

// --- Cifras destacadas -------------------------------------------------------------

// Cada cifra es [etiqueta, valor, formato, detalle]. El valor se muestra con su formato
// final desde el inicio (sin JavaScript o con movimiento reducido no cambia nada) y
// cuenta desde cero la primera vez que entra en pantalla.
function cifras(contenedor, lista) {
  contenedor.innerHTML = lista.map(([etiqueta, valor, formato, detalle]) => `
    <div class="cifra revelar">
      <div class="cifra-etiqueta">${etiqueta}</div>
      <div class="cifra-valor">${formato(valor)}</div>
      ${detalle ? `<div class="cifra-detalle">${detalle}</div>` : ""}
    </div>`).join("");
  contenedor.querySelectorAll(".cifra-valor").forEach((el, i) => contarAlVer(el, lista[i][1], lista[i][2]));
}

function contarAlVer(el, valor, formato) {
  if (reducirMovimiento) return;
  const observador = new IntersectionObserver(([entrada]) => {
    if (!entrada.isIntersecting) return;
    observador.disconnect();
    const duracion = 1100;
    const t0 = performance.now();
    const cuadro = (t) => {
      const avance = Math.min((t - t0) / duracion, 1);
      const suave = 1 - Math.pow(1 - avance, 3);
      el.textContent = formato(avance < 1 ? valor * suave : valor);
      if (avance < 1) requestAnimationFrame(cuadro);
    };
    requestAnimationFrame(cuadro);
  }, { threshold: 0.6 });
  observador.observe(el);
}

// --- Gráfico de barras horizontales (una serie) ----------------------------------------

function barrasHorizontales(contenedor, filas, { formato, tooltipHtml, anchoEtiqueta = 120, maximo = null,
                                                 referencia = null, animar = true }) {
  const altoFila = 30;
  const grosor = 18;
  // Se dibuja al ancho real del contenedor para que el texto no se achique.
  const ancho = Math.max(contenedor.clientWidth, 280);
  const alto = filas.length * altoFila + 8 + (referencia ? 18 : 0);
  const arriba = referencia ? 18 : 0;
  const anchoValor = 56;
  const tope = maximo ?? Math.max(...filas.map((f) => f.valor), referencia ? referencia.valor : 0);
  const escala = (v) => (Math.min(v, tope) / tope) * (ancho - anchoEtiqueta - anchoValor);

  const svg = nodo("svg", { class: "grafico", viewBox: `0 0 ${ancho} ${alto}`, role: "img",
                            "aria-label": contenedor.dataset.titulo || "" });
  nodo("line", { class: "base", x1: anchoEtiqueta, x2: anchoEtiqueta, y1: arriba, y2: alto - 4 }, svg);

  const barras = [];
  filas.forEach((f, i) => {
    const y = arriba + i * altoFila + (altoFila - grosor) / 2;
    const largo = Math.max(escala(f.valor), 1);
    const etiqueta = nodo("text", { x: anchoEtiqueta - 10, y: y + grosor / 2 + 4, "text-anchor": "end" }, svg);
    etiqueta.textContent = f.nombre;
    const barra = nodo("path", { class: "barra", d: rutaBarraH(anchoEtiqueta, y, largo, grosor) }, svg);
    barras.push(barra);
    const valor = nodo("text", { class: "valor", x: anchoEtiqueta + largo + 8, y: y + grosor / 2 + 4 }, svg);
    valor.textContent = formato(f.valor);
    // Zona de interacción más grande que la barra: toda la fila.
    const zona = nodo("rect", { class: "zona", x: 0, y: arriba + i * altoFila, width: ancho, height: altoFila }, svg);
    zona.addEventListener("mousemove", (e) => {
      barras.forEach((b, j) => b.classList.toggle("atenuada", j !== i));
      mostrarTooltip(e, tooltipHtml(f));
    });
    zona.addEventListener("mouseleave", () => {
      barras.forEach((b) => b.classList.remove("atenuada"));
      ocultarTooltip();
    });
  });
  if (referencia) {
    // Línea de referencia vertical, con su etiqueta arriba.
    const x = anchoEtiqueta + escala(referencia.valor);
    nodo("line", { class: "referencia", x1: x, x2: x, y1: 14, y2: alto - 4 }, svg);
    const texto = nodo("text", { class: "referencia-texto", x, y: 10, "text-anchor": "middle" }, svg);
    texto.textContent = referencia.etiqueta;
  }
  contenedor.innerHTML = "";
  contenedor.appendChild(svg);
  if (animar) aparecer(svg); else svg.classList.add("visible");
}

// --- Aparición al hacer scroll -------------------------------------------------------------

const observadorAparicion = new IntersectionObserver((entradas) => {
  for (const entrada of entradas) {
    if (entrada.isIntersecting) {
      entrada.target.classList.add("visible");
      observadorAparicion.unobserve(entrada.target);
    }
  }
}, { threshold: 0.15 });

function aparecer(elemento) {
  if (reducirMovimiento) { elemento.classList.add("visible"); return; }
  observadorAparicion.observe(elemento);
}

// Dibuja ahora y vuelve a dibujar cuando cambia el ancho de la ventana.
function alRedimensionar(dibujar) {
  dibujar();
  let ancho = window.innerWidth;
  let espera = null;
  window.addEventListener("resize", () => {
    if (window.innerWidth === ancho) return;
    ancho = window.innerWidth;
    clearTimeout(espera);
    espera = setTimeout(dibujar, 120);
  });
}

function tabla(contenedor, encabezados, filas) {
  contenedor.innerHTML = `<table><thead><tr>${encabezados.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
    <tbody>${filas.map((f) => `<tr>${f.map((c, i) => `<td class="${i ? "num" : ""}">${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

// --- Portada: el modelo escribiendo ----------------------------------------------------

function portada() {
  const caja = $("escritura");
  const tokens = D.portada.tokens;
  const inicio = 3; // «Era», « una», « noche»: el texto que recibió el modelo
  let temporizador = null;

  // El texto completo va invisible debajo para reservar su alto: así la página no salta
  // mientras se escribe.
  // Lleva el mismo formato que el texto visible (inicio en negrita) para que corte las líneas igual.
  const fantasma = tokens.map((t, i) => `<span class="tok${i < inicio ? " inicio" : ""}">${escapar(t)}</span>`).join("");
  caja.innerHTML = `<div class="fantasma" aria-hidden="true">${fantasma}</div><div class="vivo"></div>`;
  const vivo = caja.querySelector(".vivo");

  function dibujar(hasta) {
    vivo.innerHTML = tokens.slice(0, hasta).map((t, i) => {
      const clases = ["tok"];
      if (i < inicio) clases.push("inicio");
      if (i === hasta - 1 && i >= inicio) clases.push("nuevo");
      return `<span class="${clases.join(" ")}" title="token ${i + 1}">${escapar(t)}</span>`;
    }).join("") + (hasta < tokens.length ? '<span class="cursor"></span>' : "");
    $("escritura-barra").style.transform = `scaleX(${hasta / tokens.length})`;
    // La temperatura 0,7 es la que usó 14_datos_sitio.py para generar este texto.
    $("escritura-conteo").textContent = `Token ${hasta} de ${tokens.length} · temperatura 0,7`;
  }

  function escribir() {
    clearTimeout(temporizador);
    if (reducirMovimiento) { dibujar(tokens.length); return; }
    let i = inicio;
    const paso = () => {
      dibujar(i);
      if (i++ < tokens.length) temporizador = setTimeout(paso, i <= inicio + 1 ? 700 : 110);
    };
    paso();
  }

  $("repetir-escritura").addEventListener("click", escribir);

  // Cifras del proyecto completo.
  const g6 = D.etapa5.g6;
  const lista = [
    [D.portada.parametros, (v) => numero(v / 1e6, 1) + " M", "parámetros"],
    [D.etapa1.libros, (v) => numero(v), "novelas españolas"],
    [8, (v) => numero(v), "etapas documentadas"],
    [Math.exp(g6.mejor_val), (v) => numero(v), "perplejidad final"],
  ];
  const ul = $("portada-cifras");
  ul.innerHTML = lista.map(([v, f, texto]) => `<li><b>${f(v)}</b><span>${texto}</span></li>`).join("");
  ul.querySelectorAll("b").forEach((b, i) => contarAlVer(b, lista[i][0], lista[i][1]));
  // Empieza a escribir cuando la portada está a la vista.
  escribir();
}

// --- Etapa 1 ------------------------------------------------------------------------------

function etapa1() {
  const e = D.etapa1;
  const autores = e.por_autor.length;

  cifras($("cifras-1"), [
    ["Libros", e.libros, (v) => numero(v), `${autores} autores españoles, 1870-1920`],
    ["Caracteres", e.caracteres, (v) => millones(v), "después de limpiar"],
    ["Palabras", e.palabras, (v) => millones(v), `${numero(e.palabras_distintas / 1000)} mil distintas`],
    ["Caracteres distintos", e.caracteres_distintos, (v) => numero(v), "letras, signos y números"],
  ]);

  const quitado = 1 - e.despues_limpieza / e.antes_limpieza;
  $("nota-limpieza").textContent =
    `Un párrafo real de «${e.ejemplo_limpieza.titulo}» (${e.ejemplo_limpieza.autor}). En todo el corpus, la limpieza ` +
    `pasó de ${numero(e.antes_limpieza / 1e6, 1)} a ${numero(e.despues_limpieza / 1e6, 1)} millones de caracteres: se quitó un ` +
    `${porcentaje(quitado)} que no era parte de las obras.`;

  // Resaltar los cambios en ambos lados.
  const antes = escapar(e.ejemplo_limpieza.antes)
    .replace(/--/g, '<span class="m-antes">--</span>')
    .replace(/(^|[^\wáéíóúñ])á(?=[^\wáéíóúñ])/g, '$1<span class="m-antes">á</span>')
    .replace(/\n/g, '<span class="salto">↵</span>\n');
  // En despues_marcado, cada «á» antigua llega como el símbolo U+E000 (ver 14_datos_sitio.py).
  const despues = escapar(e.ejemplo_limpieza.despues_marcado)
    .replace(/—/g, '<span class="m-despues">—</span>')
    .replace(//g, '<span class="m-despues">a</span>');
  $("limpieza-antes").innerHTML = antes;
  $("limpieza-despues").innerHTML = despues;

  // Caracteres por autor.
  const filas = e.por_autor.map(([nombre, caracteres]) => ({ nombre, valor: caracteres }));
  alRedimensionar(() => barrasHorizontales($("grafico-autores"), filas, {
    formato: (v) => numero(v / 1e6, 1),
    tooltipHtml: (f) => `<b>${f.nombre}</b><br>${numero(f.valor)} caracteres<br>${porcentaje(f.valor / e.caracteres)} del corpus`,
    anchoEtiqueta: 112,
  }));
  tabla($("tabla-autores"), ["Autor", "Caracteres", "Del corpus"],
        filas.map((f) => [f.nombre, numero(f.valor), porcentaje(f.valor / e.caracteres)]));

  // División entrenamiento / validación.
  const total = e.train + e.val;
  const partes = [
    { nombre: "Entrenamiento", valor: e.train, color: "var(--serie-1)", tinta: "var(--texto-serie-1)" },
    { nombre: "Validación", valor: e.val, color: "var(--serie-2)", tinta: "var(--texto-serie-2)" },
  ];
  const barra = $("division");
  barra.setAttribute("aria-label", partes.map((p) => `${p.nombre}: ${porcentaje(p.valor / total)}`).join(", "));
  barra.innerHTML = partes.map((p) =>
    `<div style="flex:${p.valor};background:${p.color};color:${p.tinta}">${porcentaje(p.valor / total)}</div>`).join("");
  barra.querySelectorAll("div").forEach((div, i) => {
    div.addEventListener("mousemove", (ev) => mostrarTooltip(ev,
      `<b>${partes[i].nombre}</b><br>${numero(partes[i].valor)} caracteres<br>${porcentaje(partes[i].valor / total)}`));
    div.addEventListener("mouseleave", ocultarTooltip);
  });
  $("leyenda-division").innerHTML = partes.map((p) =>
    `<span><i style="background:${p.color}"></i>${p.nombre} · ${millones(p.valor)} de caracteres</span>`).join("");
}

// --- Piezas compartidas por las etapas 2 a 8 ------------------------------------------------

// Un token tal como se muestra: el espacio inicial como «·» y el salto de línea como «↵».
function verToken(t) {
  return escapar(t).replace(/^ /, '<span class="espacio">·</span>').replace(/\n/g, '<span class="espacio">↵</span>');
}

function textoToken(t) {
  return t.replace(/^ /, "").replace(/\n/g, "↵");
}

// Muestra texto del modelo con un párrafo por cada salto doble, como en las novelas.
function parrafos(elemento, texto, maximo = Infinity) {
  const partes = texto.split(/\n{2,}/).map((s) => s.trim()).filter(Boolean);
  const visibles = partes.slice(0, maximo);
  elemento.innerHTML = visibles.map((s) => `<p>${escapar(s).replace(/\n/g, "<br>")}</p>`).join("") +
    (partes.length > maximo ? "<p>…</p>" : "");
}

// Botones de opción única. Llama a alElegir(valor) al inicio y en cada cambio.
function segmentos(contenedor, opciones, alElegir, inicial = opciones[0].valor) {
  contenedor.innerHTML = opciones.map((o) =>
    `<button class="boton" type="button" data-valor="${escapar(String(o.valor))}" aria-pressed="false">${o.etiqueta}</button>`).join("");
  const botones = [...contenedor.querySelectorAll("button")];
  const elegir = (valor) => {
    botones.forEach((b) => b.setAttribute("aria-pressed", b.dataset.valor === String(valor)));
    alElegir(valor);
  };
  botones.forEach((b) => b.addEventListener("click", () => elegir(b.dataset.valor)));
  elegir(String(inicial));
}

// Ejecuta una vez cuando el elemento entra en pantalla.
function alVer(elemento, accion) {
  const observador = new IntersectionObserver(([entrada]) => {
    if (entrada.isIntersecting) { observador.disconnect(); accion(); }
  }, { threshold: 0.35 });
  observador.observe(elemento);
}

// Gráfico de líneas con varias series, cruz al pasar el mouse y etiquetas al final de cada línea.
function lineas(contenedor, { x, series, formatoY, formatoX, alto = 280 }) {
  const ancho = Math.max(contenedor.clientWidth, 280);
  const m = { arriba: 12, derecha: 96, abajo: 28, izquierda: 44 };
  const todos = series.flatMap((s) => s.valores);
  const minY = Math.floor(Math.min(...todos) * 5) / 5;
  const maxY = Math.ceil(Math.max(...todos) * 5) / 5;
  const ex = (v) => m.izquierda + (v - x[0]) / (x[x.length - 1] - x[0]) * (ancho - m.izquierda - m.derecha);
  const ey = (v) => m.arriba + (maxY - v) / (maxY - minY) * (alto - m.arriba - m.abajo);

  const svg = nodo("svg", { class: "grafico", viewBox: `0 0 ${ancho} ${alto}`, role: "img",
                            "aria-label": series.map((s) => s.nombre).join(" y ") });
  const pasoY = (maxY - minY) > 1.2 ? 0.4 : 0.2;
  for (let v = minY; v <= maxY + 1e-9; v += pasoY) {
    nodo("line", { class: "rejilla", x1: m.izquierda, x2: ancho - m.derecha, y1: ey(v), y2: ey(v) }, svg);
    nodo("text", { x: m.izquierda - 8, y: ey(v) + 4, "text-anchor": "end" }, svg).textContent = formatoY(v);
  }
  const marcas = ancho < 520 ? [5000, 10000] : [2000, 4000, 6000, 8000, 10000];
  for (const v of [x[0], ...marcas.filter((v) => v > x[0])]) {
    nodo("text", { x: ex(v), y: alto - 8, "text-anchor": "middle" }, svg).textContent = formatoX(v);
  }
  nodo("line", { class: "base", x1: m.izquierda, x2: ancho - m.derecha, y1: alto - m.abajo, y2: alto - m.abajo }, svg);

  // Etiquetas al final: se separan si quedan muy juntas.
  const finales = series.map((s) => ({ s, y: ey(s.valores[s.valores.length - 1]) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < finales.length; i++) if (finales[i].y - finales[i - 1].y < 16) finales[i].y = finales[i - 1].y + 16;

  series.forEach((s) => {
    const d = s.valores.map((v, i) => `${i ? "L" : "M"}${ex(x[i]).toFixed(1)},${ey(v).toFixed(1)}`).join("");
    nodo("path", { class: "linea", d, style: `stroke:${s.color}` }, svg);
  });
  finales.forEach(({ s, y }) => {
    const ultimo = s.valores[s.valores.length - 1];
    nodo("circle", { class: "punto-final", cx: ex(x[x.length - 1]), cy: ey(ultimo), r: 4, style: `fill:${s.color}` }, svg);
    const t = nodo("text", { class: "valor", x: ex(x[x.length - 1]) + 10, y: y + 4 }, svg);
    t.textContent = `${s.corto} · ${formatoY(ultimo)}`;
  });

  const cruz = nodo("line", { class: "cruz", y1: m.arriba, y2: alto - m.abajo, visibility: "hidden" }, svg);
  const puntos = series.map((s) => nodo("circle", { class: "punto", r: 4, style: `fill:${s.color}`, visibility: "hidden" }, svg));
  const zona = nodo("rect", { class: "zona", x: m.izquierda, y: 0, width: ancho - m.izquierda - m.derecha, height: alto }, svg);
  zona.addEventListener("mousemove", (e) => {
    const caja = svg.getBoundingClientRect();
    const px = (e.clientX - caja.left) * (ancho / caja.width);
    let i = 0;
    x.forEach((v, j) => { if (Math.abs(ex(v) - px) < Math.abs(ex(x[i]) - px)) i = j; });
    cruz.setAttribute("x1", ex(x[i])); cruz.setAttribute("x2", ex(x[i])); cruz.setAttribute("visibility", "visible");
    puntos.forEach((p, k) => {
      p.setAttribute("cx", ex(x[i])); p.setAttribute("cy", ey(series[k].valores[i])); p.setAttribute("visibility", "visible");
    });
    mostrarTooltip(e, `<b>Paso ${formatoX(x[i])}</b><br>` +
      series.map((s) => `<i class="muestra-color" style="background:${s.color}"></i>${s.nombre}: ${formatoY(s.valores[i], 3)}`).join("<br>"));
  });
  zona.addEventListener("mouseleave", () => {
    cruz.setAttribute("visibility", "hidden");
    puntos.forEach((p) => p.setAttribute("visibility", "hidden"));
    ocultarTooltip();
  });
  contenedor.innerHTML = "";
  contenedor.appendChild(svg);
  aparecer(svg);
}

// --- Etapa 2: el tokenizador --------------------------------------------------------------------

function etapa2() {
  const e = D.etapa2;
  cifras($("cifras-2"), [
    ["Vocabulario BPE", e.vocab_bpe, (v) => numero(v), `frente a ${e.vocab_caracteres} letras y signos`],
    ["Tokens por palabra", e.tokens_por_palabra_bpe, (v) => numero(v, 2), `${numero(e.tokens_por_palabra_caracteres, 2)} cortando por letras`],
    ["Texto más corto", e.tokens_por_palabra_caracteres / e.tokens_por_palabra_bpe, (v) => numero(v, 1) + " veces", "menos tokens para el mismo texto"],
    ["Corpus en tokens", e.tokens_train + e.tokens_val, (v) => millones(v), `${millones(e.tokens_train)} para entrenar`],
  ]);

  // Comparación de una frase.
  const mostrarFrase = (i) => {
    const ej = e.ejemplos[i];
    const fila = (titulo, piezas, ids, clase) => `
      <div class="fila-tokens">
        <div class="fila-titulo">${titulo}<span>${piezas.length} tokens</span></div>
        <div class="chips ${clase}">${piezas.map((t, k) =>
          `<span class="chip" style="--k:${k}"${ids ? ` data-id="${ids[k]}"` : ""}>${verToken(t)}</span>`).join("")}</div>
      </div>`;
    const caja = $("comparacion-2");
    caja.innerHTML = fila("Por letras", ej.caracteres, null, "chips-letras") + fila("BPE", ej.bpe, ej.ids, "chips-bpe");
    caja.querySelectorAll("[data-id]").forEach((chip) => {
      chip.addEventListener("mousemove", (ev) => mostrarTooltip(ev, `Token nº <b>${numero(Number(chip.dataset.id))}</b>`));
      chip.addEventListener("mouseleave", ocultarTooltip);
    });
  };
  segmentos($("frases-2"), e.ejemplos.map((ej, i) => ({ valor: i, etiqueta: escapar(ej.texto.length > 26 ? ej.texto.slice(0, 24) + "…" : ej.texto) })),
            (v) => mostrarFrase(Number(v)));

  // Animación de BPE.
  let temporizador = null;
  let palabra = Object.keys(e.animaciones)[0];
  const dibujarEstado = (estados, k) => {
    const actual = estados[k].piezas;
    const previo = k ? estados[k - 1].piezas : null;
    // La pieza nueva es la primera posición donde cambia respecto del paso anterior.
    let nueva = -1;
    if (previo) for (let j = 0; j < actual.length; j++) if (actual[j] !== previo[j]) { nueva = j; break; }
    $("bpe").innerHTML = actual.map((t, j) => `<span class="chip${j === nueva ? " unido" : ""}">${verToken(t)}</span>`).join("");
    $("bpe-paso").innerHTML = k === 0
      ? `Paso 0 · una pieza por letra: <b>${actual.length} tokens</b>`
      : `Paso ${k} de ${estados.length - 1} · une «${escapar(textoToken(actual[nueva] || ""))}», unión nº ${numero(estados[k].union + 1)} de ${numero(e.vocab_bpe)} · <b>${actual.length} ${actual.length === 1 ? "token" : "tokens"}</b>`;
  };
  const animar = () => {
    clearTimeout(temporizador);
    const estados = e.animaciones[palabra];
    if (reducirMovimiento) { dibujarEstado(estados, estados.length - 1); return; }
    let k = 0;
    const paso = () => {
      dibujarEstado(estados, k);
      if (++k < estados.length) temporizador = setTimeout(paso, k === 1 ? 1100 : 850);
    };
    paso();
  };
  let visto = false;
  segmentos($("palabras-2"), Object.keys(e.animaciones).map((p) => ({ valor: p, etiqueta: escapar(p.trim()) })), (v) => {
    palabra = v;
    if (visto) animar(); else dibujarEstado(e.animaciones[palabra], 0);
  });
  alVer($("bpe"), () => { visto = true; animar(); });
  $("repetir-bpe").addEventListener("click", animar);

  $("primeras-uniones").innerHTML = e.primeras_uniones.map((t) => `<span class="chip">${verToken(t)}</span>`).join("");
  $("ultimas-uniones").innerHTML = e.ultimas_uniones.map((t) => `<span class="chip">${verToken(t)}</span>`).join("");
}

// --- Etapa 3: bigramas ------------------------------------------------------------------------------

function etapa3() {
  const e = D.etapa3;
  cifras($("cifras-3"), [
    ["Al azar", D.etapa2.vocab_bpe, (v) => numero(v), "perplejidad: duda entre todos los tokens"],
    ["Contando pares", e.perplejidad_conteo, (v) => numero(v), "perplejidad"],
    ["Red neuronal", e.perplejidad_red, (v) => numero(v), "perplejidad, aprendiendo desde cero"],
    ["Pares vistos", e.pares_vistos, (v) => numero(v), `${porcentaje(e.pares_vistos / e.pares_posibles)} de los ${millones(e.pares_posibles)} posibles`],
  ]);

  const mostrar = (previo) => {
    const tabla_ = e.tablas[previo];
    const filas = tabla_.siguientes.map(([t, p]) => ({ nombre: textoToken(t) || "·", valor: p }));
    $("nota-bigramas").textContent =
      `«${textoToken(previo)}» aparece ${numero(tabla_.total)} veces en el texto de entrenamiento. Estas son las 8 continuaciones más frecuentes.`;
    const dibujar = () => barrasHorizontales($("grafico-bigramas"), filas, {
      formato: (v) => porcentaje(v, 1),
      tooltipHtml: (f) => `Después de «${escapar(textoToken(previo))}» viene <b>«${escapar(f.nombre)}»</b><br>${porcentaje(f.valor, 1)} de las veces`,
      anchoEtiqueta: 80,
    });
    dibujar();
    tabla($("tabla-bigramas"), ["Siguiente token", "Probabilidad"], filas.map((f) => [escapar(f.nombre), porcentaje(f.valor, 1)]));
    return dibujar;
  };
  let redibujar = null;
  segmentos($("previos-3"), Object.keys(e.tablas).map((t) => ({ valor: t, etiqueta: `«${escapar(textoToken(t))}»` })),
            (v) => { redibujar = mostrar(v); });
  alRedimensionar(() => redibujar && redibujar());
  parrafos($("texto-bigramas"), e.texto);
}

// --- Etapa 4: el Transformer ----------------------------------------------------------------------------

function etapa4() {
  const e = D.etapa4;
  const cortos = ["A · Solo embeddings", "B · + Posición", "C · Atención, 1 cabeza", "D · 6 cabezas",
                  "E · + MLP y normalización", "F · 6 bloques sin residual", "G · 6 bloques completos"];
  const filas = e.variantes.map((v, i) => ({ ...v, nombre: cortos[i] }));
  const cortisimos = ["A · Embeddings", "B · Posición", "C · 1 cabeza", "D · 6 cabezas", "E · MLP y norma", "F · Sin residual", "G · Completo"];
  alRedimensionar(() => barrasHorizontales($("grafico-variantes"), filas.map((f, i) => ({
    ...f, valor: f.perplejidad, nombre: $("grafico-variantes").clientWidth < 520 ? cortisimos[i] : f.nombre })), {
    formato: (v) => numero(v),
    tooltipHtml: (f) => `<b>${escapar(f.nombre)}</b><br>Perplejidad ${numero(f.perplejidad)}<br>${millones(f.parametros)} de parámetros<br>${f.segundos} s de entrenamiento`,
    anchoEtiqueta: $("grafico-variantes").clientWidth < 520 ? 112 : 190,
    referencia: { valor: D.etapa3.perplejidad_red, etiqueta: "Bigramas · 105" },
  }));
  tabla($("tabla-variantes"), ["Variante", "Parámetros", "Pérdida val", "Perplejidad", "Tiempo"],
        e.variantes.map((v) => [escapar(v.nombre), millones(v.parametros), numero(v.val, 3), numero(v.perplejidad), `${v.segundos} s`]));

  // Mapa de atención sobre la frase.
  const a = e.atencion;
  const n = a.tokens.length;
  let capa = a.mejor.capa, cabeza = a.mejor.cabeza, desde = n - 1;
  $("nota-atencion").innerHTML =
    `Modelo final, después del entrenamiento de la etapa 5. Elige una palabra para ver a cuáles anteriores mira para predecir lo que sigue. ` +
    `Cuanto más oscuro el fondo, más atención. La cabeza que más mira a «señora» desde «ella» es la capa ${a.mejor.capa + 1}, cabeza ${a.mejor.cabeza + 1}, con un ${porcentaje(a.mejor.valor, 0)}.`;
  const opciones = (sel, valor) => {
    sel.innerHTML = Array.from({ length: a.capas.length }, (_, i) => `<option value="${i}">${i + 1}</option>`).join("");
    sel.value = valor;
  };
  opciones($("capa-atencion"), capa);
  opciones($("cabeza-atencion"), cabeza);

  const dibujar = () => {
    const pesos = a.capas[capa][cabeza][desde];
    const maximo = Math.max(...pesos.slice(0, desde + 1));
    $("escala-max").textContent = porcentaje(maximo, 0);
    $("atencion").innerHTML = a.tokens.map((t, j) => {
      if (j > desde) return `<button type="button" class="chip-atencion futuro" data-j="${j}" title="Todavía no escrito: no se puede mirar">${verToken(t)}</button>`;
      const w = pesos[j] / maximo;
      const clases = ["chip-atencion"];
      if (j === desde) clases.push("desde");
      if (w > 0.55) clases.push("oscuro");
      return `<button type="button" class="${clases.join(" ")}" data-j="${j}" style="--w:${(w * 100).toFixed(0)}%" aria-pressed="${j === desde}">${verToken(t)}</button>`;
    }).join("");
    const orden = pesos.slice(0, desde + 1).map((p, j) => [p, j]).sort((x, y) => y[0] - x[0]).slice(0, 3);
    $("lectura-atencion").innerHTML = `Desde <b>«${escapar(textoToken(a.tokens[desde]))}»</b>, esta cabeza mira sobre todo a ` +
      orden.map(([p, j]) => `«${escapar(textoToken(a.tokens[j]))}» (${porcentaje(p, 0)})`).join(", ") + ".";
    $("atencion").querySelectorAll(".chip-atencion").forEach((b) => {
      const j = Number(b.dataset.j);
      if (j <= desde) {
        b.addEventListener("mousemove", (ev) => mostrarTooltip(ev,
          `«${escapar(textoToken(a.tokens[desde]))}» mira a «${escapar(textoToken(a.tokens[j]))}»<br><b>${porcentaje(a.capas[capa][cabeza][desde][j], 1)}</b> de su atención`));
        b.addEventListener("mouseleave", ocultarTooltip);
      }
      b.addEventListener("click", () => { desde = j; ocultarTooltip(); dibujar(); });
    });
  };
  $("capa-atencion").addEventListener("change", (ev) => { capa = Number(ev.target.value); dibujar(); });
  $("cabeza-atencion").addEventListener("change", (ev) => { cabeza = Number(ev.target.value); dibujar(); });
  dibujar();
}

// --- Etapa 5: el entrenamiento largo --------------------------------------------------------------------

function etapa5() {
  const e = D.etapa5;
  const pasos = e.g6.paso;
  cifras($("cifras-5"), [
    ["Pasos", pasos[pasos.length - 1], (v) => numero(v), "para cada modelo"],
    ["Tiempo", e.minutos.g6, (v) => numero(v) + " min", `${e.minutos.e1} min el de 1 bloque`],
    ["Memoria de GPU", e.g6.memoria_gb, (v) => numero(v, 1) + " GB", "de los 6 GB de la tarjeta"],
    ["Perplejidad", Math.exp(e.g6.mejor_val), (v) => numero(v), `${numero(Math.exp(e.e1.mejor_val))} con 1 bloque`],
  ]);

  const desde = 1; // se omite el paso 0 (8,35) para ver el detalle
  const series = [
    { nombre: "6 bloques, 12,3 M parámetros", corto: "6 bloques", valores: e.g6.val.slice(desde), color: "var(--serie-1)" },
    { nombre: "1 bloque, 3,4 M parámetros", corto: "1 bloque", valores: e.e1.val.slice(desde), color: "var(--serie-2)" },
  ];
  $("leyenda-curvas").innerHTML = series.map((s) => `<span><i style="background:${s.color}"></i>${s.nombre}</span>`).join("");
  alRedimensionar(() => lineas($("grafico-curvas"), {
    x: pasos.slice(desde), series,
    formatoY: (v, d = 1) => numero(v, d),
    formatoX: (v) => numero(v),
    alto: window.innerWidth < 600 ? 220 : 280,
  }));
  tabla($("tabla-curvas"), ["Paso", "6 bloques", "1 bloque"],
        pasos.map((p, i) => [numero(p), numero(e.g6.val[i], 3), numero(e.e1.val[i], 3)]));

  // Muestras de texto a lo largo del entrenamiento.
  const claves = Object.keys(e.g6.muestras).map(Number).sort((x, y) => x - y);
  const deslizador = $("paso-muestra");
  deslizador.max = claves.length - 1;
  const mostrar = (i) => {
    deslizador.value = i;
    $("paso-valor").textContent = numero(claves[i]);
    parrafos($("muestra"), e.g6.muestras[String(claves[i])]);
  };
  let temporizador = null;
  deslizador.addEventListener("input", () => { clearInterval(temporizador); mostrar(Number(deslizador.value)); });
  $("reproducir-muestras").addEventListener("click", () => {
    clearInterval(temporizador);
    let i = 0;
    mostrar(i);
    temporizador = setInterval(() => { if (++i >= claves.length) clearInterval(temporizador); else mostrar(i); }, 1600);
  });
  mostrar(claves.length - 1);

  // Escalera de perplejidad del proyecto.
  const escalones = [
    ["Al azar", D.etapa2.vocab_bpe, "Etapa 3"],
    ["Bigramas", D.etapa3.perplejidad_red, "Etapa 3"],
    ["Transformer, entrenamiento corto", D.etapa4.variantes[6].perplejidad, "Etapa 4"],
    ["Transformer, entrenamiento largo", Math.exp(e.g6.mejor_val), "Etapa 5"],
  ];
  $("escalera").innerHTML = escalones.map(([nombre, valor, etapa], i) => `
    <div class="escalon${i === escalones.length - 1 ? " final" : ""}">
      <span class="escalon-etapa">${etapa}</span>
      <b>${numero(valor)}</b>
      <span>${nombre}</span>
    </div>`).join('<div class="escalon-flecha" aria-hidden="true">→</div>');
}

// --- Etapa 6: la generación -------------------------------------------------------------------------------

function etapa6() {
  const e = D.etapa6;
  $("nota-temperatura").innerHTML = `Después de <b>«${escapar(e.inicio)}»</b>, los 12 tokens más probables de los ${numero(e.logits.length)}. ` +
    `Al mover la temperatura, las probabilidades se recalculan en tu navegador con los puntajes reales del modelo.`;

  const probabilidades = (temperatura) => {
    const z = e.logits.map((l) => l / temperatura);
    const max = Math.max(...z);
    const ex = z.map((v) => Math.exp(v - max));
    const suma = ex.reduce((s, v) => s + v, 0);
    return ex.map((v) => v / suma);
  };
  const tope = probabilidades(0.3)[e.top[0][0]];
  const dibujar = () => {
    const temperatura = Number($("temperatura").value);
    $("temperatura-valor").textContent = numero(temperatura, 1);
    const p = probabilidades(temperatura);
    const ordenadas = [...p].sort((x, y) => y - x);
    const top10 = ordenadas.slice(0, 10).reduce((s, v) => s + v, 0);
    $("resumen-temperatura").innerHTML = `
      <div class="cifra"><div class="cifra-etiqueta">Favorito</div><div class="cifra-valor">${porcentaje(ordenadas[0], 1)}</div><div class="cifra-detalle">«${escapar(textoToken(e.top[0][1]))}»</div></div>
      <div class="cifra"><div class="cifra-etiqueta">Los 10 primeros suman</div><div class="cifra-valor">${porcentaje(top10, 0)}</div><div class="cifra-detalle">el resto se reparte entre ${numero(e.logits.length - 10)} tokens</div></div>`;
    const filas = e.top.map(([id, t]) => ({ nombre: textoToken(t), valor: p[id] }));
    barrasHorizontales($("grafico-temperatura"), filas, {
      formato: (v) => porcentaje(v, 1),
      tooltipHtml: (f) => `<b>«${escapar(f.nombre)}»</b><br>${porcentaje(f.valor, 2)} con temperatura ${numero(temperatura, 1)}`,
      anchoEtiqueta: 90, maximo: tope, animar: false,
    });
    tabla($("tabla-temperatura"), ["Token", "Probabilidad"], filas.map((f) => [escapar(f.nombre), porcentaje(f.valor, 2)]));
  };
  $("temperatura").addEventListener("input", dibujar);
  alRedimensionar(dibujar);

  const lecturas = {
    "0.3": "Correcto pero monótono, con tendencia a repetir: «en el fondo de la calle, en el fondo de un patio».",
    "0.7": "El mejor equilibrio. Aparecen personajes de «Cañas y barro» (Neleta) y un diálogo bien armado.",
    "1.0": "Más variado, pero con frases sin sentido: «la lluvia en la república».",
    "1.5": "Se desarma y deja de formar palabras.",
  };
  segmentos($("botones-temperatura"), Object.keys(e.temperaturas).map((t) => ({ valor: t, etiqueta: numero(Number(t), 1) })), (t) => {
    parrafos($("texto-temperatura"), e.temperaturas[t]);
    $("lectura-temperatura").textContent = lecturas[t] || "";
  }, "0.7");

  parrafos($("texto-codicioso"), e.codiciosa);

  const nombresFiltro = { "puro": "Muestreo puro", "top-k 50": "Top-k 50", "top-p 0,9": "Top-p 0,9" };
  segmentos($("botones-filtros"), Object.keys(e.filtros).map((f) => ({ valor: f, etiqueta: nombresFiltro[f] || escapar(f) })),
            (f) => parrafos($("texto-filtro"), e.filtros[f]), "top-p 0,9");

  const m = e.memorizacion;
  alRedimensionar(() => barrasHorizontales($("grafico-memoria"), [
    { nombre: "Texto del modelo", valor: m.pct_generado },
    { nombre: "Texto real nunca visto", valor: m.pct_validacion },
  ], {
    formato: (v) => porcentaje(v, 1),
    tooltipHtml: (f) => `<b>${f.nombre}</b><br>${porcentaje(f.valor, 1)} de sus secuencias de 8 tokens están en el corpus`,
    anchoEtiqueta: 150,
  }));
  const sinCoincidencias = m.largos_por_muestra.filter((v) => v === 0).length;
  $("lectura-memoria").innerHTML = `El tramo copiado más largo tiene ${m.tramo_mas_largo_tokens} tokens y es una fórmula de diálogo: ` +
    `<b>«${escapar(m.tramo_mas_largo.replace(/^[\s.]+/, "").replace(/\s*\n+\s*/g, " "))}»</b>. En ${sinCoincidencias} de las ${m.largos_por_muestra.length} muestras no hubo ninguna coincidencia.`;

  parrafos($("texto-pregunta"), e.pregunta["1"], 4);
}

// --- Etapa 8: demo y API -------------------------------------------------------------------------------------

function etapa8() {
  const e = D.etapa8;
  cifras($("cifras-8"), [
    ["Pesos de la demo", e.safetensors_mb, (v) => numero(v, 1) + " MB", `de ${numero(e.pt_mb, 1)} MB del entrenamiento`],
    ["200 tokens en CPU", e.cpu_segundos_200, (v) => numero(v, 1) + " s", "con 2 núcleos, sin GPU"],
    ["Salida máxima", 300, (v) => numero(v), "tokens por pedido"],
    ["Entrada máxima", 1000, (v) => numero(v), "caracteres por pedido"],
  ]);
  alRedimensionar(() => barrasHorizontales($("grafico-pesos"), [
    { nombre: "Entrenamiento (.pt)", valor: e.pt_mb },
    { nombre: "Demo (.safetensors)", valor: e.safetensors_mb },
  ], {
    formato: (v) => numero(v, 1) + " MB",
    tooltipHtml: (f) => `<b>${f.nombre}</b><br>${numero(f.valor, 1)} MB`,
    anchoEtiqueta: 150,
  }));
}

// --- Navegación: marcar la etapa visible ---------------------------------------------------

function navegacion() {
  const enlaces = [...document.querySelectorAll(".nav-etapas a")];
  const secciones = enlaces.map((a) => document.querySelector(a.getAttribute("href")));
  const observador = new IntersectionObserver((entradas) => {
    for (const entrada of entradas) {
      if (entrada.isIntersecting) {
        enlaces.forEach((a) => a.classList.toggle("activa", a.getAttribute("href") === "#" + entrada.target.id));
        // Si el menú no cabe, se desplaza para que la etapa activa quede a la vista.
        const activa = enlaces.find((a) => a.classList.contains("activa"));
        const barra = activa && activa.parentElement;
        if (barra && barra.scrollWidth > barra.clientWidth) {
          barra.scrollTo({ left: activa.offsetLeft - barra.offsetLeft - 24, behavior: reducirMovimiento ? "auto" : "smooth" });
        }
      }
    }
  }, { rootMargin: "-40% 0px -55% 0px" });
  secciones.forEach((s) => s && observador.observe(s));
}

// --- Barra de avance de lectura ------------------------------------------------------------

function progreso() {
  const barra = $("progreso");
  const actualizar = () => {
    const total = document.documentElement.scrollHeight - window.innerHeight;
    barra.style.transform = `scaleX(${total > 0 ? Math.min(window.scrollY / total, 1) : 0})`;
  };
  window.addEventListener("scroll", actualizar, { passive: true });
  actualizar();
}

portada();
etapa1();
etapa2();
etapa3();
etapa4();
etapa5();
etapa6();
etapa8();
navegacion();
progreso();
document.querySelectorAll(".etapa-cabecera, .tarjeta, .cifra, .hallazgo, .pasos li").forEach((el) => {
  el.classList.add("revelar");
  aparecer(el);
});
