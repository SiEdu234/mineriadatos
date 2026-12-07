/* Visualizaciones de evaluación. Todas las cifras proceden de los datos recibidos. */
const LABELS = { negative: "Negativo", neutral: "Neutral", positive: "Positivo" };
const COLORS = ["#176f69", "#b65135", "#6850a2", "#386da4"];
const nf = new Intl.NumberFormat("es-EC");
const number = value => nf.format(value);
const decimal = value => Number.isFinite(value) ? value.toFixed(4).replace(".", ",") : "—";
const percentage = value => `${(value * 100).toFixed(1).replace(".", ",")} %`;
const divide = (a, b) => b ? a / b : 0;
const sum = values => values.reduce((a, b) => a + b, 0);
const label = name => LABELS[name] || name;

function el(tag, properties = {}, ...children) {
  const node = document.createElement(tag);
  Object.entries(properties).forEach(([key, value]) => {
    if (key === "className") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "style") Object.assign(node.style, value);
    else if (value !== undefined && value !== null) node.setAttribute(key, value);
  });
  children.flat().filter(Boolean).forEach(child => node.append(child));
  return node;
}
function svgNode(tag, properties, text = "") {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(properties).forEach(([key, value]) => node.setAttribute(key, value));
  node.textContent = text;
  return node;
}
function paragraph(text, className = "") { return el("p", { text, className }); }
function section(title, intro) {
  return el("section", { className: "eval-section" }, el("h3", { text: title }), intro && paragraph(intro, "eval-intro"));
}
function say(text) {
  return el("aside", { className: "eval-say" }, el("strong", { text: "Cómo decirlo" }), paragraph(text));
}
function selectField(title, values, chosen, change) {
  const select = el("select", { "aria-label": title, onchange: event => change(event.target.value) });
  values.forEach(([value, text]) => {
    const option = el("option", { value, text });
    option.selected = value === chosen;
    select.append(option);
  });
  return el("label", { className: "eval-field" }, el("span", { text: title }), select);
}

function calculate(cm, target) {
  const total = sum(cm.flat());
  const support = sum(cm[target]);
  const predicted = sum(cm.map(row => row[target]));
  const tp = cm[target][target];
  const fn = support - tp;
  const fp = predicted - tp;
  const tn = total - tp - fn - fp;
  const precision = divide(tp, tp + fp);
  const recall = divide(tp, tp + fn);
  return { total, support, predicted, tp, fn, fp, tn, precision, recall,
    f1: divide(2 * precision * recall, precision + recall),
    accuracy: divide(sum(cm.map((row, i) => row[i])), total) };
}
function cellMeaning(row, column, target) {
  if (row === target && column === target) return ["VP", "verdadero positivo", "Identificó correctamente la clase seleccionada."];
  if (row === target) return ["FN", "falso negativo", "La reseña pertenecía a la clase seleccionada, pero el modelo eligió otra."];
  if (column === target) return ["FP", "falso positivo", "El modelo asignó la clase seleccionada a una reseña de otra clase."];
  return ["VN", "verdadero negativo", "La reseña no pertenecía a la clase seleccionada y el modelo tampoco la predijo como esa clase."];
}

function renderComparison(container, state, classes, models) {
  const root = section("Comparación de modelos", "Estos resultados corresponden al conjunto seleccionado. Las métricas de entrenamiento describen ajuste; la comparación principal del proyecto utiliza prueba.");
  const values = Object.entries(models).map(([name, splits]) => {
    const record = splits[state.partition];
    const perClass = classes.map((_, i) => calculate(record.cm, i));
    const mean = key => sum(perClass.map(r => r[key])) / classes.length;
    const auc = Number.isFinite(record.metrics?.auc) ? record.metrics.auc : sum(classes.map(c => record.roc?.[c]?.auc || 0)) / classes.length;
    return { name, accuracy: perClass[0].accuracy, precision: mean("precision"), recall: mean("recall"), f1: mean("f1"), auc };
  });
  const best = values.reduce((a, b) => a.f1 >= b.f1 ? a : b);
  const table = el("table", { className: "eval-metrics-table" });
  table.append(el("thead", {}, el("tr", {}, ...["Modelo", "Accuracy", "Precisión macro", "Recall macro", "F1 macro", "AUC macro OvR"].map(text => el("th", { text, scope: "col" })))));
  const body = el("tbody");
  values.forEach(row => body.append(el("tr", { className: row.name === state.model ? "eval-selected-row" : "" }, el("th", { text: row.name, scope: "row" }), ...["accuracy", "precision", "recall", "f1", "auc"].map(key => el("td", { text: decimal(row[key]) })))));
  table.append(body);
  root.append(el("div", { className: "eval-table-wrap" }, table), paragraph(`El mayor F1 macro de este conjunto corresponde a ${best.name}: ${decimal(best.f1)}. AUC macro OvR es el promedio de las tres AUC de clase; no representa accuracy.`, "eval-note"));
  container.replaceChildren(root);
}

function renderMatrix(container, state, classes, record) {
  const cm = record.cm;
  const target = classes.indexOf(state.target);
  const derived = calculate(cm, target);
  const title = `Matriz de confusión · ${state.model}`;
  const root = section(title, "Filas: sentimiento real. Columnas: sentimiento predicho. Selecciona una celda para leerla con sus valores.");
  const modeButtons = el("div", { className: "eval-segmented", role: "group", "aria-label": "Vista de la matriz" });
  [["three", "Tres clases"], ["ovr", `${label(state.target)} frente al resto`]].forEach(([value, text]) => {
    modeButtons.append(el("button", { type: "button", text, "aria-pressed": String(state.matrixMode === value), onclick: () => {
      state.matrixMode = value; renderMatrix(container, state, classes, record);
    } }));
  });
  root.append(modeButtons);
  const matrix = el("table", { className: "eval-matrix", "aria-label": title });
  const head = el("tr", {}, el("th", { text: "Real / Predicho", scope: "col" }));
  const detail = el("article", { className: "eval-cell-detail", "aria-live": "polite" });
  if (state.matrixMode === "three") {
    classes.forEach(name => head.append(el("th", { text: label(name), scope: "col" })));
    matrix.append(el("thead", {}, head));
    const body = el("tbody");
    const max = Math.max(...cm.flat(), 1);
    cm.forEach((row, i) => {
      const tr = el("tr", {}, el("th", { text: `Real ${label(classes[i])}`, scope: "row" }));
      row.forEach((count, j) => {
        const selected = state.cell[0] === i && state.cell[1] === j;
        const strength = count / max;
        const color = strength > .6 ? "#ffffff" : "#173345";
        const bg = strength > .75 ? "#176f69" : strength > .45 ? "#9ac9c0" : strength > .15 ? "#cee6e0" : "#edf5f2";
        const button = el("button", { type: "button", text: number(count), className: selected ? "selected" : "",
          style: { backgroundColor: bg, color }, "aria-pressed": String(selected),
          "aria-label": `Real ${label(classes[i])}, predicho ${label(classes[j])}: ${number(count)} reseñas`,
          onclick: () => { state.cell = [i, j]; renderMatrix(container, state, classes, record); }
        });
        tr.append(el("td", {}, button));
      });
      body.append(tr);
    });
    matrix.append(body);
    const [i, j] = state.cell;
    const [short, name, description] = cellMeaning(i, j, target);
    detail.append(el("h4", { text: `${number(cm[i][j])} reseñas · Real ${label(classes[i])}, predicho ${label(classes[j])}` }),
      paragraph(i === j ? "Son aciertos: el sentimiento real y el predicho coinciden." : "Son errores: el sentimiento real y el predicho son diferentes."),
      paragraph(`Al considerar ${label(state.target)} como clase positiva, esta celda se cuenta como ${name} (${short}). ${description}`));
    if (i !== target && j !== target && i !== j) detail.append(paragraph("Aquí VN significa «descartó la clase seleccionada». La confusión entre las otras dos clases sigue siendo un error de la clasificación de tres clases.", "eval-note"));
  } else {
    const chosen = label(state.target);
    head.append(el("th", { text: `Predice ${chosen}`, scope: "col" }), el("th", { text: "Predice otra clase", scope: "col" }));
    matrix.append(el("thead", {}, head));
    const body = el("tbody");
    const cells = [[derived.tp, "VP", "verdaderos positivos"], [derived.fn, "FN", "falsos negativos"],
      [derived.fp, "FP", "falsos positivos"], [derived.tn, "VN", "verdaderos negativos"]];
    [0, 1].forEach(i => {
      const tr = el("tr", {}, el("th", { text: i === 0 ? `Real ${chosen}` : "Real otra clase", scope: "row" }));
      [0, 1].forEach(j => {
        const [count, short, name] = cells[i * 2 + j];
        tr.append(el("td", {}, el("button", { type: "button", text: `${short}: ${number(count)}`, onclick: () => {
          detail.replaceChildren(el("h4", { text: `${short} · ${number(count)} ${name}` }), paragraph(`Se agrupan las reseñas de las otras dos polaridades bajo «otra clase». La clase positiva del cálculo es ${chosen}.`));
        } })));
      });
      body.append(tr);
    });
    matrix.append(body);
    detail.append(paragraph(`Hay ${number(derived.support)} reseñas reales de ${chosen}. El modelo encontró ${number(derived.tp)} y dejó ${number(derived.fn)} en otras clases. Asignó ${chosen} incorrectamente a ${number(derived.fp)} reseñas.`));
  }
  root.append(el("div", { className: "eval-matrix-layout" }, el("div", { className: "eval-table-wrap" }, matrix), detail),
    paragraph(`«Positiva» en One-vs-Rest significa la clase que estamos analizando: ahora ${label(state.target)}. Puede ser negative, neutral o positive.`, "eval-note"),
    say(`En esta matriz se comparan las etiquetas reales con las predichas. Para ${label(state.target)}, el modelo identificó ${number(derived.tp)} de ${number(derived.support)} reseñas; omitió ${number(derived.fn)} y asignó esa clase incorrectamente a ${number(derived.fp)} reseñas.`));
  container.replaceChildren(root);
}

function renderMetrics(container, state, classes, record) {
  const rows = classes.map((name, i) => ({ name, ...calculate(record.cm, i) }));
  const mean = key => sum(rows.map(row => row[key])) / classes.length;
  const root = section("Métricas: qué calculamos y de dónde salen", "Los denominadores cambian: precisión mira las predicciones de una clase; recall mira sus casos reales.");
  const target = rows[classes.indexOf(state.target)];
  const definitions = [
    ["Accuracy", "Aciertos de todas las clases entre todas las reseñas.", `${number(sum(record.cm.map((r, i) => r[i])))} / ${number(target.total)} = ${decimal(target.accuracy)}`],
    [`Precisión de ${label(state.target)}`, "De las reseñas predichas en esta clase, qué proporción pertenecía realmente a ella.", `${number(target.tp)} / (${number(target.tp)} + ${number(target.fp)}) = ${decimal(target.precision)}`],
    [`Recall de ${label(state.target)}`, "De las reseñas reales de esta clase, qué proporción encontró el modelo.", `${number(target.tp)} / (${number(target.tp)} + ${number(target.fn)}) = ${decimal(target.recall)}`],
    [`F1 de ${label(state.target)}`, "Combina precisión y recall mediante su media armónica.", `2 × ${decimal(target.precision)} × ${decimal(target.recall)} / (${decimal(target.precision)} + ${decimal(target.recall)}) = ${decimal(target.f1)}`]
  ];
  const cards = el("div", { className: "eval-metric-cards" });
  definitions.forEach(([name, description, formula]) => cards.append(el("article", {}, el("h4", { text: name }), paragraph(description), el("code", { text: formula }))));
  const table = el("table", { className: "eval-metrics-table" });
  table.append(el("thead", {}, el("tr", {}, ...["Clase", "Precisión", "Recall", "F1", "Casos reales"].map(text => el("th", { text, scope: "col" })))));
  const body = el("tbody");
  rows.forEach(row => body.append(el("tr", {}, el("th", { text: label(row.name), scope: "row" }), ...[row.precision, row.recall, row.f1].map(value => el("td", { text: decimal(value) })), el("td", { text: number(row.support) }))));
  body.append(el("tr", { className: "eval-macro-row" }, el("th", { text: "Promedio macro", scope: "row" }), ...["precision", "recall", "f1"].map(key => el("td", { text: decimal(mean(key)) })), el("td", { text: "Cada clase pesa 1/3" })));
  table.append(body);
  root.append(cards, el("div", { className: "eval-table-wrap" }, table),
    paragraph(`F1 macro = (${rows.map(r => decimal(r.f1)).join(" + ")}) / 3 = ${decimal(mean("f1"))}. Se calcula el F1 de cada clase y luego se promedia. No se calcula F1 utilizando primero la precisión macro y el recall macro.`, "eval-note"),
    say(`Accuracy indica los aciertos globales. El promedio macro da el mismo peso a negative, neutral y positive. En ${state.partition === "train" ? "entrenamiento" : "prueba"}, ${state.model} obtuvo un F1 macro de ${decimal(mean("f1"))}.`));
  if (state.partition === "train" && state.model === "MLP") root.append(paragraph("En la réplica, las métricas de entrenamiento se calcularon sobre las 3 998 reseñas, incluidas las 600 de validación interna. Solo 3 398 reseñas se usaron para ajustar los pesos de MLP.", "eval-note"));
  container.replaceChildren(root);
}

function renderROC(container, state, classes, models) {
  const root = section(`ROC · ${label(state.target)} frente a las otras dos clases`, "Cada línea corresponde a un modelo. Sus puntos cambian el umbral aplicado a la probabilidad de la clase seleccionada.");
  const chart = el("div", { className: "eval-roc-chart" });
  const svg = svgNode("svg", { viewBox: "0 0 820 480", role: "img", "aria-label": `Curvas ROC para ${label(state.target)} en ${state.partition === "train" ? "entrenamiento" : "prueba"}` });
  const box = { x: 72, y: 24, width: 690, height: 376 };
  const x = value => box.x + value * box.width;
  const y = value => box.y + (1 - value) * box.height;
  for (let tick = 0; tick <= 5; tick++) {
    const value = tick / 5;
    svg.append(svgNode("line", { x1: x(value), y1: y(0), x2: x(value), y2: y(1), stroke: "#dce3e6" }),
      svgNode("line", { x1: x(0), y1: y(value), x2: x(1), y2: y(value), stroke: "#dce3e6" }),
      svgNode("text", { x: x(value), y: y(0) + 25, "text-anchor": "middle" }, value.toFixed(1)),
      svgNode("text", { x: x(0) - 12, y: y(value) + 5, "text-anchor": "end" }, value.toFixed(1)));
  }
  svg.append(svgNode("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: "#7c8990", "stroke-dasharray": "7 5", "stroke-width": 2 }),
    svgNode("text", { x: 420, y: 462, "text-anchor": "middle" }, "Tasa de falsos positivos (FPR) · hacia la derecha, más falsas alertas"),
    svgNode("text", { transform: "translate(18 215) rotate(-90)", "text-anchor": "middle" }, "Tasa de verdaderos positivos (TPR)"));
  const legend = el("ul", { className: "eval-roc-legend", "aria-label": "Modelos y AUC" });
  Object.entries(models).forEach(([name, partitions], i) => {
    const curve = partitions[state.partition]?.roc?.[state.target];
    if (!curve?.fpr?.length) return;
    const selected = name === state.model;
    const d = curve.fpr.map((value, j) => `${j ? "L" : "M"}${x(value)},${y(curve.tpr[j])}`).join(" ");
    svg.append(svgNode("path", { d, fill: "none", stroke: COLORS[i % COLORS.length], "stroke-width": selected ? 3.5 : 2, opacity: selected ? 1 : .75 }));
    legend.append(el("li", {}, el("span", { className: "eval-legend-line", style: { backgroundColor: COLORS[i % COLORS.length] } }), paragraph(`${name} · AUC de ${label(state.target)} = ${decimal(curve.auc)}`)));
  });
  const curve = models[state.model][state.partition].roc?.[state.target];
  if (!curve?.fpr?.length) {
    container.replaceChildren(root, paragraph("No hay puntos ROC disponibles para esta selección."));
    return;
  }
  const marker = svgNode("circle", { cx: x(0), cy: y(0), r: 6, fill: "#ffffff", stroke: "#142f41", "stroke-width": 3 });
  svg.append(marker);
  chart.append(svg);
  const slider = el("input", { type: "range", min: 0, max: curve.fpr.length - 1, step: 1, value: Math.min(state.rocIndex, curve.fpr.length - 1), "aria-label": `Punto ROC de ${state.model}` });
  const detail = el("article", { className: "eval-threshold-detail", "aria-live": "polite" });
  const derived = calculate(models[state.model][state.partition].cm, classes.indexOf(state.target));
  function updatePoint() {
    const index = Number(slider.value);
    state.rocIndex = index;
    const fpr = curve.fpr[index], tpr = curve.tpr[index];
    const threshold = curve.thresholds?.[index];
    const thresholdText = threshold === null || threshold === undefined || !Number.isFinite(threshold) ? "por encima de la probabilidad máxima" : decimal(threshold);
    marker.setAttribute("cx", x(fpr)); marker.setAttribute("cy", y(tpr));
    slider.setAttribute("aria-valuetext", `Umbral ${thresholdText}; verdaderos positivos ${percentage(tpr)}; falsos positivos ${percentage(fpr)}`);
    const tp = Math.round(tpr * derived.support);
    const fp = Math.round(fpr * (derived.total - derived.support));
    detail.replaceChildren(el("h4", { text: `${state.model} · Umbral ${thresholdText}` }),
      paragraph(`TPR: ${percentage(tpr)}. FPR: ${percentage(fpr)}.`),
      paragraph(`En este punto se detectan ${number(tp)} de ${number(derived.support)} reseñas reales de ${label(state.target)} y se asigna esa clase a ${number(fp)} reseñas de las otras polaridades. Estos conteos se derivan de las tasas y del soporte, con redondeo.`),
      paragraph("Al bajar el umbral, más reseñas superan la condición para esta clase: pueden aumentar tanto las detecciones como las falsas alertas. Este selector estudia una clase frente al resto; no modifica el predict multiclase ni reentrena el modelo.", "eval-note"));
  }
  slider.addEventListener("input", updatePoint);
  root.append(chart, legend, el("label", { className: "eval-roc-slider" }, el("span", { text: `Recorrer umbrales reales de ${state.model}` }), slider), detail,
    el("div", { className: "eval-roc-reading" },
      paragraph("Izquierda: menos falsas alertas. Derecha: más falsas alertas. Arriba: se encuentran más reseñas de la clase. La esquina superior izquierda combina muchas detecciones con pocas falsas alertas."),
      paragraph("Una curva no tiene que ser más «abierta». Se comparan sus posiciones para una misma tasa de falsas alertas. Si las curvas se cruzan, un modelo puede ser mejor en una zona y peor en otra. El AUC resume todo el recorrido."),
      paragraph("Los pequeños escalones aparecen porque las reseñas son un conjunto finito y los umbrales incorporan casos o grupos de casos. La diagonal representa una referencia de discriminación al azar. AUC no es accuracy.")),
    say(`La ROC compara detecciones y falsas alertas al variar el umbral de ${label(state.target)}. Una posición más alta con el mismo valor del eje X significa más detecciones con la misma tasa de falsas alertas. El AUC de esta línea pertenece a esta clase; el AUC macro de la tabla es el promedio de las tres clases.`));
  container.replaceChildren(root);
  updatePoint();
}

/** Monta un explorador y devuelve destroy() para retirar su contenido. */
export function renderEvaluation(container, data) {
  const classes = data.classes || ["negative", "neutral", "positive"];
  const models = data.models || {};
  const names = Object.keys(models);
  if (!names.length) { container.replaceChildren(paragraph("No se recibieron resultados de evaluación.")); return { destroy() {} }; }
  const state = { partition: "test", model: names[0], target: classes[0], cell: [0, 0], matrixMode: "three", rocIndex: 0 };
  const root = el("div", { className: "evaluation-explorer" });
  const toolbar = el("div", { className: "eval-toolbar" });
  const partitions = el("div", { className: "eval-segmented", role: "group", "aria-label": "Conjunto de datos" });
  const comparison = el("div"), matrix = el("div"), metrics = el("div"), roc = el("div");
  const splitButtons = [];
  [["train", "Entrenamiento"], ["test", "Evaluación / prueba"]].forEach(([value, text]) => {
    const button = el("button", { type: "button", text, "aria-pressed": String(value === state.partition), onclick: () => {
      state.partition = value; state.rocIndex = 0; refresh();
    } });
    splitButtons.push([value, button]); partitions.append(button);
  });
  toolbar.append(partitions,
    selectField("Modelo para inspeccionar", names.map(name => [name, name]), state.model, value => { state.model = value; state.rocIndex = 0; refresh(); }),
    selectField("Clase que analizamos frente al resto", classes.map(name => [name, label(name)]), state.target, value => { state.target = value; state.rocIndex = 0; refresh(); }));
  root.append(toolbar, comparison, matrix, metrics, roc);
  container.replaceChildren(root);
  function refresh() {
    splitButtons.forEach(([value, button]) => button.setAttribute("aria-pressed", String(value === state.partition)));
    const record = models[state.model][state.partition];
    if (!record?.cm) { matrix.replaceChildren(paragraph("Falta la matriz de esta selección.")); metrics.replaceChildren(); roc.replaceChildren(); return; }
    renderComparison(comparison, state, classes, models);
    renderMatrix(matrix, state, classes, record);
    renderMetrics(metrics, state, classes, record);
    renderROC(roc, state, classes, models);
  }
  refresh();
  return { destroy() { container.replaceChildren(); } };
}
