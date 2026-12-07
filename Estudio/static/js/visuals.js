/* Visualizaciones de evaluación alineadas con el informe final del Grupo 8. */
const LABELS = { negative: "Negativo (0)", neutral: "Neutral (1)", positive: "Positivo (2)" };
const SHORT_LABELS = { negative: "Negativo", neutral: "Neutral", positive: "Positivo" };
const CLASS_COLORS = { negative: "#b65135", neutral: "#b47b19", positive: "#176f69" };
const nf = new Intl.NumberFormat("es-EC");
const number = value => nf.format(value);
const decimal = value => Number.isFinite(value) ? value.toFixed(4).replace(".", ",") : "—";
const percentage = value => `${(value * 100).toFixed(1).replace(".", ",")} %`;
const divide = (a, b) => b ? a / b : 0;
const sum = values => values.reduce((a, b) => a + b, 0);
const label = name => LABELS[name] || name;
const shortLabel = name => SHORT_LABELS[name] || name;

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

function paragraph(text, className = "") {
  return el("p", { text, className });
}

function section(title, intro) {
  return el("section", { className: "eval-section" }, el("h3", { text: title }), intro && paragraph(intro, "eval-intro"));
}

function say(text) {
  return el("aside", { className: "eval-say" }, el("strong", { text: "Cómo decirlo en la defensa" }), paragraph(text));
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
  const precision = divide(tp, tp + fp);
  const recall = divide(tp, tp + fn);
  return {
    total,
    support,
    predicted,
    tp,
    fn,
    fp,
    precision,
    recall,
    f1: divide(2 * precision * recall, precision + recall),
    accuracy: divide(sum(cm.map((row, i) => row[i])), total),
  };
}

function renderComparison(container, state, classes, models) {
  const splitLabel = state.partition === "train" ? "entrenamiento (3 998 reseñas)" : "evaluación / prueba (2 498 reseñas)";
  const root = section(
    "Tabla comparativa de modelos (como en el documento)",
    `Resultados reales en ${splitLabel}. El asterisco (*) indica promedio macro: las tres polaridades pesan lo mismo (1/3 cada una).`
  );
  const values = Object.entries(models).map(([name, splits]) => {
    const record = splits[state.partition];
    const perClass = classes.map((_, i) => calculate(record.cm, i));
    const mean = key => sum(perClass.map(r => r[key])) / classes.length;
    const auc = Number.isFinite(record.metrics?.auc)
      ? record.metrics.auc
      : sum(classes.map(c => record.roc?.[c]?.auc || 0)) / classes.length;
    return { name, accuracy: perClass[0].accuracy, precision: mean("precision"), recall: mean("recall"), f1: mean("f1"), auc };
  });
  const best = values.reduce((a, b) => a.f1 >= b.f1 ? a : b);
  const table = el("table", { className: "eval-metrics-table" });
  table.append(
    el("thead", {}, el("tr", {}, ...["Modelo", "Accuracy", "Precisión*", "Recall*", "F1*", "AUC macro"].map(text => el("th", { text, scope: "col" }))))
  );
  const body = el("tbody");
  values.forEach(row =>
    body.append(
      el(
        "tr",
        { className: row.name === state.model ? "eval-selected-row" : "" },
        el("th", { text: row.name, scope: "row" }),
        ...["accuracy", "precision", "recall", "f1", "auc"].map(key => el("td", { text: decimal(row[key]) }))
      )
    )
  );
  table.append(body);
  root.append(
    el("div", { className: "eval-table-wrap" }, table),
    paragraph(
      `En este conjunto, el mayor F1 macro corresponde a ${best.name} (${decimal(best.f1)}). La selección final del proyecto usa siempre los resultados de evaluación / prueba (2 498 reseñas), no los de entrenamiento.`,
      "eval-note"
    )
  );
  container.replaceChildren(root);
}

function renderMatrix(container, state, classes, record) {
  const cm = record.cm;
  const total = sum(cm.flat());
  const hits = sum(cm.map((row, i) => row[i]));
  const title = `Matriz de confusión 3 × 3 · ${state.model}`;
  const root = section(
    title,
    "Filas: etiqueta real del dataset (output_id). Columnas: etiqueta predicha por el modelo. Haz clic en cualquier celda para leerla en palabras simples."
  );

  const matrix = el("table", { className: "eval-matrix", "aria-label": title });
  const head = el("tr", {}, el("th", { text: "Real \\ Predicho", scope: "col" }));
  classes.forEach(name => head.append(el("th", { text: label(name), scope: "col" })));
  matrix.append(el("thead", {}, head));

  const body = el("tbody");
  const max = Math.max(...cm.flat(), 1);
  cm.forEach((row, i) => {
    const tr = el("tr", {}, el("th", { text: label(classes[i]), scope: "row" }));
    row.forEach((count, j) => {
      const selected = state.cell[0] === i && state.cell[1] === j;
      const strength = count / max;
      const color = strength > 0.6 ? "#ffffff" : "#173345";
      const bg = strength > 0.75 ? "#176f69" : strength > 0.45 ? "#9ac9c0" : strength > 0.15 ? "#cee6e0" : "#edf5f2";
      const button = el("button", {
        type: "button",
        text: number(count),
        className: selected ? "selected" : "",
        style: { backgroundColor: bg, color },
        "aria-pressed": String(selected),
        "aria-label": `Real ${label(classes[i])}, predicho ${label(classes[j])}: ${number(count)} reseñas`,
        onclick: () => {
          state.cell = [i, j];
          renderMatrix(container, state, classes, record);
        },
      });
      tr.append(el("td", {}, button));
    });
    body.append(tr);
  });
  matrix.append(body);

  const [i, j] = state.cell;
  const rowTotal = sum(cm[i]);
  const cellCount = cm[i][j];
  const detail = el("article", { className: "eval-cell-detail", "aria-live": "polite" });
  detail.append(
    el("h4", { text: `${number(cellCount)} reseñas · Real ${shortLabel(classes[i])}, predicho ${shortLabel(classes[j])}` }),
    paragraph(
      i === j
        ? `Aciertos de la diagonal: ${number(cellCount)} de ${number(rowTotal)} reseñas reales de ${shortLabel(classes[i])} (${percentage(divide(cellCount, rowTotal))}) fueron clasificadas correctamente.`
        : `Error de confusión: ${number(cellCount)} reseñas eran realmente ${shortLabel(classes[i])}, pero ${state.model} las clasificó como ${shortLabel(classes[j])} (${percentage(divide(cellCount, rowTotal))} de esa fila).`
    )
  );
  if (i === 0 && j === 2) {
    detail.append(
      paragraph(
        "Este es el error más delicado del proyecto: una crítica negativa clasificada como positiva. En prueba, Regresión Logística comete 46 de estos errores y MLP comete 94 (más del doble).",
        "eval-note"
      )
    );
  } else if (i === 1 && j !== 1) {
    detail.append(
      paragraph(
        "La clase Neutral (1) suele confundirse más con Positivo o Negativo porque, según la Regla R6 de EduRABSA, agrupa comentarios débiles o mixtos que mezclan elogios y críticas.",
        "eval-note"
      )
    );
  }

  const negToPos = cm[0]?.[2] ?? 0;
  root.append(
    el("div", { className: "eval-matrix-layout" }, el("div", { className: "eval-table-wrap" }, matrix), detail),
    paragraph(
      `En la diagonal están todos los aciertos: ${number(hits)} de ${number(total)} reseñas (${percentage(divide(hits, total))}). Todo lo que queda fuera de la diagonal son errores.`,
      "eval-note"
    ),
    say(
      `En la matriz 3 por 3 las filas son el sentimiento real y las columnas el predicho. La diagonal muestra los ${number(hits)} aciertos totales de ${state.model}. Fuera de la diagonal vigilamos sobre todo cuántas reseñas negativas se predicen como positivas: aquí son ${number(negToPos)} casos.`
    )
  );
  container.replaceChildren(root);
}

function renderMetrics(container, state, classes, record) {
  const rows = classes.map((name, i) => ({
    name,
    ...calculate(record.cm, i),
    auc: record.roc?.[name]?.auc,
  }));
  const mean = key => sum(rows.map(row => row[key])) / classes.length;
  const meanAuc = Number.isFinite(record.metrics?.auc)
    ? record.metrics.auc
    : sum(rows.map(row => row.auc || 0)) / classes.length;

  const root = section(
    `Desglose por clase · ${state.model}`,
    "Misma tabla por clase que reportamos en el documento, junto con una explicación simple de qué mide cada columna."
  );

  const glossary = [
    ["Accuracy (exactitud global)", "De todas las reseñas evaluadas, qué proporción acertó el modelo en total (suma de la diagonal dividida para el total)."],
    ["Precisión", "Cuando el modelo dice que una reseña pertenece a una clase (por ejemplo Negativo), qué porcentaje de veces tenía razón."],
    ["Recall (recuperación)", "De todas las reseñas que realmente pertenecían a esa clase, qué porcentaje logró encontrar el modelo sin dejarlas pasar."],
    ["F1 y promedio macro (*)", "F1 combina Precisión y Recall en una sola nota equilibrada. El promedio macro suma las 3 clases y divide para 3 para que Positivo no tape los fallos en Negativo o Neutral."],
  ];
  const cards = el("div", { className: "eval-metric-cards" });
  glossary.forEach(([title, description]) =>
    cards.append(el("article", {}, el("h4", { text: title }), paragraph(description)))
  );

  const table = el("table", { className: "eval-metrics-table" });
  table.append(
    el("thead", {}, el("tr", {}, ...["Clase", "Precisión", "Recall", "F1", "AUC (OvR)", "Casos reales"].map(text => el("th", { text, scope: "col" }))))
  );
  const body = el("tbody");
  rows.forEach(row =>
    body.append(
      el(
        "tr",
        {},
        el("th", { text: label(row.name), scope: "row" }),
        el("td", { text: decimal(row.precision) }),
        el("td", { text: decimal(row.recall) }),
        el("td", { text: decimal(row.f1) }),
        el("td", { text: decimal(row.auc) }),
        el("td", { text: number(row.support) })
      )
    )
  );
  body.append(
    el(
      "tr",
      { className: "eval-macro-row" },
      el("th", { text: "Promedio macro (*)", scope: "row" }),
      el("td", { text: decimal(mean("precision")) }),
      el("td", { text: decimal(mean("recall")) }),
      el("td", { text: decimal(mean("f1")) }),
      el("td", { text: decimal(meanAuc) }),
      el("td", { text: `${number(rows[0].total)} total` })
    )
  );
  table.append(body);

  root.append(
    cards,
    el("div", { className: "eval-table-wrap" }, table),
    say(
      `Miramos el F1 macro (${decimal(mean("f1"))}) porque da exactamente el mismo peso a Negativo, Neutral y Positivo. Si solo miráramos el Accuracy, un modelo que acierta muchos positivos pero falla en neutrales parecería mejor de lo que realmente es.`
    )
  );
  if (state.partition === "train" && state.model === "MLP") {
    root.append(
      paragraph(
        "Nota sobre MLP en entrenamiento: estas métricas se calculan sobre las 3 998 reseñas del conjunto oficial de entrenamiento (3 398 de ajuste interno + 600 de validación interna).",
        "eval-note"
      )
    );
  }
  container.replaceChildren(root);
}

function renderROC(container, state, classes, models) {
  const splitName = state.partition === "train" ? "entrenamiento" : "evaluación / prueba";
  const record = models[state.model][state.partition];
  const root = section(
    `Curvas ROC (One-vs-Rest) · ${state.model}`,
    `Muestra las tres curvas del documento para ${state.model} en ${splitName}. Cada curva mide qué tan bien el modelo separa esa polaridad frente a las otras dos al mover el umbral de probabilidad.`
  );

  const chart = el("div", { className: "eval-roc-chart" });
  const svg = svgNode("svg", {
    viewBox: "0 0 820 490",
    role: "img",
    "aria-label": `Curvas ROC de las tres clases para ${state.model} en ${splitName}`,
  });
  const box = { x: 76, y: 26, width: 686, height: 376 };
  const x = value => box.x + value * box.width;
  const y = value => box.y + (1 - value) * box.height;

  for (let tick = 0; tick <= 5; tick++) {
    const value = tick / 5;
    svg.append(
      svgNode("line", { x1: x(value), y1: y(0), x2: x(value), y2: y(1), stroke: "#dce3e6" }),
      svgNode("line", { x1: x(0), y1: y(value), x2: x(1), y2: y(value), stroke: "#dce3e6" }),
      svgNode("text", { x: x(value), y: y(0) + 25, "text-anchor": "middle" }, value.toFixed(1)),
      svgNode("text", { x: x(0) - 12, y: y(value) + 5, "text-anchor": "end" }, value.toFixed(1))
    );
  }

  // Referencia visual de esquina ideal y diagonal al azar
  svg.append(
    svgNode("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: "#7c8990", "stroke-dasharray": "7 5", "stroke-width": 2 }),
    svgNode("circle", { cx: x(0), cy: y(1), r: 5, fill: "#176f69" }),
    svgNode("text", { x: x(0) + 10, y: y(1) + 5, fill: "#176f69", "font-size": "13", "font-weight": "600" }, "Ideal (0, 1): 100 % detecciones, 0 % falsas alarmas"),
    svgNode("text", { x: x(0.58), y: y(0.52), fill: "#5a6870", "font-size": "12" }, "Diagonal = azar (AUC 0,50)"),
    svgNode("text", { x: 420, y: 472, "text-anchor": "middle" }, "Eje X: Tasa de falsos positivos (FPR) — Más a la izquierda = menos falsas alarmas (mejor)"),
    svgNode("text", { transform: "translate(20 215) rotate(-90)", "text-anchor": "middle" }, "Eje Y: Tasa de verdaderos positivos (TPR) — Más arriba = más aciertos")
  );

  const legend = el("ul", { className: "eval-roc-legend", "aria-label": "Clases y su AUC" });
  classes.forEach(cls => {
    const curve = record.roc?.[cls];
    if (!curve?.fpr?.length) return;
    const isTarget = cls === state.target;
    const color = CLASS_COLORS[cls] || "#386da4";
    const d = curve.fpr.map((value, j) => `${j ? "L" : "M"}${x(value)},${y(curve.tpr[j])}`).join(" ");
    svg.append(
      svgNode("path", {
        d,
        fill: "none",
        stroke: color,
        "stroke-width": isTarget ? 3.5 : 2.2,
        opacity: isTarget ? 1 : 0.65,
      })
    );
    legend.append(
      el(
        "li",
        {},
        el("span", { className: "eval-legend-line", style: { backgroundColor: color } }),
        paragraph(`${label(cls)} · AUC = ${decimal(curve.auc)}`)
      )
    );
  });

  const curve = record.roc?.[state.target];
  if (!curve?.fpr?.length) {
    container.replaceChildren(root, paragraph("No hay puntos ROC disponibles para esta selección."));
    return;
  }

  const marker = svgNode("circle", {
    cx: x(0),
    cy: y(0),
    r: 6.5,
    fill: "#ffffff",
    stroke: "#142f41",
    "stroke-width": 3,
  });
  svg.append(marker);
  chart.append(svg);

  const classSelector = selectField(
    "Inspeccionar puntos de la curva",
    classes.map(name => [name, label(name)]),
    state.target,
    value => {
      state.target = value;
      state.rocIndex = 0;
      renderROC(container, state, classes, models);
    }
  );

  const slider = el("input", {
    type: "range",
    min: 0,
    max: curve.fpr.length - 1,
    step: 1,
    value: Math.min(state.rocIndex, curve.fpr.length - 1),
    "aria-label": `Punto ROC de ${label(state.target)} en ${state.model}`,
  });
  const detail = el("article", { className: "eval-threshold-detail", "aria-live": "polite" });
  const derived = calculate(record.cm, classes.indexOf(state.target));

  function updatePoint() {
    const index = Number(slider.value);
    state.rocIndex = index;
    const fpr = curve.fpr[index];
    const tpr = curve.tpr[index];
    const threshold = curve.thresholds?.[index];
    const thresholdText = threshold === null || threshold === undefined || !Number.isFinite(threshold)
      ? "muy alto (ninguna reseña supera el filtro)"
      : decimal(threshold);
    marker.setAttribute("cx", x(fpr));
    marker.setAttribute("cy", y(tpr));
    slider.setAttribute("aria-valuetext", `Umbral ${thresholdText}; detecciones ${percentage(tpr)}; falsas alarmas ${percentage(fpr)}`);
    const tp = Math.round(tpr * derived.support);
    const fp = Math.round(fpr * (derived.total - derived.support));
    detail.replaceChildren(
      el("h4", { text: `${state.model} · ${label(state.target)} · Umbral de probabilidad: ${thresholdText}` }),
      paragraph(`Eje Y (detecciones reales / TPR): ${percentage(tpr)} (${number(tp)} de ${number(derived.support)} reseñas reales).`),
      paragraph(`Eje X (falsas alarmas / FPR): ${percentage(fpr)} (${number(fp)} reseñas de otras clases marcadas por error).`),
      paragraph(
        "Mueve el deslizador hacia la derecha para ver qué pasa cuando bajamos el umbral: el modelo atrapa más reseñas reales (sube en Y), pero a cambio deja pasar más falsas alarmas (se mueve a la derecha en X).",
        "eval-note"
      )
    );
  }
  slider.addEventListener("input", updatePoint);

  const guideCards = el("div", { className: "eval-metric-cards" });
  [
    [
      "Qué significa el Eje X (horizontal)",
      "Es la Tasa de Falsos Positivos (FPR): cuántas falsas alarmas comete el modelo. Mientras más a la izquierda esté la curva (cerca de 0,0), mejor, porque significa pocas equivocaciones.",
    ],
    [
      "Qué significa el Eje Y (vertical)",
      "Es la Tasa de Verdaderos Positivos (TPR o Recall): qué porcentaje de las reseñas reales de esa clase logró detectar. Mientras más arriba esté la curva (cerca de 1,0), mejor.",
    ],
    [
      "Cerca de la esquina superior izquierda vs. derecha",
      "Una curva pegada a la esquina superior izquierda (0, 1) es excelente: detecta casi todo con muy pocas falsas alarmas. Si la curva cae hacia la derecha o hacia la diagonal punteada (AUC 0,50), significa que el modelo apenas distingue mejor que adivinar al azar.",
    ],
    [
      "Qué significa el número AUC",
      "AUC es el área bajo la curva (entre 0 y 1). En nuestro proyecto, Negativo (~0,91) y Positivo (~0,91) se acercan mucho a la esquina superior izquierda; Neutral (~0,80) queda más cerca de la diagonal por los comentarios mixtos (Regla R6). Recuerda: AUC no es lo mismo que Accuracy.",
    ],
  ].forEach(([title, text]) => guideCards.append(el("article", {}, el("h4", { text: title }), paragraph(text))));

  root.append(
    chart,
    legend,
    el("div", { className: "eval-toolbar" }, classSelector, el("label", { className: "eval-roc-slider" }, el("span", { text: `Mover umbral en la curva de ${shortLabel(state.target)}` }), slider)),
    detail,
    guideCards,
    say(
      `En la gráfica ROC el eje horizontal mide las falsas alarmas y el vertical las detecciones reales. Mientras más se pegue una curva a la esquina superior izquierda, mejor separa esa clase; la línea punteada del centro representa adivinar al azar (0,50). Aquí Negativo y Positivo superan 0,90 de AUC en ambos modelos, mientras Neutral queda cerca de 0,80 por la mezcla de elogios y críticas de la Regla R6.`
    )
  );
  container.replaceChildren(root);
  updatePoint();
}

/** Monta el explorador de evaluación alineado al documento y devuelve destroy(). */
export function renderEvaluation(container, data) {
  const classes = data.classes || ["negative", "neutral", "positive"];
  const models = data.models || {};
  const names = Object.keys(models);
  if (!names.length) {
    container.replaceChildren(paragraph("No se recibieron resultados de evaluación."));
    return { destroy() {} };
  }
  const state = { partition: "test", model: names[0], target: classes[0], cell: [0, 0], rocIndex: 0 };
  const root = el("div", { className: "evaluation-explorer" });
  const toolbar = el("div", { className: "eval-toolbar" });
  const partitions = el("div", { className: "eval-segmented", role: "group", "aria-label": "Conjunto de datos" });
  const comparison = el("div");
  const matrix = el("div");
  const metrics = el("div");
  const roc = el("div");
  const splitButtons = [];
  [["train", "Entrenamiento (3 998)"], ["test", "Evaluación / prueba (2 498)"]].forEach(([value, text]) => {
    const button = el("button", {
      type: "button",
      text,
      "aria-pressed": String(value === state.partition),
      onclick: () => {
        state.partition = value;
        state.rocIndex = 0;
        refresh();
      },
    });
    splitButtons.push([value, button]);
    partitions.append(button);
  });
  toolbar.append(
    partitions,
    selectField("Modelo para inspeccionar", names.map(name => [name, name]), state.model, value => {
      state.model = value;
      state.rocIndex = 0;
      refresh();
    })
  );
  root.append(toolbar, comparison, matrix, metrics, roc);
  container.replaceChildren(root);

  function refresh() {
    splitButtons.forEach(([value, button]) => button.setAttribute("aria-pressed", String(value === state.partition)));
    const record = models[state.model][state.partition];
    if (!record?.cm) {
      matrix.replaceChildren(paragraph("Falta la matriz de esta selección."));
      metrics.replaceChildren();
      roc.replaceChildren();
      return;
    }
    renderComparison(comparison, state, classes, models);
    renderMatrix(matrix, state, classes, record);
    renderMetrics(metrics, state, classes, record);
    renderROC(roc, state, classes, models);
  }
  refresh();
  return { destroy() { container.replaceChildren(); } };
}
