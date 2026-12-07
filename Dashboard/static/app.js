import { CLASSES, LABELS, percent, number, drawDistribution, drawProbabilities } from "./charts.js";

const $ = selector => document.querySelector(selector);
const state = { mode: "text", file: null, previewReady: false, models: [], ready: false,
  running: false, results: null, page: 0, selectedRow: 0, previewRequest: 0 };
const PAGE_SIZE = 6;
const metric = value => Number.isFinite(value) ? new Intl.NumberFormat("es-EC", { minimumFractionDigits: 4, maximumFractionDigits: 4 }).format(value) : "—";

async function responseData(response) {
  let body;
  try { body = await response.json(); } catch { throw new Error("El servidor no respondió correctamente. Vuelve a intentarlo."); }
  if (!response.ok) throw new Error(body.error || "No se pudo completar el análisis.");
  return body;
}
function error(message, target = "#input-error") {
  $(target).textContent = message || "";
  $(target).hidden = !message;
}
function refreshButton() {
  const isNgrams = state.mode === "ngrams";
  $(".input-footer").hidden = isNgrams;
  if (isNgrams) return;
  const valid = state.mode === "text" ? $("#review-text").value.trim().length > 0 : state.previewReady;
  $("#predict-button").disabled = !state.ready || !valid || state.running;
  $("#predict-button").textContent = state.mode === "text" ? "Analizar sentimiento" : "Analizar archivo";
}
function setMode(mode) {
  state.mode = mode;
  ["text", "csv", "ngrams"].forEach(name => {
    $(`#${name}-tab`).setAttribute("aria-selected", String(name === mode));
    $(`#${name}-tab`).tabIndex = name === mode ? 0 : -1;
    $(`#${name}-panel`).hidden = name !== mode;
  });
  error("");
  $("#input-status").textContent = mode === "text" ? "Escribe una reseña para comenzar." : mode === "csv" ? (state.previewReady ? "Archivo listo para analizar." : "Carga un CSV para revisar sus reseñas.") : "Desglosa cómo TF-IDF tokeniza en unigramas y bigramas.";
  refreshButton();
  if (mode === "ngrams" && state.ready && $("#ngrams-result").hidden) inspectNgrams();
}
function renderModel() {
  const selected = state.models.find(m => m.name === $("#model-select").value);
  if (!selected) return;
  $("#model-description").textContent = selected.name === "MLP"
    ? "Red neuronal con dos capas ocultas de 32 y 16 neuronas (alpha = 0,4, época 29)."
    : "Clasificador multiclase con pesos balanceados para las tres polaridades.";
  $("#model-f1").textContent = metric(selected.metrics["F1*"]);
  $("#model-accuracy").textContent = metric(selected.metrics.Accuracy);
  $("#model-precision").textContent = metric(selected.metrics["Precisión*"]);
  $("#model-recall").textContent = metric(selected.metrics["Recall*"]);
  $("#best-badge").hidden = selected.name !== state.bestModel;
}
async function loadModels() {
  const data = await responseData(await fetch("/api/models"));
  state.models = data.models;
  state.bestModel = data.best_model;
  $("#model-select").replaceChildren(...data.models.map(model => {
    const option = document.createElement("option");
    option.value = model.name;
    option.textContent = model.name;
    return option;
  }));
  $("#model-select").value = data.default_model;
  $("#model-select").disabled = false;
  state.ready = true;
  renderModel();
  refreshButton();
}
function renderPreview(data) {
  $("#preview-head").replaceChildren();
  $("#preview-body").replaceChildren();
  const header = document.createElement("tr");
  data.preview_columns.forEach(name => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = name;
    header.append(th);
  });
  $("#preview-head").append(header);
  data.preview.forEach(row => {
    const tr = document.createElement("tr");
    data.preview_columns.forEach(name => {
      const td = document.createElement("td");
      td.textContent = row[name];
      tr.append(td);
    });
    $("#preview-body").append(tr);
  });
  $("#preview-info").textContent = `${number(data.rows)} reseñas · Columnas: ${data.columns.join(", ")}`;
  $("#preview").hidden = false;
}
async function inspectFile(file) {
  const requestId = ++state.previewRequest;
  state.file = file || null;
  state.previewReady = false;
  $("#preview").hidden = true;
  $("#file-name").textContent = file?.name || "Ningún archivo seleccionado";
  error("");
  refreshButton();
  if (!file) return;
  $("#input-status").textContent = "Revisando el archivo…";
  const form = new FormData();
  form.append("file", file);
  try {
    const data = await responseData(await fetch("/api/preview", { method: "POST", body: form }));
    if (requestId !== state.previewRequest) return;
    renderPreview(data);
    state.previewReady = true;
    $("#input-status").textContent = "Archivo listo para analizar.";
  } catch (err) {
    if (requestId !== state.previewRequest) return;
    error(err.message);
    $("#input-status").textContent = "Revisa el archivo antes de continuar.";
  }
  refreshButton();
}
function showDetail(index) {
  state.selectedRow = index;
  const row = state.results.results[index];
  $("#detail-title").textContent = state.results.rows === 1 ? "Reseña analizada" : `Detalle · Registro ${number(index + 1)}`;
  $("#detail-text").textContent = row.text;
  $("#detail-badge").textContent = LABELS[row.sentimiento_predicho];
  $("#detail-badge").className = `sentiment-badge ${row.sentimiento_predicho}`;
  drawProbabilities($("#probability-bars"), row);
  $("#results-body").querySelectorAll("tr").forEach(tr => tr.classList.toggle("selected", Number(tr.dataset.index) === index));
}
function renderPage() {
  const first = state.page * PAGE_SIZE;
  const rows = state.results.results.slice(first, first + PAGE_SIZE);
  $("#results-body").replaceChildren();
  rows.forEach((row, offset) => {
    const index = first + offset;
    const tr = document.createElement("tr");
    tr.dataset.index = index;
    const id = document.createElement("td"); id.textContent = row.id || row.original_id || number(index + 1);
    const text = document.createElement("td");
    const excerpt = document.createElement("span"); excerpt.className = "review-excerpt"; excerpt.textContent = row.text; text.append(excerpt);
    const label = document.createElement("td"); const badge = document.createElement("span"); badge.className = `sentiment-badge ${row.sentimiento_predicho}`; badge.textContent = LABELS[row.sentimiento_predicho]; label.append(badge);
    const confidence = document.createElement("td"); confidence.textContent = percent(row[`probabilidad_${row.sentimiento_predicho}`]);
    const action = document.createElement("td"); const button = document.createElement("button"); button.className = "detail-button"; button.type = "button"; button.textContent = "Ver"; button.setAttribute("aria-label", `Ver detalle del registro ${index + 1}`); action.append(button);
    tr.append(id, text, label, confidence, action);
    tr.addEventListener("click", () => showDetail(index));
    $("#results-body").append(tr);
  });
  const totalPages = Math.ceil(state.results.rows / PAGE_SIZE);
  $("#page-info").textContent = `Página ${state.page + 1} de ${totalPages}`;
  $("#previous-page").disabled = state.page === 0;
  $("#next-page").disabled = state.page + 1 >= totalPages;
  showDetail(first);
}
function renderResults(data) {
  state.results = data;
  state.page = 0;
  $("#result-model").textContent = `MODELO · ${data.model}`;
  $("#result-total").textContent = `${number(data.rows)} ${data.rows === 1 ? "reseña clasificada" : "reseñas clasificadas"}`;
  CLASSES.forEach(name => {
    $(`#count-${name}`).textContent = number(data.counts[name]);
    $(`#pct-${name}`).textContent = `${percent(data.counts[name] / data.rows)} del total`;
  });
  const single = data.rows === 1;
  $("#distribution-panel").hidden = single;
  $("#result-table-section").hidden = single;
  $(".result-visuals").classList.toggle("single", single);
  if (single) showDetail(0);
  else { drawDistribution($("#distribution-chart"), data.counts, data.rows); renderPage(); }
}
async function predict() {
  if (state.running) return;
  state.running = true;
  refreshButton();
  error("");
  const dialog = $("#results-modal");
  dialog.classList.remove("has-results");
  $("#results-panel").hidden = true;
  $("#loading-panel").hidden = false;
  $("#loading-progress").value = 0;
  $("#loading-message").textContent = "Preparando el texto…";
  $("#predict-button").setAttribute("aria-busy", "true");
  dialog.showModal();
  const started = performance.now();
  const timer = setInterval(() => {
    const elapsed = performance.now() - started;
    $("#loading-progress").value = Math.min(94, elapsed / 3000 * 94);
    $("#loading-message").textContent = elapsed < 800 ? "Preparando el texto…" : elapsed < 2100 ? `Aplicando ${$("#model-select").value}…` : "Organizando los resultados…";
  }, 80);
  let options;
  if (state.mode === "text") options = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: $("#model-select").value, text: $("#review-text").value }) };
  else { const form = new FormData(); form.append("file", state.file); form.append("model", $("#model-select").value); options = { method: "POST", body: form }; }
  try {
    const data = await responseData(await fetch("/api/predict", options));
    await new Promise(resolve => setTimeout(resolve, Math.max(0, 3000 - (performance.now() - started))));
    clearInterval(timer);
    $("#loading-progress").value = 100;
    renderResults(data);
    $("#loading-panel").hidden = true;
    $("#results-panel").hidden = false;
    dialog.classList.add("has-results");
    $("#results-panel").scrollTop = 0;
    $("#close-results").focus({ preventScroll: true });
    $("#input-status").textContent = `Análisis completado con ${data.model}.`;
  } catch (err) {
    dialog.close();
    error(err.message);
    $("#input-status").textContent = "No se pudo completar el análisis.";
  } finally {
    clearInterval(timer);
    state.running = false;
    $("#predict-button").removeAttribute("aria-busy");
    refreshButton();
  }
}
function download() {
  if (!state.results) return;
  const quote = value => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const columns = state.results.columns;
  const lines = [columns.map(quote).join(","), ...state.results.results.map(row => columns.map(c => quote(row[c])).join(","))];
  const url = URL.createObjectURL(new Blob(["\uFEFF", lines.join("\r\n")], { type: "text/csv;charset=utf-8" }));
  const a = document.createElement("a"); a.href = url; a.download = `predicciones_edurabsa_${state.results.model === "MLP" ? "mlp" : "regresion_logistica"}.csv`; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function inspectNgrams() {
  error("");
  const box = $("#ngrams-result");
  try {
    const data = await responseData(await fetch("/api/tokenize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: $("#ngrams-text").value }),
    }));
    const esc = s => String(s ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
    const chip = item => {
      const cls = item.is_negation && item.in_vocab ? "ng-chip ng-neg" : item.in_vocab ? "ng-chip ng-in" : "ng-chip ng-out";
      return `<span class="${cls}" title="${esc(item.in_vocab ? "En vocabulario TF-IDF" : "Fuera de los 5 000 términos")}">${esc(item.term)}</span>`;
    };
    const uniIn = data.unigrams.filter(u => u.in_vocab).length;
    const biIn = data.bigrams.filter(b => b.in_vocab).length;
    box.innerHTML = `
      <p class="small muted">Vocabulario entrenado: <strong>${number(data.vocab_total)}</strong> términos (${number(data.vocab_unigrams)} unigramas y ${number(data.vocab_bigrams)} bigramas). Columnas activas en esta reseña: <strong>${number(data.nonzero)}</strong>.</p>
      <div class="ng-clean"><strong>Texto limpio (text_clean):</strong> <code>${esc(data.cleaned)}</code></div>
      <div class="ng-grid">
        <div class="ng-box">
          <h4>Unigramas (1 palabra) · ${data.unigrams.length} (${uniIn} en vocab.)</h4>
          <div class="ng-list">${data.unigrams.map(chip).join("")}</div>
        </div>
        <div class="ng-box">
          <h4>Bigramas (2 palabras) · ${data.bigrams.length} (${biIn} en vocab.)</h4>
          <div class="ng-list">${data.bigrams.map(chip).join("") || '<span class="ng-chip ng-out">Mínimo 2 tokens</span>'}</div>
        </div>
      </div>
      <p class="small muted">Verde: en vocabulario · Ámbar: negación en vocabulario · Gris punteado: fuera de vocabulario.</p>
      ${data.features.length ? `<section class="table-scroll"><table><thead><tr><th>Término activo</th><th>Tipo</th><th>Peso TF-IDF</th></tr></thead><tbody>${data.features.map(f => `<tr><td><code>${esc(f.term)}</code></td><td>${esc(f.kind)}</td><td>${metric(f.weight)}</td></tr>`).join("")}</tbody></table></section>` : ""}`;
    box.hidden = false;
  } catch (err) {
    box.hidden = true;
    error(err.message);
  }
}

$("#text-tab").addEventListener("click", () => setMode("text"));
$("#csv-tab").addEventListener("click", () => setMode("csv"));
$("#ngrams-tab").addEventListener("click", () => setMode("ngrams"));
$("#ngrams-button").addEventListener("click", inspectNgrams);
$(".input-tabs").addEventListener("keydown", event => {
  if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
  event.preventDefault();
  const order = ["text", "csv", "ngrams"];
  const idx = order.indexOf(state.mode);
  const next = event.key === "Home" ? 0 : event.key === "End" ? 2 : event.key === "ArrowRight" ? (idx + 1) % 3 : (idx + 2) % 3;
  setMode(order[next]);
  $(`#${state.mode}-tab`).focus();
});
$("#review-text").addEventListener("input", () => { $("#character-count").textContent = `${number($("#review-text").value.length)} caracteres`; error(""); refreshButton(); });
$("#csv-file").addEventListener("change", event => inspectFile(event.target.files?.[0]));
$("#model-select").addEventListener("change", renderModel);
$("#predict-button").addEventListener("click", predict);
$("#download-button").addEventListener("click", download);
$("#close-results").addEventListener("click", () => $("#results-modal").close());
$("#results-modal").addEventListener("cancel", event => { if (state.running) event.preventDefault(); });
$("#results-modal").addEventListener("click", event => { if (event.target !== $("#results-modal") || state.running) return; const rect = event.target.getBoundingClientRect(); if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) event.target.close(); });
$("#results-modal").addEventListener("close", () => $("#predict-button").focus());
$("#previous-page").addEventListener("click", () => { if (state.page > 0) { state.page--; renderPage(); } });
$("#next-page").addEventListener("click", () => { if ((state.page + 1) * PAGE_SIZE < state.results.rows) { state.page++; renderPage(); } });
$("#dropzone").addEventListener("dragover", event => { event.preventDefault(); event.currentTarget.classList.add("dragging"); });
$("#dropzone").addEventListener("dragleave", event => event.currentTarget.classList.remove("dragging"));
$("#dropzone").addEventListener("drop", event => { event.preventDefault(); event.currentTarget.classList.remove("dragging"); inspectFile(event.dataTransfer.files?.[0]); });
loadModels().catch(err => error(err.message, "#app-error"));
