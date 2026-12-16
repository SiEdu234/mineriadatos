import { $, esc, api, table, pythonCode, errorBox } from "./utils.js";
import { renderStage } from "./study.js";
import { renderHyperparameters } from "./parameters.js";
import { renderLab } from "./laboratory.js";

let context;
let view = "resumen";
let stageIndex = 0;
let stepIndex = 0;

const saved = JSON.parse(localStorage.getItem("assistments-study-pos") || "{}");
if (Number.isInteger(saved.stage)) stageIndex = saved.stage;
if (Number.isInteger(saved.step)) stepIndex = saved.step;

function navigate(stage, step) {
  stageIndex = stage;
  stepIndex = step;
  view = "guia";
  localStorage.setItem("assistments-study-pos", JSON.stringify({ stage, step }));
  if (location.hash !== "#guia") location.hash = "guia";
  else render();
  window.scrollTo({ top: 0, behavior: "instant" });
}

function updateNavigation() {
  document.body.dataset.view = view;
  document.querySelectorAll("[data-view]").forEach((a) => a.classList.toggle("active", a.dataset.view === view));

  $("#stage-nav").innerHTML = context.curriculum.stages
    .map((s, i) => `
      <button type="button" class="stage-link ${view === "guia" && i === stageIndex ? "active" : ""}" data-stage="${i}">
        <b>${String(i + 1).padStart(2, "0")}</b>
        <span><strong>${esc(s.title)}</strong><small>${s.steps?.length || 0} pasos con código</small></span>
      </button>
    `)
    .join("");

  $("#stage-nav").querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => navigate(Number(b.dataset.stage), 0))
  );

  $("#step-footer").hidden = view !== "guia";
  if (view === "guia") {
    const s = context.curriculum.stages[stageIndex];
    const next = s.steps[stepIndex + 1] || context.curriculum.stages[stageIndex + 1]?.steps[0];
    $("#footer-location").textContent = `Bloque ${stageIndex + 1}: ${s.title} · paso ${stepIndex + 1} de ${s.steps.length}`;
    $("#footer-next").textContent = next ? `Siguiente: ${next.title}` : "Recorrido completo. Prueba el laboratorio real.";
    $("#previous-step").disabled = stageIndex === 0 && stepIndex === 0;
    $("#next-step").textContent = next ? "Siguiente" : "Ir al laboratorio";
  }
}

function renderQuestions() {
  const main = $("#main");
  main.innerHTML = `
    <header class="page-heading">
      <p class="eyebrow">Preparación para preguntas individuales</p>
      <h1>Banco de preguntas de defensa</h1>
      <p>Filtra por bloque, busca un término o saca una pregunta al azar para practicar cómo defender el código.</p>
    </header>
    <section class="question-filters">
      <label for="question-filter">Bloque</label>
      <select id="question-filter">
        <option value="all">Todos los bloques</option>
        ${context.curriculum.stages.map((s, i) => `<option value="${i}">Bloque ${i + 1}: ${esc(s.title)}</option>`).join("")}
      </select>
      <input id="question-search" type="search" placeholder="Buscar: score, Kaiser, Ward, Silhouette, lift, poda..." aria-label="Buscar preguntas">
      <button type="button" class="button primary" id="random-question">Pregunta al azar</button>
    </section>
    <section id="question-results"></section>
  `;

  const questions = context.curriculum.stages.flatMap((s, i) =>
    (s.questions || []).map((q) => ({ ...q, stage: i, title: `Bloque ${i + 1}: ${s.title}` }))
  );

  const list = () => {
    const filter = $("#question-filter", main).value;
    const search = $("#question-search", main).value.toLowerCase();
    const found = questions.filter(
      (q) => (filter === "all" || q.stage === Number(filter)) && `${q.q} ${q.a}`.toLowerCase().includes(search)
    );
    $("#question-results", main).innerHTML = found.length
      ? found
          .map((q) => `
            <details class="question-card" open>
              <p class="question-stage">${esc(q.title)}</p>
              <summary>${esc(q.q)}</summary>
              <p class="answer">${esc(q.a)}</p>
              <section><button type="button" class="button secondary" data-qstage="${q.stage}">Ir al código del bloque</button></section>
            </details>
          `)
          .join("")
      : "<p>No hay preguntas que coincidan.</p>";

    $("#question-results", main).querySelectorAll("[data-qstage]").forEach((b) =>
      b.addEventListener("click", () => navigate(Number(b.dataset.qstage), 0))
    );
  };

  $("#question-filter", main).addEventListener("change", list);
  $("#question-search", main).addEventListener("input", list);
  $("#random-question", main).addEventListener("click", () => {
    const filter = $("#question-filter", main).value;
    const pool = questions.filter((q) => filter === "all" || q.stage === Number(filter));
    const q = pool[Math.floor(Math.random() * pool.length)];
    if (q) {
      $("#question-search", main).value = q.q;
      list();
    }
  });
  list();
}

function renderResumen() {
  const r = context.resumen;
  const main = $("#main");
  main.innerHTML = `
    <header class="page-heading">
      <p class="eyebrow">Guía rápida de defensa oral · Grupo 8</p>
      <h1>${esc(r.titulo)}</h1>
      <p>${esc(r.subtitulo)}</p>
    </header>

    <section class="resumen-banner">
      <strong>Cómo se evalúa la exposición:</strong>
      <p>${esc(r.aviso_dinamica)}</p>
    </section>

    <section class="resumen-story">
      <h2>La historia completa en 30 segundos</h2>
      ${r.historia_30s.map((p) => `<p>${esc(p)}</p>`).join("")}
    </section>

    <section class="resumen-block">
      <h2>Los 6 números clave que te salvan en cualquier pregunta</h2>
      <div class="magic-grid">
        ${r.numeros_clave
          .map(
            (n) => `
          <article class="magic-card">
            <strong class="magic-val">${esc(n.valor)}</strong>
            <h3>${esc(n.etiqueta)}</h3>
            <p>${esc(n.detalle)}</p>
          </article>
        `
          )
          .join("")}
      </div>
    </section>

    <section class="resumen-block">
      <h2>Guion rápido por bloque (orden del sorteo · 6 integrantes)</h2>
      <div class="script-grid">
        ${r.bloques
          .map(
            (b) => `
          <article class="script-card">
            <header>
              <span class="script-badge">Orden ${b.orden} · ${esc(b.tiempo)}</span>
              <span class="script-ev">${esc(b.evidencia)}</span>
            </header>
            <h3>${esc(b.titulo)}</h3>
            <p class="script-owner">Integrante asignado: <strong>${esc(b.integrante)}</strong></p>
            <ul>
              ${b.puntos.map((pt) => `<li>${esc(pt)}</li>`).join("")}
            </ul>
            <div class="say-box">
              <h3>Frase de cierre para decir en voz alta</h3>
              <p>${esc(b.frase_clave)}</p>
            </div>
            <footer>
              <button type="button" class="button secondary" data-goto-stage="${b.stage_index}">Ver código y gráficas de este bloque</button>
            </footer>
          </article>
        `
          )
          .join("")}
      </div>
    </section>

    <section class="resumen-block">
      <h2>Glosario sin tecnicismos (palabras que pueden preguntar)</h2>
      <div class="glossary-grid">
        ${r.glosario
          .map(
            (g) => `
          <article class="glossary-item">
            <h3>${esc(g.termino)}</h3>
            <p>${esc(g.significado)}</p>
          </article>
        `
          )
          .join("")}
      </div>
    </section>
  `;

  main.querySelectorAll("[data-goto-stage]").forEach((btn) =>
    btn.addEventListener("click", () => navigate(Number(btn.dataset.gotoStage), 0))
  );
}

function render() {
  stageIndex = Math.max(0, Math.min(stageIndex, context.curriculum.stages.length - 1));
  stepIndex = Math.max(0, Math.min(stepIndex, context.curriculum.stages[stageIndex].steps.length - 1));
  updateNavigation();
  if (view === "resumen") renderResumen();
  else if (view === "guia") renderStage($("#main"), context, stageIndex, stepIndex, navigate);
  else if (view === "parametros") renderHyperparameters($("#main"), context.hyperparameters);
  else if (view === "laboratorio") renderLab($("#main"));
  else if (view === "preguntas") renderQuestions();
}

$("#previous-step").addEventListener("click", () => {
  if (stepIndex > 0) navigate(stageIndex, stepIndex - 1);
  else if (stageIndex > 0) navigate(stageIndex - 1, context.curriculum.stages[stageIndex - 1].steps.length - 1);
});

$("#next-step").addEventListener("click", () => {
  if (stepIndex + 1 < context.curriculum.stages[stageIndex].steps.length) navigate(stageIndex, stepIndex + 1);
  else if (stageIndex + 1 < context.curriculum.stages.length) navigate(stageIndex + 1, 0);
  else location.hash = "laboratorio";
});

async function runSorteo() {
  const out = $("#sorteo-result");
  out.innerHTML = '<p class="muted">Sorteando turnos...</p>';
  try {
    const data = await api("/api/sorteo");
    out.innerHTML = table(
      ["Orden", "Bloque de exposición", "Integrante asignado"],
      data.asignacion.map((a) => [a.orden, a.bloque, a.integrante])
    );
  } catch (err) {
    out.innerHTML = errorBox(err.message);
  }
}

$("#run-sorteo").addEventListener("click", runSorteo);

$("#sources-button").addEventListener("click", () => {
  $("#colab-links").innerHTML = (context.overview.colabs || [])
    .map((c) => `<a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.titulo)} &nearr;</a>`)
    .join("");

  const reader = $("#source-code-reader");
  reader.innerHTML = `
    <h3>Código fuente real del proyecto</h3>
    <select id="full-source-select" aria-label="Archivo de código">
      ${Object.entries(context.sources).map(([key, s]) => `<option value="${key}">${esc(s.name)}</option>`).join("")}
    </select>
    <section id="full-source"></section>
  `;
  const show = () => {
    const source = context.sources[$("#full-source-select").value];
    $("#full-source").innerHTML = pythonCode(source.lines);
  };
  $("#full-source-select").addEventListener("change", show);
  show();
  runSorteo();
  $("#sources-dialog").showModal();
});

window.addEventListener("hashchange", () => {
  const target = location.hash.slice(1);
  view = ["resumen", "guia", "parametros", "laboratorio", "preguntas"].includes(target) ? target : "resumen";
  render();
  window.scrollTo({ top: 0, behavior: "instant" });
});

api("/api/project")
  .then((data) => {
    context = data;
    const target = location.hash.slice(1);
    view = ["resumen", "guia", "parametros", "laboratorio", "preguntas"].includes(target) ? target : "resumen";
    render();
  })
  .catch((err) => {
    $("#main").innerHTML = errorBox(err.message);
  });
