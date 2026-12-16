import { $, esc, api, table, pythonCode, errorBox } from "./utils.js";
import { renderStage } from "./study.js";
import { renderHyperparameters } from "./parameters.js";
import { renderLab } from "./laboratory.js";

let context;
let view = "guion";
let stageIndex = 0;
let stepIndex = 0;

// Popover flotante inteligente para tooltips de términos (hover, foco y toque en móvil)
const termPopover = document.createElement("div");
termPopover.id = "term-popover";
termPopover.className = "term-popover";
termPopover.setAttribute("role", "tooltip");
termPopover.hidden = true;
document.body.appendChild(termPopover);

function showTermPopover(el) {
  const term = el.dataset.term || "";
  const tip = el.dataset.tip || "";
  if (!tip) return;
  termPopover.innerHTML = `<strong>${esc(term)}</strong><p>${esc(tip)}</p>`;
  termPopover.hidden = false;
  const r = el.getBoundingClientRect();
  const pw = Math.min(340, window.innerWidth - 24);
  termPopover.style.maxWidth = `${pw}px`;
  const popRect = termPopover.getBoundingClientRect();
  let left = r.left + r.width / 2 - popRect.width / 2;
  left = Math.max(12, Math.min(left, window.innerWidth - popRect.width - 12));
  let top = r.top - popRect.height - 10;
  if (top < 12) top = r.bottom + 10;
  termPopover.style.left = `${left}px`;
  termPopover.style.top = `${top}px`;
}

function hideTermPopover() {
  termPopover.hidden = true;
}

document.addEventListener("mouseover", (e) => {
  const el = e.target.closest(".term-tip");
  if (el) showTermPopover(el);
});
document.addEventListener("mouseout", (e) => {
  if (e.target.closest(".term-tip")) hideTermPopover();
});
document.addEventListener("focusin", (e) => {
  const el = e.target.closest(".term-tip");
  if (el) showTermPopover(el);
});
document.addEventListener("focusout", (e) => {
  if (e.target.closest(".term-tip")) hideTermPopover();
});
document.addEventListener("click", (e) => {
  const el = e.target.closest(".term-tip");
  if (el) {
    e.stopPropagation();
    showTermPopover(el);
  } else if (!e.target.closest("#term-popover")) {
    hideTermPopover();
  }
});
window.addEventListener("scroll", hideTermPopover, { passive: true });

function annotateTerms(rawText, terminos) {
  const safe = esc(rawText);
  const keys = Object.keys(terminos || {}).sort((a, b) => b.length - a.length);
  if (!keys.length) return safe;
  const escapedKeys = keys.map((k) => k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const re = new RegExp(`(?<![\\wÁÉÍÓÚÜÑáéíóúüñ])(${escapedKeys.join("|")})(?![\\wÁÉÍÓÚÜÑáéíóúüñ])`, "gi");
  const lookup = new Map(keys.map((k) => [k.toLowerCase(), { label: k, tip: terminos[k] }]));
  return safe.replace(re, (match) => {
    const info = lookup.get(match.toLowerCase());
    if (!info) return match;
    return `<span class="term-tip" tabindex="0" data-term="${esc(info.label)}" data-tip="${esc(info.tip)}">${match}</span>`;
  });
}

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

function renderGuion() {
  const g = context.guion;
  const terms = g.terminos || {};
  const main = $("#main");

  const sectionsHTML = g.secciones
    .map((sec) => {
      const tablesHTML = (sec.tablas || [])
        .map((t) => {
          const hi = new Set(t.highlight_rows || []);
          return `
          <div class="guion-table-wrap">
            <h3>${esc(t.titulo)}</h3>
            <div class="table-scroll">
              <table>
                <thead><tr>${t.headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead>
                <tbody>
                  ${t.rows
                    .map(
                      (row, rIdx) => `
                    <tr class="${hi.has(rIdx) ? "row-highlight" : ""}">
                      ${row.map((cell) => `<td>${esc(cell)}</td>`).join("")}
                    </tr>
                  `
                    )
                    .join("")}
                </tbody>
              </table>
            </div>
            ${t.nota ? `<p class="small muted" style="margin-top:6px;">${annotateTerms(t.nota, terms)}</p>` : ""}
          </div>
        `;
        })
        .join("");

      const figsHTML = (sec.figuras || [])
        .map(
          (f) => `
        <figure class="guion-fig">
          <img src="/figures/${encodeURIComponent(f.file)}" alt="${esc(f.titulo)}" loading="lazy" data-zoom-src="/figures/${encodeURIComponent(f.file)}">
          <figcaption>${esc(f.titulo)}</figcaption>
          <p class="guion-fig-tip"><strong>Cómo explicar esta gráfica:</strong> ${annotateTerms(f.que_senalar, terms)}</p>
        </figure>
      `
        )
        .join("");

      const blocks = sec.code_blocks && sec.code_blocks.length
        ? sec.code_blocks
        : sec.code_file
          ? [{ titulo: "Lugar en el código", where: sec.code_where, file: sec.code_file, start: sec.code_start, end: sec.code_end }]
          : [];

      const codeBlocksHTML = blocks
        .map((cb) => {
          const src = context.sources[cb.file];
          return `
          <details class="guion-code-details">
            <summary>
              <span>${esc(cb.titulo)} · <code>${esc(cb.where)}</code></span>
              <span class="small muted">Clic para ver código</span>
            </summary>
            <div class="code-panel" style="margin-top:10px;">
              <div class="code-header">
                <span>${esc(cb.where)}</span>
                <button type="button" data-goto-stage="${sec.stage_index}">Abrir bloque completo</button>
              </div>
              ${pythonCode(src ? src.lines : [], cb.start, cb.end)}
            </div>
          </details>
        `;
        })
        .join("");

      const colabPasosHTML = (sec.colab_pasos || [])
        .map(
          (cp) => `
        <div class="colab-step-card">
          <div class="code-panel">
            <div class="code-header">
              <span>${esc(cp.celda)}</span>
            </div>
            <pre class="code-block colab-code-plain"><code>${(cp.codigo || []).map((line) => esc(line)).join("\n")}</code></pre>
          </div>
          <div class="colab-step-say">
            ${(cp.decir || []).map((p) => `<p>${annotateTerms(p, terms)}</p>`).join("")}
          </div>
        </div>
      `
        )
        .join("");

      return `
      <article class="guion-section" id="guion-bloque-${sec.orden}">
        <header class="guion-head">
          <div>
            <span class="script-badge">Orden ${sec.orden} · ${esc(sec.tiempo)}</span>
            <span class="script-ev">${esc(sec.evidencia)}</span>
          </div>
          <h2>${esc(sec.titulo)}</h2>
          <p class="script-owner">Integrante asignado en sorteo: <strong>${esc(sec.integrante)}</strong></p>
        </header>

        <div class="guion-speech">
          <h3>Qué decir (lee en orden · pasa el mouse sobre las palabras subrayadas)</h3>
          ${sec.guion.map((p) => `<p>${annotateTerms(p, terms)}</p>`).join("")}
        </div>

        ${colabPasosHTML ? `<div class="colab-steps-stack">${colabPasosHTML}</div>` : ""}
        ${tablesHTML}
        ${figsHTML ? `<div class="guion-figs">${figsHTML}</div>` : ""}
        ${codeBlocksHTML ? `<div class="guion-code-stack">${codeBlocksHTML}</div>` : ""}
      </article>
    `;
    })
    .join("");

  main.innerHTML = `
    <header class="page-heading">
      <p class="eyebrow">Guion secuencial interactivo · ASSISTments No Supervisado</p>
      <h1>${esc(g.titulo)}</h1>
      <p>${esc(g.subtitulo)}</p>
    </header>

    <nav class="guion-jump" aria-label="Saltar a bloque del guion">
      ${g.secciones
        .map((s) => `<a href="#guion-bloque-${s.orden}" data-jump="guion-bloque-${s.orden}">Bloque ${s.orden}</a>`)
        .join("")}
    </nav>

    <section class="guion-timeline">
      ${sectionsHTML}
    </section>

    <dialog id="guion-lightbox" class="figure-lightbox" closedby="any">
      <form method="dialog"><button class="button secondary" value="close">Cerrar</button></form>
      <img id="guion-lightbox-img" alt="Gráfica ampliada">
    </dialog>
  `;

  main.querySelectorAll("[data-jump]").forEach((a) =>
    a.addEventListener("click", (e) => {
      e.preventDefault();
      const target = document.getElementById(a.dataset.jump);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    })
  );

  main.querySelectorAll("[data-goto-stage]").forEach((btn) =>
    btn.addEventListener("click", () => navigate(Number(btn.dataset.gotoStage), 0))
  );

  const lb = $("#guion-lightbox", main);
  const lbImg = $("#guion-lightbox-img", main);
  main.querySelectorAll("[data-zoom-src]").forEach((img) =>
    img.addEventListener("click", () => {
      lbImg.src = img.dataset.zoomSrc;
      lb.showModal();
    })
  );
}

function render() {
  stageIndex = Math.max(0, Math.min(stageIndex, context.curriculum.stages.length - 1));
  stepIndex = Math.max(0, Math.min(stepIndex, context.curriculum.stages[stageIndex].steps.length - 1));
  updateNavigation();
  if (view === "guion") renderGuion();
  else if (view === "resumen") renderResumen();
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

const VALID_VIEWS = ["guion", "resumen", "guia", "parametros", "laboratorio", "preguntas"];

function resolveView() {
  const hash = location.hash.slice(1);
  if (VALID_VIEWS.includes(hash)) return hash;
  if (location.pathname === "/guion") return "guion";
  return "guion";
}

window.addEventListener("hashchange", () => {
  view = resolveView();
  render();
  window.scrollTo({ top: 0, behavior: "instant" });
});

api("/api/project")
  .then((data) => {
    context = data;
    view = resolveView();
    render();
  })
  .catch((err) => {
    $("#main").innerHTML = errorBox(err.message);
  });
