import { $, esc, api, num, table, pythonCode, errorBox } from "./utils.js";

const asArray = (v) => (Array.isArray(v) ? v : v ? [v] : []);

export function renderStage(main, context, stageIndex, stepIndex, onNavigate) {
  const stage = context.curriculum.stages[stageIndex];
  const steps = stage.steps || [];
  const step = steps[stepIndex] || steps[0];
  const source = context.sources[step?.code_file];
  const hasCode = source && Number.isInteger(step.start) && Number.isInteger(step.end) && step.start > 0;

  main.innerHTML = `
    <section class="phase-toolbar">
      <label>Bloque de exposición
        <select id="phase-select">
          ${context.curriculum.stages.map((s, i) => `<option value="${i}" ${i === stageIndex ? "selected" : ""}>Bloque ${i + 1}. ${esc(s.title)}</option>`).join("")}
        </select>
      </label>
      <span>Bloque ${stageIndex + 1} de ${context.curriculum.stages.length}</span>
    </section>

    <header class="page-heading">
      <p class="eyebrow">${esc(stage.phase || "")}</p>
      <h1>${esc(stage.title)}</h1>
      <p>${esc(stage.subtitle || "")}</p>
    </header>

    <section class="io-strip" aria-label="Entrada y salida de este bloque">
      <article class="io-item">
        <h3>Qué entra</h3>
        <p>${asArray(stage.inputs).map(esc).join(" · ")}</p>
      </article>
      <article class="io-item">
        <h3>Qué se obtiene</h3>
        <p>${asArray(stage.outputs).map(esc).join(" · ")}</p>
      </article>
    </section>

    <nav class="step-list" aria-label="Pasos del bloque">
      ${steps.map((s, i) => `<button type="button" class="step-chip ${i === stepIndex ? "active" : ""}" data-step="${i}" ${i === stepIndex ? 'aria-current="step"' : ""}>${i + 1}. ${esc(s.title)}</button>`).join("")}
    </nav>

    <header class="step-heading">
      <h2>${esc(step.title)}</h2>
      <span>Paso ${stepIndex + 1} de ${steps.length}</span>
    </header>

    <section class="study-grid">
      <article>
        ${hasCode ? `
          <section class="code-panel">
            <header class="code-header">
              <span>${esc(source.name)} · líneas ${step.start} a ${step.end}</span>
              <button type="button" id="copy-step-code">Copiar bloque</button>
            </header>
            ${pythonCode(source.lines, step.start, step.end)}
            <p class="code-caption">Código real del proyecto ASSISTments. A la derecha tienes la explicación paso a paso y cómo decirlo en la exposición.</p>
          </section>
        ` : ""}
      </article>

      <article class="explanation-panel">
        <p class="code-ref">${hasCode ? `${esc(source.name)} (líneas ${step.start} a ${step.end})` : "Criterio metodológico"}</p>
        ${asArray(step.explain).map((p) => `<p>${esc(p)}</p>`).join("")}
        <section class="say-box">
          <h3>Cómo explicarlo a la profesora</h3>
          <p>${esc(step.say || "")}</p>
        </section>
        ${asArray(step.notes).length ? `
          <section class="step-notes">
            <strong>Detalles que debes poder defender</strong>
            <ul>${asArray(step.notes).map((n) => `<li>${esc(n)}</li>`).join("")}</ul>
          </section>
        ` : ""}
      </article>
    </section>

    <section id="stage-interactive" class="section"></section>

    ${asArray(stage.figures).length ? `
      <section class="section">
        <h2>Gráficos y evidencias de este bloque (clic para ampliar)</h2>
        <section class="figure-grid">
          ${stage.figures.map((f) => `
            <figure>
              <img src="/figures/${encodeURIComponent(f.file)}" alt="${esc(f.caption)}" loading="lazy" tabindex="0">
              <figcaption>${esc(f.caption)}</figcaption>
              ${asArray(f.explain).map((p) => `<p>${esc(p)}</p>`).join("")}
            </figure>
          `).join("")}
        </section>
      </section>
    ` : ""}

    <section class="section">
      <h2>Preguntas de defensa de este bloque</h2>
      ${asArray(stage.questions).map((q) => `<details><summary>${esc(q.q)}</summary><p>${esc(q.a)}</p></details>`).join("")}
    </section>
  `;

  $("#phase-select", main).addEventListener("change", (e) => onNavigate(Number(e.target.value), 0));
  main.querySelectorAll("[data-step]").forEach((btn) =>
    btn.addEventListener("click", () => onNavigate(stageIndex, Number(btn.dataset.step)))
  );

  $("#copy-step-code", main)?.addEventListener("click", async (e) => {
    try {
      await navigator.clipboard.writeText(source.lines.slice(step.start - 1, step.end).join("\n"));
      e.target.textContent = "Bloque copiado";
    } catch {
      e.target.textContent = "Selecciona el texto";
    }
  });

  main.querySelectorAll("figure img").forEach((img) => {
    const open = () => {
      const dialog = document.createElement("dialog");
      dialog.className = "figure-lightbox";
      dialog.setAttribute("closedby", "any");
      const close = document.createElement("button");
      close.className = "button secondary";
      close.textContent = "Cerrar";
      const enlarged = document.createElement("img");
      enlarged.src = img.src;
      enlarged.alt = img.alt;
      dialog.append(close, enlarged);
      document.body.append(dialog);
      dialog.addEventListener("close", () => dialog.remove());
      close.addEventListener("click", () => dialog.close());
      dialog.showModal();
    };
    img.addEventListener("click", open);
    img.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
  });

  if (stageIndex === 0) {
    renderDataInspector($("#stage-interactive", main));
  }
}

function renderDataInspector(container) {
  container.innerHTML = `
    <section class="panel">
      <h2>Inspector real de los datos de ASSISTments</h2>
      <p class="muted">Cambia entre el archivo original (con score y 51,042 filas) y el dataset no supervisado ya consolidado (3,000 estudiantes sin score).</p>
      <section class="data-controls">
        <label>Archivo a mostrar
          <select id="data-vista">
            <option value="prepared">Consolidado no supervisado (3,000 estudiantes x 24 columnas)</option>
            <option value="raw">Original crudo .csv.gz (51,042 filas x 727 columnas)</option>
          </select>
        </label>
      </section>
      <section id="data-table"></section>
    </section>
  `;

  const refresh = async () => {
    const vista = $("#data-vista", container).value;
    const out = $("#data-table", container);
    out.innerHTML = '<p class="muted">Leyendo archivo real...</p>';
    try {
      const data = await api(`/api/data?vista=${encodeURIComponent(vista)}`);
      out.innerHTML = `
        <p class="small muted">${num(data.rows)} filas totales · ${data.total_cols} columnas totales · mostrando ${data.shown_cols.length} columnas clave (primeras 6 filas)</p>
        <p class="notice">${esc(data.note)}</p>
        ${table(data.shown_cols, data.sample.map((row) => data.shown_cols.map((c) => row[c])))}
      `;
    } catch (err) {
      out.innerHTML = errorBox(err.message);
    }
  };

  $("#data-vista", container).addEventListener("change", refresh);
  refresh();
}
