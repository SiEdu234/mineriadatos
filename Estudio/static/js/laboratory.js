import { $, esc, api, table, errorBox } from "./utils.js";

let activeTab = "pca";

export function renderLab(main) {
  main.innerHTML = `
    <header class="page-heading">
      <p class="eyebrow">Cálculo real en memoria sobre los 3,000 estudiantes de ASSISTments</p>
      <h1>Laboratorio interactivo de algoritmos</h1>
      <p>Cambia los parámetros de PCA, K-Means o Apriori y observa en vivo cómo cambian las métricas reales sin modificar los archivos guardados del proyecto.</p>
    </header>
    <nav class="lab-tabs" role="tablist">
      <button type="button" class="lab-tab ${activeTab === "pca" ? "active" : ""}" data-lab="pca">1. Probar PCA</button>
      <button type="button" class="lab-tab ${activeTab === "kmeans" ? "active" : ""}" data-lab="kmeans">2. Probar K-Means</button>
      <button type="button" class="lab-tab ${activeTab === "apriori" ? "active" : ""}" data-lab="apriori">3. Probar Apriori</button>
    </nav>
    <section id="lab-body"></section>
  `;

  main.querySelectorAll("[data-lab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeTab = btn.dataset.lab;
      renderLab(main);
    });
  });

  const body = $("#lab-body", main);
  if (activeTab === "pca") renderPcaLab(body);
  else if (activeTab === "kmeans") renderKmeansLab(body);
  else renderAprioriLab(body);
}

function renderPcaLab(container) {
  container.innerHTML = `
    <section class="lab-grid">
      <form class="panel lab-form" id="form-pca">
        <h3>Configuración PCA</h3>
        <label class="lab-field">Número de componentes (2 a 10)
          <input type="number" id="pca-n" min="2" max="10" value="4">
          <small>Valor del proyecto: 4 componentes (Kaiser >= 1.0).</small>
        </label>
        <label class="lab-check">
          <input type="checkbox" id="pca-scale" checked>
          Aplicar StandardScaler antes de PCA
        </label>
        <p class="small muted">Desmarca StandardScaler para comprobar en vivo cómo las columnas grandes rompen la escala.</p>
        <button type="submit" class="button primary">Ejecutar PCA real</button>
      </form>
      <section class="panel" id="out-pca"><p class="muted">Ejecutando PCA de referencia...</p></section>
    </section>
  `;

  const run = async (ev) => {
    if (ev) ev.preventDefault();
    const out = $("#out-pca", container);
    out.innerHTML = '<p class="muted">Calculando sobre 3,000 estudiantes...</p>';
    try {
      const data = await api("/api/lab/pca", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          n_components: Number($("#pca-n", container).value),
          scale: $("#pca-scale", container).checked,
        }),
      });
      out.innerHTML = `
        <div class="lab-kpis">
          <div class="lab-kpi"><span>Varianza retenida</span><strong>${data.varianza_total}%</strong></div>
          <div class="lab-kpi"><span>Componentes Kaiser (>=1)</span><strong>${data.kaiser_count}</strong></div>
          <div class="lab-kpi"><span>Escalado activo</span><strong>${data.scale ? "Sí (Z-score)" : "No (crudo)"}</strong></div>
          <div class="lab-kpi"><span>Tiempo real</span><strong>${data.tiempo_ms} ms</strong></div>
        </div>
        <p class="notice">${esc(data.interpretacion)}</p>
        ${table(
          ["Componente", "Autovalor", "Varianza (%)", "Acumulada (%)"],
          data.componentes.map((c) => [c.componente, c.autovalor, c.varianza_pct + "%", c.acumulada_pct + "%"])
        )}
      `;
    } catch (err) {
      out.innerHTML = errorBox(err.message);
    }
  };

  $("#form-pca", container).addEventListener("submit", run);
  run();
}

function renderKmeansLab(container) {
  container.innerHTML = `
    <section class="lab-grid">
      <form class="panel lab-form" id="form-km">
        <h3>Configuración K-Means</h3>
        <label class="lab-field">Número de clústeres k (2 a 8)
          <input type="number" id="km-k" min="2" max="8" value="3">
          <small>Valor del proyecto: k = 3 (Silhouette 0.4342).</small>
        </label>
        <label class="lab-field">Componentes PCA de entrada (2 a 8)
          <input type="number" id="km-pc" min="2" max="8" value="4">
          <small>Valor del proyecto: 4 componentes PCA.</small>
        </label>
        <button type="submit" class="button primary">Ejecutar K-Means real</button>
      </form>
      <section class="panel" id="out-km"><p class="muted">Ejecutando K-Means de referencia...</p></section>
    </section>
  `;

  const run = async (ev) => {
    if (ev) ev.preventDefault();
    const out = $("#out-km", container);
    out.innerHTML = '<p class="muted">Ajustando K-Means (k-means++, 20 reinicios)...</p>';
    try {
      const data = await api("/api/lab/kmeans", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          k: Number($("#km-k", container).value),
          n_components: Number($("#km-pc", container).value),
        }),
      });
      out.innerHTML = `
        <div class="lab-kpis">
          <div class="lab-kpi"><span>Silhouette</span><strong>${data.silhouette}</strong></div>
          <div class="lab-kpi"><span>Davies-Bouldin</span><strong>${data.davies_bouldin}</strong></div>
          <div class="lab-kpi"><span>Calinski-Harabasz</span><strong>${data.calinski_harabasz}</strong></div>
          <div class="lab-kpi"><span>Inercia (SSE)</span><strong>${data.sse}</strong></div>
        </div>
        ${table(
          ["Grupo (ordenado por actividad)", "Estudiantes", "%", "Problemas prom.", "Pide resp.", "Abandono", "Acierto"],
          data.grupos.map((g) => [g.cluster, g.n, g.pct + "%", g.problemas, g.pide_resp, g.abandono_pct + "%", g.acierto_pct + "%"])
        )}
      `;
    } catch (err) {
      out.innerHTML = errorBox(err.message);
    }
  };

  $("#form-km", container).addEventListener("submit", run);
  run();
}

function renderAprioriLab(container) {
  container.innerHTML = `
    <section class="lab-grid">
      <form class="panel lab-form" id="form-ap">
        <h3>Umbrales Apriori</h3>
        <label class="lab-field">Soporte mínimo (0.05 a 0.40)
          <input type="number" id="ap-sup" min="0.05" max="0.40" step="0.01" value="0.10">
          <small>Valor del proyecto: 0.10 (300 estudiantes).</small>
        </label>
        <label class="lab-field">Confianza mínima (0.40 a 0.95)
          <input type="number" id="ap-conf" min="0.40" max="0.95" step="0.05" value="0.60">
          <small>Valor del proyecto: 0.60.</small>
        </label>
        <label class="lab-field">Lift mínimo (1.00 a 2.50)
          <input type="number" id="ap-lift" min="1.00" max="2.50" step="0.05" value="1.15">
          <small>Valor del proyecto: 1.15.</small>
        </label>
        <button type="submit" class="button primary">Ejecutar Apriori real</button>
      </form>
      <section class="panel" id="out-ap"><p class="muted">Ejecutando Apriori de referencia...</p></section>
    </section>
  `;

  const run = async (ev) => {
    if (ev) ev.preventDefault();
    const out = $("#out-ap", container);
    out.innerHTML = '<p class="muted">Extrayendo itemsets y podando redundancias...</p>';
    try {
      const data = await api("/api/lab/apriori", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          min_support: Number($("#ap-sup", container).value),
          min_confidence: Number($("#ap-conf", container).value),
          min_lift: Number($("#ap-lift", container).value),
        }),
      });
      out.innerHTML = `
        <div class="lab-kpis">
          <div class="lab-kpi"><span>Itemsets frecuentes</span><strong>${data.itemsets_frecuentes}</strong></div>
          <div class="lab-kpi"><span>Reglas iniciales</span><strong>${data.reglas_iniciales}</strong></div>
          <div class="lab-kpi"><span>Reglas tras poda</span><strong>${data.reglas_podadas}</strong></div>
          <div class="lab-kpi"><span>Redundantes podadas</span><strong>${data.eliminadas}</strong></div>
        </div>
        ${data.reglas.length ? table(
          ["Antecedente", "Consecuente", "Soporte", "Confianza", "Lift", "Estudiantes"],
          data.reglas.map((r) => [r.antecedente.join(" + "), r.consecuente, r.soporte, r.confianza, r.lift, r.estudiantes])
        ) : '<p class="notice">Ninguna regla supera esos umbrales. Prueba bajar ligeramente el soporte o la confianza.</p>'}
      `;
    } catch (err) {
      out.innerHTML = errorBox(err.message);
    }
  };

  $("#form-ap", container).addEventListener("submit", run);
  run();
}
