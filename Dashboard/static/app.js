(function () {
  let INFO = null;
  let LAST_BATCH = null;

  const tabs = Array.from(document.querySelectorAll('.input-tabs [role="tab"]'));
  const panels = tabs.map((t) => document.getElementById(t.getAttribute("aria-controls")));
  const errBox = document.getElementById("app-error");
  const dialog = document.getElementById("result-dialog");
  const resTitle = document.getElementById("res-title");
  const resSub = document.getElementById("res-sub");
  const resBody = document.getElementById("res-body");

  const exSelect = document.getElementById("example-select");
  const inProb = document.getElementById("in-prob");
  const inWrong = document.getElementById("in-wrong");
  const inAns = document.getElementById("in-ans");
  const inNf = document.getElementById("in-nf");

  const csvFile = document.getElementById("csv-file");
  const btnCsv = document.getElementById("btn-eval-csv");

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function showError(msg) {
    errBox.textContent = msg;
    errBox.hidden = !msg;
  }

  // Fallback de light-dismiss para dialog[closedby="any"] (Modern Web Guidance)
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    dialog.addEventListener("pointerdown", (e) => {
      const r = dialog.getBoundingClientRect();
      if (dialog.open && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)) {
        dialog.close();
      }
    });
  }

  // Tabs accesibles con flechas
  function activateTab(idx) {
    tabs.forEach((t, i) => {
      const active = i === idx;
      t.setAttribute("aria-selected", String(active));
      t.tabIndex = active ? 0 : -1;
      panels[i].hidden = !active;
    });
    showError("");
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(idx));
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") { e.preventDefault(); activateTab((idx + 1) % tabs.length); tabs[(idx + 1) % tabs.length].focus(); }
      if (e.key === "ArrowLeft") { e.preventDefault(); activateTab((idx - 1 + tabs.length) % tabs.length); tabs[(idx - 1 + tabs.length) % tabs.length].focus(); }
    });
  });

  function syncSliders() {
    document.getElementById("val-prob").textContent = inProb.value;
    document.getElementById("val-wrong").textContent = inWrong.value;
    document.getElementById("val-ans").textContent = inAns.value;
    document.getElementById("val-nf").textContent = `${inNf.value}%`;
  }

  [inProb, inWrong, inAns, inNf].forEach((el) => el.addEventListener("input", syncSliders));

  exSelect.addEventListener("change", () => {
    const ex = INFO.ejemplos.find((x) => x.id === exSelect.value);
    if (!ex) return;
    inProb.value = ex.prob_fin;
    inWrong.value = ex.wrong_resp;
    inAns.value = ex.ans_req;
    inNf.value = ex.notfinish;
    syncSliders();
  });

  function drawMap(canvas, pc1, pc2) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    const pad = { l: 42, r: 16, t: 16, b: 32 };
    const xMin = -4, xMax = 20, yMin = -4, yMax = 16;
    const sx = (x) => pad.l + ((Math.max(xMin, Math.min(xMax, x)) - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
    const sy = (y) => H - pad.b - ((Math.max(yMin, Math.min(yMax, y)) - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);
    const cols = { 0: "#b46319", 1: "#0f6b60", 2: "#275d7d" };

    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = "#e5edf1";
    ctx.lineWidth = 1;
    for (let gx = 0; gx <= 20; gx += 5) {
      const px = sx(gx);
      ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke();
    }

    INFO.puntos.forEach((p) => {
      ctx.fillStyle = cols[p[2]];
      ctx.globalAlpha = 0.4;
      ctx.beginPath();
      ctx.arc(sx(p[0]), sy(p[1]), 2.6, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.globalAlpha = 1;

    ctx.fillStyle = "#496170";
    ctx.font = "11px Plus Jakarta Sans, Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText("PC1 (Volumen de actividad)", (pad.l + W - pad.r) / 2, H - 8);

    // Punto del estudiante evaluado
    const hx = sx(pc1), hy = sy(pc2);
    ctx.fillStyle = "#c0392b";
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(hx, hy, 7.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  document.getElementById("btn-eval-student").addEventListener("click", async () => {
    showError("");
    const resp = await fetch("/api/predict-simple", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        base_id: exSelect.value,
        prob_fin: inProb.value,
        wrong_resp: inWrong.value,
        ans_req: inAns.value,
        notfinish: inNf.value,
      }),
    });
    const d = await resp.json();
    if (!d.ok) { showError(d.error); return; }

    resTitle.textContent = d.perfil.titulo;
    resSub.textContent = `Calculado en ${d.latencia_ms} ms · Coordenadas PCA: (${d.pc1}, ${d.pc2}) · Tasa de acierto estimada: ${(d.tasa_acierto * 100).toFixed(1)}%`;

    const reglasHTML = d.reglas_activadas.length
      ? d.reglas_activadas.map((r) => `<li>${esc(r.explicacion)}</li>`).join("")
      : "<li>No se activó ninguna regla de alerta con estos valores.</li>";

    resBody.innerHTML = `
      <section class="res-summary" style="border-left-color:${d.perfil.color};">
        <h2>Recomendación para seguimiento</h2>
        <p>${esc(d.perfil.accion)}</p>
        ${d.alerta_error ? `<p style="margin-top:8px;color:#9c2b23;font-weight:700;">Alerta temprana: se activó el patrón de solicitudes frecuentes de respuesta asociadas a alto error.</p>` : ""}
      </section>
      <div class="res-grid">
        <div>
          <h3 style="margin-bottom:8px;">Posición en el mapa del curso (PC1-PC2)</h3>
          <canvas id="res-canvas" width="400" height="230"></canvas>
          <p class="small muted" style="margin-top:6px;">El punto rojo marca al estudiante evaluado frente a una muestra real del curso.</p>
        </div>
        <div>
          <h3 style="margin-bottom:8px;">Reglas Apriori que coinciden</h3>
          <ul style="margin:0;padding-left:18px;font-size:0.88rem;display:grid;gap:8px;">${reglasHTML}</ul>
        </div>
      </div>
    `;
    dialog.showModal();
    drawMap(document.getElementById("res-canvas"), d.pc1, d.pc2);
  });

  // CSV preview y carga
  csvFile.addEventListener("change", () => {
    showError("");
    const f = csvFile.files[0];
    if (!f) { btnCsv.disabled = true; return; }
    document.getElementById("file-name").textContent = f.name;
    btnCsv.disabled = false;

    const reader = new FileReader();
    reader.onload = () => {
      const lines = String(reader.result).trim().split(/\r?\n/).slice(0, 6);
      if (lines.length < 2) return;
      const headers = lines[0].split(",");
      const idxShow = ["student_id", "action_problem_finished", "action_wrong_response", "action_answer_requested", "notfinish_percent"]
        .map((name) => ({ name, i: headers.indexOf(name) }))
        .filter((x) => x.i >= 0);

      const tbl = document.getElementById("preview-table");
      tbl.innerHTML = `
        <thead><tr>${idxShow.map((c) => `<th>${esc(c.name)}</th>`).join("")}</tr></thead>
        <tbody>
          ${lines.slice(1).map((line) => {
            const cols = line.split(",");
            return `<tr>${idxShow.map((c) => `<td>${esc(cols[c.i] || "")}</td>`).join("")}</tr>`;
          }).join("")}
        </tbody>
      `;
      document.getElementById("csv-preview").hidden = false;
    };
    reader.readAsText(f);
  });

  btnCsv.addEventListener("click", async () => {
    showError("");
    const f = csvFile.files[0];
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    const resp = await fetch("/api/predict-csv", { method: "POST", body: fd });
    const d = await resp.json();
    if (!d.ok) { showError(d.error); return; }

    LAST_BATCH = d.filas;
    resTitle.textContent = `Resultados del lote (${d.total} estudiantes)`;
    resSub.textContent = `Procesado en ${d.latencia_ms} ms · ${d.alertas} estudiantes con alerta de solicitud de respuesta y error alto`;

    resBody.innerHTML = `
      <section class="res-counts">
        <div class="count-box"><strong>${d.conteo["0"]}</strong><span>Clúster 0 · Baja participación</span></div>
        <div class="count-box"><strong>${d.conteo["1"]}</strong><span>Clúster 1 · Práctica equilibrada</span></div>
        <div class="count-box"><strong>${d.conteo["2"]}</strong><span>Clúster 2 · Práctica intensiva</span></div>
      </section>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Estudiante</th><th>Clúster</th><th>Perfil</th><th>Prob. Fin.</th><th>Sin Fin.</th><th>Alerta</th></tr></thead>
          <tbody>
            ${d.filas.map((r) => `
              <tr>
                <td>${esc(r.student_id)}</td>
                <td>${r.cluster}</td>
                <td>${esc(r.perfil)}</td>
                <td>${r.prob_fin}</td>
                <td>${r.notfinish_pct}%</td>
                <td>${r.alerta ? "Sí" : "No"}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
      <div style="margin-top:14px;display:flex;justify-content:flex-end;">
        <button id="btn-dl-batch" class="button secondary" type="button">Descargar tabla en CSV</button>
      </div>
    `;
    dialog.showModal();
    document.getElementById("btn-dl-batch").addEventListener("click", () => {
      const csv = ["student_id,cluster,perfil,prob_fin,notfinish_pct,alerta"]
        .concat(LAST_BATCH.map((r) => `${r.student_id},${r.cluster},"${r.perfil}",${r.prob_fin},${r.notfinish_pct},${r.alerta}`))
        .join("\n");
      const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "resultados_lote_assistments.csv";
      a.click();
    });
  });

  // Explorador de clústeres (centroides y filtro por notfinish_percent)
  const expCluster = document.getElementById("exp-cluster");
  const expNfMin = document.getElementById("exp-nf-min");
  const expNfMax = document.getElementById("exp-nf-max");

  function renderCentroids() {
    const tbody = document.getElementById("centroids-tbody");
    const c = INFO.promedio_cohorte;
    const rows = INFO.centroides_resumen
      .map(
        (r) => `
        <tr>
          <td><span class="cluster-dot" style="background:${r.color};"></span><strong>Clúster ${r.cluster}</strong> · ${esc(r.nombre)}</td>
          <td>${r.n.toLocaleString("es-EC")} (${r.pct}%)</td>
          <td>${r.prob_fin}</td>
          <td>${r.resp_ped}</td>
          <td>${r.notfinish_pct}%</td>
          <td>${r.tasa_acierto_pct}%</td>
        </tr>
      `
      )
      .join("");
    tbody.innerHTML =
      rows +
      `<tr class="cohort-row">
        <td><strong>Promedio del cohorte</strong></td>
        <td>${c.n.toLocaleString("es-EC")} (100%)</td>
        <td>${c.prob_fin}</td>
        <td>${c.resp_ped}</td>
        <td>${c.notfinish_pct}%</td>
        <td>${c.tasa_acierto_pct}%</td>
      </tr>`;
  }

  async function refreshClusterExplorer() {
    let mn = Number(expNfMin.value);
    let mx = Number(expNfMax.value);
    if (mn > mx) {
      [mn, mx] = [mx, mn];
    }
    document.getElementById("val-exp-nf-min").textContent = `${mn}%`;
    document.getElementById("val-exp-nf-max").textContent = `${mx}%`;

    const params = new URLSearchParams({ cluster: expCluster.value, nf_min: mn, nf_max: mx });
    const resp = await fetch(`/api/clusters?${params}`);
    const d = await resp.json();
    if (!d.ok) { showError(d.error); return; }

    const r = d.resumen;
    const c = INFO.promedio_cohorte;
    const diffNf = (r.notfinish_pct - c.notfinish_pct).toFixed(1);
    const diffSign = Number(diffNf) > 0 ? `+${diffNf}` : diffNf;

    document.getElementById("exp-summary").innerHTML = `
      <div><span>Coincidencias</span><strong>${r.n.toLocaleString("es-EC")} (${r.pct}%)</strong></div>
      <div><span>Prob. fin. promedio</span><strong>${r.prob_fin} <small>(cohorte: ${c.prob_fin})</small></strong></div>
      <div><span>Abandono promedio</span><strong>${r.notfinish_pct}% <small>(${diffSign} pp vs cohorte)</small></strong></div>
      <div><span>Tasa de acierto</span><strong>${r.tasa_acierto_pct}% <small>(cohorte: ${c.tasa_acierto_pct}%)</small></strong></div>
    `;

    const tbody = document.getElementById("exp-tbody");
    tbody.innerHTML = d.muestra.length
      ? d.muestra
          .map(
            (s) => `
          <tr>
            <td>${esc(s.student_id)}</td>
            <td>C${s.cluster} · ${esc(s.perfil)}</td>
            <td>${s.prob_fin}</td>
            <td>${s.notfinish_pct}%</td>
            <td>${s.tasa_acierto_pct}%</td>
            <td>${s.resp_ped}</td>
          </tr>
        `
          )
          .join("")
      : `<tr><td colspan="6" class="muted">Ningún estudiante cumple este filtro.</td></tr>`;
  }

  expCluster.addEventListener("change", refreshClusterExplorer);
  expNfMin.addEventListener("input", refreshClusterExplorer);
  expNfMax.addEventListener("input", refreshClusterExplorer);

  // Reglas Apriori con filtros por Soporte, Confianza y Lift
  const ruleMinSup = document.getElementById("rule-min-sup");
  const ruleMinConf = document.getElementById("rule-min-conf");
  const ruleMinLift = document.getElementById("rule-min-lift");

  function renderRules() {
    const mode = document.getElementById("rules-filter").value;
    const minSup = Number(ruleMinSup.value);
    const minConf = Number(ruleMinConf.value);
    const minLift = Number(ruleMinLift.value);

    document.getElementById("val-rule-sup").textContent = minSup.toFixed(2);
    document.getElementById("val-rule-conf").textContent = `${Math.round(minConf * 100)}%`;
    document.getElementById("val-rule-lift").textContent = minLift.toFixed(2);

    const list = INFO.reglas.filter((r) => {
      if (mode !== "all" && r.categoria !== mode) return false;
      return r.soporte >= minSup - 1e-9 && r.confianza >= minConf - 1e-9 && r.lift >= minLift - 1e-9;
    });

    document.getElementById("rules-count").textContent = `${list.length} de ${INFO.reglas.length} reglas`;

    const maxLift = INFO.metricas.lift_max || 2.4;
    document.getElementById("rules-list").innerHTML = list.length
      ? list
          .map((r) => {
            const pctBar = Math.min(100, Math.round((r.lift / maxLift) * 100));
            return `
            <article class="rule-row ${r.categoria}">
              <p>${esc(r.explicacion)}</p>
              <div class="rule-meta">${esc(r.lhs_str)} &rArr; ${esc(r.rhs_str)} · Soporte ${r.soporte.toFixed(3)} · Confianza ${(r.confianza * 100).toFixed(1)}% · Lift ${r.lift.toFixed(2)} · ${r.conteo} estudiantes</div>
              <div class="lift-bar" aria-hidden="true"><span style="width:${pctBar}%"></span></div>
            </article>
          `;
          })
          .join("")
      : `<p class="muted small">Ninguna regla cumple esos umbrales mínimos. Reduce Soporte, Confianza o Lift.</p>`;
  }

  document.getElementById("rules-filter").addEventListener("change", renderRules);
  [ruleMinSup, ruleMinConf, ruleMinLift].forEach((el) => el.addEventListener("input", renderRules));

  // Panel derecho de referencia
  function renderRefModel() {
    const m = INFO.metricas;
    const sel = document.getElementById("algo-select").value;
    const desc = document.getElementById("algo-desc");
    const mainVal = document.getElementById("ref-main-val");
    const mainLbl = document.getElementById("ref-main-lbl");
    const dl = document.getElementById("ref-dl");

    if (sel === "kmeans") {
      desc.textContent = "Comprime 18 contadores en 4 componentes PCA y agrupa a los estudiantes en 3 perfiles mediante centroides.";
      mainVal.textContent = m.silhouette_kmeans;
      mainLbl.textContent = "Silhouette (k = 3)";
      dl.innerHTML = `<div><dt>Varianza 4 PCs</dt><dd>${m.varianza_4_pcs}%</dd></div><div><dt>Calinski-Harabasz</dt><dd>${m.calinski_harabasz}</dd></div>`;
    } else if (sel === "ward") {
      desc.textContent = "Construye un árbol aglomerativo completo sobre los 3,000 estudiantes minimizando la varianza interna.";
      mainVal.textContent = m.silhouette_ward;
      mainLbl.textContent = "Silhouette Ward (k = 3)";
      dl.innerHTML = `<div><dt>Altura de corte</dt><dd>d = ${m.altura_corte_ward}</dd></div><div><dt>Clústeres</dt><dd>3 ramas</dd></div>`;
    } else {
      desc.textContent = "Identifica hábitos conductuales que ocurren juntos y elimina las reglas redundantes.";
      mainVal.textContent = m.n_reglas;
      mainLbl.textContent = "reglas no redundantes";
      dl.innerHTML = `<div><dt>Lift máximo</dt><dd>${m.lift_max}</dd></div><div><dt>Reglas podadas</dt><dd>${m.n_reglas_descartadas} descartadas</dd></div>`;
    }
  }

  document.getElementById("algo-select").addEventListener("change", renderRefModel);

  async function init() {
    const resp = await fetch("/api/info");
    INFO = await resp.json();
    exSelect.innerHTML = INFO.ejemplos.map((e) => `<option value="${e.id}">${esc(e.nombre)}</option>`).join("");
    exSelect.value = "1";
    syncSliders();
    renderCentroids();
    refreshClusterExplorer();
    renderRules();
    renderRefModel();
  }

  init();
})();
