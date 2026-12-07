import { esc, metric } from './utils.js';

const series = [
  ['train', 'Entrenamiento (ajuste interno)', '#0f6b60'],
  ['val', 'Validación interna', '#b46319'],
];

function chart(history, key, best) {
  const xs = history.epoca || [];
  if (!xs.length) return '';
  const width = 730, height = 300, left = 65, right = 24, top = 24, bottom = 53;
  const plotW = width - left - right, plotH = height - top - bottom;
  const vals = series.flatMap(([s]) => history[`${s}_${key}`] || []);
  const low = key === 'acc' ? Math.max(0, Math.min(...vals) - 0.025) : Math.max(0, Math.min(...vals) - 0.04);
  const high = key === 'acc' ? Math.min(1, Math.max(...vals) + 0.025) : Math.max(...vals) + 0.04;
  const y = v => top + (high - v) / (high - low || 1) * plotH;
  const x = v => left + (v - 1) / Math.max(1, xs.at(-1) - 1) * plotW;

  let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${key === 'acc' ? 'Accuracy' : 'Log-loss'} por época">`;
  for (let i = 0; i <= 4; i++) {
    const v = low + (high - low) * i / 4;
    svg += `<line x1="${left}" y1="${y(v)}" x2="${width - right}" y2="${y(v)}" stroke="#dce5e8"/><text x="${left - 10}" y="${y(v) + 5}" text-anchor="end">${v.toFixed(3)}</text>`;
  }
  for (const e of [...new Set(Array.from({ length: 5 }, (_, i) => Math.round(1 + (xs.at(-1) - 1) * i / 4)))]) {
    svg += `<text x="${x(e)}" y="${height - bottom + 24}" text-anchor="middle">${e}</text>`;
  }
  if (best) {
    svg += `<line x1="${x(best)}" y1="${top}" x2="${x(best)}" y2="${height - bottom}" stroke="#bb4238" stroke-dasharray="5 4"/><text x="${Math.min(width - 125, x(best) + 7)}" y="19" fill="#a13c30">Elegida: ${best}</text>`;
  }
  for (const [s, , color] of series) {
    const values = history[`${s}_${key}`] || [];
    svg += `<polyline points="${values.map((v, i) => `${x(xs[i])},${y(v)}`).join(' ')}" fill="none" stroke="${color}" stroke-width="2.5"/>`;
    if (values.length === 1) svg += `<circle cx="${x(1)}" cy="${y(values[0])}" r="4" fill="${color}"/>`;
  }
  svg += `<text x="${left + plotW / 2}" y="${height - 5}" text-anchor="middle">Época</text></svg>`;
  return svg;
}

export function renderLearning(container, history, best, counts = {}) {
  if (!history?.epoca?.length) {
    container.replaceChildren();
    return;
  }
  const last = history.epoca.at(-1);
  container.innerHTML = `
    <h2>Curvas de aprendizaje del experimento (solo entrenamiento y validación)</h2>
    <p class="muted">Cada llamada a partial_fit ejecuta una época. El conjunto oficial de prueba (2 498 reseñas) permanece cerrado y no entra en estas curvas.</p>
    <nav class="learning-legend">${series.map(([, name, color]) => `<span><i style="background:${color}"></i>${name}</span>`).join('')}</nav>
    <section class="learning-grid">
      <article class="panel"><h3>Accuracy (proporción de aciertos)</h3>${chart(history, 'acc', best)}</article>
      <article class="panel"><h3>Pérdida Log-loss (error de probabilidades)</h3>${chart(history, 'loss', best)}</article>
    </section>
    <section class="panel epoch-reader">
      <label>Inspeccionar época <input type="range" min="1" max="${last}" value="${Math.min(best || last, last)}" id="learning-epoch"><strong id="learning-epoch-label"></strong></label>
      <section id="epoch-values"></section>
      <p class="small muted">Ajuste interno: ${counts.fit_n || 3398} reseñas. Validación interna: ${counts.validation_n || 600} reseñas. La evaluación final usa las 2 498 reseñas de prueba.</p>
    </section>
    <section class="say-box">
      <h3>Cómo explicarlo a la profesora</h3>
      <p>Mostramos únicamente entrenamiento interno y validación interna para detectar sobreajuste y elegir la mejor época sin tocar el conjunto de prueba. Si la pérdida de validación baja y se estabiliza sin rebotar hacia arriba, el modelo converge de forma controlada.</p>
    </section>`;
  const select = container.querySelector('#learning-epoch');
  const refresh = () => {
    const idx = Number(select.value) - 1;
    container.querySelector('#learning-epoch-label').textContent = select.value;
    container.querySelector('#epoch-values').innerHTML = `<section class="epoch-values">${series.map(([s, name]) => `<article><strong>${esc(name)}</strong><p>Accuracy: ${metric(history[`${s}_acc`][idx])}</p><p>Log-loss: ${metric(history[`${s}_loss`][idx])}</p></article>`).join('')}</section>`;
  };
  select.addEventListener('input', refresh);
  refresh();
}
