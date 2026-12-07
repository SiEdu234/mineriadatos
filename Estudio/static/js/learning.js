import { esc, metric } from './utils.js';

const series = [
  ['train', 'Entrenamiento interno (3 398 reseñas)', '#0f6b60'],
  ['val', 'Validación interna (600 reseñas)', '#b46319'],
];

function chart(history, key, best) {
  const xs = history.epoca || [];
  if (!xs.length) return '';
  const width = 730, height = 310, left = 68, right = 24, top = 26, bottom = 56;
  const plotW = width - left - right, plotH = height - top - bottom;
  const vals = series.flatMap(([s]) => history[`${s}_${key}`] || []);
  const low = key === 'acc' ? Math.max(0, Math.min(...vals) - 0.025) : Math.max(0, Math.min(...vals) - 0.04);
  const high = key === 'acc' ? Math.min(1, Math.max(...vals) + 0.025) : Math.max(...vals) + 0.04;
  const y = v => top + (high - v) / (high - low || 1) * plotH;
  const x = v => left + (v - 1) / Math.max(1, xs.at(-1) - 1) * plotW;

  let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${key === 'acc' ? 'Accuracy' : 'Pérdida Log-loss'} por época">`;
  for (let i = 0; i <= 4; i++) {
    const v = low + (high - low) * i / 4;
    svg += `<line x1="${left}" y1="${y(v)}" x2="${width - right}" y2="${y(v)}" stroke="#dce5e8"/><text x="${left - 10}" y="${y(v) + 5}" text-anchor="end">${v.toFixed(3)}</text>`;
  }
  for (const e of [...new Set(Array.from({ length: 5 }, (_, i) => Math.round(1 + (xs.at(-1) - 1) * i / 4)))]) {
    svg += `<text x="${x(e)}" y="${height - bottom + 24}" text-anchor="middle">${e}</text>`;
  }
  if (best) {
    svg += `<line x1="${x(best)}" y1="${top}" x2="${x(best)}" y2="${height - bottom}" stroke="#bb4238" stroke-dasharray="5 4"/><text x="${Math.min(width - 135, x(best) + 7)}" y="19" fill="#a13c30">Mejor época: ${best}</text>`;
  }
  for (const [s, , color] of series) {
    const values = history[`${s}_${key}`] || [];
    svg += `<polyline points="${values.map((v, i) => `${x(xs[i])},${y(v)}`).join(' ')}" fill="none" stroke="${color}" stroke-width="2.6"/>`;
    if (values.length === 1) svg += `<circle cx="${x(1)}" cy="${y(values[0])}" r="4" fill="${color}"/>`;
  }
  const yTitle = key === 'acc' ? 'Accuracy (más arriba = mejor)' : 'Log-loss (más abajo = mejor)';
  svg += `<text x="${left + plotW / 2}" y="${height - 8}" text-anchor="middle">Época (vuelta completa sobre las reseñas de ajuste)</text>`;
  svg += `<text transform="translate(17 ${top + plotH / 2}) rotate(-90)" text-anchor="middle" font-size="12">${yTitle}</text></svg>`;
  return svg;
}

export function renderLearning(container, history, best, counts = {}) {
  if (!history?.epoca?.length) {
    container.replaceChildren();
    return;
  }
  const last = history.epoca.at(-1);
  container.innerHTML = `
    <h2>Curvas de aprendizaje y pérdida del MLP (solo 2 líneas)</h2>
    <p class="muted">Cada época es una pasada completa por las ${counts.fit_n || 3398} reseñas de ajuste interno. Las 2 498 reseñas de prueba (test) no aparecen aquí porque permanecen cerradas hasta la evaluación final.</p>
    <nav class="learning-legend">${series.map(([, name, color]) => `<span><i style="background:${color}"></i>${name}</span>`).join('')}</nav>
    <section class="learning-grid">
      <article class="panel"><h3>Accuracy por época (más arriba = mejor)</h3>${chart(history, 'acc', best)}</article>
      <article class="panel"><h3>Pérdida Log-loss por época (más abajo = mejor)</h3>${chart(history, 'loss', best)}</article>
    </section>
    <section class="panel epoch-reader">
      <label>Inspeccionar época <input type="range" min="1" max="${last}" value="${Math.min(best || last, last)}" id="learning-epoch"><strong id="learning-epoch-label"></strong></label>
      <section id="epoch-values"></section>
      <p class="small muted">Ajuste interno: ${counts.fit_n || 3398} reseñas (52,3 % del total). Validación interna: ${counts.validation_n || 600} reseñas (9,2 %). Prueba oficial reservada: 2 498 reseñas (38,5 %).</p>
    </section>
    <section class="eval-metric-cards">
      <article>
        <h4>Qué muestra el Eje X (Época)</h4>
        <p>Indica cuántas veces completas la red neuronal revisó las 3 398 reseñas de entrenamiento interno para ir ajustando sus pesos paso a paso.</p>
      </article>
      <article>
        <h4>Cómo leer la curva de Accuracy (izquierda)</h4>
        <p>Mide el porcentaje de aciertos. Debe subir de izquierda a derecha. Si la línea verde sube mucho pero la naranja se queda baja o cae, la red está memorizando.</p>
      </article>
      <article>
        <h4>Cómo leer la curva de Pérdida Log-loss (derecha)</h4>
        <p>Mide qué tan equivocadas son las probabilidades que predice la red. Debe bajar de izquierda a derecha. Cuanto más cerca de 0, menos error comete.</p>
      </article>
      <article>
        <h4>Cómo reconocer sobreajuste vs. convergencia</h4>
        <p>Hay sobreajuste cuando la línea naranja (validación) rebota hacia arriba en Log-loss mientras la verde sigue bajando. Aquí ambas bajan juntas y validación se estabiliza en su mínimo (época ${best || last}) sin rebotar.</p>
      </article>
    </section>
    <section class="say-box">
      <h3>Cómo explicarlo en la defensa</h3>
      <p>En el eje horizontal están las épocas (vueltas de aprendizaje). En la gráfica de la izquierda buscamos que el accuracy suba; en la de la derecha buscamos que la pérdida log-loss baje. Mostramos solo entrenamiento y validación interna porque el conjunto de prueba no se toca durante el entrenamiento. Como la línea naranja de pérdida baja y se estabiliza sin volver a subir, demostramos que el MLP converge sin sobreajuste y elegimos los pesos de la mejor época (${best || last}).</p>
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
