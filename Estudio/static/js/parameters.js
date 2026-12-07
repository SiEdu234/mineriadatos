import { esc } from './utils.js';

const GROUP_NAMES = {
  tfidf: 'TF-IDF y N-gramas (ambos códigos)',
  rl: 'Regresión Logística (ML · Código 01)',
  mlp: 'Perceptrón Multicapa (DL · Código 02)',
  mlp_manual: 'Control por épocas del MLP (Código 02)',
  global: 'Reproducibilidad (ambos códigos)',
};

const FILE_NAMES = {
  rl: 'Codigos/local_01_regresion_logistica.py',
  mlp: 'Codigos/local_02_mlp_deep_learning.py',
  dashboard: 'Dashboard/app.py',
};

export function parameterList(content) {
  if (Array.isArray(content)) return content;
  if (Array.isArray(content.parameters)) return content.parameters;
  if (Array.isArray(content.groups)) return content.groups.flatMap(g => g.parameters.map(p => ({ ...p, group: g.title })));
  return [];
}

function formatDefault(value) {
  if (value === null) return 'None';
  if (value === true) return 'True';
  if (value === false) return 'False';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

function formatWhere(where) {
  if (!where) return 'Configuración de los notebooks';
  if (typeof where === 'string') return where;
  const file = FILE_NAMES[where.code_file] || 'Código del proyecto';
  return `${file} · líneas ${where.start}–${where.end}`;
}

export function renderHyperparameters(main, content) {
  const parameters = parameterList(content);
  main.innerHTML = `
    <header class="page-heading">
      <p class="eyebrow">Diccionario completo de los dos códigos</p>
      <h1>Hiperparámetros explicados en palabras simples</h1>
      <p>Aquí están todos los parámetros que aparecen en <code>local_01_regresion_logistica.py</code> y <code>local_02_mlp_deep_learning.py</code> (incluidos <code>relu</code>, <code>adam</code>, <code>lbfgs</code>, <code>alpha</code>, <code>min_delta</code> y <code>stop_words</code>), explicados sin asumir que ya conoces los términos técnicos.</p>
    </header>
    <section class="parameter-toolbar">
      <label>Mostrar
        <select id="parameter-filter">
          <option value="all">Todos los parámetros (${parameters.length})</option>
          <option value="tfidf">TF-IDF y tokenización</option>
          <option value="lr">Regresión Logística (ML)</option>
          <option value="mlp">MLP, ReLU, Adam y épocas (DL)</option>
          <option value="shared">Reproducibilidad (semilla)</option>
        </select>
      </label>
      <input id="parameter-search" type="search" placeholder="Buscar: relu, adam, lbfgs, alpha, C, época…" aria-label="Buscar hiperparámetro">
      <a class="button primary" href="#laboratorio">Probar cambios reales</a>
    </section>
    <section id="parameter-cards" class="parameter-cards"></section>`;

  const refresh = () => {
    const filter = main.querySelector('#parameter-filter').value;
    const search = main.querySelector('#parameter-search').value.trim().toLowerCase();
    const items = parameters.filter(p => {
      const text = JSON.stringify(p).toLowerCase();
      const model = String(p.model || p.group || '').toLowerCase();
      let category = 'shared';
      if (model.includes('tf') || model.includes('vector')) category = 'tfidf';
      else if (model.includes('log') || model === 'lr' || model === 'rl') category = 'lr';
      else if (model.includes('mlp') || model.includes('red') || model.includes('manual')) category = 'mlp';
      return (filter === 'all' || filter === category) && (!search || text.includes(search));
    });

    main.querySelector('#parameter-cards').innerHTML = items.map(p => `
      <article class="parameter-card">
        <header>
          <span class="eyebrow">${esc(GROUP_NAMES[p.model] || p.group || p.model)}</span>
          <strong class="parameter-value">${esc(formatDefault(p.default))}</strong>
        </header>
        <h2><code>${esc(p.key)}</code></h2>
        <h3>${esc(p.label || '')}</h3>
        <p>${esc(p.meaning || p.explain || '')}</p>
        <section class="parameter-effect">
          <article>
            <h4>Si aumenta o se cambia</h4>
            <p>${esc(p.up || 'Depende de la opción elegida.')}</p>
          </article>
          <article>
            <h4>Si disminuye o alternativa</h4>
            <p>${esc(p.down || 'Revisa las opciones admitidas en el código.')}</p>
          </article>
        </section>
        <p class="parameter-where"><strong>Dónde está:</strong> ${esc(formatWhere(p.where))}</p>
        ${p.say ? `<section class="say-box"><h3>Cómo decirlo en la defensa</h3><p>${esc(p.say)}</p></section>` : ''}
      </article>`).join('') || '<p>No se encontraron parámetros con ese filtro.</p>';
  };

  main.querySelector('#parameter-filter').addEventListener('change', refresh);
  main.querySelector('#parameter-search').addEventListener('input', refresh);
  refresh();
}
