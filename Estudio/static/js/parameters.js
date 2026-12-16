import { esc } from "./utils.js";

const GROUP_NAMES = {
  prep: "Preparación de datos (Colab 00)",
  pca: "Algoritmo PCA (Colab 01)",
  clust: "Clustering Ward y K-Means (Colab 02)",
  apriori: "Reglas de asociación Apriori (Colab 03)",
};

const FILE_NAMES = {
  prep: "Colab 00 · Preparación de datos",
  pca: "Colab 01 · Algoritmo PCA",
  clust: "Colab 02 · Clustering",
  apriori: "Colab 03 · Reglas Apriori",
};

export function renderHyperparameters(main, content) {
  const parameters = Array.isArray(content?.parameters) ? content.parameters : [];
  main.innerHTML = `
    <header class="page-heading">
      <p class="eyebrow">Diccionario completo de los cuatro cuadernos</p>
      <h1>Parámetros e hiperparámetros explicados en palabras simples</h1>
      <p>Cada decisión del código sobre ASSISTments (StandardScaler, Kaiser, k = 3, Ward, soporte, confianza, lift y poda) explicada con qué cambia si la mueves.</p>
    </header>
    <section class="parameter-toolbar">
      <label>Mostrar
        <select id="parameter-filter">
          <option value="all">Todos los parámetros (${parameters.length})</option>
          <option value="prep">Preparación de datos</option>
          <option value="pca">PCA</option>
          <option value="clust">Clustering (K-Means y Ward)</option>
          <option value="apriori">Apriori</option>
        </select>
      </label>
      <input id="parameter-search" type="search" placeholder="Buscar: score, Kaiser, k-means++, Ward, lift, poda..." aria-label="Buscar parámetro">
      <a class="button primary" href="#laboratorio">Probar cambios en vivo</a>
    </section>
    <section id="parameter-cards" class="parameter-cards"></section>
  `;

  const refresh = () => {
    const filter = main.querySelector("#parameter-filter").value;
    const search = main.querySelector("#parameter-search").value.trim().toLowerCase();
    const items = parameters.filter((p) => {
      const matchCat = filter === "all" || p.model === filter;
      const matchText = !search || JSON.stringify(p).toLowerCase().includes(search);
      return matchCat && matchText;
    });

    main.querySelector("#parameter-cards").innerHTML =
      items.map((p) => `
        <article class="parameter-card">
          <header>
            <span class="eyebrow">${esc(GROUP_NAMES[p.model] || p.model)}</span>
            <strong class="parameter-value">${esc(p.default)}</strong>
          </header>
          <h2><code>${esc(p.key)}</code></h2>
          <h3>${esc(p.label)}</h3>
          <p>${esc(p.meaning)}</p>
          <section class="parameter-effect">
            <article>
              <h4>Si aumenta o se cambia</h4>
              <p>${esc(p.up)}</p>
            </article>
            <article>
              <h4>Si disminuye o alternativa</h4>
              <p>${esc(p.down)}</p>
            </article>
          </section>
          <p class="parameter-where"><strong>Dónde está:</strong> ${esc(FILE_NAMES[p.where?.code_file] || "Cuaderno del proyecto")} · líneas ${p.where?.start} a ${p.where?.end}</p>
          <section class="say-box">
            <h3>Cómo decirlo en la defensa</h3>
            <p>${esc(p.say)}</p>
          </section>
        </article>
      `).join("") || "<p>No se encontraron parámetros con ese filtro.</p>";
  };

  main.querySelector("#parameter-filter").addEventListener("change", refresh);
  main.querySelector("#parameter-search").addEventListener("input", refresh);
  refresh();
}
