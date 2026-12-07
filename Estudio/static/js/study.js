import { $, esc, api, num, table, pythonCode, errorBox } from './utils.js';
import { renderEvaluation } from './visuals.js';

const asArray=value=>Array.isArray(value)?value:value?[value]:[];
const sayText=value=>typeof value==='object'?value?.text||JSON.stringify(value):value;
let renderVersion=0;

export function renderStage(main,context,stageIndex,stepIndex,onNavigate,getBaseline){
 const version=++renderVersion;
 const stage=context.curriculum.stages[stageIndex];
 const steps=stage.steps||[];
 const step=steps[stepIndex]||steps[0];
 const source=context.sources[step?.code_file];
 const hasCode=source&&Number.isInteger(step.start)&&Number.isInteger(step.end)&&step.start>0;
 main.innerHTML=`<section class="phase-toolbar"><label>Etapa del proyecto<select id="phase-select">${context.curriculum.stages.map((s,i)=>`<option value="${i}" ${i===stageIndex?'selected':''}>${i+1}. ${esc(s.title)}</option>`).join('')}</select></label><span>Etapa ${stageIndex+1} de ${context.curriculum.stages.length}</span></section>
 <header class="page-heading"><h1>${esc(stage.title)}</h1><p>${esc(stage.subtitle||'')}</p></header>
 <section class="io-strip" aria-label="Entrada y salida de esta etapa"><article class="io-item"><h3>Qué entra</h3><p>${asArray(stage.inputs).map(esc).join(' · ')}</p></article><article class="io-item"><h3>Qué se obtiene</h3><p>${asArray(stage.outputs).map(esc).join(' · ')}</p></article></section>
 <nav class="step-list" aria-label="Pasos de la etapa">${steps.map((s,i)=>`<button type="button" class="step-chip ${i===stepIndex?'active':''}" data-step="${i}" ${i===stepIndex?'aria-current="step"':''}>${i+1}. ${esc(s.title)}</button>`).join('')}</nav>
 <header class="step-heading"><h2>${esc(step.title)}</h2><span>Paso ${stepIndex+1} de ${steps.length}</span></header>
 <section class="study-grid"><article>${hasCode?`<section class="code-panel"><header class="code-header"><span>${esc(source.name)} · líneas ${step.start}–${step.end}</span><button type="button" id="copy-step-code">Copiar bloque</button></header>${pythonCode(source.lines,step.start,step.end)}<p class="code-caption">Este bloque pertenece al código de su proyecto. La explicación de la derecha señala qué hace y qué produce.</p></section>`:`<section class="concept-reference"><p class="eyebrow">${stageIndex===8?'PROPUESTA DEL INFORME':'CONTEXTO DEL CASO DE ESTUDIO'}</p><h3>${esc(stageIndex===8?'Esta acción todavía es una propuesta':'La decisión se define antes de entrenar')}</h3><p>${esc(step.reference||'Este paso establece el criterio que se utiliza al leer los datos y ejecutar los bloques siguientes. No representa una función nueva añadida al notebook.')}</p><a class="button secondary" href="/files/${stageIndex===8?'report':'article'}" target="_blank">Consultar documento original</a></section>`}</article>
 <article class="explanation-panel"><p class="code-ref">${hasCode?`${esc(source.name)} (líneas ${step.start} a ${step.end})`:'Criterio metodológico'}</p>${asArray(step.explain).map(p=>`<p>${esc(p)}</p>`).join('')}<section class="say-box"><h3>Cómo explicarlo a la profesora</h3><p>${esc(sayText(step.say))}</p></section>${asArray(step.notes).length?`<section class="step-notes"><strong>Detalles que debes poder defender</strong><ul>${asArray(step.notes).map(n=>`<li>${esc(n)}</li>`).join('')}</ul></section>`:''}</article></section>
 <section id="stage-interactive" class="section"></section>
 ${asArray(stage.figures).length?`<section class="section"><h2>Gráficos y evidencias de esta etapa</h2><section class="figure-grid">${stage.figures.map(f=>`<figure><img src="/figures/${encodeURIComponent(f.file)}" alt="${esc(f.caption)}" loading="lazy" tabindex="0"><figcaption>${esc(f.caption)}</figcaption>${asArray(f.explain).map(p=>`<p>${esc(p)}</p>`).join('')}</figure>`).join('')}</section></section>`:''}
 <section class="section"><h2>Preguntas de esta etapa</h2>${asArray(stage.questions).map(q=>`<details><summary>${esc(q.q)}</summary><p>${esc(q.a)}</p></details>`).join('')}</section>`;
 $('#phase-select').addEventListener('change',event=>onNavigate(Number(event.target.value),0));
 main.querySelectorAll('[data-step]').forEach(button=>button.addEventListener('click',()=>onNavigate(stageIndex,Number(button.dataset.step))));
 $('#copy-step-code')?.addEventListener('click',async event=>{try{await navigator.clipboard.writeText(source.lines.slice(step.start-1,step.end).join('\n'));event.target.textContent='Bloque copiado';}catch{event.target.textContent='Selecciona el bloque para copiar';}});
 main.querySelectorAll('figure img').forEach(img=>{
  const open=()=>{const dialog=document.createElement('dialog');dialog.className='figure-lightbox';const close=document.createElement('button');close.className='button secondary';close.textContent='Cerrar';const enlarged=document.createElement('img');enlarged.src=img.src;enlarged.alt=img.alt;dialog.append(close,enlarged);document.body.append(dialog);dialog.addEventListener('close',()=>dialog.remove());close.addEventListener('click',()=>dialog.close());dialog.showModal();};
  img.addEventListener('click',open);img.addEventListener('keydown',e=>{if(e.key==='Enter')open();});
 });
 if(stageIndex===1)renderDataInspector($('#stage-interactive'),context);
 if(stageIndex===3&&stage.rules?.length){$('#stage-interactive').innerHTML=`<section class="panel"><h2>Las seis reglas de anotación del caso original</h2><p class="muted">R1–R5 organizan aspectos y opiniones. R6 también define el sentimiento de la reseña completa. Nuestra réplica conserva las etiquetas oficiales: no ejecuta estas seis reglas para crearlas.</p><section class="rules-grid">${stage.rules.map(r=>`<article><p class="eyebrow">${esc(r.id)}</p><h3>${esc(r.title)}</h3><p>${esc(r.text)}</p>${r.example?`<blockquote>${esc(r.example)}</blockquote>`:''}</article>`).join('')}</section></section>`;}
 if(stageIndex===2||stageIndex===4)renderTextInspector($('#stage-interactive'),stageIndex===4);
 if(stageIndex===6){
  $('#stage-interactive').innerHTML='<section class="panel"><h2>Matrices y ROC con los modelos originales</h2><p class="muted">Calculando las probabilidades del paquete guardado…</p></section>';
  getBaseline().then(data=>{if(version!==renderVersion||!$('#stage-interactive'))return;renderEvaluation($('#stage-interactive'),data);}).catch(err=>{if(version===renderVersion&&$('#stage-interactive'))$('#stage-interactive').innerHTML=errorBox(err.message);});
 }
}

async function renderDataInspector(container,context){
 container.innerHTML=`<section class="panel data-inspector"><h2>Qué mostrar si te pide abrir los datos</h2><p class="muted">Lectura de los CSV reales (también disponibles en Dataset/EduRABSA_SA_Dataset.xlsx). Cambia entre datos crudos y preparados con codificación 0, 1, 2.</p><section class="data-controls"><label>Partición<select id="data-split"><option value="train">Entrenamiento (4 000 crudo / 3 998 limpio)</option><option value="test">Prueba (2 500 crudo / 2 498 limpio)</option></select></label><label>Vista<select id="data-prepared"><option value="0">CSV crudo (5 columnas)</option><option value="1">Preparado (text, output, text_clean, output_id)</option></select></label></section><section id="data-table"></section><section class="say-box"><h3>Cómo explicarlo</h3><p>En el archivo crudo hay cinco columnas: id, task_type, original_id, text y output. Nuestro código selecciona únicamente text (entrada X) y output (salida supervisada y), descartando los tres identificadores. Al preparar los datos se genera text_clean y output_id con enteros 0 (negative), 1 (neutral) y 2 (positive), sin usar -1.</p></section><h3 class="section">Por qué se descartaron cuatro registros</h3><section class="raw-example-grid">${Object.entries(context.overview.splits).map(([name,split])=>`<article class="raw-example"><h4>${name==='train'?'Entrenamiento':'Prueba'}</h4><p>${split.invalid_label} etiqueta inválida y ${split.empty_text_with_valid_label} texto vacío tras limpiar.</p>${split.removed.map(r=>`<p><code>${esc(r.text)}</code> · etiqueta: ${esc(r.output??'ausente')}</p>`).join('')}</article>`).join('')}</section></section>`;
 const refresh=async()=>{const target=container.querySelector('#data-table');target.innerHTML='<p>Leyendo archivo…</p>';try{const data=await api(`/api/data?split=${container.querySelector('#data-split').value}&prepared=${container.querySelector('#data-prepared').value}`);target.innerHTML=`<p class="small muted">${num(data.rows)} filas · ${data.columns.length} columnas · primeras cinco reseñas</p>${table(data.columns,data.sample.map(r=>data.columns.map(c=>r[c])))}`;}catch(err){target.innerHTML=errorBox(err.message);}};
 container.querySelectorAll('select').forEach(s=>s.addEventListener('change',refresh));refresh();
}

async function renderTextInspector(container,features){
 container.innerHTML=`<section class="panel text-lab"><h2>${features?'De la reseña a las columnas TF-IDF':'Comprueba la limpieza con una reseña'}</h2><p class="muted">Se ejecutan las reglas del código y el vectorizador guardado. El vocabulario completo contiene 5 000 columnas compartidas por todas las reseñas.</p><label for="inspect-text">Texto de entrada</label><textarea id="inspect-text">The LABS were GOOD!!! I don't recommend this COURSE. Not clear: https://example.com 123</textarea><button type="button" class="button primary" id="inspect-button">${features?'Ver tokens, n-gramas y pesos':'Ver cada transformación'}</button><section id="inspect-output"></section></section>`;
 const run=async()=>{const out=container.querySelector('#inspect-output');try{const data=await api('/api/text',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:container.querySelector('#inspect-text').value})});out.innerHTML=`<section class="cleaning-steps">${data.steps.map(s=>`<article><h4>${esc(s.title)}</h4><p>${esc(s.text)||'(vacío)'}</p></article>`).join('')}</section><h3>Tokens de TfidfVectorizer</h3><p class="small muted">El patrón por defecto conserva secuencias de al menos dos caracteres de palabra. El apóstrofe se conserva al limpiar, pero separa tokens: don't genera don; la t aislada se descarta.</p><section class="token-list">${data.tokens.map(t=>`<span>${esc(t)}</span>`).join('')}</section><h3>Unigramas y bigramas generados</h3><p class="small muted">(1, 2) combina palabras sueltas con parejas consecutivas. Esto no crea automáticamente una etiqueta de sentimiento.</p><section class="token-list">${data.ngrams.map(t=>`<span>${esc(t)}</span>`).join('')}</section>${features?`<h3>Columnas activas en el vocabulario entrenado</h3><p class="small muted">TF cuenta apariciones del término en esta reseña. DF cuenta reseñas de entrenamiento que lo contienen. Con smooth_idf por defecto, IDF = log((1 + 3 998) / (1 + DF)) + 1. Se multiplica el TF reducido por IDF y se normaliza el vector con norma L2: la suma de los cuadrados de sus pesos es 1.</p><p>Esta reseña activa <strong>${data.nonzero}</strong> de las 5 000 columnas. Las demás valen cero; la matriz se guarda de forma dispersa. Los términos desconocidos no crean columnas nuevas durante transform.</p>${table(['Término','TF en esta reseña','Reseñas de train con el término (DF)','1 + log(TF)','IDF aprendido','TF-IDF normalizado'],data.features.map(f=>[f.term,f.tf,f.df,f.sublinear_tf.toFixed(4),f.idf.toFixed(4),f.weight.toFixed(6)]))}<p class="notice">max_features=5 000 limita el vocabulario global después de min_df y max_df. Se prioriza la frecuencia de términos; no se calcula cuál es más importante para el sentimiento al escoger ese vocabulario.</p>`:''}`;}catch(err){out.innerHTML=errorBox(err.message);}};
 container.querySelector('#inspect-button').addEventListener('click',run);run();
}

export function renderNgramsView(main, context) {
  const examples = [
    { label: 'Negación compuesta (negativo)', text: "Notes were unorganized and no help on piazza, not clear at all." },
    { label: 'Comentario mixto Regla R6 (neutral)', text: "Interesting material, but the exams were not good and the grading was harsh." },
    { label: 'Reseña positiva clara', text: "The professor explains difficult concepts clearly and gives useful feedback on every assignment." },
    { label: 'Contracciones y URLs', text: "The LABS were GOOD!!! I don't recommend this COURSE. Visit https://example.com" },
  ];
  const ov = context.overview || {};
  main.innerHTML = `
    <header class="page-heading">
      <h1>Desglose de tokenización, unigramas y bigramas</h1>
      <p>Visualiza cómo una reseña en inglés pasa de texto crudo a tokens, unigramas (1 palabra), bigramas (pares consecutivos) y pesos TF-IDF dentro del vocabulario entrenado de 5 000 términos.</p>
    </header>
    <section class="io-strip" aria-label="Composición real del vocabulario TF-IDF">
      <article class="io-item">
        <h3>Vocabulario entrenado (train oficial)</h3>
        <p><strong>${num(ov.features || 5000)}</strong> términos totales: <strong>${num(ov.unigrams || 0)}</strong> unigramas y <strong>${num(ov.bigrams || 0)}</strong> bigramas aprendidos de 3 998 reseñas.</p>
      </article>
      <article class="io-item">
        <h3>Por qué se usa ngram_range = (1, 2)</h3>
        <p>Combina palabras sueltas con pares consecutivos sin eliminar stopwords, preservando negaciones como <code>not good</code>, <code>not clear</code> o <code>no help</code> en ambos algoritmos (RL y MLP).</p>
      </article>
    </section>
    <section class="panel ngram-lab">
      <label for="ngram-preset">Ejemplos reales de estudio
        <select id="ngram-preset">
          ${examples.map((e, i) => `<option value="${i}">${esc(e.label)}</option>`).join('')}
        </select>
      </label>
      <label for="ngram-input">Reseña en inglés para desglosar</label>
      <textarea id="ngram-input">${esc(examples[0].text)}</textarea>
      <button type="button" class="button primary" id="ngram-run">Desglosar tokenización y n-gramas</button>
      <section id="ngram-output" class="section"></section>
    </section>
    <section class="say-box section">
      <h3>Cómo explicarlo a la profesora</h3>
      <p>Primero limpiamos el texto en minúsculas sin quitar stopwords. Luego TfidfVectorizer aplica tokenización para separar palabras de al menos dos caracteres y genera dos niveles de n-gramas: unigramas (cada palabra individual) y bigramas (pares consecutivos de palabras). Los bigramas son clave en análisis de sentimientos porque conservan negaciones como "not good" o "no help" en lugar de separar "not" y "good". Esta misma representación entra tanto en Regresión Logística como en MLP.</p>
    </section>`;

  const input = main.querySelector('#ngram-input');
  const preset = main.querySelector('#ngram-preset');
  const out = main.querySelector('#ngram-output');

  const run = async () => {
    out.innerHTML = '<p class="muted">Analizando tokens, unigramas y bigramas…</p>';
    try {
      const data = await api('/api/text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: input.value }),
      });
      const uniIn = data.unigrams.filter(u => u.in_vocab).length;
      const biIn = data.bigrams.filter(b => b.in_vocab).length;
      const chip = (item) => {
        const cls = item.is_negation && item.in_vocab ? 'ngram-neg' : item.in_vocab ? 'ngram-in' : 'ngram-out';
        const tag = item.in_vocab ? '' : ' (fuera de vocab.)';
        return `<span class="${cls}" title="${esc(item.term + tag)}">${esc(item.term)}</span>`;
      };
      out.innerHTML = `
        <h3>1. Limpieza paso a paso</h3>
        <section class="cleaning-steps">${data.steps.map(s => `<article><h4>${esc(s.title)}</h4><p>${esc(s.text) || '(vacío)'}</p></article>`).join('')}</section>

        <h3>2. Comparación: unigramas frente a bigramas</h3>
        <p class="small muted">Verde: existe en el vocabulario TF-IDF de 5 000 términos. Ámbar: negación presente en el vocabulario. Gris punteado: no forma parte de los 5 000 términos (se ignora en transform).</p>
        <section class="ngram-split">
          <article class="ngram-box">
            <h4>Unigramas (1 palabra) · ${data.unigrams.length} generados (${uniIn} en vocabulario)</h4>
            <p class="small muted">Cada token independiente extraído por <code>(?u)\\b\\w\\w+\\b</code>.</p>
            <section class="token-list">${data.unigrams.map(chip).join('') || '<span class="ngram-out">Sin tokens</span>'}</section>
          </article>
          <article class="ngram-box">
            <h4>Bigramas (2 palabras consecutivas) · ${data.bigrams.length} generados (${biIn} en vocabulario)</h4>
            <p class="small muted">Ventana deslizante de pares adyacentes <code>(token[i], token[i+1])</code>.</p>
            <section class="token-list">${data.bigrams.map(chip).join('') || '<span class="ngram-out">Se necesitan al menos 2 tokens</span>'}</section>
          </article>
        </section>

        <h3>3. Pesos TF-IDF finales que entran al modelo (${data.nonzero} columnas activas de 5 000)</h3>
        ${data.features.length ? table(
          ['Término', 'Tipo', 'TF', 'DF en train', '1 + log(TF)', 'IDF', 'Peso TF-IDF (L2)'],
          data.features.map(f => [f.term, f.kind, f.tf, f.df, f.sublinear_tf.toFixed(4), f.idf.toFixed(4), f.weight.toFixed(6)])
        ) : '<p class="notice">Ningún término de este texto pertenece al vocabulario entrenado de 5 000 términos.</p>'}`;
    } catch (err) {
      out.innerHTML = errorBox(err.message);
    }
  };

  preset.addEventListener('change', () => {
    input.value = examples[Number(preset.value)].text;
    run();
  });
  main.querySelector('#ngram-run').addEventListener('click', run);
  run();
}
