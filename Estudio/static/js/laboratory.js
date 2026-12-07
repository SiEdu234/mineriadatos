import { api, esc, metric, delay, errorBox, pythonCode } from './utils.js';
import { parameterList } from './parameters.js';
import { renderEvaluation } from './visuals.js';
import { renderLearning } from './learning.js';

const statusLabels={queued:'Preparado',running:'Entrenando',completed:'Terminado',cancelled:'Cancelado',failed:'Error'};
let pollToken=0;
let config,result,selected='Regresión Logística',currentJob=null;
const formValues={};
const defaults=model=>({...structuredClone(config.defaults),model,model_params:model==='MLP'?structuredClone(config.mlp_defaults):structuredClone(config.defaults.model_params)});

export async function renderLab(main,context,getBaseline){
 main.innerHTML=`<header class="page-heading"><p class="eyebrow">EXPERIMENTAR CON EL CÓDIGO</p><h1>Laboratorio de hiperparámetros</h1><p>Modifica valores, entrena un modelo y compara sus resultados con la corrida guardada. Se utilizan las 3 998 reseñas de entrenamiento y las 2 498 de prueba completas.</p></header><section id="lab-workspace"><p class="panel">Preparando las opciones del laboratorio…</p></section>`;
 try{config=config||await api('/api/lab/config');if(!main.querySelector('#lab-workspace'))return;build(main,context,getBaseline);}catch(err){main.querySelector('#lab-workspace').innerHTML=errorBox(err.message);}
}
function field(key,label,value,group,info,options=null,attrs=''){
 const id=`param-${group}-${key}`;
 const element=options?`<select id="${id}" data-group="${group}" data-key="${key}">${options.map(([v,t])=>`<option value='${esc(JSON.stringify(v))}' ${JSON.stringify(v)===JSON.stringify(value)?'selected':''}>${esc(t)}</option>`).join('')}</select>`:`<input id="${id}" data-group="${group}" data-key="${key}" type="${key==='hidden_layer_sizes'?'text':'number'}" value="${esc(Array.isArray(value)?value.join(', '):value)}" ${attrs}>`;
 return `<article class="lab-field"><label for="${id}">${esc(label)}<code>${esc(key)}</code></label>${element}<p>${esc(info)}</p></article>`;
}
function build(main,context,getBaseline){
 const values=formValues[selected]||defaults(selected);const tf=values.tfidf,mp=values.model_params,tr=values.training;
 const meta=parameterList(context.hyperparameters);
 const help=(key,fallback)=>{const p=meta.find(p=>p.key===key&&p.model===(selected==='MLP'?'mlp':'rl'))||meta.find(p=>p.key===key);return p?.meaning||fallback;};
 main.querySelector('#lab-workspace').innerHTML=`<section class="lab-top-controls"><label>Modelo que vas a entrenar<select id="lab-model"><option ${selected==='Regresión Logística'?'selected':''}>Regresión Logística</option><option ${selected==='MLP'?'selected':''}>MLP</option></select></label><button type="button" class="button secondary" id="restore-params">Restaurar valores de la réplica</button><span class="lab-data-label">Dataset completo · semilla editable</span></section><section class="lab-layout"><form id="lab-form" class="lab-form"><fieldset><legend>Representación TF-IDF</legend><section class="lab-fields">
 ${field('max_features','Tamaño máximo del vocabulario',tf.max_features,'tfidf',help('max_features','Máximo de columnas de unigramas y bigramas.'),null,'min="100" max="10000" step="100"')}
 ${field('ngram_range','Palabras y parejas consecutivas',tf.ngram_range,'tfidf',help('ngram_range','Longitudes de n-gramas que se generan.'),[[[1,1],'(1, 1) · unigramas'],[[1,2],'(1, 2) · unigramas y bigramas'],[[2,2],'(2, 2) · solo bigramas'],[[1,3],'(1, 3) · hasta trigramas']])}
 ${field('min_df','Mínimo de reseñas por término',tf.min_df,'tfidf',help('min_df','Número mínimo de documentos que contienen el término.'),null,'min="1" max="30" step="1"')}
 ${field('max_df','Máxima proporción de reseñas',tf.max_df,'tfidf',help('max_df','Excluye términos presentes por encima de esta proporción.'),null,'min="0.1" max="1" step="0.05"')}
 ${field('sublinear_tf','Reducir el efecto de las repeticiones',tf.sublinear_tf,'tfidf',help('sublinear_tf','True aplica 1 + log(tf) antes del peso IDF.'),[[true,'True · TF logarítmico'],[false,'False · TF sin esa reducción']])}
 </section></fieldset><fieldset><legend>${esc(selected)}</legend><section class="lab-fields">${selected==='Regresión Logística'?`
 ${field('C','Intensidad inversa de regularización',mp.C,'model_params',help('C','Un C menor implica mayor regularización.'),null,'min="0.0001" max="100" step="any"')}
 ${field('class_weight','Peso de las clases',mp.class_weight,'model_params',help('class_weight','Balanced aumenta el peso relativo de clases menos frecuentes.'),[['balanced','balanced'],[null,'None · sin balanceo']])}
 ${field('max_iter','Límite de iteraciones del optimizador',mp.max_iter,'model_params',help('max_iter','Un límite bajo puede impedir que el ajuste converja.'),null,'min="1" max="2000" step="1"')}
 ${field('solver','Método de optimización',mp.solver,'model_params',help('solver','lbfgs es el solver de su réplica.'),[['lbfgs','lbfgs · réplica'],['saga','saga · experimento']])}`:`
 ${field('hidden_layer_sizes','Neuronas por capa oculta',mp.hidden_layer_sizes,'model_params',help('hidden_layer_sizes','Escribe las neuronas separadas por comas, por ejemplo 32, 16.'),null,'placeholder="32, 16"')}
 ${field('activation','Función de activación',mp.activation,'model_params',help('activation','Introduce relaciones no lineales entre las capas.'),[['relu','relu · réplica'],['tanh','tanh'],['logistic','logistic'],['identity','identity']])}
 ${field('alpha','Regularización L2',mp.alpha,'model_params',help('alpha','Penaliza pesos grandes durante el ajuste.'),null,'min="0" max="10" step="any"')}
 ${field('batch_size','Reseñas por actualización',mp.batch_size,'model_params',help('batch_size','Registros que se procesan antes de una actualización.'),null,'min="8" max="1024" step="1"')}
 ${field('learning_rate_init','Tamaño inicial del ajuste',mp.learning_rate_init,'model_params',help('learning_rate_init','Adam utiliza esta tasa como escala inicial de actualización.'),null,'min="0.000001" max="0.1" step="any"')}
 ${field('solver','Optimizador de la red',mp.solver,'model_params',help('solver','Adam es el de la réplica; SGD también admite actualizaciones mediante partial_fit.'),[['adam','adam · réplica'],['sgd','sgd · experimento']])}<article class="lab-field fixed-field"><strong>early_stopping = False</strong><p>La parada se controla en el ciclo manual. Activarla dentro del estimador es incompatible con este uso de partial_fit.</p></article>`}</section></fieldset>
 ${selected==='MLP'?`<fieldset><legend>Controles del ciclo manual de MLP</legend><section class="lab-fields">${field('max_epochs','Máximo de épocas',tr.max_epochs,'training',help('MLP_MAX_EPOCAS','Número máximo de llamadas a partial_fit.'),null,'min="1" max="120" step="1"')}${field('validation_fraction','Fracción de validación interna',tr.validation_fraction,'training',help('MLP_VAL_SIZE','Parte de train que se reserva para elegir la mejor época.'),null,'min="0.05" max="0.4" step="0.01"')}${field('patience','Épocas consecutivas sin mejora',tr.patience,'training',help('MLP_PACIENCIA','Cuántas épocas sin mejora se toleran antes de parar.'),null,'min="1" max="30" step="1"')}${field('min_delta','Mejora mínima en log-loss',tr.min_delta,'training',help('MLP_MIN_DELTA','La nueva pérdida debe bajar al menos esta cantidad.'),null,'min="0" max="0.1" step="any"')}</section></fieldset>`:''}
 <fieldset><legend>Reproducibilidad</legend>${field('seed','Semilla',values.seed,'root','Controla la división interna, inicialización y orden de MLP. Con LR/lbfgs no introduce aleatoriedad en el solver.',null,'min="0" max="2147483647" step="1"')}</fieldset><p class="notice">Este laboratorio reproduce el orden del notebook: TF-IDF se ajusta sobre las 3 998 reseñas antes de separar la validación del MLP. Las métricas de prueba se observan, pero no deciden la parada. Elegir muchas configuraciones según prueba convierte esa comparación en exploratoria.</p><footer class="lab-submit"><button type="submit" class="button primary" id="run-experiment">Entrenar con estos valores</button><button type="button" class="button secondary" id="cancel-experiment" disabled>Cancelar entrenamiento</button></footer></form>
 <aside class="lab-run-panel panel"><p class="eyebrow">ESTADO DE LA EJECUCIÓN</p><h2 id="job-status">Listo para experimentar</h2><p id="job-message">Los resultados aparecerán cuando termine el entrenamiento real.</p><progress id="job-progress" hidden></progress><p id="job-time" class="small muted"></p><h3>Cambios frente a la réplica</h3><section id="params-diff"></section><h3>Código que ejecutará el experimento</h3><section id="lab-code"></section><p class="small muted">Los parámetros del paquete original se conservan. Cada ejecución entrena un candidato nuevo en memoria.</p></aside></section><section id="lab-error"></section><section id="lab-history" class="section"></section><section id="lab-result" class="section"></section>`;
 const read=()=>{
  const value=defaults(selected);
  main.querySelectorAll('#lab-form [data-key]').forEach(input=>{let v=input.tagName==='SELECT'?JSON.parse(input.value):input.dataset.key==='hidden_layer_sizes'?input.value.split(',').map(x=>Number(x.trim())):Number(input.value);if(input.dataset.group==='root')value[input.dataset.key]=v;else value[input.dataset.group][input.dataset.key]=v;});
  return value;
 };
 const changed=()=>{
  const p=read();formValues[selected]=p;
  const base=defaults(selected),diff=[];
  for(const group of ['tfidf','model_params','training'])for(const [key,value]of Object.entries(p[group]))if(JSON.stringify(value)!==JSON.stringify(base[group][key]))diff.push(`${key}: ${JSON.stringify(base[group][key])} → ${JSON.stringify(value)}`);
  if(p.seed!==base.seed)diff.push(`seed: ${base.seed} → ${p.seed}`);
  main.querySelector('#params-diff').innerHTML=diff.length?`<ul>${diff.map(d=>`<li>${esc(d)}</li>`).join('')}</ul>`:'<p>Se mantienen los valores originales.</p>';
  const py=value=>JSON.stringify(value).replaceAll('true','True').replaceAll('false','False').replaceAll('null','None');
  const tfCode='{'+Object.entries(p.tfidf).map(([key,v])=>`${JSON.stringify(key)}: ${key==='ngram_range'?`(${v.join(', ')})`:py(v)}`).join(', ')+'}';
  const code=[`# Variables: entrada = text, salida = output -> 0, 1, 2 (sin -1)`,`MAPA_ETIQUETAS = {'negative': 0, 'neutral': 1, 'positive': 2}`,`vectorizer = TfidfVectorizer(**${tfCode})`,`X_train = vectorizer.fit_transform(train_df['text_clean'])`,`X_test = vectorizer.transform(test_df['text_clean'])`,`y_train = train_df['output_id'].to_numpy(dtype=int)`,`y_test = test_df['output_id'].to_numpy(dtype=int)`,``,`${selected==='MLP'?'mlp':'modelo_rl'} = ${selected==='MLP'?'MLPClassifier':'LogisticRegression'}(`,...Object.entries({...p.model_params,random_state:p.seed}).map(([key,v])=>`    ${key}=${key==='hidden_layer_sizes'?`(${v.join(', ')}${v.length===1?',':''})`:py(v)},`),`)`,...(selected==='MLP'?[`# max_epochs=${p.training.max_epochs}; patience=${p.training.patience}`,`# Validación interna 85/15 sobre train; test permanece cerrado hasta evaluar.`]:[`modelo_rl.fit(X_train, y_train)`])];
  main.querySelector('#lab-code').innerHTML=pythonCode(code);
 };
 main.querySelector('#lab-form').addEventListener('input',changed);main.querySelector('#lab-form').addEventListener('change',changed);
 main.querySelector('#lab-model').addEventListener('change',e=>{selected=e.target.value;build(main,context,getBaseline);});
 main.querySelector('#restore-params').addEventListener('click',()=>{delete formValues[selected];build(main,context,getBaseline);});
 main.querySelector('#lab-form').addEventListener('submit',async event=>{event.preventDefault();try{const job=await api('/api/lab/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(read())});currentJob=job.id;localStorage.setItem('edurabsa-lab-job',job.id);poll(main,job.id,getBaseline);}catch(err){main.querySelector('#lab-error').innerHTML=errorBox(err.message);}});
 main.querySelector('#cancel-experiment').addEventListener('click',async()=>{if(currentJob)try{const r=await api(`/api/lab/jobs/${currentJob}/cancel`,{method:'POST'});main.querySelector('#job-message').textContent=r.message;}catch(err){main.querySelector('#lab-error').innerHTML=errorBox(err.message);}});
 changed();
 const old=localStorage.getItem('edurabsa-lab-job');if(old)poll(main,old,getBaseline);else if(result)displayResult(main,result,getBaseline);
}
async function poll(main,id,getBaseline){
 currentJob=id;
 const token=++pollToken;
 while(token===pollToken&&main.querySelector('#job-status')&&localStorage.getItem('edurabsa-lab-job')===id){
  try{
   const job=await api(`/api/lab/jobs/${id}`);if(token!==pollToken||!main.querySelector('#job-status'))return;
   const running=['queued','running'].includes(job.status);
   main.querySelector('#job-status').textContent=statusLabels[job.status]||job.status;
   main.querySelector('#job-message').textContent=job.progress.message;
   main.querySelector('#job-time').textContent=`Configuración en ejecución: ${job.params.model}`;
   main.querySelector('#run-experiment').disabled=running;main.querySelector('#cancel-experiment').disabled=!running;
   main.querySelector('#lab-model').disabled=running;main.querySelector('#restore-params').disabled=running;
   const progress=main.querySelector('#job-progress');progress.hidden=!running;
   if(job.progress.max_epochs&&job.progress.epoch){progress.max=job.progress.max_epochs;progress.value=job.progress.epoch;}else progress.removeAttribute('value');
   if(job.history?.epoca?.length)renderLearning(main.querySelector('#lab-history'),job.history,job.best_epoch);
   if(job.status==='completed'){result=job.result;await displayResult(main,result,getBaseline);return;}
   if(job.status==='failed'){main.querySelector('#lab-error').innerHTML=errorBox(job.error);return;}
   if(job.status==='cancelled')return;
  }catch(err){if(main.querySelector('#lab-error'))main.querySelector('#lab-error').innerHTML=errorBox(err.message);localStorage.removeItem('edurabsa-lab-job');return;}
  await delay(850);
 }
}
async function displayResult(main,data,getBaseline){
 const region=main.querySelector('#lab-result');if(!region)return;
 const name=data.params.model;
 main.querySelector('#job-time').textContent=`${data.elapsed} s · ${data.feature_count} columnas TF-IDF · ${data.train_n} train / ${data.test_n} prueba${data.epochs_run?` · ${data.epochs_run} épocas, elegida ${data.best_epoch}`:''}`;
 main.querySelector('#lab-error').innerHTML=(data.warnings||[]).map(w=>`<p class="notice">${esc(w)}</p>`).join('');
 if(data.history?.epoca?.length)renderLearning(main.querySelector('#lab-history'),data.history,data.best_epoch,data);
 const baseline=await getBaseline();if(!main.querySelector('#lab-result'))return;
 const base=baseline.models[name];
 const rows=['accuracy','precision','recall','f1','auc'].map(key=>{const a=base.test.metrics[key],b=data.models[name].test.metrics[key];return `<tr><th>${esc({accuracy:'Accuracy',precision:'Precisión macro',recall:'Recall macro',f1:'F1 macro',auc:'AUC macro'}[key])}</th><td>${metric(a)}</td><td>${metric(b)}</td><td class="${b>a?'better':b<a?'worse':''}">${b-a>=0?'+':''}${metric(b-a)}</td></tr>`;}).join('');
 region.innerHTML=`<header class="page-heading"><p class="eyebrow">RESULTADOS CALCULADOS</p><h2>${esc(name)} · réplica frente al experimento</h2></header><section class="table-scroll"><table><thead><tr><th>Métrica de prueba</th><th>Paquete original</th><th>Nuevo entrenamiento</th><th>Diferencia</th></tr></thead><tbody>${rows}</tbody></table></section><p class="notice">${data.notes.map(esc).join(' ')}</p><button type="button" class="button secondary" id="download-experiment">Descargar configuración y resultados</button><section id="experiment-evaluation"></section>`;
 const combined={classes:data.classes,models:{[`${name} · original`]:base,[`${name} · experimento`]:data.models[name]}};
 renderEvaluation(region.querySelector('#experiment-evaluation'),combined);
 region.querySelector('#download-experiment').addEventListener('click',()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='experimento_edurabsa.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
}
