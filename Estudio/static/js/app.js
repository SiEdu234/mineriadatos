import { $, esc, api, pythonCode, errorBox } from './utils.js';
import { renderStage, renderNgramsView } from './study.js';
import { renderHyperparameters } from './parameters.js';
import { renderLab } from './laboratory.js';

let context,baselinePromise,view='guia',stageIndex=0,stepIndex=0;
const saved=JSON.parse(localStorage.getItem('edurabsa-study-position')||'{}');
stageIndex=Number.isInteger(saved.stage)?saved.stage:0;stepIndex=Number.isInteger(saved.step)?saved.step:0;
const getBaseline=()=>baselinePromise||(baselinePromise=api('/api/baseline').catch(err=>{baselinePromise=null;throw err;}));

function navigate(stage,step){stageIndex=stage;stepIndex=step;view='guia';localStorage.setItem('edurabsa-study-position',JSON.stringify({stage,step}));if(location.hash!=='#guia')location.hash='guia';else render();window.scrollTo({top:0,behavior:'instant'});}
function updateNavigation(){
 document.body.dataset.view=view;
 document.querySelectorAll('[data-view]').forEach(a=>a.classList.toggle('active',a.dataset.view===view));
 $('#stage-nav').innerHTML=context.curriculum.stages.map((s,i)=>`<button type="button" class="stage-link ${view==='guia'&&i===stageIndex?'active':''}" data-stage="${i}"><b>${String(i+1).padStart(2,'0')}</b><span><strong>${esc(s.title)}</strong><small>${s.steps?.length||0} pasos con explicación</small></span></button>`).join('');
 $('#stage-nav').querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>navigate(Number(b.dataset.stage),0)));
 $('#step-footer').hidden=view!=='guia';
 if(view==='guia'){
  const s=context.curriculum.stages[stageIndex];const next=s.steps[stepIndex+1]||context.curriculum.stages[stageIndex+1]?.steps[0];
  $('#footer-location').textContent=`${stageIndex+1}. ${s.title} · paso ${stepIndex+1} de ${s.steps.length}`;
  $('#footer-next').textContent=next?`Después: ${next.title}`:'Recorrido completo. Practica en el laboratorio.';
  $('#previous-step').disabled=stageIndex===0&&stepIndex===0;
  $('#next-step').textContent=next?'Siguiente':'Ir al laboratorio';
 }
}
function render(){
 stageIndex=Math.max(0,Math.min(stageIndex,context.curriculum.stages.length-1));stepIndex=Math.max(0,Math.min(stepIndex,context.curriculum.stages[stageIndex].steps.length-1));
 updateNavigation();
 if(view==='guia')renderStage($('#main'),context,stageIndex,stepIndex,navigate,getBaseline);
 else if(view==='ngramas')renderNgramsView($('#main'),context);
 else if(view==='parametros')renderHyperparameters($('#main'),context.hyperparameters);
 else if(view==='laboratorio')renderLab($('#main'),context,getBaseline);
 else if(view==='preguntas')renderQuestions();
}
function renderQuestions(){
 $('#main').innerHTML=`<header class="page-heading"><p class="eyebrow">DEFENDER EL CÓDIGO</p><h1>Practica las preguntas</h1><p>Localiza el bloque que respalda la respuesta y explica la decisión con tus palabras.</p></header><section class="question-filters"><label for="question-filter">Etapa</label><select id="question-filter"><option value="all">Todas las etapas</option>${context.curriculum.stages.map((s,i)=>`<option value="${i}">${esc(s.title)}</option>`).join('')}</select><input id="question-search" type="search" placeholder="Buscar: tokenización, época, neutral…" aria-label="Buscar preguntas"><button type="button" class="button primary" id="random-question">Pregunta al azar</button></section><section id="question-results"></section>`;
 const questions=context.curriculum.stages.flatMap((s,i)=>(s.questions||[]).map(q=>({...q,stage:i,title:s.title})));
 const list=()=>{const filter=$('#question-filter').value,search=$('#question-search').value.toLowerCase();const found=questions.filter(q=>(filter==='all'||q.stage===Number(filter))&&(`${q.q} ${q.a}`).toLowerCase().includes(search));$('#question-results').innerHTML=found.length?found.map(q=>`<details class="question-card"><p class="question-stage">${esc(q.title)}</p><summary>${esc(q.q)}</summary><p class="answer">${esc(q.a)}</p><section><button type="button" class="button secondary" data-question-stage="${q.stage}">Ir al código de la etapa</button></section></details>`).join(''):'<p>No hay preguntas que coincidan.</p>';$('#question-results').querySelectorAll('[data-question-stage]').forEach(b=>b.addEventListener('click',()=>navigate(Number(b.dataset.questionStage),0)));};
 $('#question-filter').addEventListener('change',list);$('#question-search').addEventListener('input',list);$('#random-question').addEventListener('click',()=>{const filter=$('#question-filter').value;const pool=questions.filter(q=>filter==='all'||q.stage===Number(filter));const q=pool[Math.floor(Math.random()*pool.length)];$('#question-search').value=q.q;list();});list();
}
$('#previous-step').addEventListener('click',()=>{if(stepIndex>0)navigate(stageIndex,stepIndex-1);else if(stageIndex>0)navigate(stageIndex-1,context.curriculum.stages[stageIndex-1].steps.length-1);});
$('#next-step').addEventListener('click',()=>{if(stepIndex+1<context.curriculum.stages[stageIndex].steps.length)navigate(stageIndex,stepIndex+1);else if(stageIndex+1<context.curriculum.stages.length)navigate(stageIndex+1,0);else location.hash='laboratorio';});
$('#sources-button').addEventListener('click',()=>{
 const reader=$('#source-code-reader');reader.innerHTML=`<h3>Código completo de consulta</h3><select id="full-source-select" aria-label="Archivo de código">${Object.entries(context.sources).map(([key,s])=>`<option value="${key}">${esc(s.name)}</option>`).join('')}</select><section id="full-source"></section>`;
 const show=()=>{const source=context.sources[$('#full-source-select').value];$('#full-source').innerHTML=pythonCode(source.lines);};$('#full-source-select').addEventListener('change',show);show();$('#sources-dialog').showModal();
});
$('#close-sources').addEventListener('click',()=>$('#sources-dialog').close());
window.addEventListener('hashchange',()=>{view=['guia','ngramas','parametros','laboratorio','preguntas'].includes(location.hash.slice(1))?location.hash.slice(1):'guia';render();window.scrollTo({top:0,behavior:'instant'});});
api('/api/project').then(data=>{context=data;view=['guia','ngramas','parametros','laboratorio','preguntas'].includes(location.hash.slice(1))?location.hash.slice(1):'guia';render();}).catch(err=>$('#main').innerHTML=errorBox(err.message));
