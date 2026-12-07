export const $ = selector => document.querySelector(selector);
export const num = n => new Intl.NumberFormat('es-EC').format(n);
export const metric = n => Number.isFinite(n) ? new Intl.NumberFormat('es-EC',{minimumFractionDigits:4,maximumFractionDigits:4}).format(n) : '—';
export const esc = value => String(value ?? '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
export const delay = ms => new Promise(resolve=>setTimeout(resolve,ms));
export async function api(path,options){const response=await fetch(path,options);let data;try{data=await response.json();}catch{throw new Error('El servidor no respondió con datos válidos.');}if(!response.ok)throw new Error(data.error||'No se pudo completar la operación.');return data;}
export function table(columns,rows){return `<section class="table-scroll"><table><thead><tr>${columns.map(c=>`<th scope="col">${esc(c)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></section>`;}
export function errorBox(message){return `<p class="error" role="alert">${esc(message)}</p>`;}
export function pythonCode(lines,start=1,end=lines.length){
 const token=/(#[^\n]*$|(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|\b(?:def|return|for|in|if|else|elif|import|from|as|with|try|except|class|raise|not|and|or|is|None|True|False|break|continue|global)\b|\b\d+(?:\.\d+)?\b)/g;
 return `<pre class="code-block" tabindex="0" aria-label="Código fuente, líneas ${start} a ${end}"><code>${lines.slice(start-1,end).map((line,i)=>{
  let pos=0,out='';for(const match of line.matchAll(token)){out+=esc(line.slice(pos,match.index));const text=match[0],kind=text.startsWith('#')?'comment':/^["']/.test(text)?'string':/^\d/.test(text)?'number':'keyword';out+=`<span class="py-${kind}">${esc(text)}</span>`;pos=match.index+text.length;}out+=esc(line.slice(pos));
  return `<span class="code-line" data-line="${start+i}"><span class="line-number">${start+i}</span><span>${out||' '}</span></span>`;
 }).join('')}</code></pre>`;
}
