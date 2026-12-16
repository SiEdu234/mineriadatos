export const $ = (sel, root = document) => root.querySelector(sel);

export function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export async function api(url, options) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Error HTTP ${res.status}`);
  return data;
}

export function num(value) {
  return Number(value).toLocaleString("es-EC");
}

export function table(headers, rows) {
  return `<div class="table-scroll"><table><thead><tr>${headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}

export function errorBox(msg) {
  return `<div class="error">${esc(msg)}</div>`;
}

const PY_KEYWORDS = /\b(def|return|import|from|as|if|elif|else|for|in|while|not|and|or|True|False|None|with|try|except|break|continue)\b/g;

function highlightLine(line) {
  const escaped = esc(line);
  const commentIdx = escaped.indexOf("#");
  const codePart = commentIdx >= 0 ? escaped.slice(0, commentIdx) : escaped;
  const commentPart = commentIdx >= 0 ? `<span class="py-comment">${escaped.slice(commentIdx)}</span>` : "";
  const colored = codePart
    .replace(/(&quot;[^&]*?&quot;|'[^']*?')/g, '<span class="py-string">$1</span>')
    .replace(PY_KEYWORDS, '<span class="py-keyword">$1</span>')
    .replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="py-number">$1</span>');
  return colored + commentPart;
}

export function pythonCode(lines, start = 1, end = lines.length) {
  const from = Math.max(1, start);
  const to = Math.min(lines.length, end);
  const html = [];
  for (let i = from; i <= to; i++) {
    html.push(`<span class="code-line"><span class="line-number">${i}</span><span>${highlightLine(lines[i - 1] ?? "")}</span></span>`);
  }
  return `<pre class="code-block"><code>${html.join("")}</code></pre>`;
}
