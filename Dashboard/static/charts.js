export const CLASSES = ["negative", "neutral", "positive"];
export const LABELS = { negative: "Negativo", neutral: "Neutral", positive: "Positivo" };
const COLORS = { negative: "#b64a39", neutral: "#a16b24", positive: "#176f69" };
export const percent = value => new Intl.NumberFormat("es-EC", { style: "percent", maximumFractionDigits: 1 }).format(value);
export const number = value => new Intl.NumberFormat("es-EC").format(value);

function svgElement(tag, attrs, text = "") {
  const item = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attrs).forEach(([key, value]) => item.setAttribute(key, value));
  item.textContent = text;
  return item;
}

export function drawDistribution(svg, counts, total) {
  svg.replaceChildren();
  const max = Math.max(...Object.values(counts), 1);
  CLASSES.forEach((name, i) => {
    const y = 22 + i * 60;
    svg.append(svgElement("text", { x: 0, y: y + 17 }, LABELS[name]));
    svg.append(svgElement("rect", { x: 85, y, width: 270, height: 25, rx: 3, fill: "#eef1ee" }));
    if (counts[name] > 0) svg.append(svgElement("rect", { x: 85, y, width: (counts[name] / max) * 270, height: 25, rx: 3, fill: COLORS[name] }));
    svg.append(svgElement("text", { x: 369, y: y + 10, "font-weight": "600" }, number(counts[name])));
    svg.append(svgElement("text", { x: 369, y: y + 29, "font-size": "12", fill: "#60727d" }, percent(counts[name] / total)));
  });
}

export function drawProbabilities(container, row) {
  container.replaceChildren();
  CLASSES.forEach(name => {
    const item = document.createElement("p");
    item.className = "probability-row";
    const label = document.createElement("span");
    label.textContent = LABELS[name];
    const track = document.createElement("span");
    track.className = "probability-track";
    const fill = document.createElement("span");
    fill.className = "probability-fill";
    fill.style.width = `${row[`probabilidad_${name}`] * 100}%`;
    fill.style.background = COLORS[name];
    track.append(fill);
    const value = document.createElement("strong");
    value.textContent = percent(row[`probabilidad_${name}`]);
    item.append(label, track, value);
    container.append(item);
  });
}
