// MAGI-2 Live Preview: the film while it is drawn, sent by the samplers after every step (preview.py).
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TYPE = "Magi2SM120Preview";
const CSS = `
.magi2-pv { box-sizing: border-box; width: 100%; height: 100%; display: flex; flex-direction: column; gap: 6px; font: 12px/1.4 system-ui, sans-serif; color: var(--input-text, #ddd); }
.magi2-pv-films { flex: 1; min-height: 0; display: grid; gap: 4px; background: #000; border-radius: 6px; overflow: hidden; }
.magi2-pv-films img { width: 100%; height: 100%; min-height: 0; object-fit: contain; display: block; }
.magi2-pv-note { place-self: center; padding: 12px; text-align: center; color: #aaa; }
.magi2-pv-bar { height: 4px; border-radius: 2px; background: var(--border-color, #444); overflow: hidden; }
.magi2-pv-bar div { height: 100%; width: 0; background: #4fb3ff; }
.magi2-pv-graphs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.magi2-pv-graph { background: rgba(0, 0, 0, .3); border-radius: 6px; padding: 4px 6px; }
.magi2-pv-graph svg { display: block; width: 100%; height: 44px; }
.magi2-pv-graph div { display: flex; justify-content: space-between; color: #aaa; }`;

const el = (tag, cls, props = {}) => Object.assign(document.createElement(tag), { className: cls }, props);

function graph(title, color, unit) {
    const box = el("div", "magi2-pv-graph"), head = el("div", ""), now = el("span", ""), svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    head.append(el("span", "", { textContent: title }), now);
    svg.setAttribute("viewBox", "0 0 100 44");
    svg.setAttribute("preserveAspectRatio", "none");
    box.append(head, svg);
    return { box, draw(values) {
        const known = values.filter((v) => v != null), top = Math.max(...known, 1e-6), wide = 100 / Math.max(values.length, 6);
        svg.replaceChildren(...values.map((v, i) => {
            const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect"), tall = v == null ? 0 : Math.max(1, (v / top) * 42);
            for (const [k, x] of Object.entries({ x: i * wide + wide * .1, y: 44 - tall, width: wide * .8, height: tall, fill: color })) bar.setAttribute(k, x);
            return bar;
        }));
        now.textContent = known.length ? unit(known.at(-1)) : "";
    } };
}

function mount(node) {
    const root = el("div", "magi2-pv"), films = el("div", "magi2-pv-films"), bar = el("div", "magi2-pv-bar"), fill = el("div", ""), text = el("div", "magi2-pv-text"), graphs = el("div", "magi2-pv-graphs");
    const change = graph("change per step", "#e0a050", (v) => v.toFixed(2)), time = graph("step time", "#4fb3ff", (v) => `${v.toFixed(v < 10 ? 1 : 0)} s`);
    let changes = [], times = [];
    bar.append(fill);
    graphs.append(change.box, time.box);
    root.append(films, bar, text, graphs);
    films.append(el("div", "magi2-pv-note", { textContent: "The film shows up here after the first step." }));
    node.magi2Preview = {
        show(d) {
            if (d.first && !d.text.startsWith("2nd")) { changes = []; times = []; }
            changes.push(d.change);
            times.push(d.seconds);
            films.style.gridTemplateColumns = `repeat(${d.films.length > 1 ? 2 : 1}, 1fr)`;
            const old = [...films.querySelectorAll("img")];
            if (old.length === d.films.length) old.forEach((img, i) => { img.src = d.films[i]; });
            else films.replaceChildren(...d.films.map((src) => el("img", "", { src })));
            fill.style.width = `${Math.round(d.done * 100)}%`;
            text.textContent = d.text;
            change.draw(changes);
            time.draw(times);
        },
        end(words) { if (text.textContent) text.textContent = words; },
    };
    node.addDOMWidget("preview", "MAGI2_PREVIEW", root, { serialize: false, hideOnZoom: false, getValue: () => "", setValue: () => {}, getMinHeight: () => 260 });
}

function panels(graph, out = []) {
    for (const n of graph?._nodes ?? graph?.nodes ?? []) {
        if (n.magi2Preview) out.push(n);
        if (n.subgraph) panels(n.subgraph, out);
    }
    return out;
}

app.registerExtension({
    name: "MAGI2.SM120.Preview",
    init() {
        document.head.append(el("style", "", { textContent: CSS }));
        api.addEventListener("magi2_preview", ({ detail }) => {
            const id = String(detail.node).split(":").pop(); // inside a subgraph: 12:5
            panels(app.graph).filter((n) => String(n.id) === id).forEach((n) => n.magi2Preview.show(detail));
        });
        const end = (words) => () => panels(app.graph).forEach((n) => n.magi2Preview.end(words));
        api.addEventListener("execution_success", end("Done"));
        api.addEventListener("execution_interrupted", end("Stopped"));
        api.addEventListener("execution_error", end("Stopped by an error"));
    },
    nodeCreated(node) {
        if (node.comfyClass !== TYPE) return;
        mount(node);
        node.setSize([Math.max(node.size[0], 420), Math.max(node.size[1], 520)]);
    },
});
