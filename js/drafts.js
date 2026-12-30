// The drafts board of "MAGI-2 SM120 Drafts": play the small drafts, pick one, and only that one is finished.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const HEAD = 34, GAP = 8, TILE_W = 232, EMPTY_H = 96, EDGE = 20, BAR = 34;
const CSS = `
.m2d{display:flex;flex-direction:column;height:100%;box-sizing:border-box;font:12px/1.35 Inter,system-ui,sans-serif;color:#dcd8e8;
  background:#17141f;border:1px solid #3a3350;border-radius:8px;overflow:hidden}
.m2d-head{display:flex;align-items:center;gap:6px;height:${HEAD}px;flex:none;padding:0 6px 0 10px;box-sizing:border-box;border-bottom:1px solid #2b2540}
.m2d-info{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#a49dbb}
.m2d-info.warn{color:#f0a94a}
.m2d button{font:inherit;color:#e6e1f5;background:#2c2542;border:1px solid #463b68;border-radius:6px;padding:3px 9px;cursor:pointer}
.m2d button:hover{background:#3b3159}
.m2d button.main{background:#6d4fd0;border-color:#8468e0;color:#fff}
.m2d button.main:hover{background:#7d60e0}
.m2d-grid{flex:1;min-height:0;overflow-y:auto;padding:${GAP}px;box-sizing:border-box;display:grid;gap:${GAP}px;align-content:start}
.m2d-empty{flex:1;display:flex;align-items:center;justify-content:center;padding:0 16px;color:#a49dbb;text-align:center}
.m2d-tile{display:flex;flex-direction:column;background:#211c30;border:1px solid #352d4e;border-radius:8px;overflow:hidden;min-width:0}
.m2d-tile.on{border-color:#a78bfa;box-shadow:0 0 0 1px #a78bfa}
.m2d-tile video{width:100%;flex:1;min-height:0;background:#0e0c14;object-fit:contain;display:block}
.m2d-bar{display:flex;align-items:center;gap:6px;height:${BAR}px;flex:none;padding:0 6px 0 9px;box-sizing:border-box}
.m2d-bar span{flex:1;min-width:0;color:#a49dbb;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
`;

function el(tag, cls, props = {}, ...kids) {
    const e = Object.assign(document.createElement(tag), props);
    if (cls) e.className = cls;
    e.append(...kids);
    return e;
}

const SHAPE = { "16:9": 9 / 16, "9:16": 16 / 9, "4:3": 3 / 4, "3:4": 4 / 3, "1:1": 1 };
const clipUrl = (file) => api.apiURL(`/view?${new URLSearchParams({ filename: file, subfolder: "magi2_drafts", type: "output" })}`);

function makeBoard(node, inputName) {
    let picked = "", finishing = false, state = { drafts: [], total: 0, lost: false }, drawn = "";
    const root = el("div", "m2d"), info = el("span", "m2d-info"), body = el("div");
    const fresh = el("button", "", { textContent: "New seeds", title: "Move on to seeds you have not seen. Drafts already made are kept." });
    body.style.cssText = "flex:1;min-height:0;display:flex;flex-direction:column";
    root.append(el("div", "m2d-head", {}, info, fresh), body);

    const named = (n) => node.widgets?.find((w) => w.name === n);
    const columns = () => Math.max(1, Math.min(state.drafts.length, Math.floor((node.size[0] - 30 - GAP) / (TILE_W + GAP))));
    // Upright films get a lower limit, or two of them would fill the screen.
    const tileHeight = () => {
        const wide = (node.size[0] - 30 - GAP * (columns() + 1)) / columns();
        return Math.round(Math.min(wide * (SHAPE[named("aspect_ratio")?.value] ?? 9 / 16), 360)) + BAR;
    };
    const height = () => {
        if (!state.drafts.length) return HEAD + EMPTY_H + EDGE;
        return HEAD + GAP + Math.ceil(state.drafts.length / columns()) * (tileHeight() + GAP) + 2 + EDGE;
    };

    function changed() {
        node.graph?.setDirtyCanvas(true, true);
        app.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.();
    }

    function status() {
        const { drafts, total, lost } = state, chosen = drafts.find((d) => d.id === picked);
        let text = "";
        if (drafts.length && drafts.length < total) text = `Draft ${drafts.length} of ${total} is ready`;
        else if (chosen) text = `Seed ${chosen.seed} is picked`;
        else if (lost) text = "The prompt or settings changed: these are new drafts, pick again";
        else if (drafts.length) text = "Pick the one to finish";
        info.textContent = info.title = text;
        info.classList.toggle("warn", Boolean(lost && !chosen));
    }

    async function pick(id) {
        picked = id;
        for (const t of body.querySelectorAll(".m2d-tile")) t.classList.toggle("on", t.dataset.id === id);
        status();
        changed();
        // Only this one run asks to finish. A later Run with a new prompt draws new drafts.
        finishing = true;
        try { await app.queuePrompt(0, 1); } finally { finishing = false; }
    }

    function tile(d) {
        const video = el("video", "", { src: clipUrl(d.file), controls: true, loop: true, preload: "metadata" });
        video.onerror = () => { label.textContent = `Seed ${d.seed}: the file was deleted`; };
        // One at a time, or the sounds mix.
        video.onplay = () => { for (const v of body.querySelectorAll("video")) if (v !== video) v.pause(); };
        const label = el("span", "", { textContent: `Seed ${d.seed}` });
        const t = el("div", "m2d-tile", {}, video, el("div", "m2d-bar", {}, label,
            el("button", "main", { textContent: "Finish this one", title: "Redraw this draft at full size now", onclick: () => pick(d.id) })));
        t.dataset.id = d.id;
        t.classList.toggle("on", d.id === picked);
        return t;
    }

    function layout() {
        const grid = body.firstElementChild;
        if (!grid?.classList.contains("m2d-grid")) return;
        grid.style.gridTemplateColumns = `repeat(${columns()},minmax(0,1fr))`;
        grid.style.gridAutoRows = `${tileHeight()}px`;
    }

    function draw() {
        // Only touch what is new: a draft that is playing goes on playing while the next one arrives.
        const ids = state.drafts.map((d) => d.id), old = drawn ? drawn.split(" ") : [];
        if (!ids.length) body.replaceChildren(el("div", "m2d-empty", { textContent: "Press Run. The drafts show up here one by one, and nothing is finished until you pick one." }));
        else if (old.length && old.every((id, i) => id === ids[i])) body.firstElementChild.append(...state.drafts.slice(old.length).map(tile));
        else body.replaceChildren(el("div", "m2d-grid", {}, ...state.drafts.map(tile)));
        drawn = ids.join(" ");
        layout();
        status();
    }

    function show(next) {
        const before = height();
        state = { drafts: next?.drafts ?? [], total: next?.total ?? 0, lost: Boolean(next?.lost) };
        node.properties.magi2_drafts = state;
        draw();
        if (height() !== before) node.setSize([node.size[0], node.computeSize()[1]]); // the board has a fixed height: spare room is of no use
        changed();
    }

    fresh.onclick = () => {
        const seed = named("first_seed"), count = named("drafts");
        if (!seed) return;
        const step = Number(count?.value) || 1, last = seed.options?.max ?? 2147483639;
        seed.value = Number(seed.value) + step > last ? 0 : Number(seed.value) + step;
        picked = "";
        show(null);
    };

    node.magi2ShowDrafts = show;
    const executed = node.onExecuted;
    node.onExecuted = function (out, ...rest) {
        const r = executed?.call(this, out, ...rest);
        if (out?.magi2_drafts?.[0]) show(out.magi2_drafts[0]);
        return r;
    };
    const configured = node.onConfigure;
    node.onConfigure = function (...a) {
        const r = configured?.apply(this, a);
        const kept = this.properties?.magi2_drafts;
        if (Array.isArray(kept?.drafts)) { state = { drafts: kept.drafts, total: kept.total ?? kept.drafts.length, lost: false }; drawn = ""; draw(); }
        return r;
    };
    const resized = node.onResize;
    node.onResize = function (...a) { const r = resized?.apply(this, a); layout(); return r; };

    const widget = node.addDOMWidget(inputName, "MAGI2_DRAFTBOARD", root, {
        getValue: () => picked,
        setValue: (v) => { picked = typeof v === "string" ? v : ""; drawn = ""; draw(); },
        getMinHeight: height,
        getMaxHeight: height,
    });
    widget.serializeValue = () => (finishing && picked ? `${picked}!` : picked);
    draw();
    return { widget, minWidth: 520, minHeight: height() };
}

app.registerExtension({
    name: "MAGI2.SM120.Drafts",
    init() {
        document.head.append(el("style", "", { textContent: CSS }));
        api.addEventListener("magi2_drafts", ({ detail }) => {
            if (detail.workflow && app.graph?.id && detail.workflow !== app.graph.id) return; // another workflow, same node number
            app.graph?.getNodeById?.(Number(detail.node))?.magi2ShowDrafts?.(detail);
        });
    },
    getCustomWidgets() { return { MAGI2_DRAFTBOARD: makeBoard }; },
});
