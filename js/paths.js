// No node asks for a typed path. Every path field becomes a list of what is on this PC, with Browse at the end.
// The value stays in the node's own field (hidden), so saved workflows keep working.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const ROW = 30, EDGE = 20; // the classic canvas keeps 10 px free above and below a widget
// kind: what to look for. always: shown without opening the advanced settings.
const PATHS = {
    c_root: { kind: "model", label: "Model folder", always: true },
    d_root: { kind: "second", label: "Second SSD", when: (n) => value(n, "ssds") === "2 SSDs" },
    drives: { kind: "second", label: "Extra folders", many: true },
    lora_path: { kind: "lora", label: "LoRA", none: "None (use the LoRA node)" },
    text_encoder_dir: { kind: "encoder", label: "Encoder folder" },
    wan_vae_path: { kind: "vae", label: "Video decoder" },
    cache_dir: { kind: "folder", label: "Prompt cache" },
    out_mp4: { kind: "mp4", label: "Extra MP4", none: "Off", save: true },
    cache_path: { kind: "cond", label: "Saved prompt", none: "Pick one", always: true },
    ref_video_1: { kind: "video", label: "Video", none: "None", always: true },
    ref_audio_1: { kind: "audio", label: "Sound", none: "None", always: true },
};
const FOLDER_KINDS = ["model", "second", "encoder", "folder"];

const CSS = `
.m2p{box-sizing:border-box;display:flex;flex-direction:column;overflow:hidden;font:12px/1.2 system-ui,sans-serif;color:#cfc8e2;background:#17141f;border:1px solid #3a3350;border-radius:8px}
.m2p-row{display:flex;align-items:center;gap:8px;height:${ROW}px;flex:none;padding:0 6px 0 10px;box-sizing:border-box}.m2p-row+.m2p-row{border-top:1px solid #2b2540}
.m2p-row b{width:88px;flex:none;font-weight:500;color:#a49dbb}
.m2p select{flex:1;min-width:0;height:22px;font:inherit;color:#e6e1f5;background:#17141f;border:1px solid #352d4e;border-radius:5px;padding:0 5px;text-overflow:ellipsis}
dialog.m2p-look{width:min(620px,88vw);height:min(560px,80vh);padding:14px;gap:10px;background:#1b1726;color:#e6e1f5;border:1px solid #514171;border-radius:10px}
dialog.m2p-look[open]{display:flex;flex-direction:column;box-sizing:border-box;font:13px/1.3 system-ui,sans-serif}dialog.m2p-look::backdrop{background:#0009}
.m2p-look strong{font-size:14px}.m2p-look .bar{display:flex;gap:8px}.m2p-look input{flex:1;min-width:0;font:inherit;color:#e6e1f5;background:#100e17;border:1px solid #514171;border-radius:6px;padding:7px 9px}
.m2p-look button{font:inherit;color:#e6e1f5;background:#2c2542;border:1px solid #463b68;border-radius:6px;padding:5px 11px;cursor:pointer}.m2p-look button:hover{background:#3b3159}
.m2p-look button.main{background:#6d4fd0;border-color:#8468e0}.m2p-look button:disabled{opacity:.45;cursor:default}
.m2p-list{flex:1;min-height:0;overflow:auto;background:#100e17;border:1px solid #352d4e;border-radius:6px;padding:4px}
.m2p-list div{padding:6px 9px;border-radius:5px;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.m2p-list div:hover{background:#2c2542}
.m2p-list div.on{background:#4a3a86}.m2p-list em{font-style:normal;color:#4fc78e;margin-left:8px}.m2p-look footer{display:flex;justify-content:flex-end;gap:8px}
`;

const el = (tag, cls, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); if (cls) e.className = cls; e.append(...kids); return e; };
const field = (node, name) => node.widgets?.find((w) => w.name === name);
const value = (node, name) => String(field(node, name)?.value ?? "").trim();
const ask = async (route, body) => {
    const res = await api.fetchApi(`/magi2_sm120/${route}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const got = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(got.error || "Restart ComfyUI: this page is newer than the running nodes.");
    return got;
};

/** A look into the folders of this PC. Gives the picked path, or null. */
function browse(kind, label, start, save) {
    return new Promise((done) => {
        const folderKind = FOLDER_KINDS.includes(kind);
        let here = "", picked = "", asked = 0;
        const path = el("input", "", { spellcheck: false, placeholder: "Folder" }), list = el("div", "m2p-list"), up = el("button", "", { textContent: "Up" });
        const name = el("input", "", { spellcheck: false, value: start.split(/[\\/]/).pop() || "film.mp4", placeholder: "File name" });
        const cancel = el("button", "", { textContent: "Cancel" }), take = el("button", "main", { textContent: folderKind ? "Use this folder" : save ? "Save here" : "Use this file" });
        const dialog = el("dialog", "m2p-look", {}, el("strong", "", { textContent: label }), el("div", "bar", {}, up, path), list, ...(save ? [el("div", "bar", {}, name)] : []), el("footer", "", {}, cancel, take));
        const ready = () => { take.disabled = !(folderKind ? here : save ? here && name.value.trim() : picked); };
        const row = (text, act, extra) => { const d = el("div", "", { textContent: text, title: text }); if (extra) d.append(el("em", "", { textContent: extra })); d.onclick = () => act(d); return d; };
        async function open(to) {
            const mine = ++asked;
            let got;
            try { got = await ask("browse", { path: to, kind }); } catch (e) { if (mine === asked) list.replaceChildren(el("div", "", { textContent: e.message })); return; }
            if (mine !== asked) return;
            here = got.path; picked = ""; path.value = here; up.disabled = got.up === null; up.onclick = () => open(got.up);
            list.replaceChildren(...got.folders.map((f) => row(`📁 ${f.name}`, () => open(f.path), f.model ? "MAGI-2 is here" : "")),
                ...got.files.map((f) => { const d = row(f.name, () => { list.querySelector(".on")?.classList.remove("on"); d.classList.add("on"); if (save) name.value = f.name; else picked = f.path; ready(); }); if (!save) d.ondblclick = () => end(f.path); return d; }));
            if (!list.children.length) list.append(el("div", "", { textContent: folderKind || save ? "No folders in here." : "Nothing that fits in here." }));
            list.scrollTop = 0; ready();
        }
        const end = (v) => { done(v); dialog.close(); };
        path.onkeydown = (e) => { e.stopPropagation(); if (e.key === "Enter") { e.preventDefault(); open(path.value); } };
        name.oninput = ready; name.onkeydown = (e) => e.stopPropagation();
        take.onclick = () => end(folderKind ? here : save ? `${here.replace(/\/$/, "")}/${name.value.trim().replace(/(\.mp4)?$/i, ".mp4")}` : picked);
        cancel.onclick = () => end(null);
        dialog.onclose = () => { done(null); dialog.remove(); };
        document.body.append(dialog); dialog.showModal(); open(start);
    });
}

function pathLists(node) {
    const mine = Object.entries(PATHS).filter(([n]) => field(node, n));
    if (!mine.length) return;
    const root = el("div", "m2p"), rows = {};
    let known = {}, asked = 0, shown = -1;
    root.addEventListener("pointerdown", (e) => e.stopPropagation());
    const modelFolder = () => value(node, "c_root") || value((node.graph?._nodes || node.graph?.nodes || []).find((n) => n.comfyClass === "Magi2SM120Loader") || {}, "c_root");
    const short = (p, all) => { const s = p.split(/[\\/]/), n = s.pop(); return FOLDER_KINDS.includes(all.kind) || !n ? p : n; };

    function draw(fit = true) {
        let count = 0;
        for (const [name, how] of mine) {
            const w = field(node, name), row = rows[name], pick = row.lastChild, now = value(node, name), wired = node.inputs?.some((i) => i.name === name && i.link != null);
            w.hidden = true;
            w.options = { ...w.options, hidden: true };
            const show = Boolean(how.always || now || wired || how.when?.(node) || (!how.when && node.properties?.show_advanced));
            row.style.display = show ? "" : "none";
            count += show;
            if (document.activeElement === pick) continue;
            const got = known[how.kind] || { auto: "", found: [] }, parts = how.many ? now.split(";").map((s) => s.trim()).filter(Boolean) : [];
            const empty = got.auto ? `Automatic: ${got.auto}` : how.none || (how.many ? "None" : "Automatic");
            const options = [["", empty], ...(now && !got.found.includes(now) ? [[now, how.many ? parts.join(" + ") : short(now, how)]] : []), ...got.found.map((p) => [p, short(p, how)]), ["\n", how.many && now ? "Browse… (adds a folder)" : "Browse…"]];
            pick.replaceChildren(...(wired ? [el("option", "", { value: now, textContent: "Set by a wire" })] : options.map(([v, t]) => el("option", "", { value: v, textContent: t, title: v }))));
            pick.value = now; pick.title = now || got.auto || ""; pick.disabled = Boolean(wired);
        }
        if (count === shown) return;
        const before = node.computeSize()[1];
        shown = count;
        panel.hidden = !count;
        root.style.display = count ? "" : "none";
        panel.options = { ...panel.options, hidden: !count };
        if (fit) node.setSize([node.size[0], Math.max(node.computeSize()[1], node.size[1] + node.computeSize()[1] - before)]);
        node.graph?.setDirtyCanvas(true, true);
    }
    async function find(again) {
        if (!again && Date.now() - asked < 20000) return draw();
        asked = Date.now();
        try { known = await ask("paths", { kinds: [...new Set(mine.map(([, h]) => h.kind))], c_root: modelFolder() }); } catch { /* Browse and the saved value still work */ }
        draw();
    }
    function set(name, v) {
        const w = field(node, name);
        w.value = v;
        w.callback?.(v);
        draw();
        if (name === "c_root") find(true);
        node.graph?.setDirtyCanvas(true, true);
        app.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.();
    }
    for (const [name, how] of mine) {
        const pick = el("select");
        pick.onchange = async () => {
            const v = pick.value, now = value(node, name);
            pick.blur();
            if (v !== "\n") return set(name, v);
            pick.value = now;
            const got = await browse(how.kind, `${how.label}: choose a ${FOLDER_KINDS.includes(how.kind) ? "folder" : how.save ? "place and a name" : "file"}`, (how.many ? now.split(";").pop().trim() : now) || known[how.kind]?.auto || known[how.kind]?.found?.[0] || "", how.save);
            if (got) set(name, how.many && now ? `${now};${got}` : got);
        };
        rows[name] = el("div", "m2p-row", { title: field(node, name).tooltip || field(node, name).options?.tooltip || "" }, el("b", "", { textContent: how.label }), pick);
        root.append(rows[name]);
    }
    const tall = () => (shown > 0 ? shown * ROW + 2 + EDGE : 0);
    const panel = node.addDOMWidget("paths", "MAGI2_PATHS", root, { serialize: false, getValue: () => "", setValue: () => {}, getMinHeight: tall, getMaxHeight: tall });
    panel.serialize = false;
    node.magi2DrawPaths = draw;
    root.addEventListener("pointerenter", () => find());
    const ssds = field(node, "ssds"), before = ssds?.callback;
    if (ssds) ssds.callback = function (...a) { const r = before?.apply(this, a); draw(); return r; };
    const configured = node.onConfigure;
    node.onConfigure = function (...a) { const r = configured?.apply(this, a); draw(); setTimeout(() => find(true), 0); return r; };
    draw();
    setTimeout(() => find(true), 0);
}

app.registerExtension({
    name: "MAGI2.SM120.Paths",
    init() { document.head.append(el("style", "", { textContent: CSS })); },
});

export { PATHS, pathLists };
