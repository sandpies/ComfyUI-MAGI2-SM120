// Reference board for "MAGI-2 Omni Prompt + References": drop files in, they become ref_1, ref_2, ...
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { PATHS, pathLists } from "./paths.js";

const TILE_W = 148, TILE_H = 196, GAP = 8, HEAD = 34, WRITER_H = 30, EMPTY_H = 150, MAX_ROWS = 3;
const EDGE = 20; // the classic canvas keeps 10 px free above and below a widget
const EXT = {
    image: /\.(png|jpe?g|webp|bmp|gif|tiff?)$/i,
    video: /\.(mp4|mov|webm|mkv|avi|m4v)$/i,
    audio: /\.(wav|mp3|flac|ogg|m4a|aac|opus)$/i,
};
const WORDS = { image: ["picture", "pictures"], video: ["video", "videos"], audio: ["sound", "sounds"] };

const CSS = `
.m2r{display:flex;flex-direction:column;height:100%;box-sizing:border-box;font:12px/1.35 Inter,system-ui,sans-serif;color:#dcd8e8;
  background:#17141f;border:1px solid #3a3350;border-radius:8px;overflow:hidden}
.m2r.m2r-review{width:min(620px,86vw);height:min(530px,78vh);padding:18px;gap:12px;box-shadow:0 20px 80px #0009;font-size:14px}
.m2r-review::backdrop{background:#080611ad}
.m2r-review textarea{flex:1;min-height:0;resize:none;background:#100e17;color:#e5e1ef;border:1px solid #514171;border-radius:6px;padding:14px;font:13px/1.55 ui-monospace,Consolas,monospace}
.m2r-review span{font-size:12px;color:#bcb4cf}
.m2r-review footer{display:flex;justify-content:flex-end;gap:8px}
.m2r-review button{padding:6px 15px}
.m2r-notice{padding:16px;display:grid;place-items:center;gap:12px;text-align:center;overflow:auto}
.m2r button:disabled{opacity:.55;cursor:wait}
.m2r.over{border-color:#a78bfa;background:#1f1a2e}
.m2r-head{display:flex;align-items:center;gap:6px;height:${HEAD}px;flex:none;padding:0 6px 0 10px;box-sizing:border-box;border-bottom:1px solid #2b2540}
.m2r-info{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#a49dbb}
.m2r-info.bad{color:#ff9c8f}
.m2r-writer{display:flex;align-items:center;gap:7px;height:${WRITER_H}px;flex:none;padding:0 6px 0 10px;box-sizing:border-box;border-bottom:1px solid #2b2540;color:#a49dbb}
.m2r-writer i{width:7px;height:7px;flex:none;border-radius:50%;background:#6b6480}.m2r-writer.ok i{background:#4fc78e}.m2r-writer.bad i{background:#ff9c8f}
.m2r-writer select{min-width:0;height:22px;font:inherit;color:#e6e1f5;background:#17141f;border:1px solid #352d4e;border-radius:5px;padding:0 5px;text-overflow:ellipsis}.m2r-w1{flex:2}.m2r-w2{flex:3}.m2r-writer.bad .m2r-w2{color:#ff9c8f}
.m2r.m2r-setup{height:fit-content;width:min(520px,86vw)}.m2r-field{display:flex;align-items:center;gap:10px}.m2r-field b{width:70px;font-weight:600}
.m2r-field input{flex:1;font:inherit;color:#e6e1f5;background:#100e17;border:1px solid #514171;border-radius:6px;padding:7px 9px}.m2r-field input:disabled{opacity:.5}
.m2r button{font:inherit;color:#e6e1f5;background:#2c2542;border:1px solid #463b68;border-radius:6px;padding:3px 9px;cursor:pointer}
.m2r button:hover{background:#3b3159}
.m2r button.main{background:#6d4fd0;border-color:#8468e0;color:#fff}
.m2r button.main:hover{background:#7d60e0}
.m2r-grid{flex:1;min-height:0;overflow-y:auto;padding:${GAP}px;box-sizing:border-box;display:grid;gap:${GAP}px;
  grid-template-columns:repeat(auto-fill,minmax(${TILE_W - 12}px,1fr));grid-auto-rows:${TILE_H}px;align-content:start}
.m2r-empty{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;margin:${GAP}px;cursor:pointer;
  border:1.5px dashed #4a3f6e;border-radius:8px;color:#a49dbb;text-align:center}
.m2r-empty b{color:#e6e1f5;font-weight:600;font-size:13px}
.m2r-tile{--k:#5aa9ff;display:flex;flex-direction:column;background:#211c30;border:1px solid #352d4e;border-radius:8px;overflow:hidden;min-width:0}
.m2r-tile.video{--k:#f0a94a}.m2r-tile.audio{--k:#4fc78e}
.m2r-tile.drag{opacity:.35}.m2r-tile.target{outline:2px solid #a78bfa}
.m2r-pic{position:relative;flex:1;min-height:0;background:#0e0c14;cursor:grab}
.m2r-pic img,.m2r-pic video{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none}
.m2r-wave{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:30px;color:var(--k)}
.m2r-tile .m2r-tag{position:absolute;left:5px;top:5px;padding:1px 7px;border:0;border-radius:5px;background:var(--k);color:#14101f;font-weight:700}
.m2r-tile .m2r-x,.m2r-tile .m2r-snd{position:absolute;top:5px;padding:1px 6px;border:0;background:#0e0c14cc}
.m2r-tile .m2r-x{right:5px}.m2r-tile .m2r-snd{right:32px}
.m2r-name{padding:3px 7px 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#8f88a6;font-size:10.5px}
.m2r-tile select,.m2r-tile input{font:inherit;color:#e6e1f5;background:#17141f;border:1px solid #352d4e;border-radius:5px;margin:3px 5px 0;padding:2px 5px;min-width:0;height:23px;box-sizing:border-box}
.m2r-tile input{margin-bottom:5px}
.m2r-picks{display:flex;gap:4px;margin:3px 5px 0}.m2r-picks select{margin:0;flex:1;width:0}.m2r-picks .m2r-size{flex:none;width:78px;padding:2px}
.m2r-model{padding:7px 9px;gap:3px;justify-content:flex-start}
.m2r-line{display:flex;gap:7px;min-width:0}.m2r-line i{font-style:normal;width:11px;flex:none;text-align:center;color:#a49dbb}
.m2r-line span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.m2r-line.folder{color:#a49dbb}.m2r-line.ok i{color:#4fc78e}.m2r-line.missing,.m2r-line.bad{color:#ff9c8f}.m2r-line.missing i,.m2r-line.bad i{color:#ff9c8f}
.m2r-line.bad span{white-space:normal}.m2r-line.optional i{color:#f0a94a}
.m2r-text{flex:1;min-height:0;margin:0;padding:10px;overflow:auto;white-space:pre-wrap;user-select:text;color:#e6e1f5;font:11.5px/1.45 ui-monospace,Consolas,monospace}
`;

function el(tag, cls, props = {}, ...kids) {
    const e = Object.assign(document.createElement(tag), props);
    if (cls) e.className = cls;
    e.append(...kids);
    return e;
}

const kindOf = (file) => {
    const m = String(file.type || "").split("/")[0];
    return ["image", "video", "audio"].find((k) => EXT[k].test(file.name)) || (EXT[m] ? m : null);
};

function viewUrl(path) {
    const i = path.lastIndexOf("/");
    const q = new URLSearchParams({ filename: path.slice(i + 1), subfolder: i < 0 ? "" : path.slice(0, i), type: "input" });
    return api.apiURL(`/view?${q}`);
}

function makeBoard(node, inputName, inputData) {
    const { roles, limits, sizes = {} } = inputData[1];
    let refs = [], busy = "", problem = "", showing = null, dragged = -1;
    const root = el("div", "m2r");
    const info = el("span", "m2r-info");
    const look = el("button", "", { textContent: "Final prompt", title: "See exactly what the model will be sent" });
    let pending = null, previous = null;
    const enhance = el("button", "main", { textContent: "Enhance" });
    const undo = el("button", "", { textContent: "Undo", hidden: true });
    const add = el("button", "", { textContent: "+ Add files" });
    const picker = el("input", "", { type: "file", multiple: true, accept: "image/*,video/*,audio/*,.mkv" });
    picker.style.display = "none";
    const body = el("div");
    body.style.cssText = "flex:1;min-height:0;display:flex;flex-direction:column";
    // The writer behind Enhance, as in HTC: who, which model, and the address and key behind the cog. What is shown is what is used.
    const TOLD = "The language model that writes for Enhance. Pictures are never sent to it, only your text, roles and notes.";
    const whoPick = el("select", "m2r-w1", { title: TOLD }), modelPick = el("select", "m2r-w2", { title: "The model that writes" });
    const cog = el("button", "", { textContent: "⚙", title: "Address, API key and test" });
    const writerRow = el("div", "m2r-writer", {}, el("i"), el("span", "", { textContent: "Writer" }), whoPick, modelPick, cog);
    let writer = null, asked = 0;
    const same = (m) => m.model === writer.model && (writer.writer !== "auto" || m.base === writer.base);
    function showWriter() {
        whoPick.replaceChildren(...writer.choices.map((c) => el("option", "", { value: c.id, textContent: c.name })));
        whoPick.value = writer.writer;
        const list = writer.models.some(same) || !writer.model ? writer.models : [{ base: writer.url, model: writer.model }, ...writer.models];
        const text = (m) => (writer.writer === "auto" ? `${m.model} · ${new URL(m.base).host}` : m.model);
        modelPick.replaceChildren(...(list.some(same) ? [] : [el("option", "", { value: "-1", textContent: writer.problem || "Pick a model" })]),
            ...list.map((m, i) => el("option", "", { value: String(i), textContent: text(m) })));
        modelPick.value = String(list.findIndex(same));
        modelPick.disabled = !list.length;
        modelPick.onchange = () => { const m = list[+modelPick.value]; if (m) tellWriter({ model: m.model, base: m.base }); };
        writerRow.title = writer.problem || (writer.online ? "Online: your text is sent to this service." : "Runs on this PC");
        writerRow.classList.toggle("ok", !writer.problem);
        writerRow.classList.toggle("bad", Boolean(writer.problem));
    }
    async function tellWriter(patch) {
        asked = Date.now();
        let got;
        try {
            const res = await api.fetchApi("/magi2_sm120/writer", patch
                ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(patch) } : undefined);
            got = res.status === 404 ? { error: "Restart ComfyUI: this page is newer than the running nodes." } : await res.json();
        } catch { got = { error: "ComfyUI does not answer." }; }
        if (got.error) { modelPick.replaceChildren(el("option", "", { textContent: got.error })); writerRow.classList.add("bad"); return got; }
        writer = got;
        showWriter();
        return got;
    }
    whoPick.onchange = () => tellWriter({ writer: whoPick.value });
    root.addEventListener("pointerenter", () => { if (Date.now() - asked > 20000 && ![whoPick, modelPick].includes(document.activeElement)) tellWriter(); });
    cog.onclick = () => {
        if (!writer) return;
        const auto = writer.writer === "auto", name = writer.choices.find((c) => c.id === writer.writer).name;
        const url = el("input", "", { value: writer.url, placeholder: "http://127.0.0.1:1234/v1", disabled: auto, spellcheck: false });
        const key = el("input", "", { type: "password", autocomplete: "off", disabled: auto, placeholder: writer.key_set ? "saved; type a new one to replace it" : "only if the writer asks for one" });
        const said = el("span", "", { textContent: auto ? "It looks for writers on this PC by itself. For an address or a key, choose a writer by name first." : "" });
        const close = el("button", "", { textContent: "Close" }), forget = el("button", "", { textContent: "Forget key", hidden: !writer.key_set }), save = el("button", "main", { textContent: auto ? "Look again" : "Save and test" });
        const row = (label, field) => el("label", "m2r-field", {}, el("b", "", { textContent: label }), field);
        const dialog = el("dialog", "m2r m2r-review m2r-setup", {}, el("strong", "", { textContent: `Writer for Enhance: ${name}` }), row("Address", url), row("API key", key), said,
            el("span", "", { textContent: "The key stays on this PC, in ComfyUI's user folder. It is never shown again and never saved in a workflow or a video. A new address needs its key again." }),
            el("footer", "", {}, close, forget, save));
        const send = async (patch) => {
            save.disabled = true;
            said.textContent = "Testing…";
            const got = await tellWriter(patch);
            save.disabled = false;
            said.textContent = got.error || got.problem || `Works. ${got.models.length} model${got.models.length === 1 ? "" : "s"}${got.model ? `, using ${got.model}` : ""}.`;
            if (!got.error) { url.value = got.url; key.value = ""; forget.hidden = !got.key_set; key.placeholder = got.key_set ? "saved; type a new one to replace it" : "only if the writer asks for one"; }
        };
        save.onclick = () => send(auto ? undefined : { url: url.value, ...(key.value ? { key: key.value } : {}) });
        forget.onclick = () => send({ key: "" });
        close.onclick = () => dialog.close();
        dialog.onclose = () => dialog.remove();
        document.body.append(dialog);
        dialog.showModal();
    };
    tellWriter();

    // The text encoder reads the finished prompt. The list shows what is installed; the value itself lives in the node's text_encoder field.
    const readPick = el("select", "m2r-w2"), readRow = el("div", "m2r-writer", { title: "The model that reads your finished prompt, once for every new prompt. Smaller ones need less space on the SSD and give a slightly different take." },
        el("i"), el("span", "", { textContent: "Text encoder" }), readPick);
    let encoders = null, askedEncoders = 0;
    const readWidget = () => node.widgets?.find((w) => w.name === "text_encoder");
    const label = (id) => { const e = encoders?.found.find((x) => x.id === id); return id[0].toUpperCase() + id.slice(1) + (!e ? "" : e.state === "ok" ? ` · ${e.gb} GB` : e.state === "missing" ? " · not installed" : " · not complete"); };
    function showEncoder() {
        const w = readWidget();
        if (!w) return;
        w.hidden = true;
        w.options = { ...w.options, hidden: true };
        const folder = node.widgets.find((x) => x.name === "text_encoder_dir")?.value?.trim(), linked = node.inputs?.some((i) => i.name === "text_encoder" && i.link != null);
        const ok = (id) => !encoders || encoders.found.find((x) => x.id === id)?.state === "ok";
        const auto = encoders ? (encoders.auto ? `Auto: ${label(encoders.auto)}` : "None installed: run the setup") : "Auto";
        if (folder || linked) readPick.replaceChildren(el("option", "", { value: w.value, textContent: folder ? `Your folder: ${folder}` : "Set by a wire" }));
        else readPick.replaceChildren(el("option", "", { value: "auto", textContent: auto }), ...(w.options.values || []).filter((v) => v !== "auto").map((v) => el("option", "", { value: v, textContent: label(v), disabled: !ok(v) && v !== w.value })));
        readPick.value = w.value;
        readPick.disabled = Boolean(folder || linked);
        const fine = folder || linked || (w.value === "auto" ? encoders?.auto : ok(w.value));
        readRow.classList.toggle("ok", Boolean(encoders && fine));
        readRow.classList.toggle("bad", Boolean(encoders && !fine));
    }
    async function findEncoders() {
        askedEncoders = Date.now();
        const loader = (node.graph?._nodes || node.graph?.nodes || []).find((n) => n.comfyClass === "Magi2SM120Loader");
        try {
            const res = await api.fetchApi("/magi2_sm120/encoders", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ c_root: loader?.widgets?.find((w) => w.name === "c_root")?.value || "" }) });
            if (res.ok) encoders = await res.json();
        } catch { /* the list still works, without sizes */ }
        showEncoder();
    }
    readPick.onchange = () => { const w = readWidget(); w.value = readPick.value; w.callback?.(w.value); showEncoder(); changed(); };
    root.addEventListener("pointerenter", () => { if (document.activeElement === readPick) return; if (Date.now() - askedEncoders > 20000) findEncoders(); else showEncoder(); });
    const configured = node.onConfigure;
    node.onConfigure = function (...a) { const r = configured?.apply(this, a); showEncoder(); setTimeout(findEncoders, 0); return r; };
    setTimeout(findEncoders, 0);
    root.append(el("div", "m2r-head", {}, info, look, add, undo, enhance), writerRow, readRow, body, picker);

    const promptWidget = () => node.widgets?.find((w) => w.name === "prompt");
    const columns = () => Math.max(1, Math.floor((node.size[0] - 30 - GAP) / (TILE_W - 12 + GAP)));
    const height = () => {
        if (!refs.length) return HEAD + 2 * WRITER_H + EMPTY_H + EDGE;
        const rows = Math.min(MAX_ROWS, Math.ceil(refs.length / columns()));
        return HEAD + 2 * WRITER_H + GAP + rows * (TILE_H + GAP) + 2 + EDGE;
    };

    function unknown(value) {
        const found = String(value).match(/\bref_(\d+|\?)/g) || [];
        return [...new Set(found)].filter((m) => { const n = m.slice(4); return n === "?" || +n < 1 || +n > refs.length; });
    }

    function status() {
        const prompt = promptWidget()?.value || "";
        const wrong = unknown(prompt);
        const json = prompt.trimStart().startsWith("{");
        enhance.textContent = pending ? "Working…" : json ? "Format JSON" : "Enhance";
        enhance.title = json ? "Format locally without a writer" : "The writer named below turns your idea into a full MAGI-2 prompt. You see it before it is used.";
        enhance.disabled = Boolean(pending || busy || showing !== null || node.inputs?.some(i => i.name === "prompt" && i.link != null));
        undo.hidden = !pending && !(previous && previous.after === prompt && previous.refs === JSON.stringify(refs));
        undo.textContent = pending ? "Cancel" : "Undo";
        const count = ["image", "video", "audio"].map((k) => [refs.filter((r) => r.kind === k).length, k]).filter(([n]) => n)
            .map(([n, k]) => `${n} ${WORDS[k][n === 1 ? 0 : 1]}`).join(", ");
        const text = busy || problem || (wrong.length ? `Prompt mentions ${wrong.join(", ")}: not on the board` : count || "No references yet");
        info.textContent = info.title = text;
        info.classList.toggle("bad", !busy && Boolean(problem || wrong.length));
    }

    // Moving or removing a reference changes the slot numbers: the prompt follows.
    function rearrange(next) {
        const slot = new Map(refs.map((r, i) => [i + 1, next.indexOf(r) + 1]));
        const w = promptWidget();
        if (w && typeof w.value === "string") {
            const text = w.value.replace(/\bref_(\d+)\b/g, (all, n) => (slot.has(+n) ? `ref_${slot.get(+n) || "?"}` : all));
            if (text !== w.value) w.value = text;
        }
        setRefs(next);
    }

    function setRefs(next) {
        const before = height();
        refs = next;
        problem = "";
        showing = null;
        draw();
        const grow = height() - before;
        if (grow) node.setSize([node.size[0], Math.max(node.computeSize()[1], node.size[1] + grow)]);
        changed();
    }

    function changed() {
        status();
        node.graph?.setDirtyCanvas(true, true);
        app.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.();
    }

    function insertMention(n) {
        const w = promptWidget(), box = w?.inputEl || w?.element;
        if (!w) return;
        const at = box?.selectionStart ?? w.value.length, end = box?.selectionEnd ?? at;
        const pad = at && !/\s/.test(w.value[at - 1]) ? " " : "";
        w.value = `${w.value.slice(0, at)}${pad}ref_${n}${w.value.slice(end)}`;
        box?.focus?.();
        box?.setSelectionRange?.(at + pad.length + `ref_${n}`.length, at + pad.length + `ref_${n}`.length);
        changed();
    }

    function tile(r, i) {
        const url = viewUrl(r.file), t = el("div", `m2r-tile ${r.kind}`), pic = el("div", "m2r-pic", { draggable: true });
        if (r.kind === "image") pic.append(el("img", "", { src: url, loading: "lazy", draggable: false }));
        else if (r.kind === "video") pic.append(el("video", "", { src: `${url}#t=0.1`, muted: true, preload: "metadata" }));
        else pic.append(el("div", "m2r-wave", { textContent: "♪" }));
        pic.append(el("button", "m2r-tag", { textContent: `ref_${i + 1}`, title: "Put this name in the prompt", onclick: () => insertMention(i + 1) }));
        if (r.kind === "video") {
            pic.append(el("button", "m2r-snd", {
                textContent: r.sound === false ? "🔇" : "🔊", title: "Use this video's own sound too",
                onclick: () => { r.sound = r.sound === false; draw(); changed(); },
            }));
        }
        pic.append(el("button", "m2r-x", { textContent: "✕", title: "Remove", onclick: () => rearrange(refs.filter((x) => x !== r)) }));
        pic.addEventListener("dragstart", (e) => { dragged = i; t.classList.add("drag"); e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/magi2-ref", String(i)); });
        pic.addEventListener("dragend", () => { dragged = -1; t.classList.remove("drag"); });
        t.addEventListener("dragover", (e) => { if (dragged >= 0 && dragged !== i) { e.preventDefault(); t.classList.add("target"); } });
        t.addEventListener("dragleave", () => t.classList.remove("target"));
        t.addEventListener("drop", (e) => {
            if (dragged < 0) return;
            e.preventDefault();
            e.stopPropagation();
            const next = refs.slice(), [moved] = next.splice(dragged, 1);
            next.splice(i, 0, moved);
            dragged = -1;
            rearrange(next);
        });
        const role = el("select", "", { title: "What the model should take from it" }, ...roles[r.kind].map((x) => el("option", "", { value: x, textContent: x })));
        role.value = r.role;
        role.onchange = () => { r.role = role.value; changed(); };
        const note = el("input", "", { value: r.note || "", placeholder: "Note (optional)", title: "Added to this reference's line in the prompt" });
        note.oninput = () => { r.note = note.value; };
        note.onchange = changed;
        const name = r.file.slice(r.file.lastIndexOf("/") + 1);
        const picks = el("div", "m2r-picks", {}, role);
        if (sizes[r.kind]) {
            const full = r.kind === "image" ? "Full: about 1 megapixel, what MAGI-2 was made for" : "Full: at most 896 x 512, what MAGI-2 was made for";
            const size = el("select", "m2r-size", { title: `How large it goes into the film model. ${full}. Smaller: faster steps and less memory, fewer details.` },
                ...sizes[r.kind].map((x) => el("option", "", { value: String(x), textContent: x ? `${x} MP` : "Full" })));
            size.value = String(sizes[r.kind].includes(r.size) ? r.size : 0);
            size.onchange = () => { r.size = +size.value; changed(); };
            picks.append(size);
        }
        t.append(pic, el("div", "m2r-name", { textContent: name, title: name }), picks, note);
        return t;
    }

    function draw() {
        look.textContent = showing === null ? "Final prompt" : "Back";
        if (showing !== null) body.replaceChildren(el("pre", "m2r-text", { textContent: showing }));
        else if (refs.length) body.replaceChildren(el("div", "m2r-grid", {}, ...refs.map(tile)));
        else {
            body.replaceChildren(el("div", "m2r-empty", { onclick: () => picker.click() },
                el("b", "", { textContent: "Drop pictures, videos or sounds here" }),
                el("span", "", { textContent: `Up to ${limits.image} pictures, ${limits.video} videos and ${limits.audio} sounds` })));
        }
        status();
    }

    async function addFiles(files) {
        const list = [...files], fresh = [], failed = [];
        for (const [i, f] of list.entries()) {
            const kind = kindOf(f);
            if (!kind) { failed.push(`${f.name}: not a picture, video or sound`); continue; }
            if ([...refs, ...fresh].filter((r) => r.kind === kind).length >= limits[kind]) { failed.push(`${f.name}: ${limits[kind]} ${WORDS[kind][1]} is the limit`); continue; }
            busy = `Adding ${i + 1} of ${list.length}...`;
            status();
            try {
                const form = new FormData();
                form.append("image", f, f.name);
                form.append("subfolder", "magi2_refs");
                form.append("type", "input");
                const res = await api.fetchApi("/upload/image", { method: "POST", body: form });
                if (!res.ok) throw new Error(`upload failed (${res.status})`);
                const got = await res.json();
                const first = kind === "image" && ![...refs, ...fresh].some((r) => r.kind === "image");
                fresh.push({ file: got.subfolder ? `${got.subfolder}/${got.name}` : got.name, kind, role: first ? "Character" : roles[kind][0], note: "" });
            } catch (e) { failed.push(`${f.name}: ${e.message}`); }
        }
        busy = "";
        if (fresh.length) setRefs([...refs, ...fresh]);
        problem = failed.length ? failed[0] + (failed.length > 1 ? ` (+${failed.length - 1} more)` : "") : "";
        status();
    }

    function settings() {
        // Only trust a single directly connected sampler with literal widget values.
        const targets = new Set();
        for (const out of node.outputs || []) {
            for (const id of out.links || []) {
                const target = node.graph?.getNodeById(node.graph.links?.[id]?.target_id);
                if (target?.widgets?.some(w => w.name === "seconds")) targets.add(target);
            }
        }
        const sampler = targets.size === 1 ? [...targets][0] : null;
        const get = name => sampler?.inputs?.some(i => i.name === name && i.link != null)
            ? undefined : sampler?.widgets?.find(w => w.name === name)?.value;
        const literal = get("seconds");
        const brief = String(promptWidget()?.value || "");
        const duration = brief.match(/^\s*(\d+(?:\.\d+)?)\s*-?\s*(?:s|sec|seconds?)\b/i)
            || brief.match(/\b(\d+(?:\.\d+)?)\s*-?\s*(?:s|sec|seconds?)\s+(?:clip|video|film|animation|sequence)\b/i);
        const seconds = duration ? Number(duration[1]) : literal ?? 5;
        return { seconds, aspect_ratio: get("aspect_ratio") ?? "16:9", literal };
    }

    function writePrompt(text) {
        const w = promptWidget();
        w.value = text;
        w.callback?.(text);
        problem = "";
        showing = null;
        draw();
        changed();
    }

    function review(text, snapshot, formatting, word, writer) {
        const cancel = el("button", "", { textContent: "Cancel" });
        const apply = el("button", "main", { textContent: "Use prompt" });
        const area = el("textarea", "", { value: text, spellcheck: false, ariaLabel: "Suggested prompt" });
        const title = formatting ? "Formatted prompt" : `Suggested prompt · ${snapshot.seconds}s · ${snapshot.aspect_ratio}${writer ? ` · by ${writer.model}` : ""}`;
        const note = el("span", "", { textContent: (refs.length ? "" : "The # headings are MAGI-2's own caption layout: leave them in. ") + "Change any words you like." + (refs.length ? " What each reference is gets added by itself." : "") });
        if (!formatting && snapshot.literal !== undefined && snapshot.literal !== snapshot.seconds) {
            note.textContent = `Your brief requests ${snapshot.seconds}s. The sampler is set to ${snapshot.literal}s and will stay unchanged.`;
        }
        if (word) note.textContent = word;
        const dialog = el("dialog", "m2r m2r-review", {},
            el("strong", "", { textContent: title }), area, note, el("footer", "", {}, cancel, apply));
        dialog.onclose = () => dialog.remove();
        function dismiss() { dialog.close(); dialog.remove(); }
        cancel.onclick = dismiss;
        apply.onclick = () => {
            if (!area.value.trim()) return;
            if (snapshot.prompt !== promptWidget()?.value || snapshot.refs !== JSON.stringify(refs)
                || (!formatting && JSON.stringify(settings()) !== snapshot.settings)) {
                dismiss();
                problem = "Inputs changed. Please try again.";
                status();
                return;
            }
            const wrong = unknown(area.value);
            if (wrong.length) { note.textContent = `Missing from the board: ${wrong.join(", ")}`; return; }
            previous = { before: snapshot.prompt, after: area.value, refs: snapshot.refs };
            writePrompt(area.value);
            dismiss();
        };
        document.body.append(dialog);
        dialog.showModal();
        area.setSelectionRange(0, 0);
    }

    enhance.onclick = async () => {
        const prompt = promptWidget()?.value || "";
        if (!prompt.trim()) { problem = "Write a prompt first."; status(); return; }
        const formatting = prompt.trimStart().startsWith("{");
        const snapshot = { prompt, refs: JSON.stringify(refs), settings: JSON.stringify(settings()), ...settings() };
        const controller = new AbortController();
        pending = controller;
        problem = "";
        status();
        try {
            const res = await api.fetchApi("/magi2_sm120/suggest", {
                method: "POST", headers: { "Content-Type": "application/json" }, signal: controller.signal,
                body: JSON.stringify({ prompt, refs, seconds: snapshot.seconds, aspect_ratio: snapshot.aspect_ratio }),
            });
            const got = await res.json();
            if (!res.ok || typeof got.text !== "string") throw new Error(got.error || "The writer did not return a prompt.");
            if (!controller.signal.aborted && root.isConnected) review(got.text, snapshot, formatting, got.note, writer);
        } catch (e) {
            if (!controller.signal.aborted) {
                problem = e.message || "Writer unavailable.";
                body.replaceChildren(el("div", "m2r-notice", {},
                    el("span", "", { textContent: problem }),
                    el("button", "", { textContent: "Back", onclick: () => { problem = ""; draw(); } })));
            }
        } finally {
            pending = null;
            status();
        }
    };
    undo.onclick = () => {
        if (pending) { pending.abort(); return; }
        if (previous && previous.after === promptWidget()?.value && previous.refs === JSON.stringify(refs)) {
            const original = previous.before;
            previous = null;
            writePrompt(original);
        }
    };

    add.onclick = () => picker.click();
    picker.onchange = () => { addFiles(picker.files); picker.value = ""; };
    look.onclick = async () => {
        if (showing !== null) { showing = null; draw(); return; }
        try {
            const res = await api.fetchApi("/magi2_sm120/compose", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ prompt: promptWidget()?.value ?? "", refs }) });
            const got = await res.json();
            if (!res.ok) throw new Error(got.error || res.status);
            showing = got.text || "(empty prompt)";
        } catch (e) { problem = String(e.message || e); }
        draw();
    };
    const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
    root.addEventListener("dragover", (e) => { if (hasFiles(e)) { e.preventDefault(); e.stopPropagation(); root.classList.add("over"); } });
    root.addEventListener("dragleave", (e) => { if (!root.contains(e.relatedTarget)) root.classList.remove("over"); });
    root.addEventListener("drop", (e) => {
        root.classList.remove("over");
        if (!hasFiles(e)) return;
        e.preventDefault();
        e.stopPropagation(); // or ComfyUI opens the file as a workflow
        addFiles(e.dataTransfer.files);
    });

    const widget = node.addDOMWidget(inputName, "MAGI2_REFBOARD", root, {
        getValue: () => JSON.stringify(refs),
        setValue: (v) => {
            previous = null;
            pending?.abort();
            try { const got = typeof v === "string" ? JSON.parse(v || "[]") : v; refs = Array.isArray(got) ? got : []; } catch { refs = []; }
            showing = null;
            draw();
        },
        getMinHeight: height,
        getMaxHeight: height,
    });
    setTimeout(() => {
        const w = promptWidget(), box = w?.inputEl || w?.element;
        box?.addEventListener?.("input", () => { problem = ""; status(); });
        status();
    }, 0);
    draw();
    return { widget, minWidth: 480, minHeight: height() };
}

// The loader says in plain words what it found, and what to do when something is missing.
const LABELS = { c_root: "Model folder", d_root: "Second SSD folder", ssds: "SSDs", drives: "Own folder list", non_exp_fp8: "FP8 (saves RAM)", lora_path: "LoRA file", lora_strength: "LoRA strength" };
function modelStatus(node) {
    const box = el("div", "m2r m2r-model"), named = (n) => node.widgets?.find((w) => w.name === n);
    for (const [name, label] of Object.entries(LABELS)) { const w = named(name); if (w) w.label = label; }
    let turn = 0, timer = 0;
    const line = (mark, cls, text) => el("div", `m2r-line ${cls}`, { title: text }, el("i", "", { textContent: mark }), el("span", "", { textContent: text }));
    async function look() {
        const mine = ++turn, ask = Object.fromEntries(["c_root", "d_root", "drives", "ssds", "experts"].map((n) => [n, String(named(n)?.value ?? "")]));
        let got;
        try {
            const res = await api.fetchApi("/magi2_sm120/check", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(ask) });
            if (!res.ok) throw new Error();
            got = await res.json();
        } catch { got = null; }
        if (mine !== turn) return;
        if (!got) { box.replaceChildren(line("!", "bad", "Restart ComfyUI to finish the update of this pack")); return; }
        const rows = got.second ? [line("▸", "folder", `Second SSD: ${got.second}`)] : [];
        for (const p of got.parts) rows.push(line({ ok: "✓", missing: "✕", optional: "–" }[p.state], p.state, `${p.name}: ${p.text}`));
        if (!got.ok) rows.push(line("→", "bad", got.hint || "Run setup_magi2.bat in the pack folder: it downloads what is missing and sets the folders"));
        box.replaceChildren(...rows);
        box.dataset.ok = String(got.ok);
    }
    const soon = () => { clearTimeout(timer); timer = setTimeout(look, 250); };
    for (const n of ["c_root", "d_root", "drives", "ssds", "experts"]) {
        const w = named(n), before = w?.callback;
        if (w) w.callback = function (...a) { const r = before?.apply(this, a); soon(); return r; };
    }
    const configured = node.onConfigure;
    node.onConfigure = function (...a) { const r = configured?.apply(this, a); soon(); return r; };
    const tall = () => 194;
    const w = node.addDOMWidget("model_status", "MAGI2_STATUS", box, { serialize: false, getValue: () => "", setValue: () => {}, getMinHeight: tall, getMaxHeight: tall });
    w.serialize = false;
    soon();
}

// The new node style folds "advanced" fields away by itself; the classic canvas shows them all, so fold them here.
function foldAdvanced(node) {
    const all = (node.widgets || []).filter((w) => w.options?.advanced), fields = window.LiteGraph?.vueNodesMode ? [] : all.filter((w) => !(w.name in PATHS));
    const paths = all.filter((w) => w.name in PATHS);
    if (!fields.length && !paths.length) return;
    const button = node.addWidget("button", "advanced", null, () => {
        node.properties.show_advanced = !node.properties.show_advanced;
        const before = node.computeSize()[1];
        apply();
        node.setSize([node.size[0], node.size[1] + node.computeSize()[1] - before]);
        node.graph?.setDirtyCanvas(true, true);
    }, { serialize: false });
    button.serialize = false;
    const apply = () => {
        const open = Boolean(node.properties.show_advanced);
        for (const w of fields) w.hidden = !open;
        node.magi2DrawPaths?.(false);
        button.label = !fields.length && window.LiteGraph?.vueNodesMode ? (open ? "Hide own folders" : "Own folders") : open ? "Hide advanced settings" : `Show ${fields.length + paths.length} advanced settings`;
    };
    const configured = node.onConfigure;
    node.onConfigure = function (...args) { const r = configured?.apply(this, args); apply(); return r; };
    apply();
    node.setSize([node.size[0], node.computeSize()[1]]);
}

app.registerExtension({
    name: "MAGI2.SM120.OmniRefs",
    init() { document.head.append(el("style", "", { textContent: CSS })); },
    nodeCreated(node) { if (String(node.comfyClass || "").startsWith("Magi2SM120")) { pathLists(node); if (node.comfyClass === "Magi2SM120Loader") modelStatus(node); foldAdvanced(node); } },
    getCustomWidgets() { return { MAGI2_REFBOARD: makeBoard }; },
});
