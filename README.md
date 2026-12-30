# ComfyUI-MAGI2-SM120

Running a **482B MoE video+audio model** on a single **RTX 5090 (32 GB, SM120)** inside native Windows ComfyUI. Yes, it actually works. Yes, it still hurts a little. No, your fan curve will not be forgotten.

Benchmarked against a **64 GB RAM simulated limit** — because apparently suffering in luxury wasn't character-building enough.

## New: packed experts

The experts are most of the model, and every step has to read all of them from your SSD. So we made them smaller: our own packed format, unpacked on the card while it renders.

Seconds per step for a 5 s film with sound, on an RTX 5090 held at 450 W with one fast Gen5 SSD:

| | Read per step | `896x512`, 12.5 fps | `1280x720`, 12.5 fps | `1280x720`, 25 fps |
| --- | --- | --- | --- | --- |
| **Small** | **133 GB** | **13.4 s** | **18.2 s** | **34.5 s** |
| NVFP4, the version before this one | 261 GB | 26.4 s | not measured | 39.5 s |

Whole films, all steps together (loading and decoding not counted):

| Small | 16 steps | 6 steps with the turbo LoRA |
| --- | --- | --- |
| `896x512`, 12.5 fps | 4 min 7 s | 1 min 55 s |
| `1280x720`, 25 fps | not measured | 4 min 51 s |

One PC, one scene. The two `896x512` films were timed shortly before the last speed-up of the engine. Part of that speed-up helps the NVFP4 files too: at `1280x720`, 25 fps they now need 33.8 s a step here, about the same as small. The slower your SSD, the more the smaller files help.

The whole install shrinks from about 385 GB to about **218 GB**, and new installs do not need the NVFP4 files at all. Smaller experts are a trade: the same prompt and seed give you a different take, not the same film twice. There is also a **big** version (181 GB) that stays closer to the original numbers.

## What you actually get

- **Two-stage `720p @ 25 fps` with stereo audio** in ~**9.8 min** on mid-speed storage (~**5–6 min** projected once storage stops being the bottleneck): 8 small draft steps (`768×432`), enlarge through real pixels (`TurboVAED → bicubic → Wan2.2_VAE`, no latent-resize ghosts), then 4 full-size `720p` refinement steps.
- **Peak VRAM ~`17.4 / 23.1 GiB`** at `720p` (with `non_exp_fp8` on and part-level ring streaming). Lowest free RAM stays ~**`12.9 GiB`** inside the `64 GB` target limit — no pagefile meltdown.
- **Runtime FP32 LoRA** (`Wx + scale * B(Ax)`) so tiny DMD2 deltas don't get crushed straight back to zero inside `bf16` or packed `fp8`.
- **One SSD or two:** put the whole model in one folder, or split it over two SSDs to load faster.

## Nodes

| Display name | Class | What it does |
|---|---|---|
| `MAGI-2 SM120 Loader` | `Magi2SM120Loader` | Points at the model and shows what it found, with a ✕ on whatever is missing. Loads when sampling starts and stays loaded for the next seed. |
| `MAGI-2 SM120 Omni Prompt + References` | `Magi2SM120OmniEncode` | **Start here.** Drop up to `50` pictures, `10` videos and `10` sounds on the board. They become `ref_1`, `ref_2`, ...; pick a role and its line in the prompt is written for you. Drag to reorder: the names in your prompt follow. Same prompt + references = the encoder is skipped. |
| `MAGI-2 SM120 Encode Prompt/Ref (wired)` | `Magi2SM120EncodeCond` | The same encoder for pictures that come out of other nodes (`ref_image_1..4`, plus paths / JSON for the rest). |
| `MAGI-2 SM120 LoRA` | `Magi2SM120LoraLoader` | Pick a LoRA from `<c_root>/loras` or `ComfyUI/models/loras` (files with `magi` in the name). Applied unmerged, so it is safe on FP8. Bypass it to render without. |
| `MAGI-2 SM120 Load Cached Cond` | `Magi2SM120LoadCond` | Skips loading a 27B text encoder just to change a seed. Thank yourself later. |
| `MAGI-2 SM120 Two-Stage Sampler` | `Magi2SM120TwoStageSampler` | 8 draft + pixel enlarge + 4 full-size refinement steps. The sane default. |
| `MAGI-2 SM120 Drafts` | `Magi2SM120DraftBoard` | Draws several small drafts, one seed each, and waits. Play them with sound on the node and press **Finish this one**. |
| `MAGI-2 SM120 Finish Draft` | `Magi2SM120FinishDraft` | Redraws the picked draft at full size, with the same sound. |
| `MAGI-2 SM120 Sampler` | `Magi2SM120Sampler` | Classic 16-step single-pass reference (slower, sharper baseline). |

Ready-to-drop workflows:

- `workflows/magi2_sm120_two_stage_720p.json`: 8 small draft steps + 4 full-size steps, no LoRA needed.

There is no turbo workflow on purpose: in our first try at 720p (6 steps), the current work-in-progress turbo LoRA did not look good enough. The LoRA node is there for when better ones arrive.

## Setup

**You need:** Windows 11, an **RTX 5090 (32 GB)**, **64 GB of RAM**, one or two fast NVMe SSDs, [Git](https://git-scm.com) and a recent ComfyUI. Built and run on Python 3.12, PyTorch 2.13 (CUDA 13.2) and the CUDA 13.2 toolkit; nothing else has been tried yet.

1. In `ComfyUI/custom_nodes`:
   ```powershell
   git clone https://github.com/sandpies/ComfyUI-MAGI2-SM120
   ```
   The same pack is on Hugging Face: `git clone https://huggingface.co/sandpies/ComfyUI-MAGI2-SM120`
2. Close ComfyUI and double-click **`setup_magi2.bat`** in the new folder. It shows your drives, asks a few questions (which experts, which folder), tells you what it will do, and then does it: Sand AI's code, the model and the FP8 pack. **No pip packages:** ComfyUI's own Python has everything it needs. Stop it whenever you like; run it again and it goes on from there.
3. Start ComfyUI, open a workflow from `workflows/`, drop your references on the board (or leave it empty for plain text-to-video) and queue. Go make tea. Not coffee: tea takes longer to steep.

### Which experts?

Most of MAGI-2 is its experts: 463 billion of the 482 billion numbers. They do not fit in memory, so every step reads them from the SSD. The setup asks which version you want:

| | Small | Big | NVFP4 |
| --- | --- | --- | --- |
| Whole install | about **218 GB** | about **268 GB** | about **385 GB** |
| Experts | 133 GB, 2.3 bits each | 181 GB, 3.1 bits each | 261 GB |
| 5 s at `896x512`, 12.5 fps, per step | about **13 s** | not measured yet | about **26 s** |
| SSDs | one | one | one or two |

- Small and big are our own packed format: made from the NVFP4 weights, fitted on recorded films and unpacked on the card while it renders.
- Times are from one PC with an RTX 5090 and one fast Gen5 SSD. A slower SSD makes every version slower, NVFP4 the most.
- Kept to 12 GB of card memory, the same PC needs about 14 s a step with small. It has not been tried on a real 12 or 16 GB card yet.
- The compiled kernels are for the 50 series (SM120) only.
- Already have the pack? Run the setup again and choose another version. They can live side by side, and the loader's **experts** list switches between them.

### One SSD or two?

This is for NVFP4 only.

| | 1 SSD | 2 SSDs |
| --- | --- | --- |
| Free space | about **385 GB** | about **270 GB** + **120 GB** |
| Speed | works, about 29% slower per draft step | faster: both load at the same time |
| RAM | `6.75 GiB` less | |

- Two SSDs only help when they are two physical drives. Two letters on the same drive gain nothing; the setup warns you.
- Changed your mind, or bought a new SSD? Run the setup again. Model files already on your PC are copied, not downloaded again. The old ones stay until you delete them.
- The **SSDs** switch on the Model box changes it for one workflow. `auto` follows the setup.

### Which folder goes where?

The **Model** box can stay empty: it then uses the folders from the setup. To use another folder, paste the one that holds all of these:

```text
magi2_ckpt/
  base/            the video model (model-00001 ... model-00037), plus the FP8 pack. With small or big: only the FP8 pack and the small files
  experts/small/   or experts/big/: experts_L02 ... experts_L37
  text_encoder/    Qwen3.5-27B
  vae/  turbo_vae/  ear_vae/
  loras/           optional
```

With 2 SSDs, the second folder only needs its own `base/`. The box shows a ✓ or ✕ for every part, so you see at once what is missing.

<details><summary>Setup by hand</summary>

Run these in the pack folder, with ComfyUI's own Python:

```powershell
git clone https://github.com/SandAI-org/MAGI-2
copy paths.example.json paths.json
python download_models.py
python engine/fp8_dense.py --pack
```

Fill in `paths.json` before the download: `checkpoint` is the model folder, `checkpoint_2` the second SSD (or empty).

</details>

## Quick notes & known grief

- **Pick before you pay:** `workflows/magi2_sm120_drafts_720p.json` makes only the small drafts first. Full size is spent on the one you like.
- **Nothing is drawn twice:** drafts and finished full-size steps are kept in `output/magi2_drafts`. If decoding runs out of memory, press Run again and only the decoding is repeated. Delete the folder whenever you want the space back.
- **Cancel works between steps,** and the progress bar counts them.
- **Two-stage vs 16-step:** stills are clean with zero ghosting; expect slightly softer fine detail and audio ~5 dB quieter (audio finishes during the 8 draft steps). Bump `full_steps` to `6` if you want extra bite.
- **Memory hand-over:** a new prompt lets the video model go first; it comes back when sampling starts. The 27B text encoder is read from the SSD layer by layer, so it needs about 5 GB of GPU memory and hardly any RAM.
- **Reader queue (`8 × 8 MiB`):** capped deliberately so Windows keeps responding while streaming `243 GiB` of experts per step. Pushing it to `QD=32` turns your desktop into a museum exhibit.
- **LoRA caveat:** early WIP distill checkpoints can still look rough at `720p` even in runtime FP32 mode. Don't blame the engine first.
- **Compiled GPU code:** the kernels are in `engine/compiled`, built for SM120 cards only. Coming from an older version? FlashInfer, triton, CUTLASS and accelerate are not used by this pack any more.

## License

The model and everything built on it, this pack included, falls under the **MAGI Model Community License Agreement** (see `LICENSE` and `NOTICE`): **non-commercial use only** unless you have a commercial license from Sand AI. This is an unofficial community pack, not made or endorsed by Sand AI.

## Credits

- **Sand AI** — `MAGI-2` (482B MoE joint audio-video model, released under the MAGI Model Community License v1.0 — check license terms before redistributing or commercial use).
- **FlashInfer** & **SystemPanic** — SM120 sparse attention / `b12x` MoE kernels (Apache-2.0; shipped compiled in `engine/compiled`).
- **ELEZIOR** — publicly described the two-stage pixel-enlarge recipe (*MAGI-2 Omega Super Fast*). Implementation here is clean-room.
- **Wan-AI** & **earlab** — `Wan2.2_VAE` and `EAR_VAE`.
- **Alissonerdx** — `MAGI-2-ComfyUI` community quantization / `DISTILL_LORAS.md` research.
