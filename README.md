# MAGI-2 Tied Experts for ComfyUI

Video with sound from **MAGI-2** (482 billion weights) on one **RTX 30, 40 or 50 card**, in ComfyUI on Windows or Linux. The model is far too big for any graphics card, so most of it is read from your SSD in every step. This pack makes that part small and fast.

- **Tied Experts:** our own packed format for the largest part of the model, 133 GB to read per step instead of 261 GB
- **Text to video**, or up to 50 pictures, 10 videos and 10 sounds as references
- **Swap the people in a video:** same dance, camera and cuts, with your own characters, see [how](#swap-the-people-in-a-video)
- **Drafts:** look at several small versions with sound, finish only the one you like
- **No pip packages:** ComfyUI's own Python has everything

**[Install](#install)** · [Speed](#speed) · [Which cards?](#which-cards) · [Which experts?](#which-experts) · [Workflows](#workflows) · [Swap people](#swap-the-people-in-a-video) · [Good to know](#good-to-know)

Non-commercial use only, see [License](#license).

## New on January 2, 2027

**Videos and references**

- **Swap the people in a video** with three lines, a sheet for each new person and your video, see [how](#swap-the-people-in-a-video)
- **Long reference videos cost less:** every picture and video on the board has its own size. New and still experimental: `trim_videos` leaves out the parts of a reference video that do not change, such as sky or sand, and keeps what moves in its right place. Start with `drop 70%`
- **Character sheets cost less:** `sheet_background` can leave the empty black of a sheet out of the film model, and large sheets no longer run out of memory in the text encoder
- **Enhance** writes out both hands and joins the steps, so the film has fewer extra arms and sudden cuts. With a video it writes the short swap prompt instead

**Faster, and you see what happens**

- **Live preview:** **MAGI-2 Live Preview** shows the film after every step, as a small moving picture, with the time of each step. For a sharp picture put [taew2_2.safetensors](https://huggingface.co/lightx2v/Autoencoders/resolve/main/taew2_2.safetensors) (23 MB) into `ComfyUI/models/vae_approx`. Without it you get rough colors.
- **Several films in one go:** up to 4 small films share the reading from the SSD: 7.7 s a step for each film instead of 11.0 s, see [several films](#several-films-in-one-go)
- **720p in less time:** the [second pass](#second-pass) draws the film small, sizes it up in latents and finishes it at 720p. 5 seconds at 25 fps take **5 min 17 s** instead of 7 min 26 s
- **Long films at 720p:** the second pass works in chunks that overlap, and every frame keeps the brightness and color of the small film

**Cleaner pictures**

- **Even movement at 25 fps:** MAGI-2 learned a stutter from its training films, such as one picture a second that comes twice. `even_motion` on the **Sampler** takes it out, see [Good to know](#good-to-know)
- **No turbo LoRA in the second pass:** it burns skin and textures there. `second_pass` on the LoRA node turns a LoRA on for it, good for one that brings a style or a person
- **Black stays black:** the upscaler could draw glittering patches into a completely black picture. These are now caught

**For experts**

- **LoRA node:** `skip_layers` and `from_step`. The DMD2 turbo LoRAs now leave layers 0 and 1 alone by themselves (`auto`), where they spoiled the picture. `none` works as before
- **LoRA for the first steps only:** `to_step` on the LoRA node. For example 6 with 8 steps in the Sampler: the last two steps run without the LoRA
- **Decoding:** the full Wan 2.2 decoder needs half the memory, and goes on in smaller tiles when the card is full
- **`step_plan`, 8 steps (draft):** a quicker look at a scene without a LoRA. Not for the real film

<details><summary>New on January 1</summary>

- **Small and big made anew** from the original weights: closer to them, same size and speed
- **Mini experts:** 94 GB to read per step instead of 133 GB, see [Which experts?](#which-experts)
- **Faster without turbo:** `more_skips` computes 10 of 16 steps
- **Films up to 30 seconds** in one go, even at `1280x720` and 25 fps, see [the times](#long-films)
- **Too big for the card?** The film goes through it in slices instead of running out of memory
- **32 GB of RAM** is enough with small
- **Text encoder in three sizes:** 56, 31 or 18 GB
- **Enhance** turns a short idea into a full caption with a language model on your own PC
- **No more typed paths:** every folder is a list of what is on your PC, with a Browse button
- **Fixed:** strips of broken color in films with a reference and a LoRA, and a reference picture flashing up as the first frame

</details>

## Speed

5 seconds with sound, seconds per step:

| Experts | `896x512`, 12.5 fps | `1280x720`, 12.5 fps | `1280x720`, 25 fps |
| --- | --- | --- | --- |
| **Small (133 GB)** | **13.4 s** | **18.2 s** | **34.5 s** |
| Previous version, NVFP4 (261 GB) | 26.4 s | not measured | 39.5 s |

All steps of a whole film with small, without loading and decoding:

| | 16 steps | 6 steps, turbo LoRA |
| --- | --- | --- |
| `896x512`, 12.5 fps | 4 min 7 s | 1 min 55 s |
| `1280x720`, 25 fps | 5 min 1 s, with `more_skips` | 4 min 51 s |

Measured on one PC with one scene: RTX 5090 held at 450 W, one fast Gen5 SSD. The slower your SSD, the more small and mini help. Mini was only timed in one long film, see below. NVFP4 files got faster in this version too: 33.8 s a step at `1280x720`, 25 fps.

### Second pass

For `1280x720` without a LoRA:

1. [Download `wan2.2_latent_upscaler_v4_mamad8.safetensors`](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler/resolve/main/wan2.2_latent_upscaler_v4_mamad8.safetensors) (234 MB, by [Mamad8](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler))
2. Put it into `ComfyUI/models/latent_upscale_models`
3. Open `magi2_second_pass_720p.json`

`1280x720` or `720x1280` at 25 fps with small experts, 16 steps of which 10 are computed, then 3 steps at full size:

| Film | Chunks | Small film | Second pass | **Whole film** |
| --- | --- | --- | --- | --- |
| 5 s | 1 | not noted | not noted | **5 min 17 s** |
| 10 s, one single take | 2 | 5 min 24 s | 3 min 27 s | **10 min 15 s** |
| 12 s, one single take | 2 | 7 min 32 s | 4 min 52 s | **14 min 13 s** |
| 15 s, six shots | 3 | 9 min 48 s | 5 min 58 s | not timed in one run |

The whole film includes loading and decoding. 5 seconds with all steps at 720p took 7 min 26 s. One film each, on the same PC as above. The 5-second film was timed before `match_colors`, which adds a few seconds. A film turns out a little different from one drawn at 720p.

**Longer films are finished in chunks** of about 5 seconds that overlap. They take every step together and are blended after each one.

All of it is set on the **Latent Upscaler** node:

| Setting | Default | What it does |
| --- | --- | --- |
| `second_steps` | 3 | steps at full size |
| `denoise` | 0.30 | how much is drawn again: 0.20 goes with 2 steps, 0.30 with 3 |
| `first_pass_size` | 0.70 | size of the first pass, compared with 720p |
| `chunking` | on | off: the whole film at once |
| `chunk_seconds` | 5.5 | about how long a chunk is |
| `overlap_seconds` | 0.8 | how much two chunks share |
| `match_colors` | on | every frame keeps the brightness and color of the small film, so chunks do not drift apart: in the 15-second film, 0.2 within a shot instead of 6.6 (of 255) |
| `auto_denoise` | off | on: `denoise` follows the number of steps (2: 0.20, 3: 0.30, 4: 0.35). On in the example workflow |

### Several films in one go

Put several prompts, or several seeds, into ComfyUI's **Create List** node and connect it to `cond` or `seed` of the Sampler. `magi2_several_films.json` is set up like this with two prompts.

Films of the same size and length are then drawn together, up to 4 at a time: each part of the model is read from the SSD once for all of them. Every film comes out exactly as if it were drawn alone. Second passes and decoding follow film by film. What does not fit on the card together is split into smaller groups by itself.

Measured on an RTX 5090 with 64 GB RAM, small film of a 720p video (896x512, 5 s, 12.5 fps, `small`), a step once the card is warmed up:

| Drawn together | A step | For each film |
|---|---:|---:|
| 1 film | 11.0 s | 11.0 s |
| 2 films | 16.1 s | 8.1 s |
| 4 films | 30.9 s | 7.7 s |

Step skipping by threshold (`more_skips` off and `fbc_v_thresh` above 0) draws every film by itself.

### Long films

Each row is one film with sound, made in one go on the same RTX 5090 with 64 GB of RAM:

| Film | Experts | Steps | Each step | All steps |
| --- | --- | --- | --- | --- |
| **30 s, `1280x720`, 25 fps** | small | 6, turbo LoRA | 413 s | 43 min 25 s |
| 30 s, `896x512`, 12.5 fps | small | 16, 10 of them computed | 53 s | 9 min 15 s |
| 15 s, `896x512`, 25 fps | mini | 16, 10 of them computed | 58 s | 9 min 41 s |

Loading and decoding come on top; the first step takes longer than the others. The turbo LoRA cost the 30-second `1280x720` film quality: a person showed up twice for a moment. That size has not been run without turbo. The 30-second films used the first small, which reads as much as the new one.

**A film too big for the card goes through it in slices.** The rest waits in RAM (30 GB for the first film above), and the pack switches to this by itself. The result is the same: one step of a 10-second `896x512` film gave identical numbers both ways. In slices it took 11 GB on the card and 24 s instead of 16 s. If a film is too big even for that, the node stops before the first step and says how much memory it needs. Long films have not been run on smaller cards.

## You need

- Windows 11 or Linux, and a recent ComfyUI (tested with Python 3.12 and PyTorch 2.13 on Windows, Python 3.11 and PyTorch 2.16 on Ubuntu 22.04). Windows 10 is untested
- An RTX 30, 40 or 50 card with 12 GB or more, see [Which cards?](#which-cards)
- 64 GB of RAM, or 32 GB with small. We tested 32 GB by locking RAM on a bigger PC until 24 GB was free: 5 seconds at `1280x720` and 25 fps went through, with 10 GB to spare
- A fast NVMe SSD with about 218 GB free
- [Git](https://git-scm.com)

## Which cards?

| Cards | Mini, small and big | NVFP4 | What we ran |
| --- | --- | --- | --- |
| RTX 50 | yes | yes | Whole films on an RTX 5090 |
| RTX 40 | **yes, new** | no | Single steps on an NVIDIA L4, same chip generation |
| RTX 30 | **yes, new** | no | Single steps on an NVIDIA A40, same chip generation |

The RTX 30 and 40 series are new here: the tests were single steps on rented Linux machines, not whole films on a Windows PC. Please [tell us](https://github.com/sandpies/ComfyUI-MAGI2-Tied-Experts/issues) how it runs on yours.

| Memory on the card | What fits (5 seconds) |
| --- | --- |
| 12 GB | up to `1280x720` at 12.5 fps, very tight |
| 16 GB | up to `1280x720` at 25 fps, tight |
| 24 GB and more | up to `1280x720` at 25 fps |

12, 16 and 24 GB were tested by limiting an RTX 5090, one step each, not on real cards of that size.

## Install

1. In `ComfyUI/custom_nodes`:
   ```powershell
   git clone https://github.com/sandpies/ComfyUI-MAGI2-Tied-Experts
   ```
2. Close ComfyUI and double-click **`setup_magi2.bat`** in the new folder. It asks which experts and which folder, then downloads everything. You can stop it and run it again; it goes on where it was.
   **On Linux:** run `bash setup_magi2.sh` in the new folder instead. It finds ComfyUI's own Python and asks the same questions; for the folder it wants a full path like `/home/you/magi2_ckpt`. If it finds the wrong Python: `PY=/path/to/python bash setup_magi2.sh`.
3. Start ComfyUI, open a workflow from the pack's `workflows` folder and queue.

**Updating?** Run `git pull` in the pack folder you have and restart ComfyUI. The files you have keep working. To get the new small, mini or big, run the setup again.

**Linux is new.** We ran the whole install and whole films in ComfyUI on one rented machine (Ubuntu 22.04, RTX PRO 6000 with 96 GB, 1.5 TB of RAM). Home PCs with Linux and WSL are untested. Mini was checked with 2 of its 36 layers on an NVIDIA A40: the same result as on Windows, but no whole film yet.

**Why so many files?** The model is one file per layer, so each step can read just the parts it needs from your SSD. The setup puts them where they belong; there is nothing to sort by hand.

## Which experts?

Mini, small and big are the Tied Experts. They are on [Hugging Face](https://huggingface.co/sandpies/ComfyUI-MAGI2-Tied-Experts), and the setup downloads the one you choose.

| | Mini | Small | Big | NVFP4 |
| --- | --- | --- | --- | --- |
| Whole install | 280 GB | **218 GB** | 268 GB | 385 GB |
| Read per step | **94 GB** | 133 GB | 181 GB | 261 GB |
| Bits per weight | 1.1 and 2.3 | 2.3 | 3.1 | 4.5 |

**Start with small.** Take **mini** if your SSD is slow and has room to spare: it reads less but takes *more* space than small. It keeps every expert twice, rough and good. Each step reads the good copy only of the experts that did the most in the step before, and the rough copy of all others. The first step reads every good copy. Mini is new: one 15-second film has been made with it, and it has not been compared side by side with small yet.

**Big** should stay closest to the original, but the new one was only checked on two layers: no film and no speed test yet. All three are now made from the original BF16 weights, no longer from the NVFP4 files, and give more bits to the experts that do more. In our tests on three layers the new small was closer to the original than the old one in every score, at the same size and speed. **You have small or big already?** They keep working. Update the pack and run the setup again to replace them with the new ones. The same prompt and seed give a different take with each of them. They can be installed side by side; the **experts** list on the loader switches between them.

## Workflows

| File | What it does |
| --- | --- |
| `magi2_one_pass.json` | **Start here.** All steps at full size: 540p, 12.5 fps, 16 steps of which 10 are computed |
| `magi2_second_pass_720p.json` | 720p at 25 fps in less time, with the **Latent Upscaler** node wired in. Needs one more file, see [the second pass](#second-pass) |
| `magi2_several_films.json` | Two prompts in one go, each saved as its own 720p video, see [several films](#several-films-in-one-go) |
| `magi2_drafts_720p.json` | For trying out ideas: several small drafts, you pick one and only that is finished at 720p. Faster, but softer than one pass, with quieter sound |

The turbo LoRA is not included. To use it, put the **LoRA** node between **Loader** and **Sampler** in the first workflow and set `strength` 0.60, `skip_layers` 0,1,38,39 and `to_step` 6, with 8 steps and `more_skips` off in the Sampler. At full strength with 6 steps it is faster, but it can draw a third arm.

## Nodes

| Node | What it does |
| --- | --- |
| **Loader** | Finds the model and marks what is missing with a ✕ |
| **Omni Prompt + References** | Your prompt, with a board for pictures, videos and sounds. Each picture and video has its own size: smaller makes every step faster, with fewer details. `trim_videos` leaves out what a reference video does not show anew (still sky, sand, walls) and keeps what moves, in its place |
| **Encode Prompt/Ref (wired)** | The same, for pictures that come from other nodes |
| **Load Cached Cond** | Uses an encoded prompt again |
| **LoRA** | Adds a LoRA from `ComfyUI/models/loras` (with `magi` in its name) |
| **MAGI-2 Live Preview** | Shows the film while it is drawn. Put it between the model (or the LoRA) and the sampler; it changes nothing in the film |
| **Latent Upscaler (2nd pass)** | Wire it into the Sampler: the film is drawn small, sized up in latents, then its last steps are drawn again at 720p. Steps, denoise, first pass size, chunking and color matching are on the node. Needs a file in `ComfyUI/models/latent_upscale_models` (see [the second pass](#second-pass)) |
| **Two-Stage Sampler** | Small steps first, then full size. Kept for older workflows; use **Sampler** for new films |
| **Drafts** and **Finish Draft** | Draw several, finish one |
| **Sampler** | All steps at full size. `more_skips` (on) makes films without turbo faster: 10 of 16 steps are computed, the others take over the result of the step before. Off works as in earlier versions |

### Swap the people in a video

Three lines are enough, and **Enhance** can write them from a rough idea. On **Omni Prompt + References**, add a sheet for each new person as `Character`, then the video as `Motion`. The numbers follow the order on the board:

```text
The same video as ref_3, with the same dance, camera moves, cuts and beach.
ref_1 replaces the dancer with long dark hair, in her cream hoodie and pink shorts.
ref_2 replaces the dancer with short light hair, in her white shirt, black tie and black skirt.
```

- Say who is replaced by what you can see (hair, clothes), and name the new clothes
- Choose the `aspect_ratio` of your video on the **Sampler**, and 25 fps for a dance
- Set the video to `0.3 MP` and `trim_videos` to `drop 70%`. With 16 steps and `more_skips`, 15 seconds of `832x624` at 25 fps took 16 minutes on an RTX 5090, without loading and decoding
- MAGI-2 makes its own version of the music. For the real song, put the video's own sound back on the finished film

Only use videos and pictures of people who agreed to it.

### Optional prompt enhancement

On **Omni Prompt + References**, click **Enhance** to preview an editable MAGI-2 caption. **Use prompt** applies it. **Undo** restores the original until you edit it. Queueing never calls the writer. Paste a SandAI T2V or I2V caption JSON object to use **Format JSON** offline.

The **Writer** line on the node shows which language model does it. Leave it on *Whatever is running on this PC*, or choose basalt, LM Studio, Unsloth Studio, llama.cpp, Ollama, KoboldCpp, text-generation-webui, Jan, vLLM, an online one (OpenAI, Gemini, Claude, Grok, OpenRouter), or type your own address. Tested with basalt; the online ones have not been tried with a real key yet, so [tell us](https://github.com/sandpies/ComfyUI-MAGI2-Tied-Experts/issues) if one fails. The cog holds the address, the API key and a test. With an online writer your text is sent to that service; with one on this PC nothing leaves it. A writer on this PC takes turns with MAGI-2 on the graphics card: Enhance waits for a running render, and the writer is asked to unload before the next one. The writer receives the brief, timing, aspect ratio and reference roles, notes and sound settings. Media stays on the board.

With references the caption comes as plain sections (CINEMATOGRAPHY, SCENE, PERFORMANCE, SOUND), without them in MAGI-2's own layout with # headings: leave those in.

With a video as `Motion` or `Reference`, **Enhance** writes a few short lines instead: what stays as in the video, who replaces whom, and what changes. It cannot see the video, so say who is replaced by hair or clothes.

The writer uses a single directly connected sampler when available and defaults to 5 seconds and 16:9. Start with `30s` to specify a duration up to 30 seconds. This sets the caption's timeline only, not the sampler.

## Good to know

- **`even_motion` (off by default):** for films drawn at 25 fps. Repeated pictures go, and NVIDIA's frame generation draws new ones where the movement jumps. The film keeps its length but can come out at 30 fps, so connect the Sampler's `fps` to your save node. It adds 3 to 9 seconds for films of 5 to 15 seconds on an RTX 5090. Needs an RTX card and the `nvvfx` package from the Nvidia RTX nodes. Films without repeated pictures, films at 12.5 fps and films from the Refiner stay as they are
- **Drafts** are finished in 4 steps at full size, so the film is softer than one pass, its sound is quieter, and fast movement can smear. `full_steps` 6 gives more detail.
- **Text encoder:** the setup offers the original (56 GB), FP8 (31 GB) and 4-bit (18 GB). You can have several; **Text encoder** at the top of the prompt node shows which ones you have and switches. The same prompt and seed give a slightly different take with each.
- **Long films:** up to 30 seconds in one go, see [the times](#long-films). Smaller cards: try 12.5 fps or `896x512` first.
- **A reference picture with the same shape as the film** (a 3:4 photo for a 3:4 film) used to show up as its first frame. The pack now places it on another canvas by itself.
- **Nothing is drawn twice:** drafts and finished steps stay in `output/magi2_drafts`. Delete that folder to get the space back.
- **Cancel** works within a step.

<details><summary>Folders, two SSDs, setup by hand</summary>

**Folders.** An empty **Model** box uses the folders from the setup. Another folder must hold:

```text
magi2_ckpt/
  base/            the FP8 pack and small files (NVFP4: also model-00001 ... model-00037)
  experts/small/   or experts/mini/, experts/big/: experts_L02 ... experts_L37
  text_encoder/    Qwen3.5-27B; text_encoder_fp8/ or text_encoder_4bit/ for the smaller ones
  vae/  turbo_vae/  ear_vae/
  loras/           optional
```

**Two SSDs** are for NVFP4 only: about 270 GB on one and 120 GB on the other. They must be two physical drives.

**By hand,** in the pack folder, with ComfyUI's own Python:

```powershell
git clone https://github.com/SandAI-org/MAGI-2
copy paths.example.json paths.json
python download_models.py --experts small
```

Set `checkpoint` in `paths.json` to your model folder first.

</details>

## License

The model and everything built on it, this pack included, is under the **MAGI Model Community License Agreement** (`LICENSE`, `NOTICE`): **non-commercial use only**, unless Sand AI gives you a commercial license. Unofficial: not made or endorsed by Sand AI.

## Credits

- **Sand AI:** MAGI-2
- **DAGroup-PKU:** the NVFP4 weights, and the base files next to our experts
- **FlashInfer** and **SystemPanic:** attention and expert kernels (Apache-2.0), shipped compiled
- **Mamad8:** the [Wan 2.2 latent upscaler v4](https://huggingface.co/Mamad8/Wan2.2-Latent-Upscaler) (Apache-2.0) that the second pass runs on. You download the file yourself; the code that runs it here is ours
- **ELEZIOR:** the publicly described two-stage recipe; our code is our own
- **Wan-AI** and **earlab:** Wan2.2 VAE and EAR VAE
- **Alissonerdx:** MAGI-2 quantization and LoRA research
