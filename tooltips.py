"""Every text a user sees when hovering a node. A field without one is caught by missing()."""
from __future__ import annotations

FIELDS = {
    "engine": "From the Model node, or from the LoRA node behind it.",
    "cond": "From the References & prompt node.",
    # model
    "c_root": "The folder that holds base, text_encoder, vae, turbo_vae and ear_vae. Leave it empty to use paths.json, or ComfyUI/models/magi2 if you have none.",
    "ssds": "1 SSD: the whole model is in the model folder. 2 SSDs: it is split over two, which loads faster. auto: uses the second one when your setup has it.",
    "d_root": "Only with 2 SSDs: the folder on the second one, with its own base folder. Empty = the one from the setup.",
    "drives": "Only for unusual setups: your own list of folders with the model-000xx files, separated by ;  This replaces the two folders above for the video model.",
    "non_exp_fp8": "Uses the smaller FP8 copy of the dense part and saves about 12 GB of RAM. auto: on when you have made it (setup_magi2.bat does it). With 64 GB of RAM, keep it on.",
    "keep_frac": "How much of the picture each part looks at, from the second step on. 0.15 = the closest 15%. Higher is slower and may be more exact.",
    "first_step_keep": "The same for the first step only, where the layout is decided. 0 = use dense_first_n instead.",
    "dense_first_n": "This many first steps look at everything. Very slow at 720p. The first step follows first_step_keep unless that is 0.",
    "chunk": "Pieces the dense layers work in. Lower it if you run out of GPU memory; the picture stays the same.",
    "moe_chunk": "Pieces the expert layers work in. Lower it if you run out of GPU memory; the picture stays the same.",
    "vram_cache_gib": "How many GB of the model stay on the GPU between steps. Lower it if you run out of GPU memory.",
    "bounce_mib": "Transfer buffer between RAM and GPU, in MB. Leave it at 1280; 0 turns it off and is slower.",
    "lora_path": "Full path to a LoRA file. The LoRA node is easier; use one or the other.",
    "lora_strength": "Strength of the LoRA file above.",
    # LoRA
    "lora": "LoRAs in your model folder's loras folder, and files with 'magi' in the name from ComfyUI/models/loras. Press R after adding one.",
    "strength": "1.0 is what the turbo LoRA was made for. Lower = weaker, 0 = off.",
    "skip_layers": "Layers of the model this LoRA leaves alone. auto: 0 and 1 for the DMD2 turbo LoRAs, where they spoil the picture. none: uses all of it. Or your own, like 0,1,38-39.",
    "from_step": "The LoRA starts at this step. 1 = from the beginning. Later: the model lays out the scene by itself and the LoRA only finishes it.",
    "to_step": "The last step with the LoRA. 0 = until the end. For example 6 of 8: the LoRA sets up the film and the model finishes the last two steps by itself.",
    "second_pass": "On: the LoRA also works in the second pass, good for a LoRA that brings a style or a person. Off: the model finishes the film by itself. Keep it off for a turbo LoRA, it burns skin and textures there.",
    # prompt
    "refs": "Drop pictures, videos and sounds here. They become ref_1, ref_2, ... in this order. Drag a picture to change the order: the names in your prompt follow. The size next to the role is how large a picture or video goes into the film model: smaller makes every step faster and keeps fewer details.",
    "prompt": "What happens in the video. Call your references by name, like: ref_1 walks into ref_2. What each reference is for gets added for you; press Final prompt to see all of it.",
    "text_encoder": "Which Qwen3.5-27B reads your prompt. original: 56 GB on the SSD. FP8: 31 GB. 4-bit: 18 GB. auto takes the best one that is there.",
    "sheet_background": "For character sheets on a black background. leave out: the empty black does not go into the film model, which makes every step a bit faster. Pictures with the role Place or Style always stay whole.",
    "trim_videos": "For reference videos: leaves out what the frame before already shows, like a still sky or sand, and keeps who and what moves, all in its right place. Less to look at in every step, so it is faster, and a video on Full costs about as much as a small one. off: all of it.",
    "text_encoder_dir": "Folder with Qwen3.5-27B. Empty = text_encoder in the model folder.",
    "wan_vae_path": "The Wan2.2_VAE.pth file. Empty = the one in the model folder.",
    "cache_dir": "Where finished prompts are kept, so the same prompt and references never need the text encoder twice. Empty = cond_cache in the model folder. Safe to clear.",
    "ref_image_1": "A picture from another node. It becomes the first reference.",
    "ref_image_2": "A second picture from another node.",
    "ref_image_3": "A third picture from another node.",
    "ref_image_4": "A fourth picture from another node.",
    "ref_video_1": "Path to a video of 2 to 30 seconds. Its sound is used too.",
    "ref_audio_1": "Path to a sound of 2 to 30 seconds.",
    "extra_refs_json": 'More references as a list, for example [{"image_path": "C:/a.png"}, {"video_path": "C:/b.mp4"}].',
    "cache_path": "A saved prompt file (cond_....pt) from the cond_cache folder. Only needed to load one by hand: the prompt node reuses them by itself.",
    # samplers
    "resolution": "720p is 1280 x 720 in 16:9. 540p is quicker and needs less memory. In 16:9 it is 896 x 512.",
    "aspect_ratio": "Shape of the video. 9:16 is upright, for phones.",
    "seconds": "Length of the video. Longer means slower steps. What does not fit on the card goes through it in slices from your RAM; 5 is the usual length.",
    "fps": "Frames per second. 25 is smooth, 12.5 is about twice as light.",
    "seed": "Same seed and same settings = same video. A new seed gives a new take, and the prompt is not read again.",
    "steps": "16 without a LoRA. With the turbo LoRA: 6, or 8 for the sharpest result. Never 4 at 720p: moving edges get ghosts.",
    "fbc_v_thresh": "Skips a step when the picture hardly changed since the last one. Higher skips more: faster, less exact. 0 = never skip; keep 0 with the turbo LoRA.",
    "fbc_a_thresh": "The same limit for the sound. A step is skipped only when picture and sound both hardly changed.",
    "fbc_max_consec": "At most this many steps skipped in a row.",
    "draft_steps": "Steps for the small first version. It decides the movement and makes all of the sound.",
    "draft_scale": "Size of the small first version. 0.6 = 768 x 432 for 720p. Smaller is faster but loses detail in the movement.",
    "full_steps": "Full-size steps that add the detail. 4 is the tested setting, 6 is sharper and slower.",
    "start_t": "How freely the full-size part may redraw the small version. 0.92 is tested. Lower stays closer to it and is softer.",
    "full_shift": "How the full-size steps are spread. Higher spends more of them early, on the big shapes.",
    "hold": "How firmly each full-size step keeps the light and colour of the small version, one number per step. 1 = fully, 0 = free. The last number counts for any further steps.",
    "hold_sigma": "How broad that light and colour is. Higher holds only the overall mood, lower also holds smaller shapes.",
    "draft": "From the Drafts node.",
    "drafts": "How many small versions to make, each with its own seed. They are drawn one after the other and kept, so a draft you already have costs nothing.",
    "first_seed": "Seed of the first draft. The next ones count up from it. New seeds on the board moves on for you.",
    "picked": "The draft that goes on to full size. Press Finish this one on the board; until then nothing else runs.",
    "decoder": "Turns the finished film into pictures. TurboVAED is quick, Wan 2.2 is the full decoder: slower, with more fine detail. Change only this and press Run: the steps are kept, only the decoding is done again.",
    "latent_upscaler": "For the second pass: wire in the MAGI-2 Latent Upscaler node. The film is then drawn small first, sized up in latents and finished at 720p. Nothing wired in, or the node bypassed: everything is drawn at full size.",
    "second_steps": "Steps of the second pass, each at full 720p. 3 is the usual. 2 is faster and changes less.",
    "denoise": "How much of the film the second pass draws again. 0.30 goes with 3 steps, 0.20 with 2. Higher: more new detail, but faces and movement can change.",
    "first_pass_size": "How large the film is drawn first, compared with 720p. 0.70 = 896 x 512. Smaller: faster, but small faces and hands get worse.",
    "chunking": "On: a long film is finished in chunks that overlap. They take every step together and are blended after each one. Faster, and needs less card memory. Short films stay in one piece: with the usual settings, everything under about 8 seconds. Off: always the whole film at once.",
    "chunk_seconds": "About how long one chunk is. All chunks of a film are equally long, so it can come out a little different; the console says how long they are. Shorter: less card memory, but more places where chunks meet, and not always faster, because every chunk reads the experts from the SSD again. Does nothing with chunking off.",
    "overlap_seconds": "How much of the film two neighbouring chunks share. In it, one fades into the other. Longer: a smoother change, but slower. Does nothing with chunking off.",
    "match_colors": "On: every frame of the finished film gets the brightness and color of the same frame in the small film, so they do not drift from chunk to chunk. Decodes the small film too, which takes a little longer. It also works with chunking off.",
    "auto_denoise": "On: the denoise follows the number of steps (1 or 2: 0.20, 3: 0.30, 4: 0.35, then slowly up to 0.50) and the number in denoise is not used. Off: denoise counts.",
    "upscaler": "Files from ComfyUI/models/latent_upscale_models that fit MAGI-2 (made for the Wan 2.2 VAE). Press R after adding one.",
    "step_plan": "8 steps (draft): for trying out a scene. Looks at the film 8 times instead of 10, at fixed moments, about a fifth less time. The film turns out a little different, as with another seed. When a lot rushes past sideways (railings, fences, trees), thin things can turn see-through, and now and then a person gets an extra arm. Leave it Off for the real film. Needs 16 steps and no LoRA; more_skips does nothing then. Off: more_skips decides.",
    "even_motion": "For films drawn at 25 fps: takes out the stutter MAGI-2 picked up from its training films. Pictures that come twice go, and NVIDIA's frame generation draws new ones where the movement jumps. The film keeps its length, but can come out at 30 fps, so wire this node's fps into your Save Video node. Needs an RTX card. Films without the stutter stay as they are.",
    "tiny_vae": "What turns the steps into pictures. auto: the small taew2_2 file if it is in ComfyUI/models/vae_approx, else rough colors. The rough colors need no file.",
    "max_resolution": "The longer side of the preview in pixels.",
    "preview_fps": "Pictures per second in the preview. It always plays at the speed of the film. With rough colors there are at most fps / 4.",
    "refiner": "Makes the finished film larger: 540p becomes 1920 x 1088, in one extra step. 25 fps also adds a picture between every two; in fast scenes these can smear. 12.5 fps leaves them out: best for fights and animation. It redraws fine detail, so small faces can change a little. Switch it on for a film you already made and only this part is run.",
    "out_mp4": "Also save an MP4 straight to this path. Leave it empty: the Save Video node already does it.",
}

NODES = {
    "Magi2SM120OmniEncode": "Your references and your prompt in one place. Up to 50 pictures, 10 videos and 10 sounds.",
    "Magi2SM120Loader": "Points at the MAGI-2 model and shows what it found. The model loads when the video starts, and stays loaded for the next one.",
    "Magi2SM120LatentUpscaler": "The second pass: wire it into latent_upscaler of the Sampler. The film is drawn small, sized up in latents without decoding, then finished at 720p. Bypass it (Ctrl+B) to draw everything at full size.",
    "Magi2SM120LoraLoader": "Adds a LoRA to the model. Put it between Model and the sampler. Bypass it (Ctrl+B) to render without.",
    "Magi2SM120EncodeCond": "Prompt and references for pictures that come from other nodes. For your own files, References & prompt is easier.",
    "Magi2SM120LoadCond": "Loads a saved prompt file by hand. The prompt node already reuses them by itself.",
    "Magi2SM120Sampler": "Makes the video in one full-size pass. Use it with the turbo LoRA (6 to 8 steps), or without one at 16 steps. Several prompts or seeds at once: put them in a Create List node. Films of the same size are then drawn together, which is faster than one after the other.",
    "Magi2SM120TwoStageSampler": "Makes a small version first, then redraws it at full size. The fast way without a LoRA.",
    "Magi2SM120DraftBoard": "Makes several small versions first and waits. You play them, pick one, and only that one is made at full size.",
    "Magi2SM120Preview": "Shows the film while it is drawn: a small moving picture after every step, and the time of each step. Put it between the model (or the LoRA) and the sampler. The film stays the same. Bypass it (Ctrl+B) to go without.",
    "Magi2SM120FinishDraft": "Redraws the draft you picked at full size. The sound is the one you heard in the draft.",
}

OUTPUTS = {
    "latent_upscaler": "Connect to latent_upscaler of the Sampler.",
    "engine": "Connect to the LoRA node or a sampler.",
    "cond": "Connect to the sampler.",
    "draft": "The draft you picked. Connect to Finish Draft.",
    "full_prompt": "The complete prompt that was sent, with the reference lines.",
    "images": "The frames of the video.",
    "audio": "The sound that belongs to it, in stereo.",
    "fps": "Connect to Create Video, so the speed is right.",
    "mp4_path": "Path of the extra MP4, if you asked for one.",
}


def apply(schema):
    """Puts the texts on a node: its own, one on every setting, one on every output."""
    schema.description = NODES.get(schema.node_id, "")
    for field in schema.inputs:
        field.tooltip = FIELDS.get(field.id, field.tooltip)
    for out in schema.outputs:
        out.tooltip = OUTPUTS.get(out.display_name, "")
    return schema


def missing(nodes: list) -> list[str]:
    out = []
    for schema in (n.define_schema() for n in nodes):
        out += [f"{schema.node_id}.{f.id}" for f in schema.inputs if not f.tooltip]
        out += [f"{schema.node_id} -> {o.display_name}" for o in schema.outputs if not o.tooltip]
        out += [] if schema.description else [schema.node_id]
    return out
