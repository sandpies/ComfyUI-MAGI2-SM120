"""Downloads everything the pack needs. Safe to stop and start again. setup_magi2.bat runs this for you.

    python download_models.py                                                      folders from paths.json
    python download_models.py --dir E:/magi2_ckpt --second-dir none                everything on one SSD
    python download_models.py --dir E:/magi2_ckpt --second-dir D:/magi2_ckpt       split over two SSDs
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine"))
import pack_paths

BASE_REPO = "DAGroup-PKU/RBA-MAGI-2-NVFP4"
SECOND_DRIVE_LAYERS = {3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 32, 35}
META = ["audio_latent_stats.safetensors", "config.json", "configs.json", "configs/magi2.json", "model.safetensors.index.json", "quant_config.json", "model-00001-of-00037.safetensors"]
EXTRAS = ("text_encoder", "vae", "turbo_vae", "ear_vae", "loras")
ONE, FIRST, SECOND = 385, 270, 120  # GB, with the 24 GB FP8 pack


def plan(first: str, second: str) -> list[tuple[str, str]]:
    jobs = [(name, os.path.join(first, "base")) for name in META]
    for layer in range(2, 38):
        root = second if second and layer in SECOND_DRIVE_LAYERS else first
        jobs.append((f"model-{layer:05d}-of-00037.safetensors", os.path.join(root, "base")))
    return jobs


def room(first: str, second: str) -> None:
    need = {first: FIRST, second: SECOND} if second else {first: ONE}
    for root, gb in need.items():
        os.makedirs(root, exist_ok=True)
        have = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs) / 1e9
        free = shutil.disk_usage(root).free / 1e9
        if free + have < gb:
            raise SystemExit(f"{root} needs about {gb - have:.0f} GB more, but only {free:.0f} GB is free there.")


def copy_known(src: str, dst: str) -> None:
    """Take a file that is already on this PC. The old one stays where it is."""
    if os.path.isfile(dst) or not os.path.isfile(src):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"Copying {src}")
    shutil.copyfile(src, dst + ".part")
    os.replace(dst + ".part", dst)


def reuse(folders: list[str], first: str, jobs: list[tuple[str, str]]) -> None:
    for old in folders:
        for name, base in [*jobs, ("non_exp_fp8.bin", os.path.join(first, "base")), ("non_exp_fp8.json", os.path.join(first, "base"))]:
            copy_known(os.path.join(old, "base", name), os.path.join(base, name))
        if os.path.normcase(os.path.normpath(old)) == os.path.normcase(os.path.normpath(first)):
            continue
        for part in EXTRAS:
            for folder, dirs, files in os.walk(os.path.join(old, part)):
                dirs[:] = [d for d in dirs if d != ".cache"]
                for name in files:
                    src = os.path.join(folder, name)
                    copy_known(src, os.path.join(first, os.path.relpath(src, old)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=pack_paths.CHECKPOINT)
    ap.add_argument("--second-dir", default=pack_paths.CHECKPOINT_2, help='a folder on a second SSD, or "none"')
    ap.add_argument("--copy-from", default="", help="folders that already hold model files, separated by ;")
    ap.add_argument("--turbo-lora", action="store_true", help="also fetch Alissonerdx's DMD2 LoRA")
    args = ap.parse_args()
    first, second = args.dir, "" if args.second_dir.strip().lower() == "none" else args.second_dir
    from huggingface_hub import hf_hub_download, snapshot_download

    room(first, second)
    jobs = plan(first, second)
    reuse([p.strip() for p in args.copy_from.split(";") if p.strip()], first, jobs)
    at = lambda name: os.path.join(first, name)
    snapshot_download("sand-ai/MAGI-2-TurboVAED", local_dir=at("turbo_vae"))
    hf_hub_download("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", local_dir=at("vae"))
    hf_hub_download("earlab/EAR_VAE", "pretrained_weight/ear_vae_44k.pyt", local_dir=at("ear_vae"))
    if args.turbo_lora:
        hf_hub_download("Alissonerdx/MAGI-2-ComfyUI", "loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors", local_dir=first)
    snapshot_download("Qwen/Qwen3.5-27B", local_dir=at("text_encoder"))
    for name, folder in jobs:
        hf_hub_download(BASE_REPO, name, local_dir=folder)
    print("All files are in place.")


if __name__ == "__main__":
    main()
