"""Downloads everything the pack needs. Safe to stop and start again. The setup (setup_magi2.bat, on Linux setup_magi2.sh) runs this for you.

    python download_models.py                                                      folders from paths.json
    python download_models.py --dir E:/magi2_ckpt --second-dir none                everything on one SSD
    python download_models.py --dir E:/magi2_ckpt --second-dir D:/magi2_ckpt       split over two SSDs
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine"))
import pack_paths

BASE_REPO = "DAGroup-PKU/RBA-MAGI-2-NVFP4"
SECOND_DRIVE_LAYERS = {3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 32, 35}
META = ["audio_latent_stats.safetensors", "config.json", "configs.json", "configs/magi2.json", "model.safetensors.index.json", "quant_config.json", "model-00001-of-00037.safetensors"]
EXTRAS = ("text_encoder", "text_encoder_fp8", "text_encoder_4bit", "vae", "turbo_vae", "ear_vae", "loras")
ONE, FIRST, SECOND = 385, 270, 120  # GB, with the 24 GB FP8 pack
MAIN = "model-00001-of-00037.safetensors"  # everything but the experts, 37 GB. With packed experts only the FP8 pack made from it stays.
PACKED_REPO = "sandpies/ComfyUI-MAGI2-Tied-Experts"
PACKED = {"small": ("tied_experts_v2/small", 218), "mini": ("tied_experts_v2/mini", 280), "big": ("tied_experts_v2/big", 268)}  # name in <folder>/experts -> (folder in the repo, GB for everything)


# --text-encoder -> (folder, repo, its weights if they are one file, GB less than the original)
ENCODERS = {"original": ("text_encoder", "Qwen/Qwen3.5-27B", "", 0), "fp8": ("text_encoder_fp8", "Qwen/Qwen3.5-27B-FP8", "", 25),
            "4bit": ("text_encoder_4bit", "Alissonerdx/MAGI-2-ComfyUI", "qwen3.5_27b_w4a8_int.safetensors", 37)}


def packed_plan(first: str, size: str) -> list[tuple[str, str]]:
    files = [f"experts_L{n:02d}.safetensors" for n in range(2, 38)]
    if size == "mini":  # every expert twice: a rough copy, and a good one in its own folder
        files = ["paired.json", *files, *(f"good/{n}" for n in files)]
    return [(n, os.path.join(first, "experts", size)) for n in files]


def plan(first: str, second: str) -> list[tuple[str, str]]:
    jobs = [(name, os.path.join(first, "base")) for name in META]
    for layer in range(2, 38):
        root = second if second and layer in SECOND_DRIVE_LAYERS else first
        jobs.append((f"model-{layer:05d}-of-00037.safetensors", os.path.join(root, "base")))
    return jobs


def room(first: str, second: str, experts: str = "nvfp4", linked: float = 0) -> None:
    """linked: GB in the first folder's drive that found files save."""
    need = {first: PACKED[experts][1]} if experts in PACKED else {first: FIRST, second: SECOND} if second else {first: ONE}
    for root, gb in need.items():
        os.makedirs(root, exist_ok=True)
        have = (linked if root == first else 0) + sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs) / 1e9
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


def comfy_folders() -> list[str]:
    """Where this ComfyUI keeps its models: its own folder and what extra_model_paths.yaml names."""
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    found = [os.path.join(root, "models")]
    try:
        import yaml

        with open(os.path.join(root, "extra_model_paths.yaml"), encoding="utf-8") as f:
            for part in (yaml.safe_load(f) or {}).values():
                base = os.path.join(root, os.path.expandvars(os.path.expanduser(str(part.get("base_path", "")))))
                found += [os.path.join(base, line.strip()) for kind, lines in part.items() if kind not in ("base_path", "is_default") for line in str(lines).splitlines() if line.strip()]
    except (OSError, ImportError, AttributeError, ValueError):
        pass
    except Exception as e:  # a broken yaml file: the setup goes on without it
        print(f"extra_model_paths.yaml could not be read ({type(e).__name__}).")
    return [f for f in dict.fromkeys(map(os.path.normpath, found)) if os.path.isdir(f)]


def find_files(folders: list[str]) -> dict[tuple[str, int], str]:
    """(name, size) -> path of the large files in these folders."""
    found = {}
    for top in folders:
        for folder, _, files in os.walk(top):
            for name in files:
                path = os.path.join(folder, name)
                try:
                    size = os.path.getsize(path)
                except OSError:
                    continue
                if size > 50_000_000:
                    found.setdefault((name, size), path)
    return found


def saved(first: str, found: dict) -> float:
    """GB that need no room: files the setup would fetch, found on the drive of the first folder."""
    big = [("Wan2.2_VAE.pth", 2818839170)] + [k for k in found if k[0].startswith("model.safetensors-") and k[0].endswith("-of-00011.safetensors")]
    big = [k for k in big if k[0].endswith(".pth") or k[1] > 4e9]  # the original's parts; the FP8 ones are smaller
    here = lambda p: os.path.splitdrive(os.path.abspath(p))[0].lower()
    return sum(size for name, size in set(big) if (name, size) in found and os.name == "nt" and here(found[name, size]) == here(first) and not os.path.exists(os.path.join(first, "vae" if name.endswith(".pth") else "text_encoder", name))) / 1e9


def take_found(repo: str, dest: str, found: dict, only: str = "") -> None:
    """Files of this repo that are already on the PC. On the same drive they take no extra room. The download that
    follows compares their checksums and fetches a file anew if it is another one; the one found is never changed."""
    from huggingface_hub import HfApi

    if not found:
        return
    for item in HfApi().model_info(repo, files_metadata=True).siblings:
        name, size, dst = item.rfilename, item.size, os.path.join(dest, item.rfilename)
        src = found.get((os.path.basename(name), size))
        if (only and name != only) or not src or os.path.exists(dst) or os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(dst)):
            continue
        print(f"Already on this PC: {src}")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:  # another drive
            copy_known(src, dst)


def first_version(path: str) -> bool:
    """An expert file from before 2027: one step size for all experts. It still works, but the new ones of the same size are closer to the original."""
    with open(path, "rb") as f:
        return b"canonical codes up to 12 bits\"" in f.read(1 << 20)


def fetch_packed(name: str, folder: str, size: str) -> None:
    """One file of our experts. A stopped download goes on where it was. A file of the first version is replaced."""
    from huggingface_hub import hf_hub_download

    if os.path.isfile(os.path.join(folder, name)) and (name.endswith(".json") or not first_version(os.path.join(folder, name))):
        return
    tmp = os.path.join(folder, ".part")
    got = hf_hub_download(PACKED_REPO, f"{PACKED[size][0]}/{name}", local_dir=tmp)
    os.makedirs(os.path.dirname(os.path.join(folder, name)), exist_ok=True)
    os.replace(got, os.path.join(folder, name))


def fp8_pack(first: str) -> None:
    """Makes the FP8 pack. The 37 GB file it is made from goes again, but only if it was downloaded here for this."""
    base = os.path.join(first, "base")
    if all(os.path.isfile(os.path.join(base, f"non_exp_fp8.{x}")) for x in ("bin", "json")):
        return
    from huggingface_hub import hf_hub_download

    here = os.path.join(base, MAIN)
    ours = not os.path.isfile(here)
    src = here if not ours else hf_hub_download(BASE_REPO, MAIN, local_dir=os.path.join(first, ".for_fp8"))
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine", "fp8_dense.py"), "--pack", "--src", src, "--out-dir", base], check=True)
    if ours:
        shutil.rmtree(os.path.join(first, ".for_fp8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=pack_paths.CHECKPOINT)
    ap.add_argument("--second-dir", default=pack_paths.CHECKPOINT_2, help='a folder on a second SSD, or "none"')
    ap.add_argument("--copy-from", default="", help="folders that already hold model files, separated by ;")
    ap.add_argument("--turbo-lora", action="store_true", help="also fetch Alissonerdx's DMD2 LoRA")
    ap.add_argument("--experts", default="nvfp4", choices=["nvfp4", *PACKED], help="small, mini or big: our packed experts, one SSD, far less to read")
    ap.add_argument("--text-encoder", default="original", choices=list(ENCODERS), help="original 56 GB, fp8 31 GB (both Qwen's own), 4bit 18 GB (Alissonerdx's for ComfyUI)")
    args = ap.parse_args()
    first, second = args.dir, "" if args.second_dir.strip().lower() == "none" else args.second_dir
    from huggingface_hub import hf_hub_download, snapshot_download

    packed = args.experts in PACKED
    second = "" if packed else second
    found = find_files(comfy_folders())
    room(first, second, args.experts, saved(first, found) + ENCODERS[args.text_encoder][3])
    jobs = [(n, d) for n, d in plan(first, "") if n in META and n != MAIN] if packed else plan(first, second)
    reuse([p.strip() for p in args.copy_from.split(";") if p.strip()], first, jobs)
    at = lambda name: os.path.join(first, name)
    take_found("sand-ai/MAGI-2-TurboVAED", at("turbo_vae"), found)
    take_found("Wan-AI/Wan2.2-TI2V-5B", at("vae"), found, "Wan2.2_VAE.pth")
    take_found("earlab/EAR_VAE", at("ear_vae"), found, "pretrained_weight/ear_vae_44k.pyt")
    folder, repo, one, _ = ENCODERS[args.text_encoder]
    take_found(repo, at(folder), found, one)
    snapshot_download("sand-ai/MAGI-2-TurboVAED", local_dir=at("turbo_vae"))
    hf_hub_download("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", local_dir=at("vae"))
    hf_hub_download("earlab/EAR_VAE", "pretrained_weight/ear_vae_44k.pyt", local_dir=at("ear_vae"))
    if args.turbo_lora:
        hf_hub_download("Alissonerdx/MAGI-2-ComfyUI", "loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors", local_dir=first)
    if one:  # made for ComfyUI: the weights alone. The small files next to them come from Qwen.
        hf_hub_download(repo, one, local_dir=at(folder))
        snapshot_download("Qwen/Qwen3.5-27B", local_dir=at(folder), allow_patterns=["*.json", "*.jinja", "merges.txt", "LICENSE"], ignore_patterns=["model.safetensors.index.json"])
    else:
        snapshot_download(repo, local_dir=at(folder))
    for name, folder in jobs:
        hf_hub_download(BASE_REPO, name, local_dir=folder)
    if packed:
        fp8_pack(first)
        for name, folder in packed_plan(first, args.experts):
            fetch_packed(name, folder, args.experts)
    print("All files are in place.")


if __name__ == "__main__":
    main()
