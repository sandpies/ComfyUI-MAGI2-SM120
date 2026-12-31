"""Setup assistant: asks where the model goes (1 or 2 SSDs), then does every step. Windows: double-click setup_magi2.bat. Linux: ./setup_magi2.sh

Safe to stop and start again: finished steps are skipped.
    --check     only show what is there and what is missing
    --dry-run   ask everything, then show the steps without doing them
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys

PACK = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PACK, "engine"))
import model_check
import pack_paths

import download_models

MAGI2_URL = "https://github.com/SandAI-org/MAGI-2"
PATHS = os.path.join(PACK, "paths.json")
WINDOWS = os.name == "nt"


def ask(question: str, allowed: tuple[str, ...] = (), default: str = "") -> str:
    while True:
        answer = input(f"{question}{f' [{default}]' if default else ''}: ").strip().strip('"') or default
        if not allowed or answer.lower() in allowed:
            return answer
        print(f"  Please type {' or '.join(allowed)}.")


def mounts() -> list[dict]:
    """Linux: every mounted disk with its free space."""
    found = {}
    with open("/proc/mounts", encoding="utf-8") as f:
        for line in f:
            source, folder = line.split()[:2]
            folder = folder.encode().decode("unicode_escape")
            if (source.startswith("/dev/") or folder == "/") and not source.startswith("/dev/loop") and not folder.startswith(("/boot", "/etc", "/snap", "/usr", "/run")) and os.path.isdir(folder):
                known = found.get(os.stat(folder).st_dev)
                if known is None or len(folder) < len(known["letter"]):
                    found[os.stat(folder).st_dev] = {"letter": folder, "disk": str(os.stat(folder).st_dev), "media": "", "bus": "", "name": source, "free": shutil.disk_usage(folder).free / 1e9}
    return sorted(found.values(), key=lambda d: d["letter"])


def standing(folder: str) -> str:
    """The folder itself, or the nearest one above it that exists."""
    while not os.path.isdir(folder):
        folder = os.path.dirname(folder)
    return folder


def drive_of(folder: str, drives: list[dict]) -> str:
    """The physical drive a folder is on."""
    if not WINDOWS:
        return str(os.stat(standing(folder)).st_dev)
    letter = folder[0].upper()
    return next((d["disk"] for d in drives if d["letter"] == letter and d["disk"]), letter)


def disks() -> list[dict]:
    """Every fixed drive letter with its free space, and which physical drive it sits on."""
    if not WINDOWS:
        return mounts()
    ps = (
        "Get-Partition | ? DriveLetter | % { $d = Get-PhysicalDisk -DeviceNumber $_.DiskNumber -EA SilentlyContinue; "
        "'{0}|{1}|{2}|{3}|{4}' -f $_.DriveLetter,$_.DiskNumber,$d.MediaType,$d.BusType,$d.FriendlyName }"
    )
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=40).stdout
        rows = [line.split("|") for line in out.splitlines() if line.count("|") == 4]
    except (OSError, subprocess.TimeoutExpired):
        rows = []
    rows = rows or [[c, "", "", "", ""] for c in "CDEFGHIJKLMNOPQRSTUVWXYZ" if os.path.isdir(f"{c}:/")]
    found = []
    for letter, number, media, bus, name in rows:
        try:
            free = shutil.disk_usage(f"{letter}:/").free / 1e9
        except OSError:
            continue
        found.append({"letter": letter.upper(), "disk": number, "media": media, "bus": bus, "name": name.strip(), "free": free})
    return sorted(found, key=lambda d: d["letter"])


def show_pc(drives: list[dict]) -> None:
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=20
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        gpu = ""
    print(f"  Graphics card: {gpu or 'no NVIDIA card found'}")
    if gpu and "RTX 50" not in gpu:
        print("    Choose small, mini or big: the NVFP4 experts only run on the RTX 50 series.")
    ram = ctypes.c_ulonglong(0)
    if not WINDOWS:
        import magi2_linuxio

        ram.value = magi2_linuxio.total_ram() // 1024
    if ram.value or ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(ram)):
        gb = ram.value / 1024**2
        print(f"  RAM: {gb:.0f} GB" + ("" if gb >= (63 if WINDOWS else 60) else "\n    With 32 GB, take small and keep other programs closed." if gb >= 30 else "\n    ! 32 GB is the smallest amount we tested."))
    print(f"  Python: {sys.version.split()[0]} ({sys.executable})")
    print("  Drives:")
    for d in drives:
        kind = " ".join(x for x in (d["bus"], d["media"]) if x and x != "Unspecified")
        slow = "   ! too slow for this" if d["media"] == "HDD" or d["bus"] == "USB" else ""
        print(f"    {d['letter']}{':' if WINDOWS else ''}  {d['free']:5.0f} GB free   {d['name']} {f'({kind})' if kind else ''}{slow}")


def ask_linux(question: str, drives: list[dict], need: int, used: str, saved: str) -> str:
    left = [d for d in drives if d["disk"] != used and os.access(d["letter"], os.W_OK)] or drives
    best = max(left, key=lambda d: d["free"], default=None)
    home = os.path.expanduser("~")
    if best and (best["letter"] == "/" or drive_of(home, drives) == best["disk"]):
        best = {**best, "letter": home}
    default = saved or (os.path.join(best["letter"], "magi2_ckpt") if best else "")
    while True:
        folder = os.path.expanduser(ask(f"{question} (about {need} GB; a folder)", default=default))
        if os.path.isabs(folder) and os.access(standing(folder), os.W_OK):
            return os.path.normpath(folder)
        print(f"  That folder cannot be used. It has to start with / and be yours to write in. Example: {home}/magi2_ckpt")


def ask_folder(question: str, drives: list[dict], need: int, used: str = "", saved: str = "") -> str:
    if not WINDOWS:
        return ask_linux(question, drives, need, used, saved)
    left = [d for d in drives if d["letter"] != used and d["media"] != "HDD" and d["bus"] != "USB"]
    if used:
        disk = next((d["disk"] for d in drives if d["letter"] == used), "")
        left = [d for d in left if not disk or d["disk"] != disk] or left
    best = max(left, key=lambda d: d["free"], default=None)
    default = saved or (f"{best['letter']}:/magi2_ckpt" if best else "")
    while True:
        folder = ask(f"{question} (about {need} GB; a drive letter or a folder)", default=default)
        if len(folder.rstrip(":/\\")) == 1:
            folder = f"{folder[0].upper()}:/magi2_ckpt"
        folder = model_check.clean(folder).replace("\\", "/")
        if os.path.isabs(folder) and os.path.isdir(os.path.splitdrive(folder)[0] + "/"):
            return folder
        print("  That drive does not exist. Example: E:/magi2_ckpt")


def choose_experts() -> str:
    print("\nWhich expert weights?")
    print(f"  1 = small: about {download_models.PACKED['small'][1]} GB in all, 133 GB to read in every step. Start with this one")
    print(f"  2 = mini:  about {download_models.PACKED['mini'][1]} GB in all, 94 GB to read in every step: for a slow SSD with room to spare")
    print(f"  3 = big:   about {download_models.PACKED['big'][1]} GB in all, closer to the original")
    print(f"  4 = NVFP4: about {download_models.ONE} GB in all, can be split over two SSDs")
    return {"1": "small", "2": "mini", "3": "big", "4": "nvfp4"}[ask("1, 2, 3 or 4", ("1", "2", "3", "4"), "1")]


def choose_encoder() -> str:
    print("\nWhich text encoder? It reads your prompt once for every new prompt.")
    print("  1 = original: 56 GB")
    print("  2 = FP8:      31 GB, Qwen's own smaller version")
    print("  3 = 4-bit:    18 GB, Alissonerdx's version for ComfyUI")
    return {"1": "original", "2": "fp8", "3": "4bit"}[ask("1, 2 or 3", ("1", "2", "3"), "1")]


def choose(drives: list[dict], experts: str = "nvfp4", less: int = 0) -> tuple[str, str]:  # less: GB saved by a smaller text encoder
    if experts != "nvfp4":
        saved = pack_paths.CHECKPOINT if os.path.isfile(PATHS) else ""
        return ask_folder("Where should it go?", drives, download_models.PACKED[experts][1] - less, saved=saved), ""
    print("\nHow many SSDs should the model use?")
    print(f"  1 = simple: everything in one folder, about {download_models.ONE} GB")
    print(f"  2 = faster loading: about {download_models.FIRST} GB on one and {download_models.SECOND} GB on another")
    saved, saved_2 = (pack_paths.CHECKPOINT, pack_paths.CHECKPOINT_2) if os.path.isfile(PATHS) else ("", "")
    if ask("1 or 2", ("1", "2"), "2" if saved_2 else "1") == "1":
        return ask_folder("Where should it go?", drives, download_models.ONE - less, saved=saved), ""
    first = ask_folder("First SSD", drives, download_models.FIRST - less, saved=saved)
    while True:
        second = ask_folder("Second SSD", drives, download_models.SECOND, used=first[0].upper() if WINDOWS else drive_of(first, drives), saved=saved_2)
        a, b = drive_of(first, drives), drive_of(second, drives)
        if a != b:
            return first, second
        print("  That is the same physical drive as the first one, so nothing would load faster.")
        if ask("  Use only 1 SSD instead? y or n", ("y", "n"), "y").lower() == "y":
            return first, ""


def steps(first: str, second: str, experts: str = "nvfp4", encoder: str = "original") -> tuple[dict, list[tuple[str, list[str]]]]:
    repo = pack_paths.setting("repo")
    settings = {"repo": repo, "checkpoint": first, "checkpoint_2": second}
    py, todo = sys.executable, []
    if not os.path.isfile(os.path.join(pack_paths.MAGI2_REPO, "inference", "pipeline", "pipeline.py")):
        todo.append(("Sand AI's inference code", ["git", "clone", "--depth", "1", MAGI2_URL, pack_paths.MAGI2_REPO]))
    fetch = [py, os.path.join(PACK, "download_models.py"), "--dir", first, "--second-dir", second or "none", "--experts", experts, "--text-encoder", encoder]
    old = [p for p in (pack_paths.CHECKPOINT, pack_paths.CHECKPOINT_2) if p and os.path.isdir(p)]
    fetch += ["--copy-from", ";".join(old)] if old else []
    todo.append(("The model (this is the long one)", fetch))
    base = os.path.join(first, "base")
    if experts == "nvfp4" and not all(os.path.isfile(os.path.join(base, f"non_exp_fp8.{x}")) for x in ("bin", "json")):
        shard = os.path.join(base, "model-00001-of-00037.safetensors")
        pack = [py, os.path.join(PACK, "engine", "fp8_dense.py"), "--pack", "--src", shard, "--out-dir", base]
        todo.append(("FP8 pack (saves 12 GB of RAM)", pack))
    return settings, todo


def show_model(first: str, second: str, experts: str = "") -> bool:
    if not experts and not os.path.isfile(os.path.join(first, "base", "model-00002-of-00037.safetensors")):
        experts = next((n for n in download_models.PACKED if os.path.isdir(os.path.join(first, "experts", n))), "")
    got = model_check.check(first, second, experts=os.path.join(first, "experts", experts) if experts in download_models.PACKED else "")
    print(f"\nModel folder: {got['folder']}" + (f"\nSecond SSD:   {got['second']}" if got["second"] else ""))
    for p in got["parts"]:
        print(f"  [{ {'ok': 'ok', 'missing': 'MISSING', 'optional': 'not yet'}[p['state']] }] {p['name']}: {p['text']}")
    return got["ok"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    print("MAGI-2 setup\n")
    drives = disks()
    show_pc(drives)
    if args.check:
        return 0 if show_model(pack_paths.CHECKPOINT, pack_paths.CHECKPOINT_2) else 1
    experts = choose_experts()
    encoder = choose_encoder()
    first, second = choose(drives, experts, download_models.ENCODERS[encoder][3])
    settings, todo = steps(first, second, experts, encoder)
    print("\nThis will happen:")
    print(f"  0. Save your folders in {PATHS}")
    for i, (title, _) in enumerate(todo, 1):
        print(f"  {i}. {title}")
    print("\nThe model is under Sand AI's license (LICENSE): non-commercial use only.")
    if args.dry_run:
        print(json.dumps(settings, indent=2))
        for _, command in todo:
            print("  " + subprocess.list2cmdline(command))
        return 0
    if ask("Close ComfyUI first. Agree and start? y or n", ("y", "n")).lower() != "y":
        print("Nothing was changed.")
        return 0
    if os.path.isfile(PATHS):
        shutil.copy2(PATHS, PATHS + ".bak")
    with open(PATHS, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    for i, (title, command) in enumerate(todo, 1):
        print(f"\n--- {i} of {len(todo)}: {title}")
        if title.startswith("FP8") and all(os.path.isfile(os.path.join(first, "base", f"non_exp_fp8.{x}")) for x in ("bin", "json")):
            print("Already there.")
            continue
        try:
            code = subprocess.run(command).returncode
        except FileNotFoundError:
            print(f"{command[0]} is not installed." + (" Get it from https://git-scm.com" if command[0] == "git" and WINDOWS else " Install git with your package manager." if command[0] == "git" else ""))
            code = 1
        if code:
            print("\nThis step did not finish. Run the setup again: it goes on from here.")
            return 1
    if not show_model(first, second, experts):
        return 1
    print("\nDone. Start ComfyUI and open a workflow from the pack's workflows folder.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Run the setup again any time.")
        raise SystemExit(1) from None
