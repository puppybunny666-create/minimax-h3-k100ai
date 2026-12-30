#!/usr/bin/env python3
"""Apply the verified MiniMax-H3 K100 AI overlay with reversible backups.

Run inside the container. Full-file overlays are intentionally pinned to the
runtime layout documented in deploy/README.md. The first backup is never
overwritten by later mode switches.
"""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

DEPLOY_ROOT = Path(__file__).resolve().parent
OVERLAYS = DEPLOY_ROOT / "overlays"
STATE = Path(os.environ.get("H3_STATE_DIR", "/var/lib/h3-k100ai"))
PRISTINE = STATE / "pristine"
MANIFEST = STATE / "manifest.json"

TARGETS = {
    "minimax_h3_video.py": "multimodal_gen/configs/models/vaes/minimax_h3_video.py",
    "usp.py": "multimodal_gen/runtime/layers/usp.py",
    "fsdp_load.py": "multimodal_gen/runtime/loader/fsdp_load.py",
    "minimax_h3_qchunk.py": "multimodal_gen/runtime/models/dits/minimax_h3.py",
    "visual_encoding_sp.py": "multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/visual_encoding.py",
    "reference_encoding_sp.py": "multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py",
}
ALWAYS = ("minimax_h3_video.py", "usp.py", "fsdp_load.py")
REF_ONLY = ("minimax_h3_qchunk.py", "visual_encoding_sp.py", "reference_encoding_sp.py")


def sglang_root():
    override = os.environ.get("H3_SGLANG_ROOT")
    if override:
        return Path(override).resolve()
    import importlib.util

    spec = importlib.util.find_spec("sglang")
    if spec is None or not spec.origin:
        raise RuntimeError("sglang is not installed in this Python environment")
    return Path(spec.origin).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".h3-tmp")
    shutil.copy2(source, temporary)
    if sha256(source) != sha256(temporary):
        raise RuntimeError(f"copy verification failed: {source} -> {target}")
    os.replace(temporary, target)


def selected(mode):
    return ALWAYS + (REF_ONLY if mode == "ref2va" else ())


def check_sources():
    missing = [name for name in TARGETS if not (OVERLAYS / name).is_file()]
    if missing:
        raise RuntimeError(f"missing overlay files: {missing}")
    for name in TARGETS:
        ast.parse((OVERLAYS / name).read_text(encoding="utf-8"), filename=name)
    checksums = {}
    for line in (OVERLAYS / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        checksums[name.strip()] = digest
    for name in TARGETS:
        if checksums.get(name) != sha256(OVERLAYS / name):
            raise RuntimeError(f"overlay SHA-256 mismatch: {name}")
    dtk_version = os.environ.get("DTK_VERSION", "2604").replace(".", "")
    if dtk_version != "2604" and os.environ.get("H3_ALLOW_UNTESTED") != "1":
        raise RuntimeError("only DTK 26.04 is tested; set H3_ALLOW_UNTESTED=1 after reviewing compatibility")


def backup_once(target, root, dry_run=False):
    if not target.is_file():
        raise RuntimeError(f"upstream target does not exist: {target}")
    backup = PRISTINE / target.relative_to(root)
    if not backup.exists() and not dry_run:
        backup.parent.mkdir(parents=True, exist_ok=True)
        atomic_copy(target, backup)
    return backup


def apply(mode, dry_run=False):
    if mode not in ("t2va", "fl2va", "ref2va"):
        raise ValueError(mode)
    check_sources()
    root = sglang_root()
    chosen = selected(mode)
    for name in TARGETS:
        target = root / TARGETS[name]
        backup = backup_once(target, root, dry_run)
        source = OVERLAYS / name if name in chosen else backup
        print(f"{'WOULD APPLY' if dry_run else 'APPLY'} {name} -> {target}")
        if not dry_run:
            atomic_copy(source, target)
    if not dry_run:
        STATE.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": 1,
            "mode": mode,
            "sglang_root": str(root),
            "targets": {
                name: {"path": str(root / TARGETS[name]), "sha256": sha256(root / TARGETS[name])}
                for name in TARGETS
            },
        }
        temporary = MANIFEST.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, MANIFEST)
    print(f"H3_OVERLAY_READY mode={mode} state={STATE}")


def rollback(dry_run=False):
    root = sglang_root()
    for name, relative in TARGETS.items():
        target = root / relative
        backup = PRISTINE / relative
        if not backup.is_file():
            raise RuntimeError(f"missing pristine backup: {backup}")
        print(f"{'WOULD RESTORE' if dry_run else 'RESTORE'} {target}")
        if not dry_run:
            atomic_copy(backup, target)
    print("H3_OVERLAY_ROLLBACK_OK")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("apply", "rollback"):
        command = sub.add_parser(action)
        command.add_argument("--dry-run", action="store_true")
        if action == "apply":
            command.add_argument("--mode", choices=("t2va", "fl2va", "ref2va"), required=True)
    args = parser.parse_args()
    if args.action == "apply":
        apply(args.mode, args.dry_run)
    else:
        rollback(args.dry_run)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"H3_DEPLOY_ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
