#!/usr/bin/env python3
"""Isolated state-transition test; no SGLang installation or GPU required."""

import importlib.util
import os
from pathlib import Path
import tempfile


with tempfile.TemporaryDirectory() as temporary:
    base = Path(temporary)
    fake_sglang = base / "sglang"
    state = base / "state"
    os.environ["H3_SGLANG_ROOT"] = str(fake_sglang)
    os.environ["H3_STATE_DIR"] = str(state)
    spec = importlib.util.spec_from_file_location("h3_install", Path(__file__).parents[1] / "install.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    originals = {}
    for name, relative in module.TARGETS.items():
        target = fake_sglang / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        originals[name] = f"original-{name}\n"
        target.write_text(originals[name], encoding="utf-8")

    module.apply("ref2va", dry_run=True)
    assert not state.exists(), "dry-run must not create state or backups"
    module.apply("ref2va")
    for name in module.REF_ONLY:
        target = fake_sglang / module.TARGETS[name]
        assert target.read_bytes() == (module.OVERLAYS / name).read_bytes()
    module.apply("t2va")
    for name in module.REF_ONLY:
        target = fake_sglang / module.TARGETS[name]
        assert target.read_text(encoding="utf-8") == originals[name]
    module.apply("ref2va")
    module.apply("fl2va")
    module.rollback()
    for name, relative in module.TARGETS.items():
        assert (fake_sglang / relative).read_text(encoding="utf-8") == originals[name]
    print("H3_INSTALL_STATE_TRANSITIONS_OK")
