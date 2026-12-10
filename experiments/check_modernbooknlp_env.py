#!/usr/bin/env python3
"""Read-only diagnostics for the current interpreter's native ModernBookNLP/Pocket stack."""
from __future__ import annotations
import importlib
import json
import platform
import sys

MODULES = ("torch", "transformers", "spacy", "torch_geometric", "pocket_tts", "booknlp")
report = {"python": sys.executable, "python_version": sys.version, "platform": platform.platform(), "modules": {}}
for name in MODULES:
    try:
        mod = importlib.import_module(name)
        report["modules"][name] = {"available": True, "version": getattr(mod, "__version__", "unknown"),
                                   "file": getattr(mod, "__file__", None)}
    except Exception as exc:
        report["modules"][name] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
torch = sys.modules.get("torch")
if torch is not None:
    report["torch_runtime"] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(getattr(getattr(torch.backends, "mps", None), "is_available", lambda: False)()),
    }
print(json.dumps(report, indent=2))
