"""Resolve paths relative to the handoff folder."""
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
EXPERIMENTS = PACKAGE / "experiments"
REPORTS = PACKAGE / "reports"
KVASIR = PACKAGE / "datasets" / "kvasir_capsule" / "prepared"
TORCH_HUB = PACKAGE / "models" / "pretrained" / "hub"


def load_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for item in manifest["items"]:
        image_path = Path(item["path"])
        if not image_path.is_absolute():
            item["path"] = str(PACKAGE / image_path)
    return manifest


def portable_manifest(manifest):
    items = [
        {**item, "path": Path(item["path"]).resolve().relative_to(PACKAGE).as_posix()}
        for item in manifest["items"]
    ]
    return {**manifest, "items": items}
