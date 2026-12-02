"""Render deterministic CADICA annotation samples for a visual preflight audit."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .runtime import load_manifest


def render(manifest_path: Path, out: Path, count: int = 6):
    manifest = load_manifest(manifest_path)
    candidates = [(video, frame) for video in manifest["videos"] for frame in video["frames"]
                  if frame["annotation_status"] == "positive"]
    # Spread samples across the sorted manifest while preferring multi-box examples.
    multi = [(v, f) for v, f in candidates if len(f["boxes"]) > 1]
    pool = multi if len(multi) >= count else candidates
    indexes = [round(i * (len(pool) - 1) / max(count - 1, 1)) for i in range(count)]
    tiles = []
    font = ImageFont.load_default()
    for index in indexes:
        video, frame = pool[index]
        with Image.open(Path(manifest["root"]) / frame["path"]) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        for box in frame["boxes"]:
            xyxy = box["xyxy"]
            draw.rectangle(xyxy, outline="#00ff66", width=3)
            label = box["category"]
            left, top = xyxy[:2]
            label_box = draw.textbbox((left, max(0, top - 14)), label, font=font)
            draw.rectangle(label_box, fill="black")
            draw.text((left, max(0, top - 14)), label, fill="#00ff66", font=font)
        caption = f"{video['video_id']} frame {frame['frame_id']} | {video['split']} | {len(frame['boxes'])} boxes"
        tile = Image.new("RGB", (image.width, image.height + 24), "white")
        tile.paste(image, (0, 24))
        ImageDraw.Draw(tile).text((6, 6), caption, fill="black", font=font)
        tiles.append(tile)
    columns = 3
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 512, rows * 536), "#dddddd")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % columns) * 512, (i // columns) * 536))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    sheet.save(out)
    print(f"Rendered {len(tiles)} positive multi-box samples to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.count <= 12:
        parser.error("count must be between 1 and 12")
    render(args.manifest, args.out, args.count)


if __name__ == "__main__":
    main()
