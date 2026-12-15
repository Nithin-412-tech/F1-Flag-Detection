from __future__ import annotations

"""Build Day 15 contact sheets directly from the five ZIP files.

Run from the F1 flag detection project root:
    python src/day15_build_contact_sheets_v2.py

This script only reads the ZIP files and writes JPEG contact sheets. It does
not extract, rename, delete, or modify the collected images or YOLO labels.
"""

from pathlib import Path
from zipfile import ZipFile, BadZipFile
import cv2
import numpy as np

ROOT = Path.cwd()
ZIP_DIR = ROOT / "day15_real_candidates_v2" / "_zips"
SHEET_DIR = ROOT / "day15_real_candidates_v2" / "_contact_sheets"

CATEGORIES = [
    "green_grass",
    "green_track_borders",
    "blue_barriers",
    "red_yellow_cars",
    "sponsor_advertisements",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TILE_W, TILE_H, CAPTION_H = 520, 300, 44
COLS = 2


def make_sheet(category: str, zip_path: Path, output_path: Path) -> int:
    if not zip_path.is_file():
        print(f"MISSING ZIP: {zip_path}")
        return 0

    tiles: list[tuple[str, np.ndarray]] = []
    try:
        with ZipFile(zip_path, "r") as archive:
            entries = [
                item for item in archive.infolist()
                if Path(item.filename).suffix.lower() in IMAGE_EXTENSIONS
                and not item.is_dir()
            ]
            for item in entries:
                raw = archive.read(item)
                data = np.frombuffer(raw, dtype=np.uint8)
                image = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if image is None:
                    print(f"  Could not decode: {item.filename}")
                    continue
                tiles.append((Path(item.filename).name, image))
    except BadZipFile:
        print(f"INVALID ZIP: {zip_path}")
        return 0

    if not tiles:
        print(f"NO IMAGES FOUND in {zip_path.name}")
        return 0

    rows = (len(tiles) + COLS - 1) // COLS
    margin_top = 72
    sheet = np.full(
        (margin_top + rows * (TILE_H + CAPTION_H), COLS * TILE_W, 3),
        38,
        dtype=np.uint8,
    )
    title = f"{category} — {len(tiles)} images — VISUALLY CHECK FOR FLAGS / DUPLICATES"
    cv2.putText(sheet, title[:90], (16, 44), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (245, 245, 245), 2, cv2.LINE_AA)

    for index, (filename, image) in enumerate(tiles):
        h, w = image.shape[:2]
        scale = min(TILE_W / w, TILE_H / h)
        resized = cv2.resize(
            image,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        tile = np.full((TILE_H, TILE_W, 3), 18, dtype=np.uint8)
        x = (TILE_W - resized.shape[1]) // 2
        y = (TILE_H - resized.shape[0]) // 2
        tile[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        row, col = divmod(index, COLS)
        top, left = margin_top + row * (TILE_H + CAPTION_H), col * TILE_W
        sheet[top:top + TILE_H, left:left + TILE_W] = tile
        cv2.putText(sheet, filename[:65], (left + 8, top + TILE_H + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245),
                    1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), sheet):
        print(f"FAILED TO SAVE: {output_path}")
        return 0
    print(f"CREATED: {output_path} ({len(tiles)} images)")
    return len(tiles)


def main() -> None:
    if not ZIP_DIR.is_dir():
        raise SystemExit(
            f"ZIP folder not found: {ZIP_DIR}\n"
            "Run this command from the F1 flag detection project root."
        )

    print("DAY 15 — BUILD CONTACT SHEETS FROM THE FIVE ZIP FILES")
    print(f"Reading ZIPs: {ZIP_DIR}")
    print(f"Saving sheets: {SHEET_DIR}\n")
    total = 0
    for category in CATEGORIES:
        print(f"--- {category} ---")
        count = make_sheet(
            category,
            ZIP_DIR / f"{category}.zip",
            SHEET_DIR / f"{category}_review.jpg",
        )
        total += count
    print("\nDONE")
    print(f"Total image files shown in contact sheets: {total}")
    print(f"Open this folder: {SHEET_DIR.resolve()}")
    print("Do not use these as negative training images until every picture is visually checked for flags.")


if __name__ == "__main__":
    main()
