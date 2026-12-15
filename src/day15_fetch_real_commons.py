from __future__ import annotations

import csv
import datetime as dt
import email.utils
import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Run this script from the F1 flag detection project root.
# This version uses Wikimedia Commons CATEGORY membership instead of broad
# full-text search, which previously returned unrelated PDF/article matches.
# Images remain candidates until visually checked for any visible flags.

ROOT = Path("day15_real_candidates")
ZIP_DIR = ROOT / "_zips"
SHEET_DIR = ROOT / "_contact_sheets"
API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "F1FlagDetectionDataset/2.0 "
    "(https://github.com/Nithin-412-tech/F1-Flag-Detection; educational research)"
)
TARGET_PER_CATEGORY = 10
MIN_SECONDS_BETWEEN_REQUESTS = 5.0
MAX_RATE_LIMIT_RETRIES = 3
PHASH_DISTANCE_LIMIT = 6
MIN_IMAGE_BYTES = 35_000
MIN_DIMENSION = 500
MAX_FILES_PER_CATEGORY_SOURCE = 80

# These are real Commons categories identified as relevant to the intended
# negative-image themes. Category membership is only a starting point:
# every downloaded image must still be visually reviewed.
CATEGORIES: dict[str, list[str]] = {
    "green_grass": [
        "Run-off area",
        "Formula One circuits",
    ],
    "green_track_borders": [
        "Painted racetrack curbs",
        "Racetrack curbs",
        "Red and white racetrack curbs",
    ],
    "blue_barriers": [
        "Crash barriers in racing circuits",
        "SAFER barrier",
        "Tecpro Barriers",
        "Tire barriers",
    ],
    "red_yellow_cars": [
        "Red and yellow racing automobiles",
        "Yellow racing automobiles",
        "Red racing automobiles",
    ],
    "sponsor_advertisements": [
        "Pirelli advertisements",
        "BWT advertisements in automobile racing",
        "Advertising boards",
    ],
}

ALLOWED_LICENSE_TERMS = (
    "cc by", "cc by-sa", "cc0", "public domain", "pd-", "gfdl"
)
_last_request_time = 0.0


class RateLimitError(RuntimeError):
    pass


def clean_html(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("value", "")
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def retry_delay(headers: Any, retry_number: int) -> float:
    value = headers.get("Retry-After") if headers else None
    if value:
        try:
            return max(10.0, float(value))
        except (TypeError, ValueError):
            try:
                retry_at = email.utils.parsedate_to_datetime(value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=dt.timezone.utc)
                return max(10.0, (retry_at - dt.datetime.now(dt.timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    return 90.0 * (2 ** (retry_number - 1))


def get_bytes(url: str, timeout: int = 45) -> bytes:
    global _last_request_time
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json,image/avif,image/webp,image/*,*/*;q=0.8",
        },
    )
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        remaining = MIN_SECONDS_BETWEEN_REQUESTS - (time.monotonic() - _last_request_time)
        if remaining > 0:
            time.sleep(remaining)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read()
                _last_request_time = time.monotonic()
                return data
        except urllib.error.HTTPError as exc:
            _last_request_time = time.monotonic()
            if exc.code not in {429, 503}:
                raise
            if attempt >= MAX_RATE_LIMIT_RETRIES:
                raise RateLimitError(
                    f"Wikimedia returned HTTP {exc.code} after {MAX_RATE_LIMIT_RETRIES} retries. "
                    "The script stopped without sending more requests."
                ) from exc
            delay = retry_delay(exc.headers, attempt + 1)
            print(f"  HTTP {exc.code}; respecting back-off and waiting {delay:.0f} seconds...")
            time.sleep(delay)
        except urllib.error.URLError:
            _last_request_time = time.monotonic()
            raise
    raise RateLimitError("Rate-limit retry loop ended unexpectedly.")


def api_json(params: dict[str, Any]) -> dict[str, Any]:
    url = API_URL + "?" + urllib.parse.urlencode(params)
    return json.loads(get_bytes(url).decode("utf-8"))


def category_file_titles(category: str) -> list[str]:
    """Fetch direct files from one Commons category (not full-text search)."""
    titles: list[str] = []
    params: dict[str, Any] = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": f"Category:{category}",
        "cmtype": "file",
        "cmnamespace": 6,
        "cmlimit": 50,
        "format": "json",
    }
    while len(titles) < MAX_FILES_PER_CATEGORY_SOURCE:
        payload = api_json(params)
        members = payload.get("query", {}).get("categorymembers", [])
        titles.extend(item["title"] for item in members if item.get("title"))
        continuation = payload.get("continue", {}).get("cmcontinue")
        if not continuation:
            break
        params["cmcontinue"] = continuation
    return titles[:MAX_FILES_PER_CATEGORY_SOURCE]


def image_info_for_titles(titles: list[str]) -> list[dict[str, Any]]:
    """Fetch metadata in API batches, avoiding one metadata call per image."""
    pages: list[dict[str, Any]] = []
    for start in range(0, len(titles), 40):
        batch = titles[start:start + 40]
        payload = api_json({
            "action": "query",
            "titles": "|".join(batch),
            "prop": "imageinfo",
            "iiprop": "url|extmetadata",
            "iiurlwidth": 1280,
            "format": "json",
        })
        pages.extend(payload.get("query", {}).get("pages", {}).values())
    return pages


def allowed_license(short_name: str) -> bool:
    normalized = short_name.lower().strip()
    return any(term in normalized for term in ALLOWED_LICENSE_TERMS)


def perceptual_hash(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(np.float32(small))[:8, :8]
    values = low.flatten()[1:]
    median = float(np.median(values))
    result = 0
    for bit in (low.flatten() > median):
        result = (result << 1) | int(bit)
    return result


def hamming_distance(first: int, second: int) -> int:
    return (first ^ second).bit_count()


def safe_stem(title: str) -> str:
    stem = Path(title).stem
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return stem[:65] or "commons_image"


def download_candidate(page: dict[str, Any], category: str) -> dict[str, Any] | None:
    title = str(page.get("title", ""))
    info_list = page.get("imageinfo", [])
    if not info_list:
        return None
    info = info_list[0]
    mime = str(info.get("mime", "")).lower()
    if mime not in {"image/jpeg", "image/png", "image/webp"}:
        return None

    metadata = info.get("extmetadata", {})
    license_name = clean_html(metadata.get("LicenseShortName"))
    license_url = clean_html(metadata.get("LicenseUrl"))
    if not allowed_license(license_name):
        return None

    width = int(info.get("width", 0) or 0)
    height = int(info.get("height", 0) or 0)
    if min(width, height) < MIN_DIMENSION:
        return None

    image_url = info.get("thumburl") or info.get("url")
    if not image_url:
        return None
    raw = get_bytes(image_url, timeout=60)
    if len(raw) < MIN_IMAGE_BYTES:
        return None

    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        return None
    h, w = decoded.shape[:2]
    if min(w, h) < MIN_DIMENSION:
        return None

    suffix = ".jpg" if mime == "image/jpeg" else (".png" if mime == "image/png" else ".webp")
    page_url = "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(
        title.replace(" ", "_"), safe="():,_-"
    )
    return {
        "title": title,
        "bytes": raw,
        "digest": hashlib.sha256(raw).hexdigest(),
        "phash": perceptual_hash(decoded),
        "suffix": suffix,
        "width": w,
        "height": h,
        "page_url": page_url,
        "image_url": image_url,
        "author": clean_html(metadata.get("Artist")),
        "credit": clean_html(metadata.get("Credit")),
        "description": clean_html(metadata.get("ImageDescription")),
        "license": license_name,
        "license_url": license_url,
        "category_source": category,
    }


def make_contact_sheet(paths: list[Path], output: Path, title: str) -> None:
    tile_w, tile_h, caption_h, columns = 360, 220, 42, 2
    rows = (len(paths) + columns - 1) // columns
    sheet = np.full((rows * (tile_h + caption_h) + 60, columns * tile_w, 3), 38, np.uint8)
    cv2.putText(sheet, title, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    for index, path in enumerate(paths):
        image = cv2.imread(str(path))
        if image is None:
            continue
        h, w = image.shape[:2]
        scale = min(tile_w / w, tile_h / h)
        resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        tile = np.full((tile_h, tile_w, 3), 25, np.uint8)
        x = (tile_w - resized.shape[1]) // 2
        y = (tile_h - resized.shape[0]) // 2
        tile[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        row, col = divmod(index, columns)
        top, left = 60 + row * (tile_h + caption_h), col * tile_w
        sheet[top:top + tile_h, left:left + tile_w] = tile
        cv2.putText(sheet, path.name[:48], (left + 8, top + tile_h + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    ZIP_DIR.mkdir(parents=True, exist_ok=True)
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    seen_sha: set[str] = set()
    seen_phash: list[int] = []
    summary: list[tuple[str, int, str]] = []

    print("DAY 15 - REAL MOTORSPORT IMAGE COLLECTION (COMMONS CATEGORIES)")
    print("Using category membership, not broad text search.")
    print(f"One request at a time; minimum pause {MIN_SECONDS_BETWEEN_REQUESTS:.1f} seconds.")
    print("Only freely reusable image licences are accepted.")
    print("No YOLO labels are created; visually confirm no flags first.\n")

    for category, source_categories in CATEGORIES.items():
        category_dir = ROOT / category
        category_dir.mkdir(parents=True, exist_ok=True)
        for old_file in category_dir.iterdir():
            if old_file.is_file() and old_file.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                old_file.unlink()

        print(f"\n--- {category} ---")
        titles: list[str] = []
        for source in source_categories:
            print(f"Reading Commons category: {source}")
            try:
                source_titles = category_file_titles(source)
            except RateLimitError as exc:
                print(f"\nSTOPPING SAFELY: {exc}")
                return
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                print(f"  Could not read category {source!r}: {exc}")
                continue
            if not source_titles:
                print("  No direct files found in this category.")
            titles.extend(source_titles)

        # Preserve order while removing repeated file titles.
        titles = list(dict.fromkeys(titles))
        if not titles:
            print("No source files found for this category.")
            accepted: list[dict[str, Any]] = []
        else:
            print(f"Found {len(titles)} category file entries; reading file metadata in batches.")
            try:
                pages = image_info_for_titles(titles)
            except RateLimitError as exc:
                print(f"\nSTOPPING SAFELY: {exc}")
                return
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                print(f"  Metadata request failed: {exc}")
                pages = []

            accepted = []
            for page in pages:
                if len(accepted) >= TARGET_PER_CATEGORY:
                    break
                try:
                    candidate = download_candidate(page, category)
                except RateLimitError as exc:
                    print(f"\nSTOPPING SAFELY: {exc}")
                    return
                except (urllib.error.URLError, TimeoutError) as exc:
                    print(f"  Download failed for {page.get('title', 'unknown')}: {exc}")
                    continue
                if candidate is None:
                    continue
                if candidate["digest"] in seen_sha:
                    print(f"  Exact duplicate skipped: {candidate['title']}")
                    continue
                if any(hamming_distance(candidate["phash"], old) <= PHASH_DISTANCE_LIMIT for old in seen_phash):
                    print(f"  Near duplicate skipped: {candidate['title']}")
                    continue
                index = len(accepted) + 1
                filename = f"{category}_{index:02d}_{safe_stem(candidate['title'])}{candidate['suffix']}"
                (category_dir / filename).write_bytes(candidate["bytes"])
                candidate["filename"] = filename
                accepted.append(candidate)
                seen_sha.add(candidate["digest"])
                seen_phash.append(candidate["phash"])
                print(f"  Accepted {index:02d}: {candidate['title']} ({candidate['width']}x{candidate['height']}, {candidate['license']})")

        credits_path = category_dir / "CREDITS.csv"
        with credits_path.open("w", newline="", encoding="utf-8-sig") as handle:
            fields = ["filename", "source_title", "author", "credit", "license", "license_url", "source_page", "category_source", "description"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for item in accepted:
                writer.writerow({
                    "filename": item["filename"],
                    "source_title": item["title"],
                    "author": item["author"],
                    "credit": item["credit"],
                    "license": item["license"],
                    "license_url": item["license_url"],
                    "source_page": item["page_url"],
                    "category_source": item["category_source"],
                    "description": item["description"],
                })

        note = (
            "Wikimedia Commons candidate photographs.\n"
            "Category membership does not guarantee image content is suitable.\n"
            "Inspect every image for visible flags before using as a negative YOLO example.\n"
            "No empty YOLO labels are created until visual confirmation.\n"
            "See CREDITS.csv for individual author, source, and licence details.\n"
        )
        (category_dir / "REVIEW_REQUIRED.txt").write_text(note, encoding="utf-8")
        paths = sorted(p for p in category_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        if paths:
            make_contact_sheet(paths, SHEET_DIR / f"{category}_review.jpg", f"{category}: {len(paths)} candidates")

        zip_path = ZIP_DIR / f"{category}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                archive.write(path, arcname=f"{category}/{path.name}")
            archive.write(credits_path, arcname=f"{category}/CREDITS.csv")
            archive.write(category_dir / "REVIEW_REQUIRED.txt", arcname=f"{category}/REVIEW_REQUIRED.txt")

        summary.append((category, len(accepted), str(zip_path)))
        status = "TARGET MET" if len(accepted) == TARGET_PER_CATEGORY else f"PARTIAL: {len(accepted)}/{TARGET_PER_CATEGORY}"
        print(f"ZIP created: {zip_path} [{status}]")

    print("\n========== DAY 15 COLLECTION SUMMARY ==========")
    total = 0
    for category, count, path in summary:
        print(f"{category}: {count}/{TARGET_PER_CATEGORY} images | {path}")
        total += count
    print(f"TOTAL: {total}/50 unique real image candidates")
    print(f"ZIP folder: {ZIP_DIR.resolve()}")
    print(f"Review sheets: {SHEET_DIR.resolve()}")
    print("Remember: verify every contact sheet and image before creating empty YOLO labels.")
    if total < 50:
        print("Some categories had fewer than 10 suitable licensed images; no duplicates were added.")


if __name__ == "__main__":
    main()
