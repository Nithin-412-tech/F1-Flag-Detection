from __future__ import annotations

"""Collect real, openly reusable motorsport-related photos from Wikimedia Commons.

Run from the root of the F1 flag detection project:
    python src/day15_collect_real_motorsport_v2.py

This version intentionally writes to day15_real_candidates_v2/ so it does not
replace or delete the user's previous Day 15 folders or scripts.

Important:
- The script does NOT create YOLO labels.
- Every image must be visually checked for flags before it is used as a negative.
- Each ZIP contains CREDITS.csv and REVIEW_REQUIRED.txt.
- The script prints a reason for each rejected candidate and a rejection summary.
"""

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
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()
OUTPUT_ROOT = PROJECT_ROOT / "day15_real_candidates_v2"
ZIP_DIR = OUTPUT_ROOT / "_zips"
SHEET_DIR = OUTPUT_ROOT / "_contact_sheets"
API_URL = "https://commons.wikimedia.org/w/api.php"

USER_AGENT = (
    "F1FlagDetectionDataset/3.0 "
    "(educational project; https://github.com/Nithin-412-tech/F1-Flag-Detection)"
)

TARGET_PER_CATEGORY = 10
MIN_DIMENSION = 500
MIN_SECONDS_BETWEEN_REQUESTS = 2.5
MAX_RATE_LIMIT_RETRIES = 3
BATCH_SIZE = 20
MAX_FILES_PER_SOURCE_CATEGORY = 100
MIN_DOWNLOAD_BYTES = 5_000
PHASH_DISTANCE_LIMIT = 4

# The category names below are Wikimedia Commons category titles.
# Direct category membership is used. A category may still contain irrelevant
# files; all downloaded images must be reviewed manually.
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

# Accept only licences suitable for reuse and adaptation. NC and ND variants
# are deliberately excluded. Public-domain material is also accepted.
ALLOWED_LICENSE_TERMS = (
    "cc by",
    "cc-by",
    "cc by-sa",
    "cc-by-sa",
    "cc0",
    "cc zero",
    "public domain",
    "public-domain",
    "pdm",
    "pd-art",
    "pd-old",
    "pd-us",
    "pd-self",
    "pd-ineligible",
    "pd-gov",
    "pd-textlogo",
    "pd-shape",
    "pd-font",
    "pd-simple",
    "pd-usa",
    "pd-eu",
    "pd-world",
    "pd-anon",
    "pd-author",
    "pd-expired",
    "pd-1996",
    "pd-1923",
)

_last_request_time = 0.0


class CommonsRateLimitError(RuntimeError):
    """Raised when Commons continues to rate-limit the client."""


# ---------------------------------------------------------------------------
# HTTP / API
# ---------------------------------------------------------------------------


def _wait_between_requests() -> None:
    global _last_request_time
    remaining = MIN_SECONDS_BETWEEN_REQUESTS - (time.monotonic() - _last_request_time)
    if remaining > 0:
        time.sleep(remaining)


def _retry_after_seconds(headers: Any, attempt: int) -> float:
    value = headers.get("Retry-After") if headers else None
    if value:
        try:
            return max(15.0, float(value))
        except (TypeError, ValueError):
            try:
                retry_at = email.utils.parsedate_to_datetime(value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=dt.timezone.utc)
                return max(15.0, (retry_at - dt.datetime.now(dt.timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    return 60.0 * (2 ** attempt)


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    """Fetch one URL with a descriptive User-Agent and conservative retries."""
    global _last_request_time
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json,image/avif,image/webp,image/*,*/*;q=0.8",
        },
    )

    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        _wait_between_requests()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
                _last_request_time = time.monotonic()
                return body
        except urllib.error.HTTPError as exc:
            _last_request_time = time.monotonic()
            if exc.code not in {429, 503}:
                raise
            if attempt >= MAX_RATE_LIMIT_RETRIES:
                raise CommonsRateLimitError(
                    f"Wikimedia returned HTTP {exc.code} after {MAX_RATE_LIMIT_RETRIES} retries. "
                    "The script stopped safely."
                ) from exc
            delay = _retry_after_seconds(exc.headers, attempt)
            print(f"  HTTP {exc.code}; waiting {delay:.0f} seconds before retrying...")
            time.sleep(delay)
        except urllib.error.URLError:
            _last_request_time = time.monotonic()
            raise

    raise CommonsRateLimitError("Rate-limit retry loop ended unexpectedly.")


def api_json(params: dict[str, Any]) -> dict[str, Any]:
    query = urllib.parse.urlencode(params, doseq=True)
    url = f"{API_URL}?{query}"
    raw = fetch_bytes(url)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Commons returned a non-JSON API response: {exc}") from exc

    if "error" in payload:
        error = payload["error"]
        raise RuntimeError(
            f"Commons API error {error.get('code', 'unknown')}: "
            f"{error.get('info', 'no details')}"
        )
    return payload


# ---------------------------------------------------------------------------
# COMMONS CATEGORY + METADATA
# ---------------------------------------------------------------------------


def get_category_file_titles(category_name: str) -> list[str]:
    """Get direct file members from one category, following API continuation."""
    titles: list[str] = []
    params: dict[str, Any] = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": f"Category:{category_name}",
        "cmtype": "file",
        "cmnamespace": 6,
        "cmlimit": 50,
        "format": "json",
    }

    while len(titles) < MAX_FILES_PER_SOURCE_CATEGORY:
        payload = api_json(params)
        members = payload.get("query", {}).get("categorymembers", [])
        titles.extend(
            str(item["title"])
            for item in members
            if isinstance(item, dict) and item.get("title")
        )
        continuation = payload.get("continue", {})
        token = continuation.get("cmcontinue") if isinstance(continuation, dict) else None
        if not token:
            break
        params["cmcontinue"] = token

    # Keep first occurrence of each title.
    return list(dict.fromkeys(titles))[:MAX_FILES_PER_SOURCE_CATEGORY]


def get_image_metadata(titles: list[str]) -> list[dict[str, Any]]:
    """Get image URLs, MIME, dimensions and reuse/author metadata in small batches."""
    pages: list[dict[str, Any]] = []
    for start in range(0, len(titles), BATCH_SIZE):
        batch = titles[start : start + BATCH_SIZE]
        payload = api_json(
            {
                "action": "query",
                "titles": "|".join(batch),
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|mime|size",
                "iiurlwidth": 1280,
                "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Credit|ImageDescription",
                "format": "json",
            }
        )
        pages_obj = payload.get("query", {}).get("pages", {})
        if isinstance(pages_obj, dict):
            pages.extend(page for page in pages_obj.values() if isinstance(page, dict))

    return pages


# ---------------------------------------------------------------------------
# METADATA / LICENCE / IMAGE FILTERS
# ---------------------------------------------------------------------------


def metadata_text(value: Any) -> str:
    """Extract readable text from Commons extmetadata values."""
    if isinstance(value, dict):
        value = value.get("value", "")
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def licence_is_reusable(licence_name: str, licence_url: str) -> bool:
    """Accept CC BY, CC BY-SA, CC0 and public-domain licences; reject NC/ND."""
    name = licence_name.lower().strip()
    url = licence_url.lower().strip()

    # Explicitly avoid non-commercial and no-derivatives variants.
    if any(token in name for token in ("by-nc", "by nc", "by-nd", "by nd", "noncommercial", "non-commercial", "no derivatives")):
        return False

    if any(term in name for term in ALLOWED_LICENSE_TERMS):
        return True

    # Some Commons entries have an incomplete display name but a clear URL.
    if "creativecommons.org/licenses/by/" in url:
        return True
    if "creativecommons.org/licenses/by-sa/" in url:
        return True
    if "creativecommons.org/publicdomain/zero/" in url:
        return True
    if "creativecommons.org/publicdomain/mark/" in url:
        return True
    if "creativecommons.org/publicdomain/" in url and "licenses/" not in url:
        return True

    return False


def perceptual_hash(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(small))[:8, :8]
    values = dct.flatten()[1:]
    median = float(np.median(values))
    result = 0
    for bit in (dct.flatten() > median):
        result = (result << 1) | int(bit)
    return result


def hamming_distance(first: int, second: int) -> int:
    return (first ^ second).bit_count()


def safe_filename_stem(title: str) -> str:
    name = title.split(":", 1)[-1]
    name = Path(name).stem
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return (name[:70] or "commons_photo")


def decide_and_download(
    page: dict[str, Any],
    category_folder: str,
    source_category: str,
    rejection_counts: Counter[str],
) -> dict[str, Any] | None:
    """Validate one Commons file, download it, decode it, and return metadata.

    Unlike the previous script, every rejection reason is counted and printed
    in the per-category summary rather than silently returning None.
    """
    title = str(page.get("title", "<untitled file>"))
    imageinfo = page.get("imageinfo")
    if not isinstance(imageinfo, list) or not imageinfo:
        rejection_counts["No imageinfo returned"] += 1
        print(f"    REJECT {title}: no imageinfo returned")
        return None

    info = imageinfo[0]
    mime = str(info.get("mime", "")).lower().strip()
    width = int(info.get("width", 0) or 0)
    height = int(info.get("height", 0) or 0)
    extmetadata = info.get("extmetadata")
    if not isinstance(extmetadata, dict):
        extmetadata = {}

    licence_name = metadata_text(extmetadata.get("LicenseShortName"))
    licence_url = metadata_text(extmetadata.get("LicenseUrl"))

    # Use original file MIME as a hint only. The OpenCV decoder below is the
    # final test, which avoids false rejections if Commons metadata differs.
    if mime and not mime.startswith("image/"):
        rejection_counts[f"Not an image MIME ({mime})"] += 1
        print(f"    REJECT {title}: MIME is {mime}, not an image")
        return None

    if min(width, height) < MIN_DIMENSION:
        rejection_counts["Image dimensions below minimum or missing"] += 1
        print(f"    REJECT {title}: dimensions {width}x{height}; need at least {MIN_DIMENSION}px on both sides")
        return None

    if not licence_is_reusable(licence_name, licence_url):
        reason = f"Licence not accepted ({licence_name or 'missing licence metadata'})"
        rejection_counts[reason] += 1
        print(f"    REJECT {title}: {reason}")
        return None

    # The thumbnail is a manageable-size review image. Prefer a thumbnail URL,
    # but fall back to original URL if Commons did not return one.
    image_url = info.get("thumburl") or info.get("url")
    if not image_url:
        rejection_counts["No image URL"] += 1
        print(f"    REJECT {title}: Commons returned no thumbnail/original URL")
        return None

    try:
        raw = fetch_bytes(str(image_url), timeout=75)
    except CommonsRateLimitError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        rejection_counts["Image download failed"] += 1
        print(f"    REJECT {title}: download failed ({exc})")
        return None

    if len(raw) < MIN_DOWNLOAD_BYTES:
        rejection_counts["Downloaded file too small"] += 1
        print(f"    REJECT {title}: downloaded file is only {len(raw):,} bytes")
        return None

    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        rejection_counts["OpenCV could not decode file"] += 1
        print(f"    REJECT {title}: downloaded data is not a supported raster image")
        return None

    actual_height, actual_width = decoded.shape[:2]
    if min(actual_width, actual_height) < MIN_DIMENSION:
        rejection_counts["Decoded image dimensions below minimum"] += 1
        print(f"    REJECT {title}: downloaded thumbnail is {actual_width}x{actual_height}")
        return None

    # Derive suffix from the decoded thumbnail MIME, then the original MIME.
    thumbmime = str(info.get("thumbmime", "")).lower()
    effective_mime = thumbmime or mime
    if effective_mime in {"image/jpeg", "image/jpg"}:
        suffix = ".jpg"
    elif effective_mime == "image/png":
        suffix = ".png"
    elif effective_mime == "image/webp":
        suffix = ".webp"
    else:
        # OpenCV has decoded it successfully; JPEG is the safest re-encoded form.
        suffix = ".jpg"
        ok, encoded = cv2.imencode(".jpg", decoded, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        if ok:
            raw = encoded.tobytes()

    page_url = "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(
        title.replace(" ", "_"), safe="():,_-.,'"
    )

    return {
        "title": title,
        "bytes": raw,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "phash": perceptual_hash(decoded),
        "filename_stem": safe_filename_stem(title),
        "suffix": suffix,
        "width": actual_width,
        "height": actual_height,
        "source_page": page_url,
        "image_url": str(image_url),
        "author": metadata_text(extmetadata.get("Artist")),
        "credit": metadata_text(extmetadata.get("Credit")),
        "description": metadata_text(extmetadata.get("ImageDescription")),
        "licence": licence_name,
        "licence_url": licence_url,
        "category_source": source_category,
        "original_mime": mime,
    }


# ---------------------------------------------------------------------------
# CONTACT SHEETS / CSV / ZIP OUTPUT
# ---------------------------------------------------------------------------


def create_contact_sheet(image_paths: list[Path], output_path: Path, title: str) -> None:
    if not image_paths:
        return

    tile_width = 420
    tile_height = 260
    caption_height = 42
    columns = 2
    rows = (len(image_paths) + columns - 1) // columns
    sheet = np.full(
        (70 + rows * (tile_height + caption_height), columns * tile_width, 3),
        34,
        dtype=np.uint8,
    )
    cv2.putText(sheet, title[:90], (18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 245, 245), 2, cv2.LINE_AA)

    for index, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        scale = min(tile_width / w, tile_height / h)
        resized = cv2.resize(
            image,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        tile = np.full((tile_height, tile_width, 3), 20, dtype=np.uint8)
        x = (tile_width - resized.shape[1]) // 2
        y = (tile_height - resized.shape[0]) // 2
        tile[y : y + resized.shape[0], x : x + resized.shape[1]] = resized

        row, column = divmod(index, columns)
        top = 70 + row * (tile_height + caption_height)
        left = column * tile_width
        sheet[top : top + tile_height, left : left + tile_width] = tile
        cv2.putText(
            sheet,
            image_path.name[:55],
            (left + 8, top + tile_height + 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet)


def write_credit_csv(category_dir: Path, accepted: list[dict[str, Any]]) -> Path:
    csv_path = category_dir / "CREDITS.csv"
    columns = [
        "filename",
        "source_title",
        "author",
        "credit",
        "licence",
        "licence_url",
        "source_page",
        "category_source",
        "original_mime",
        "width",
        "height",
        "description",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for item in accepted:
            writer.writerow({key: item.get(key, "") for key in columns})
    return csv_path


def write_review_note(category_dir: Path, category: str, count: int) -> Path:
    note_path = category_dir / "REVIEW_REQUIRED.txt"
    note_path.write_text(
        f"Category: {category}\n"
        f"Candidate image count: {count}\n\n"
        "These are candidate photographs from Wikimedia Commons.\n"
        "Category membership does not guarantee that each image is suitable.\n"
        "Open every image and visually confirm that NO flags are visible before\n"
        "using it as a negative YOLO training example.\n"
        "No empty YOLO labels were created by this script.\n"
        "See CREDITS.csv for individual source, author and licence information.\n",
        encoding="utf-8",
    )
    return note_path


def make_zip(category: str, category_dir: Path, zip_path: Path) -> None:
    image_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    image_paths = sorted(
        path for path in category_dir.iterdir()
        if path.is_file() and path.suffix.lower() in image_extensions
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in image_paths:
            archive.write(path, arcname=f"{category}/{path.name}")
        for filename in ("CREDITS.csv", "REVIEW_REQUIRED.txt"):
            path = category_dir / filename
            if path.exists():
                archive.write(path, arcname=f"{category}/{filename}")


def print_rejection_summary(rejection_counts: Counter[str]) -> None:
    if not rejection_counts:
        print("    Rejection summary: no rejected candidates before target was met.")
        return
    print("    Rejection reasons:")
    for reason, count in rejection_counts.most_common():
        print(f"      {count:>3}  {reason}")


# ---------------------------------------------------------------------------
# MAIN WORKFLOW
# ---------------------------------------------------------------------------


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    ZIP_DIR.mkdir(parents=True, exist_ok=True)
    SHEET_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("DAY 15 — REAL MOTORSPORT PHOTOGRAPH COLLECTION (VERSION 2)")
    print("Output folder: day15_real_candidates_v2 (old folders are not changed)")
    print(f"Target: {TARGET_PER_CATEGORY} images per category; {len(CATEGORIES) * TARGET_PER_CATEGORY} total")
    print(f"Minimum dimension: {MIN_DIMENSION}px on both sides")
    print(f"Request spacing: {MIN_SECONDS_BETWEEN_REQUESTS:.1f} seconds")
    print("Accepted licences: CC BY, CC BY-SA, CC0 and public domain")
    print("CC BY-NC and CC BY-ND are rejected")
    print("No YOLO labels are created; inspect images for flags first.")
    print("=" * 72)

    all_sha256: set[str] = set()
    all_phashes: list[int] = []
    final_summary: list[tuple[str, int, Path]] = []

    for category, source_categories in CATEGORIES.items():
        print(f"\n--- {category} ---")
        category_dir = OUTPUT_ROOT / category
        category_dir.mkdir(parents=True, exist_ok=True)

        # Keep files already present in this new v2 output directory. This makes
        # a rerun non-destructive; only new unique candidates are added.
        existing_images = sorted(
            path for path in category_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        accepted: list[dict[str, Any]] = []
        rejection_counts: Counter[str] = Counter()

        # If rerunning, count current images toward this category target and
        # seed global duplicate checking with their contents.
        for existing_path in existing_images:
            raw_existing = existing_path.read_bytes()
            digest = hashlib.sha256(raw_existing).hexdigest()
            if digest not in all_sha256:
                all_sha256.add(digest)
                decoded_existing = cv2.imdecode(np.frombuffer(raw_existing, dtype=np.uint8), cv2.IMREAD_COLOR)
                if decoded_existing is not None:
                    all_phashes.append(perceptual_hash(decoded_existing))

        titles_to_sources: dict[str, str] = {}
        for source_category in source_categories:
            print(f"  Reading category: {source_category}")
            try:
                file_titles = get_category_file_titles(source_category)
            except CommonsRateLimitError as exc:
                print(f"\nSTOPPED SAFELY: {exc}")
                print("The partial output folder has been preserved.")
                return
            except Exception as exc:
                print(f"    Could not read this category: {type(exc).__name__}: {exc}")
                continue

            print(f"    Commons returned {len(file_titles)} direct file entries.")
            for file_title in file_titles:
                titles_to_sources.setdefault(file_title, source_category)

        titles = list(titles_to_sources)
        if not titles:
            print("  No direct file entries were found for this category.")

        # Read image metadata in batches. The previous script silently rejected
        # every candidate. This version prints filter reasons and counts.
        pages: list[dict[str, Any]] = []
        if titles:
            try:
                pages = get_image_metadata(titles)
            except CommonsRateLimitError as exc:
                print(f"\nSTOPPED SAFELY: {exc}")
                print("The partial output folder has been preserved.")
                return
            except Exception as exc:
                print(f"  Metadata request failed: {type(exc).__name__}: {exc}")

        print(f"  Metadata returned for {len(pages)} files.")
        if titles and not pages:
            print("  WARNING: file titles were found, but the metadata response contained no pages.")

        # Review candidates in the metadata order until we fill the target.
        for page in pages:
            image_count_now = len(existing_images) + len(accepted)
            if image_count_now >= TARGET_PER_CATEGORY:
                break

            title = str(page.get("title", "<untitled>"))
            source_category = titles_to_sources.get(title, "Wikimedia Commons category")
            try:
                candidate = decide_and_download(
                    page,
                    category,
                    source_category,
                    rejection_counts,
                )
            except CommonsRateLimitError as exc:
                print(f"\nSTOPPED SAFELY: {exc}")
                print("The partial output folder has been preserved.")
                return

            if candidate is None:
                continue

            if candidate["sha256"] in all_sha256:
                rejection_counts["Exact duplicate image"] += 1
                print(f"    REJECT {title}: exact duplicate")
                continue

            if any(
                hamming_distance(candidate["phash"], previous_hash) <= PHASH_DISTANCE_LIMIT
                for previous_hash in all_phashes
            ):
                rejection_counts["Near-duplicate image"] += 1
                print(f"    REJECT {title}: near duplicate")
                continue

            index = len(existing_images) + len(accepted) + 1
            filename = (
                f"{category}_{index:02d}_"
                f"{candidate['filename_stem']}{candidate['suffix']}"
            )
            image_path = category_dir / filename
            image_path.write_bytes(candidate["bytes"])
            candidate["filename"] = filename
            accepted.append(candidate)
            all_sha256.add(candidate["sha256"])
            all_phashes.append(candidate["phash"])
            print(
                f"    ACCEPT {index:02d}: {title} "
                f"({candidate['width']}x{candidate['height']}; {candidate['licence']})"
            )

        # Preserve existing candidates but add metadata rows for this run.
        credits_path = write_credit_csv(category_dir, accepted)
        review_note = write_review_note(category_dir, category, len(existing_images) + len(accepted))

        image_paths = sorted(
            path for path in category_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if image_paths:
            contact_sheet_path = SHEET_DIR / f"{category}_review.jpg"
            create_contact_sheet(image_paths, contact_sheet_path, f"{category}: {len(image_paths)} candidates — REVIEW FLAGS")
            print(f"  Contact sheet: {contact_sheet_path}")

        zip_path = ZIP_DIR / f"{category}.zip"
        make_zip(category, category_dir, zip_path)
        total_in_category = len(image_paths)
        final_summary.append((category, total_in_category, zip_path))
        print(f"  ZIP created: {zip_path} [{total_in_category}/{TARGET_PER_CATEGORY} images]")
        print_rejection_summary(rejection_counts)

    print("\n" + "=" * 72)
    print("DAY 15 COLLECTION SUMMARY")
    total_images = 0
    for category, count, zip_path in final_summary:
        print(f"{category}: {count}/{TARGET_PER_CATEGORY} images | {zip_path}")
        total_images += count
    print(f"TOTAL: {total_images}/{len(CATEGORIES) * TARGET_PER_CATEGORY} image candidates")
    print(f"ZIP folder: {ZIP_DIR.resolve()}")
    print(f"Contact sheets: {SHEET_DIR.resolve()}")
    print("Reminder: inspect all images and confirm there are no flags before creating empty YOLO labels.")
    print("=" * 72)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by user. Existing files were not deliberately deleted.")
    except Exception as exc:
        print(f"\nUNEXPECTED ERROR: {type(exc).__name__}: {exc}")
        raise
