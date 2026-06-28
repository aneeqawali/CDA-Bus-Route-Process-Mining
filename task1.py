import re
import csv
import time
import logging
import argparse
from urllib.parse import urljoin
import requests
import pdfplumber
from io import BytesIO
from pathlib import Path
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

CDA_BASE        = "https://www.cda.gov.pk"
CDA_TRANSIT_URL = "https://www.cda.gov.pk/cdaTransitMap"
OUTPUT_CSV      = "routes.csv"

CSV_COLUMNS = [
    "route_id", "short_name", "long_name", "direction",
    "total_trips", "average_headway_min",
    "trip_id", "trip_start_time", "stop_sequence",
    "stop_name", "arrival_time", "departure_time", "source_file",
]

TIME_RE = re.compile(r"\b\d{2}:\d{2}:\d{2}\b")
TRIP_RE = re.compile(r"^([\w][\w\-]*-\d+)\s+(\d{2}:\d{2}:\d{2})$")


def clean(t):
    return " ".join((t or "").split()).strip()


def fix_concat(line):
    """Insert space where stop name runs directly into a time.
    e.g. 'Police Foundation Metro Station06:01:50 06:02:10'
      -> 'Police Foundation Metro Station 06:01:50 06:02:10'
    """
    return re.sub(r"([A-Za-z])(\d{2}:\d{2}:\d{2})", r"\1 \2", line)


def parse_header(lines):
    meta = {"route_id": "", "short_name": "", "long_name": "",
            "direction": "", "total_trips": "", "average_headway_min": ""}
    key_map = {
        "route id":        "route_id",
        "short name":      "short_name",
        "long name":       "long_name",
        "direction":       "direction",
        "total trips":     "total_trips",
        "average headway": "average_headway_min",
    }
    for line in lines:
        lower = line.lower()
        for kw, field in key_map.items():
            if lower.startswith(kw):
                value = clean(line[len(kw):].lstrip(" :\t"))
                value = re.sub(r"\(min\)", "", value, flags=re.I).strip()
                if value:
                    meta[field] = value
                break
    return meta


def extract_words_as_lines(page):
    """Fallback: reconstruct lines from word x/y positions."""
    try:
        words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
    except Exception:
        return []
    buckets = {}
    for w in words:
        key = round(w["top"] / 3) * 3
        buckets.setdefault(key, []).append(w)
    return [" ".join(w["text"] for w in sorted(v, key=lambda x: x["x0"]))
            for v in [buckets[k] for k in sorted(buckets)]]


def parse_pdf_bytes(pdf_bytes, source_name):
    rows = []

    with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
        all_lines = []
        for page in pdf.pages:
            # extract_text() is the most reliable for CDA PDFs
            text = page.extract_text() or ""
            if text:
                for ln in text.splitlines():
                    c = clean(fix_concat(ln))
                    if c:
                        all_lines.append(c)
            else:
                # Fallback if no text layer
                for ln in extract_words_as_lines(page):
                    c = clean(fix_concat(ln))
                    if c:
                        all_lines.append(c)

        # Drop adjacent duplicates that appear at page boundaries
        deduped, prev = [], None
        for ln in all_lines:
            if ln != prev:
                deduped.append(ln)
            prev = ln
        all_lines = deduped

        if not all_lines:
            log.warning("No text extracted from %s", source_name)
            return rows

        meta = parse_header(all_lines[:30])

        current_trip_id    = ""
        current_trip_start = ""
        stop_seq           = 0
        in_stop_table      = False
        i = 0

        while i < len(all_lines):
            line = all_lines[i]

            # ── "Trip ID  Start Time" header row ─────────────────────────
            if re.search(r"trip\s+id", line, re.I) and re.search(r"start\s+time", line, re.I):
                in_stop_table = False
                i += 1
                continue

            # ── Trip row: "176064-0 06:00:00" ────────────────────────────
            m = TRIP_RE.match(line)
            if m:
                current_trip_id    = m.group(1)
                current_trip_start = m.group(2)
                stop_seq           = 0
                in_stop_table      = False
                i += 1
                continue

            # ── Column header: "stop_name arrival_time departure_time" ───
            if re.search(r"stop_name|stop name", line, re.I) and \
               re.search(r"arrival", line, re.I):
                in_stop_table = True
                i += 1
                continue

            # ── Stop data row ─────────────────────────────────────────────
            if current_trip_id and in_stop_table:
                times = TIME_RE.findall(line)
                if len(times) >= 2:
                    arr  = times[-2]
                    dep  = times[-1]
                    name = TIME_RE.sub("", line).strip(" -:\t")
                    name = re.sub(r"\s{2,}", " ", name).strip()
                    if name:
                        stop_seq += 1
                        rows.append({
                            **meta,
                            "trip_id":         current_trip_id,
                            "trip_start_time": current_trip_start,
                            "stop_sequence":   stop_seq,
                            "stop_name":       name,
                            "arrival_time":    arr,
                            "departure_time":  dep,
                            "source_file":     source_name,
                        })
            i += 1

    return rows


def discover_route_table():
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    resp = session.get(CDA_TRANSIT_URL, timeout=30)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    routes = []

    for tr in soup.find_all("tr"):
        cells = tr.find_all("td")
        if len(cells) < 6:
            continue

        route_no = clean(cells[0].get_text(" ", strip=True))
        short_name = clean(cells[1].get_text(" ", strip=True))
        long_name = clean(cells[2].get_text(" ", strip=True))
        direction = clean(cells[3].get_text(" ", strip=True))
        headway = clean(cells[4].get_text(" ", strip=True))
        link = tr.find("a", href=True)
        detail_url = link["href"] if link else ""

        if short_name:
            routes.append({
                "route_no": route_no,
                "short_name": short_name,
                "long_name": long_name,
                "direction": direction,
                "average_headway_min": headway,
                "detail_url": detail_url,
            })

    return routes


def make_metadata_row(route):
    return {
        "route_id": route["short_name"],
        "short_name": route["short_name"],
        "long_name": route["long_name"],
        "direction": route["direction"],
        "total_trips": "",
        "average_headway_min": route["average_headway_min"],
        "trip_id": f"{route['short_name']}-meta",
        "trip_start_time": "00:00:00",
        "stop_sequence": 0,
        "stop_name": route["long_name"],
        "arrival_time": "00:00:00",
        "departure_time": "00:00:00",
        "source_file": "CDA_ROUTE_TABLE",
    }


# ── Downloader ────────────────────────────────────────────────────────────────
def discover_pdf_urls():
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    try:
        resp = session.get(CDA_TRANSIT_URL, timeout=30)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        links = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if ".pdf" in href.lower():
                links.append((Path(href.split("?")[0]).name, urljoin(CDA_TRANSIT_URL, href)))
        for tag in soup.find_all(["iframe", "embed"], src=True):
            src = tag["src"]
            if ".pdf" in src.lower():
                links.append((Path(src.split("?")[0]).name, urljoin(CDA_TRANSIT_URL, src)))
        if links:
            log.info("Found %d PDF links on CDA portal.", len(links))
            return list({url: (f, url) for f, url in links}.values())
    except Exception as exc:
        log.error("Scrape failed: %s", exc)

    log.info("Using fallback URL patterns.")
    urls = []
    for pfx in ["FR", "ST", "BRT"]:
        for n in range(1, 30):
            for d in ["Forward", "Backward"]:
                fname = f"{pfx}-{n:02d}_{d}.pdf"
                urls.append((fname, f"{CDA_BASE}/uploads/transit/{fname}"))
    return urls


def download_pdf(url, session, retries=3):
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code == 200 and resp.content[:4] == b"%PDF":
                return resp.content
            if resp.status_code == 404:
                return None
        except requests.RequestException as exc:
            log.warning("Attempt %d failed for %s: %s", attempt, url, exc)
        time.sleep(2 ** attempt)
    return None


def parse_local_directory(directory):
    all_rows = []
    pdf_files = sorted(Path(directory).glob("*.pdf"))
    if not pdf_files:
        pdf_files = sorted(Path(directory).glob("*.PDF"))
    log.info("Found %d PDFs in %s", len(pdf_files), directory)
    for pdf_path in pdf_files:
        log.info("Parsing: %s", pdf_path.name)
        try:
            rows = parse_pdf_bytes(pdf_path.read_bytes(), pdf_path.name)
            log.info("  → %d rows", len(rows))
            all_rows.extend(rows)
        except Exception as exc:
            log.error("  ✗ %s: %s", pdf_path.name, exc)
    return all_rows


def write_csv(rows, output_path):
    if not rows:
        log.warning("No data to write.")
        return
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    log.info("Wrote %d rows → %s", len(rows), output_path)


def main():
    parser = argparse.ArgumentParser(description="CDA Bus Route PDF Extractor")
    parser.add_argument("--local", metavar="DIR",
                        help="Parse PDFs from a local directory instead of downloading.")
    parser.add_argument("--output", default=OUTPUT_CSV,
                        help=f"Output CSV path (default: {OUTPUT_CSV})")
    args = parser.parse_args()

    if args.local:
        all_rows = parse_local_directory(args.local)
    else:
        pdf_urls = discover_pdf_urls()
        session  = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0"})
        all_rows = []
        for fname, url in pdf_urls:
            log.info("Downloading: %s", url)
            pdf_bytes = download_pdf(url, session)
            if pdf_bytes is None:
                continue
            try:
                rows = parse_pdf_bytes(pdf_bytes, fname)
                log.info("  → %d rows from %s", len(rows), fname)
                all_rows.extend(rows)
            except Exception as exc:
                log.error("  ✗ %s: %s", fname, exc)
            time.sleep(0.5)

        present_routes = {row.get("short_name", "") for row in all_rows if row.get("short_name")}
        route_table = discover_route_table()
        missing_routes = [route for route in route_table if route["short_name"] not in present_routes]
        if missing_routes:
            log.info("Adding %d metadata-only routes from CDA route table.", len(missing_routes))
            for route in missing_routes:
                all_rows.append(make_metadata_row(route))

    write_csv(all_rows, args.output)
    print(f"\n  Done! {len(all_rows)} records → {args.output}")


if __name__ == "__main__":
    main()