"""
Крок 1: Дослідження загальної бази ЄДРСР (`edrsr.duckdb`, усі роки 2006–2026)
за статтями КК України про тероризм (ст. 258, 258-1, 258-2, 258-3, 258-4, 258-5, 258-6)
та побудова відтворюваного корпусу судових рішень.

Що робить скрипт:
1. Витягує 100% дедуплікованих метаданих рішень за 13 кодами категорій (старий та новий довідники ЄДРСР),
   включно з відновленням `doc_url` із попередніх зрізів бази, якщо в останньому зрізі поле порожнє.
2. Відокремлює кримінальне судочинство (`justice_kind = '2'`) від поодиноких некримінальних аномалій реєстру.
3. Генерує повні статистичні зрізи (за статтями, роками, формами рішень, інстанціями, регіонами, судами).
4. Завантажує повні тексти (UTF-8 `.txt`, із підтримкою resume) для всього корпусу підсумкових рішень:
   - усі доступні вироки (`texts/verdicts/`),
   - усі доступні постанови апеляційної/касаційної інстанцій (`texts/postanovy/`).
5. Формує готові індекси/черги (`queues/`) для подальшого аналізу або LLM-екстракції.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import requests

# Configure local paths via environment variables before running Step 1:
#   EDRSR_DOWNLOADER_ROOT — path to edrsr_downloader (containing data/edrsr.duckdb)
#   TERRORISM_CORPUS_DIR  — output directory for downloaded texts & metadata
DOWNLOADER_ROOT = Path(os.environ.get("EDRSR_DOWNLOADER_ROOT", "./edrsr_downloader"))
if DOWNLOADER_ROOT.exists():
    sys.path.insert(0, str(DOWNLOADER_ROOT))
from app.config import USER_AGENT  # noqa: E402
from app.text_extractor import extract_text_from_bytes  # noqa: E402

DB_PATH = Path(os.environ.get("EDRSR_DB_PATH", str(DOWNLOADER_ROOT / "data" / "edrsr.duckdb")))
PROJECT_DIR = Path(os.environ.get("TERRORISM_CORPUS_DIR", str(Path(__file__).resolve().parent.parent)))

META_DIR = PROJECT_DIR / "metadata"
ANALYTICS_DIR = PROJECT_DIR / "analytics"
TEXTS_VERDICTS_DIR = PROJECT_DIR / "texts" / "verdicts"
TEXTS_POSTANOVY_DIR = PROJECT_DIR / "texts" / "postanovy"
LOGS_DIR = PROJECT_DIR / "logs"
QUEUES_DIR = PROJECT_DIR / "queues"

# Повний мапінг кодів категорій ЄДРСР (старий + новий довідник) для ст. 258..258-6 КК України
ARTICLE_ORDER = [
    "ст. 258",
    "ст. 258-1",
    "ст. 258-2",
    "ст. 258-3",
    "ст. 258-4",
    "ст. 258-5",
    "ст. 258-6",
]

TARGET_CODES: Dict[str, Tuple[str, str, str]] = {
    "2058":  ("ст. 258",   "Терористичний акт", "legacy"),
    "40656": ("ст. 258",   "Терористичний акт", "current"),
    "5314":  ("ст. 258-1", "Втягнення у вчинення терористичного акту", "legacy"),
    "40657": ("ст. 258-1", "Втягнення у вчинення терористичного акту", "current"),
    "5315":  ("ст. 258-2", "Публічні заклики до вчинення терористичного акту", "legacy"),
    "40658": ("ст. 258-2", "Публічні заклики до вчинення терористичного акту", "current"),
    "5316":  ("ст. 258-3", "Створення терористичної групи чи терористичної організації", "legacy"),
    "40659": ("ст. 258-3", "Створення терористичної групи чи терористичної організації", "current"),
    "5317":  ("ст. 258-4", "Сприяння вчиненню терористичного акту", "legacy"),
    "40660": ("ст. 258-4", "Сприяння вчиненню терористичного акту", "current"),
    "5318":  ("ст. 258-5", "Фінансування тероризму", "legacy"),
    "40661": ("ст. 258-5", "Фінансування тероризму", "current"),
    "13680": ("ст. 258-6", "Перетинання державного кордону України з терористичною метою", "current"),
}

DECISION_COLS = [
    "doc_id", "cause_num", "adjudication_date", "receipt_date", "ds_year",
    "justice_kind", "justice_name", "judgment_code", "judgment_name",
    "court_code", "court_name", "instance_code", "instance_name",
    "region_code", "region_name", "category_code", "category_name",
    "article", "article_title", "judge", "doc_url", "url_recovered_from_earlier_slice",
]


def setup_directories() -> None:
    for d in [META_DIR, ANALYTICS_DIR, TEXTS_VERDICTS_DIR, TEXTS_POSTANOVY_DIR, LOGS_DIR, QUEUES_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def export_metadata_and_stats() -> Tuple[List[Dict[str, str]], List[Dict[str, str]], Dict[str, Any]]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("PRAGMA disable_progress_bar;")

    con.execute("CREATE TEMP TABLE target_cats (category_code VARCHAR, article VARCHAR, article_title VARCHAR, vocab VARCHAR)")
    con.executemany(
        "INSERT INTO target_cats VALUES (?, ?, ?, ?)",
        [(code, art, title, vocab) for code, (art, title, vocab) in TARGET_CODES.items()],
    )

    # Save category mapping with raw/dedup counts
    map_rows = con.execute("""
        SELECT tc.article, tc.article_title, tc.category_code, cc.name AS db_category_name, tc.vocab
        FROM target_cats tc
        LEFT JOIN cause_categories cc ON tc.category_code = cc.category_code
        ORDER BY tc.article, CAST(tc.category_code AS INTEGER)
    """).fetchall()
    write_csv(
        META_DIR / "category_mapping.csv",
        ["article", "article_title", "category_code", "db_category_name", "vocab"],
        [dict(zip(["article", "article_title", "category_code", "db_category_name", "vocab"], r)) for r in map_rows],
    )

    # Deduplicate all rows across all years (2006–2026), preserving latest metadata AND recovering non-empty doc_url from any slice
    sql = """
        WITH matched AS (
            SELECT
                d.doc_id,
                d.cause_num,
                CAST(d.adjudication_date AS VARCHAR) AS adjudication_date,
                CAST(d.receipt_date AS VARCHAR) AS receipt_date,
                dm.year AS ds_year,
                CAST(d.dataset_id AS INTEGER) AS ds_id_int,
                d.justice_kind,
                jk.name AS justice_name,
                d.judgment_code,
                jf.name AS judgment_name,
                d.court_code,
                c.name AS court_name,
                c.instance_code,
                i.name AS instance_name,
                c.region_code,
                r.name AS region_name,
                d.category_code,
                cc.name AS category_name,
                tc.article,
                tc.article_title,
                d.judge,
                coalesce(trim(d.doc_url), '') AS doc_url
            FROM documents d
            JOIN datasets_meta dm ON d.dataset_id = dm.dataset_id
            JOIN target_cats tc ON d.category_code = tc.category_code
            LEFT JOIN cause_categories cc ON d.category_code = cc.category_code
            LEFT JOIN justice_kinds jk ON d.justice_kind = jk.justice_kind
            LEFT JOIN courts c ON d.court_code = c.court_code
            LEFT JOIN instances i ON c.instance_code = i.instance_code
            LEFT JOIN regions r ON c.region_code = r.region_code
            LEFT JOIN judgment_forms jf ON d.judgment_code = jf.judgment_code
        ),
        url_best AS (
            SELECT
                doc_id,
                ARG_MAX(doc_url, ds_year * 100000 + ds_id_int) FILTER (WHERE doc_url != '') AS best_url
            FROM matched
            GROUP BY doc_id
        ),
        ranked AS (
            SELECT
                m.*,
                coalesce(ub.best_url, '') AS best_url,
                ROW_NUMBER() OVER (PARTITION BY m.doc_id ORDER BY m.ds_year DESC, m.ds_id_int DESC) AS rn
            FROM matched m
            LEFT JOIN url_best ub ON m.doc_id = ub.doc_id
        )
        SELECT
            doc_id, cause_num, adjudication_date, receipt_date, ds_year,
            justice_kind, justice_name, judgment_code, judgment_name,
            court_code, court_name, instance_code, instance_name,
            region_code, region_name, category_code, category_name,
            article, article_title, judge,
            CASE WHEN doc_url != '' THEN doc_url ELSE best_url END AS final_url,
            CASE WHEN doc_url = '' AND best_url != '' THEN 1 ELSE 0 END AS url_recovered_from_earlier_slice
        FROM ranked
        WHERE rn = 1
        ORDER BY ds_year DESC, adjudication_date DESC, doc_id DESC
    """
    rows_raw = con.execute(sql).fetchall()
    db_years = con.execute("SELECT MIN(year), MAX(year), COUNT(*), SUM(row_count) FROM datasets_meta").fetchone()
    con.close()

    all_dedup = [dict(zip(DECISION_COLS, ["" if v is None else str(v) for v in r])) for r in rows_raw]
    crim_rows = [r for r in all_dedup if r["justice_kind"] == "2"]
    non_crim_rows = [r for r in all_dedup if r["justice_kind"] != "2"]

    verdicts_all = [r for r in crim_rows if r["judgment_code"] == "1"]
    verdicts_url = [r for r in verdicts_all if r["doc_url"]]
    postanovy_all = [r for r in crim_rows if r["judgment_code"] == "2"]
    postanovy_url = [r for r in postanovy_all if r["doc_url"]]
    ukhvaly_all = [r for r in crim_rows if r["judgment_code"] == "5"]

    write_csv(META_DIR / "all_decisions_258_criminal_all_years.csv", DECISION_COLS, crim_rows)
    write_csv(META_DIR / "non_criminal_anomalies.csv", DECISION_COLS, non_crim_rows)
    write_csv(META_DIR / "verdicts_258_all_meta.csv", DECISION_COLS, verdicts_all)
    write_csv(META_DIR / "verdicts_258_with_url.csv", DECISION_COLS, verdicts_url)
    write_csv(META_DIR / "postanovy_258_all_meta.csv", DECISION_COLS, postanovy_all)
    write_csv(META_DIR / "postanovy_258_with_url.csv", DECISION_COLS, postanovy_url)
    write_csv(META_DIR / "ukhvaly_258_all_meta.csv", DECISION_COLS, ukhvaly_all)

    # --- Analytics tables (based on criminal corpus) ---
    # 1. By article (including ст. 258-6 with 0)
    article_titles = {art: title for (_, (art, title, _)) in TARGET_CODES.items()}
    by_art_rows = []
    for art in ARTICLE_ORDER:
        sub = [r for r in crim_rows if r["article"] == art]
        v_sub = [r for r in sub if r["judgment_code"] == "1"]
        p_sub = [r for r in sub if r["judgment_code"] == "2"]
        u_sub = [r for r in sub if r["judgment_code"] == "5"]
        years = [int(r["ds_year"]) for r in sub if r["ds_year"].isdigit()]
        by_art_rows.append({
            "article": art,
            "article_title": article_titles[art],
            "total_decisions": len(sub),
            "unique_cases": len({r["cause_num"] for r in sub if r["cause_num"]}),
            "with_url": sum(1 for r in sub if r["doc_url"]),
            "url_recovered": sum(1 for r in sub if r["url_recovered_from_earlier_slice"] == "1"),
            "verdicts_total": len(v_sub),
            "verdicts_with_url": sum(1 for r in v_sub if r["doc_url"]),
            "postanovy_total": len(p_sub),
            "postanovy_with_url": sum(1 for r in p_sub if r["doc_url"]),
            "ukhvaly_total": len(u_sub),
            "ukhvaly_with_url": sum(1 for r in u_sub if r["doc_url"]),
            "other_forms": len(sub) - len(v_sub) - len(p_sub) - len(u_sub),
            "min_year": min(years) if years else "",
            "max_year": max(years) if years else "",
        })
    write_csv(ANALYTICS_DIR / "stats_by_article.csv", list(by_art_rows[0].keys()), by_art_rows)

    # 2. By year
    years_all = sorted({int(r["ds_year"]) for r in crim_rows if r["ds_year"].isdigit()})
    by_year_rows = []
    for yr in years_all:
        sub = [r for r in crim_rows if r["ds_year"] == str(yr)]
        v_sub = [r for r in sub if r["judgment_code"] == "1"]
        p_sub = [r for r in sub if r["judgment_code"] == "2"]
        u_sub = [r for r in sub if r["judgment_code"] == "5"]
        by_year_rows.append({
            "year": yr,
            "total_decisions": len(sub),
            "with_url": sum(1 for r in sub if r["doc_url"]),
            "verdicts_total": len(v_sub),
            "verdicts_with_url": sum(1 for r in v_sub if r["doc_url"]),
            "postanovy_total": len(p_sub),
            "postanovy_with_url": sum(1 for r in p_sub if r["doc_url"]),
            "ukhvaly_total": len(u_sub),
        })
    write_csv(ANALYTICS_DIR / "stats_by_year.csv", list(by_year_rows[0].keys()), by_year_rows)

    # 3. By year x article
    by_ya_rows = []
    for yr in years_all:
        row: Dict[str, Any] = {"year": yr}
        for art in ARTICLE_ORDER:
            sub = [r for r in crim_rows if r["ds_year"] == str(yr) and r["article"] == art]
            row[f"{art}_all"] = len(sub)
            row[f"{art}_verdicts"] = sum(1 for r in sub if r["judgment_code"] == "1")
        by_ya_rows.append(row)
    write_csv(ANALYTICS_DIR / "stats_by_year_article.csv", list(by_ya_rows[0].keys()), by_ya_rows)

    # 4. By judgment form
    jf_counter = Counter((r["judgment_code"], r["judgment_name"]) for r in crim_rows)
    jf_rows = []
    for (jc, jn), cnt in jf_counter.most_common():
        sub = [r for r in crim_rows if r["judgment_code"] == jc]
        jf_rows.append({
            "judgment_code": jc,
            "judgment_name": jn,
            "total_decisions": cnt,
            "with_url": sum(1 for r in sub if r["doc_url"]),
            "share_pct": round(cnt / len(crim_rows) * 100, 2) if crim_rows else 0.0,
        })
    write_csv(ANALYTICS_DIR / "stats_by_judgment_form.csv", list(jf_rows[0].keys()), jf_rows)

    # 5. By instance
    inst_counter = Counter((r["instance_code"], r["instance_name"]) for r in crim_rows)
    inst_rows = []
    for (ic, iname), cnt in inst_counter.most_common():
        sub = [r for r in crim_rows if r["instance_code"] == ic]
        inst_rows.append({
            "instance_code": ic,
            "instance_name": iname,
            "total_decisions": cnt,
            "verdicts_total": sum(1 for r in sub if r["judgment_code"] == "1"),
            "postanovy_total": sum(1 for r in sub if r["judgment_code"] == "2"),
            "ukhvaly_total": sum(1 for r in sub if r["judgment_code"] == "5"),
        })
    write_csv(ANALYTICS_DIR / "stats_by_instance.csv", list(inst_rows[0].keys()), inst_rows)

    # 6. By region
    reg_counter = Counter(r["region_name"] or "(не вказано)" for r in crim_rows)
    reg_rows = []
    for reg, cnt in reg_counter.most_common():
        sub = [r for r in crim_rows if (r["region_name"] or "(не вказано)") == reg]
        reg_rows.append({
            "region_name": reg,
            "total_decisions": cnt,
            "verdicts_total": sum(1 for r in sub if r["judgment_code"] == "1"),
            "verdicts_with_url": sum(1 for r in sub if r["judgment_code"] == "1" and r["doc_url"]),
            "postanovy_total": sum(1 for r in sub if r["judgment_code"] == "2"),
        })
    write_csv(ANALYTICS_DIR / "stats_by_region.csv", list(reg_rows[0].keys()), reg_rows)

    # 7. Top courts
    court_counter = Counter((r["court_code"], r["court_name"], r["region_name"]) for r in crim_rows)
    court_rows = []
    for (ccode, cname, rname), cnt in court_counter.most_common(50):
        sub = [r for r in crim_rows if r["court_code"] == ccode]
        court_rows.append({
            "court_code": ccode,
            "court_name": cname,
            "region_name": rname,
            "total_decisions": cnt,
            "verdicts_total": sum(1 for r in sub if r["judgment_code"] == "1"),
            "postanovy_total": sum(1 for r in sub if r["judgment_code"] == "2"),
        })
    write_csv(ANALYTICS_DIR / "stats_top_courts.csv", list(court_rows[0].keys()), court_rows)

    summary: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "database_span": {
            "min_year": db_years[0],
            "max_year": db_years[1],
            "datasets_count": db_years[2],
            "total_raw_rows_in_db": db_years[3],
        },
        "criminal_corpus": {
            "total_decisions": len(crim_rows),
            "unique_cases": len({r["cause_num"] for r in crim_rows if r["cause_num"]}),
            "with_url": sum(1 for r in crim_rows if r["doc_url"]),
            "url_recovered_from_earlier_slice": sum(1 for r in crim_rows if r["url_recovered_from_earlier_slice"] == "1"),
            "verdicts_total": len(verdicts_all),
            "verdicts_with_url": len(verdicts_url),
            "postanovy_total": len(postanovy_all),
            "postanovy_with_url": len(postanovy_url),
            "ukhvaly_total": len(ukhvaly_all),
            "ukhvaly_with_url": sum(1 for r in ukhvaly_all if r["doc_url"]),
        },
        "non_criminal_anomalies": len(non_crim_rows),
        "by_article": by_art_rows,
        "by_judgment_form": jf_rows,
        "by_instance": inst_rows,
    }
    return verdicts_url, postanovy_url, summary


class TextDownloader:
    def __init__(self, out_dir: Path, log_path: Path, workers: int = 12, timeout_sec: int = 25, max_retries: int = 3):
        self.out_dir = out_dir
        self.log_path = log_path
        self.workers = workers
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self._tl = threading.local()

    def _session(self) -> requests.Session:
        s = getattr(self._tl, "session", None)
        if s is None:
            s = requests.Session()
            s.headers.update({"User-Agent": USER_AGENT})
            adapter = requests.adapters.HTTPAdapter(pool_connections=self.workers, pool_maxsize=self.workers * 2)
            s.mount("http://", adapter)
            s.mount("https://", adapter)
            self._tl.session = s
        return s

    def _process_one(self, row: Dict[str, str]) -> Tuple[str, str, str, str, str]:
        doc_id = row["doc_id"].strip()
        art = row["article"].strip()
        url = row["doc_url"].strip()
        out_path = self.out_dir / f"{doc_id}.txt"

        if out_path.exists() and out_path.stat().st_size > 0:
            return doc_id, art, "already_present", str(out_path), ""

        if not url:
            return doc_id, art, "no_url", "", "empty url"

        sess = self._session()
        raw_bytes = None
        ctype = ""
        err = ""
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = sess.get(url, timeout=self.timeout_sec, allow_redirects=True)
                if resp.ok:
                    raw_bytes = resp.content
                    ctype = resp.headers.get("Content-Type", "")
                    break
                err = f"HTTP {resp.status_code}"
                if resp.status_code == 404:
                    break
            except Exception as e:
                err = str(e)
            time.sleep(min(2 ** (attempt - 1), 6) * 0.4)

        if raw_bytes is None:
            return doc_id, art, "http_error", "", err

        try:
            text, _ext = extract_text_from_bytes(raw_bytes, url=url, content_type=ctype)
        except Exception as e:
            return doc_id, art, "parse_error", "", str(e)

        if not text or not text.strip():
            return doc_id, art, "empty_text", "", "empty after extract"

        out_path.write_text(text, encoding="utf-8")
        return doc_id, art, "downloaded_ok", str(out_path), ""

    def run(self, rows: List[Dict[str, str]]) -> Dict[str, Any]:
        status_counts = Counter()
        by_art_ok = Counter()
        errors: List[Dict[str, str]] = []

        with self.log_path.open("w", encoding="utf-8-sig", newline="") as lf:
            w = csv.writer(lf)
            w.writerow(["timestamp", "doc_id", "article", "status", "path", "error"])
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futs = [pool.submit(self._process_one, r) for r in rows]
                for fut in as_completed(futs):
                    doc_id, art, status, fpath, err = fut.result()
                    status_counts[status] += 1
                    if status in {"already_present", "downloaded_ok"}:
                        by_art_ok[art] += 1
                    else:
                        errors.append({"doc_id": doc_id, "article": art, "status": status, "error": err})
                    w.writerow([datetime.now().isoformat(timespec="seconds"), doc_id, art, status, fpath, err])

        return {
            "requested": len(rows),
            "status_counts": dict(status_counts),
            "ready_texts_by_article": dict(by_art_ok),
            "ready_texts_total": sum(by_art_ok.values()),
            "error_count": len(errors),
            "errors_sample": errors[:15],
        }


def build_queue(rows: List[Dict[str, str]], texts_dir: Path, out_csv: Path, segment: str) -> List[Dict[str, str]]:
    queue_cols = [
        "doc_id", "cause_num", "adjudication_date", "ds_year", "article", "article_title",
        "judgment_code", "judgment_name", "court_name", "region_name", "instance_code",
        "instance_name", "segment", "txt_path", "char_len",
    ]
    queue_rows = []
    for r in rows:
        txt_path = texts_dir / f"{r['doc_id']}.txt"
        if txt_path.exists() and txt_path.stat().st_size > 0:
            char_len = len(txt_path.read_text(encoding="utf-8", errors="ignore"))
            queue_rows.append({
                "doc_id": r["doc_id"],
                "cause_num": r["cause_num"],
                "adjudication_date": r["adjudication_date"],
                "ds_year": r["ds_year"],
                "article": r["article"],
                "article_title": r["article_title"],
                "judgment_code": r["judgment_code"],
                "judgment_name": r["judgment_name"],
                "court_name": r["court_name"],
                "region_name": r["region_name"],
                "instance_code": r["instance_code"],
                "instance_name": r["instance_name"],
                "segment": segment,
                "txt_path": str(txt_path),
                "char_len": str(char_len),
            })
    write_csv(out_csv, queue_cols, queue_rows)
    return queue_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true", help="Only export metadata and statistics")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    t0 = time.time()
    setup_directories()
    print("[1/3] Exporting deduplicated metadata & macro statistics from edrsr.duckdb...")
    verdicts_url, postanovy_url, summary = export_metadata_and_stats()
    cc = summary["criminal_corpus"]
    print(
        f"Done metadata: {cc['total_decisions']:,} criminal decisions "
        f"({cc['unique_cases']:,} unique cases, {cc['with_url']:,} with URL; "
        f"URL recovered from earlier slice: {cc['url_recovered_from_earlier_slice']})."
    )
    print(
        f"Verdicts: {cc['verdicts_total']:,} ({cc['verdicts_with_url']:,} with URL) | "
        f"Postanovy: {cc['postanovy_total']:,} ({cc['postanovy_with_url']:,} with URL) | "
        f"Ukhvaly: {cc['ukhvaly_total']:,} ({cc['ukhvaly_with_url']:,} with URL)."
    )

    if not args.skip_download:
        print(f"[2/3] Downloading {len(verdicts_url)} verdicts -> {TEXTS_VERDICTS_DIR} ...")
        dl_v = TextDownloader(TEXTS_VERDICTS_DIR, LOGS_DIR / "download_verdicts.csv", workers=args.workers).run(verdicts_url)
        print("Verdicts download:", json.dumps(dl_v, ensure_ascii=False))

        print(f"[2b/3] Downloading {len(postanovy_url)} postanovy -> {TEXTS_POSTANOVY_DIR} ...")
        dl_p = TextDownloader(TEXTS_POSTANOVY_DIR, LOGS_DIR / "download_postanovy.csv", workers=args.workers).run(postanovy_url)
        print("Postanovy download:", json.dumps(dl_p, ensure_ascii=False))

        summary["download_verdicts"] = dl_v
        summary["download_postanovy"] = dl_p

        print("[3/3] Building ready corpus queues...")
        qv = build_queue(verdicts_url, TEXTS_VERDICTS_DIR, QUEUES_DIR / "corpus_verdicts_ready.csv", "verdict")
        qp = build_queue(postanovy_url, TEXTS_POSTANOVY_DIR, QUEUES_DIR / "corpus_postanovy_ready.csv", "postanova")
        q_all = qv + qp
        write_csv(
            QUEUES_DIR / "corpus_final_decisions_ready.csv",
            list(q_all[0].keys()) if q_all else ["doc_id"],
            q_all,
        )
        summary["ready_queues"] = {
            "verdicts_ready": len(qv),
            "postanovy_ready": len(qp),
            "final_decisions_ready": len(q_all),
        }

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    (META_DIR / "corpus_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Finished in {summary['elapsed_sec']}s. Summary -> {META_DIR / 'corpus_summary.json'}")


if __name__ == "__main__":
    main()
