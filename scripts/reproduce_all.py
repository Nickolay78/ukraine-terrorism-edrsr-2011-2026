"""
Автономний скрипт повного відтворення очищеного корпусу (N = 562 унікальні вироки),
усіх таблиць, статистичних тестів та графіків (300 DPI) емпіричного дослідження
судової практики ЄДРСР у справах про тероризм (ст. 258 – 258-6 КК України, 2011–2026 рр.).

Запуск із кореня репозиторію:
    python scripts/reproduce_all.py
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TABLES_DIR = ROOT / "results" / "tables"
CHARTS_DIR = ROOT / "results" / "charts"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def chi2_yates_2x2(a: int, n1: int, c: int, n2: int) -> Tuple[float, float]:
    b = n1 - a
    d = n2 - c
    N = a + b + c + d
    den = (a + b) * (c + d) * (a + c) * (b + d)
    if den == 0:
        return 0.0, 1.0
    num = N * max(0.0, abs(a * d - b * c) - N / 2.0) ** 2
    chi2 = num / den
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return chi2, p


def mann_whitney_u(x: List[float], y: List[float]) -> Tuple[float, float]:
    comb = sorted([(v, 0) for v in x] + [(v, 1) for v in y])
    i = 0
    rsum_x = 0.0
    while i < len(comb):
        j = i
        while j < len(comb) and comb[j][0] == comb[i][0]:
            j += 1
        avg_r = (i + 1 + j) / 2.0
        for k in range(i, j):
            if comb[k][1] == 0:
                rsum_x += avg_r
        i = j
    nx, ny = len(x), len(y)
    u = rsum_x - nx * (nx + 1) / 2.0
    mu = nx * ny / 2.0
    sd = math.sqrt(nx * ny * (nx + ny + 1) / 12.0)
    z = abs(u - mu) / sd if sd else 0.0
    p = math.erfc(z / math.sqrt(2.0))
    return u, p


def fmt_p(p: float) -> str:
    if p < 0.0001:
        return "< 0.0001"
    return f"{p:.4f}"


def adj_year(row: Dict[str, str]) -> int:
    ad = (row.get("adjudication_date") or "").strip()
    if len(ad) >= 4 and ad[:4].isdigit():
        return int(ad[:4])
    return int(row.get("ds_year") or 0)


def main() -> None:
    raw_rows = load_csv(DATA_DIR / "results_terrorism_610.csv")
    excl_rows = load_csv(DATA_DIR / "excluded_documents.csv")
    excl_ids = {r["doc_id"].strip() for r in excl_rows}
    corrections: Dict[str, Dict[str, Any]] = json.loads((DATA_DIR / "corrections_log.json").read_text(encoding="utf-8"))

    # Apply exclusions and verified text-based corrections + build human-readable audit changelog
    rows: List[Dict[str, str]] = []
    changelog_rows: List[Dict[str, Any]] = []
    for r in raw_rows:
        did = r["doc_id"].strip()
        if did in excl_ids:
            continue
        r_copy = dict(r)
        if did in corrections:
            note = str(corrections[did].get("_note", "")).strip()
            for k, v in corrections[did].items():
                if not k.startswith("_"):
                    old_val = str(r_copy.get(k, ""))
                    new_val = str(v)
                    if old_val != new_val:
                        changelog_rows.append({
                            "doc_id": did,
                            "cause_num": r_copy.get("cause_num", ""),
                            "adjudication_date": r_copy.get("adjudication_date", ""),
                            "field": k,
                            "raw_llm_value": old_val,
                            "final_value": new_val,
                            "note": note,
                            "edrsr_url": f"https://reyestr.court.gov.ua/Review/{did}",
                        })
                    r_copy[k] = new_val
        r_copy["adj_year"] = str(adj_year(r_copy))
        rows.append(r_copy)

    save_csv(DATA_DIR / "results_terrorism_clean_562.csv", rows)
    save_csv(DATA_DIR / "audit_changelog.csv", changelog_rows)

    art_macro = load_csv(DATA_DIR / "stats_by_article.csv")
    w1 = [r for r in rows if r["crime_wave"] == "хвиля_2014_2021"]
    w2 = [r for r in rows if r["crime_wave"] == "хвиля_2022_2026"]
    wc = [r for r in rows if r["crime_wave"] == "триваючий_2014_2026"]
    uniq_cases = len({r["cause_num"].strip() for r in rows if r.get("cause_num")})

    # Tail effect by adjudication_date year (NOT ds_year)
    v22 = [r for r in rows if adj_year(r) >= 2022]
    v22_w1 = sum(1 for r in v22 if r["crime_wave"] == "хвиля_2014_2021")
    v22_w2 = sum(1 for r in v22 if r["crime_wave"] == "хвиля_2022_2026")
    v22_wc = sum(1 for r in v22 if r["crime_wave"] == "триваючий_2014_2026")
    v22_w1_pct = round(v22_w1 / len(v22) * 100, 1) if v22 else 0.0
    v22_w2_pct = round(v22_w2 / len(v22) * 100, 1) if v22 else 0.0
    v22_wc_pct = round(v22_wc / len(v22) * 100, 1) if v22 else 0.0

    # --- Table 1: Macro EDRSR by article + clean extracted count (by EDRSR category) ---
    ext_by_cat = Counter(r["category_article"] for r in rows)
    t1_rows = []
    for m in art_macro:
        art = m["article"]
        t1_rows.append({
            "article": art,
            "article_title": m["article_title"],
            "total_decisions": int(m["total_decisions"]),
            "unique_cases": int(m["unique_cases"]),
            "verdicts_total": int(m["verdicts_total"]),
            "verdicts_with_url": int(m["verdicts_with_url"]),
            "verdicts_clean_analyzed": ext_by_cat.get(art, 0),
            "postanovy_total": int(m["postanovy_total"]),
            "ukhvaly_total": int(m["ukhvaly_total"]),
            "years": f"{m['min_year']}–{m['max_year']}" if m["min_year"] else "—",
        })
    save_csv(TABLES_DIR / "table1_macro_edrsr_by_article.csv", t1_rows)

    # --- Table 2: Evolution Wave 1 (2014-2021) vs Wave 2 (2022-2026) ---
    indicators: List[Tuple[str, Callable[[Dict[str, str]], bool]]] = [
        ("ст. 258 (Терористичний акт)", lambda r: r["article_verified"] == "258"),
        ("ст. 258-3 (Терористична організація)", lambda r: r["article_verified"] == "258-3"),
        ("Афіліація: ДНР / ЛНР", lambda r: r["affiliated_entity"] in ("ДНР", "ЛНР")),
        ("Афіліація: спецслужби РФ (прямо у вироку)", lambda r: r["affiliated_entity"] == "спецслужби_РФ_ФСБ_ГРУ"),
        ("Афіліація: представник РФ (службу не названо)", lambda r: r["affiliated_entity"] == "представник_РФ_службу_не_названо"),
        ("Афіліація: замовника/організацію не вказано", lambda r: r["affiliated_entity"] == "не_вказано"),
        ("Мотив (за вироком): ідеологічно-політичний", lambda r: r["motivation_type"] == "ідеологічно_політична"),
        ("Мотив (за вироком): корисливий", lambda r: r["motivation_type"] == "корислива_за_винагороду"),
        ("Мотив (за вироком): змішаний", lambda r: r["motivation_type"] == "змішана"),
        ("Канал вербування: Telegram", lambda r: r["comms_or_recruitment_channel"] == "Telegram"),
        ("Спосіб: вибух / СВП", lambda r: r["act_method"] == "вибух_СВП"),
        ("Спосіб: підпал", lambda r: r["act_method"] == "підпал"),
        ("Стадія: готування / замах (ст. 14/15)", lambda r: r["crime_stage"] in ("готування_ст14", "замах_ст15")),
        ("Обвинувачені: жінки (виключно)", lambda r: r["defendant_gender"] == "жінка"),
        ("Обвинувачені: неповнолітні", lambda r: r["is_minor"] == "True"),
        ("Раніше судимі обвинувачені", lambda r: r["prior_convictions"] == "раніше_суджений"),
        ("Заочне провадження (in absentia)", lambda r: r["is_in_absentia"] == "True"),
        ("Угода про визнання винуватості", lambda r: r["is_plea_deal"] == "True"),
    ]

    t2_rows = []
    for label, fn in indicators:
        a = sum(1 for r in w1 if fn(r))
        c = sum(1 for r in w2 if fn(r))
        p1 = round(a / len(w1) * 100, 1)
        p2 = round(c / len(w2) * 100, 1)
        chi2, pval = chi2_yates_2x2(a, len(w1), c, len(w2))
        t2_rows.append({
            "indicator": label,
            "w1_n": a,
            "w1_pct": p1,
            "w2_n": c,
            "w2_pct": p2,
            "diff_pp": round(p2 - p1, 1),
            "ratio": round(p2 / p1, 2) if p1 > 0 else None,
            "chi2": round(chi2, 2),
            "p_value": fmt_p(pval),
        })
    save_csv(TABLES_DIR / "table2_evolution_waves_comparison.csv", t2_rows)

    # --- Tables 2a, 2b, 2c: Per-article wave comparisons (controlling for article composition) ---
    def build_article_table(art_code: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        s1 = [r for r in w1 if r["article_verified"] == art_code]
        s2 = [r for r in w2 if r["article_verified"] == art_code]
        art_indicators = [item for item in indicators if not item[0].startswith("ст. 258")]
        out_rows = []
        for label, fn in art_indicators:
            a = sum(1 for r in s1 if fn(r))
            c = sum(1 for r in s2 if fn(r))
            if a == 0 and c == 0:
                continue
            p1 = round(a / len(s1) * 100, 1) if s1 else 0.0
            p2 = round(c / len(s2) * 100, 1) if s2 else 0.0
            chi2, pval = chi2_yates_2x2(a, len(s1), c, len(s2))
            out_rows.append({
                "indicator": label,
                "w1_n": a,
                "w1_pct": p1,
                "w2_n": c,
                "w2_pct": p2,
                "diff_pp": round(p2 - p1, 1),
                "chi2": round(chi2, 2),
                "p_value": fmt_p(pval),
            })
        y1 = [float(r["prison_years"]) for r in s1 if r["punishment_type"] == "реальне_позбавлення_волі" and r["prison_years"] not in ("", "None", None)]
        y2 = [float(r["prison_years"]) for r in s2 if r["punishment_type"] == "реальне_позбавлення_волі" and r["prison_years"] not in ("", "None", None)]
        u_val, p_val = mann_whitney_u(y1, y2) if (y1 and y2) else (0.0, 1.0)
        meta = {
            "w1_n": len(s1), "w2_n": len(s2),
            "w1_real_n": len(y1), "w1_med": round(statistics.median(y1), 2) if y1 else None, "w1_mean": round(statistics.mean(y1), 2) if y1 else None,
            "w2_real_n": len(y2), "w2_med": round(statistics.median(y2), 2) if y2 else None, "w2_mean": round(statistics.mean(y2), 2) if y2 else None,
            "mw_U": round(u_val, 1), "mw_p": fmt_p(p_val),
        }
        return out_rows, meta

    t2a_rows, art258_meta = build_article_table("258")
    t2b_rows, art258_3_meta = build_article_table("258-3")
    save_csv(TABLES_DIR / "table2a_evolution_art258.csv", t2a_rows)
    save_csv(TABLES_DIR / "table2b_evolution_art258_3.csv", t2b_rows)

    t2c_rows = []
    for art_code, art_name in [
        ("258-2", "ст. 258-2 (Публічні заклики до теракту)"),
        ("258-4", "ст. 258-4 (Сприяння вчиненню теракту)"),
        ("258-5", "ст. 258-5 (Фінансування тероризму)"),
        ("перекваліфіковано_інша", "Перекваліфіковано на іншу статтю КК"),
    ]:
        s1 = [r for r in w1 if r["article_verified"] == art_code]
        s2 = [r for r in w2 if r["article_verified"] == art_code]
        y1 = [float(r["prison_years"]) for r in s1 if r["punishment_type"] == "реальне_позбавлення_волі" and r["prison_years"] not in ("", "None", None)]
        y2 = [float(r["prison_years"]) for r in s2 if r["punishment_type"] == "реальне_позбавлення_волі" and r["prison_years"] not in ("", "None", None)]
        t2c_rows.append({
            "article": art_name,
            "w1_n": len(s1),
            "w1_in_absentia": sum(1 for r in s1 if r["is_in_absentia"] == "True"),
            "w1_median_years": round(statistics.median(y1), 2) if y1 else None,
            "w2_n": len(s2),
            "w2_in_absentia": sum(1 for r in s2 if r["is_in_absentia"] == "True"),
            "w2_median_years": round(statistics.median(y2), 2) if y2 else None,
        })
    save_csv(TABLES_DIR / "table2c_other_articles_by_wave.csv", t2c_rows)

    # Known-only metrics for Telegram and Motivation (fixing D2, D3)
    def known_stats(col: str, target_val: str) -> Dict[str, Any]:
        out = {}
        for wname, sub in [("w1", w1), ("w2", w2)]:
            known = [r for r in sub if r[col] not in ("не_вказано", "", "None")]
            unk_n = len(sub) - len(known)
            hit = sum(1 for r in known if r[col] == target_val)
            out[wname] = {
                "total": len(sub),
                "known": len(known),
                "unknown": unk_n,
                "unknown_pct": round(unk_n / len(sub) * 100, 1),
                "hit": hit,
                "pct_of_all": round(hit / len(sub) * 100, 1),
                "pct_of_known": round(hit / len(known) * 100, 1) if known else 0.0,
            }
        return out

    telegram_known = known_stats("comms_or_recruitment_channel", "Telegram")
    mercenary_known = known_stats("motivation_type", "корислива_за_винагороду")
    ideol_known = known_stats("motivation_type", "ідеологічно_політична")

    # --- Table 3: Sentencing & Procedure ---
    def real_years(sub: List[Dict[str, str]]) -> List[float]:
        return [
            float(r["prison_years"])
            for r in sub
            if r["punishment_type"] == "реальне_позбавлення_волі" and r["prison_years"] not in ("", "None", None)
        ]

    groups = [
        ("Усі вироки (очищений корпус)", rows),
        ("Хвиля 2014–2021", w1),
        ("Хвиля 2022–2026", w2),
        ("Заочні (in absentia)", [r for r in rows if r["is_in_absentia"] == "True"]),
        ("Очні (за участі обвинуваченого)", [r for r in rows if r["is_in_absentia"] == "False"]),
        ("Угода про визнання винуватості", [r for r in rows if r["is_plea_deal"] == "True"]),
    ]
    t3_rows = []
    for gname, sub in groups:
        yrs = real_years(sub)
        t3_rows.append({
            "group": gname,
            "total_verdicts": len(sub),
            "real_prison_n": len(yrs),
            "median_years": round(statistics.median(yrs), 2) if yrs else None,
            "mean_years": round(statistics.mean(yrs), 2) if yrs else None,
            "min_years": round(min(yrs), 2) if yrs else None,
            "max_years": round(max(yrs), 2) if yrs else None,
            "confiscation_pct": round(sum(1 for r in sub if r["confiscation_of_property"] == "True") / max(1, len(sub)) * 100, 1),
            "art69_pct": round(sum(1 for r in sub if r["art69_lower_than_min"] == "True") / max(1, len(sub)) * 100, 1),
            "art75_pct": round(sum(1 for r in sub if r["punishment_type"] == "умовно_ст75") / max(1, len(sub)) * 100, 1),
            "art69_and_75_pct": round(sum(1 for r in sub if r["art69_lower_than_min"] == "True" and r["punishment_type"] == "умовно_ст75") / max(1, len(sub)) * 100, 1),
        })
    save_csv(TABLES_DIR / "table3_sentencing_and_procedure.csv", t3_rows)

    # --- Table 3a: In absentia vs in person by article ---
    t3a_rows = []
    in_abs_by_art_meta: Dict[str, Any] = {}
    for art_code, art_label in [
        ("258", "ст. 258 (Терористичний акт)"),
        ("258-2", "ст. 258-2 (Публічні заклики)"),
        ("258-3", "ст. 258-3 (Терористична організація)"),
        ("258-4", "ст. 258-4 (Сприяння теракту)"),
        ("258-5", "ст. 258-5 (Фінансування тероризму)"),
        ("перекваліфіковано_інша", "Перекваліфіковано на іншу статтю"),
    ]:
        sub = [r for r in rows if r["article_verified"] == art_code]
        ab = [r for r in sub if r["is_in_absentia"] == "True"]
        pe = [r for r in sub if r["is_in_absentia"] == "False"]
        y_ab = real_years(ab)
        y_pe = real_years(pe)
        if len(y_ab) >= 2 and len(y_pe) >= 2:
            u_a, p_a = mann_whitney_u(y_ab, y_pe)
            u_str, p_str = round(u_a, 1), fmt_p(p_a)
        else:
            u_str, p_str = None, "—"
        row3a = {
            "article": art_label,
            "total_n": len(sub),
            "abs_n": len(ab),
            "abs_real_n": len(y_ab),
            "abs_median_years": round(statistics.median(y_ab), 2) if y_ab else None,
            "abs_mean_years": round(statistics.mean(y_ab), 2) if y_ab else None,
            "abs_conf_pct": round(sum(1 for r in ab if r["confiscation_of_property"] == "True") / len(ab) * 100, 1) if ab else None,
            "abs_art69_pct": round(sum(1 for r in ab if r["art69_lower_than_min"] == "True") / len(ab) * 100, 1) if ab else None,
            "abs_art75_pct": round(sum(1 for r in ab if r["punishment_type"] == "умовно_ст75") / len(ab) * 100, 1) if ab else None,
            "per_n": len(pe),
            "per_real_n": len(y_pe),
            "per_median_years": round(statistics.median(y_pe), 2) if y_pe else None,
            "per_mean_years": round(statistics.mean(y_pe), 2) if y_pe else None,
            "per_conf_pct": round(sum(1 for r in pe if r["confiscation_of_property"] == "True") / len(pe) * 100, 1) if pe else None,
            "per_art69_pct": round(sum(1 for r in pe if r["art69_lower_than_min"] == "True") / len(pe) * 100, 1) if pe else None,
            "per_art75_pct": round(sum(1 for r in pe if r["punishment_type"] == "умовно_ст75") / len(pe) * 100, 1) if pe else None,
            "mw_U": u_str,
            "mw_p": p_str,
        }
        t3a_rows.append(row3a)
        if u_str is not None:
            in_abs_by_art_meta[art_code] = {"U": u_str, "p": p_str, "abs_med": row3a["abs_median_years"], "per_med": row3a["per_median_years"]}
    save_csv(TABLES_DIR / "table3a_in_absentia_by_article.csv", t3a_rows)

    y_w1 = real_years(w1)
    y_w2 = real_years(w2)
    y_abs = real_years([r for r in rows if r["is_in_absentia"] == "True"])
    y_per = real_years([r for r in rows if r["is_in_absentia"] == "False"])
    u_waves, p_waves = mann_whitney_u(y_w1, y_w2)
    u_abs, p_abs = mann_whitney_u(y_abs, y_per)

    w2_rewards = [float(r["money_usd_normalized"]) for r in w2 if r["money_role"] == "винагорода_виконавцю" and r["money_usd_normalized"] not in ("", "None")]
    life_verdicts = [r["doc_id"] for r in rows if r["punishment_type"] == "довічне_позбавлення_волі"]
    domestic_verdicts = [r["doc_id"] for r in rows if r["terrorism_typology"] == "внутрішній_неповʼязаний_з_РФ_теракт"]
    full_acq = [r["doc_id"] for r in rows if r["verdict_guilt"] == "виправдувальний"]
    part_acq = [r["doc_id"] for r in rows if r["verdict_guilt"] == "частково_виправдувальний"]
    missing_prison = [r["doc_id"] for r in rows if r["punishment_type"] == "реальне_позбавлення_волі" and r["prison_years"] in ("", "None")]

    stats_summary = {
        "n_raw_extracted": len(raw_rows),
        "n_excluded_total": len(excl_ids),
        "n_clean_verdicts": len(rows),
        "n_unique_cases": uniq_cases,
        "n_wave_2014_2021": len(w1),
        "n_wave_2022_2026": len(w2),
        "n_continuing_2014_2026": len(wc),
        "tail_effect_by_adj_date_2022_2026": {
            "total_verdicts_2022_2026": len(v22),
            "wave_2014_2021_n": v22_w1, "wave_2014_2021_pct": v22_w1_pct,
            "wave_2022_2026_n": v22_w2, "wave_2022_2026_pct": v22_w2_pct,
            "continuing_n": v22_wc, "continuing_pct": v22_wc_pct,
        },
        "telegram_known_vs_all": telegram_known,
        "mercenary_known_vs_all": mercenary_known,
        "ideological_known_vs_all": ideol_known,
        "mann_whitney_waves": {"U": round(u_waves, 1), "p": fmt_p(p_waves), "med_w1": round(statistics.median(y_w1), 2), "med_w2": round(statistics.median(y_w2), 2)},
        "mann_whitney_in_absentia_vs_in_person": {"U": round(u_abs, 1), "p": fmt_p(p_abs), "med_abs": round(statistics.median(y_abs), 2), "med_per": round(statistics.median(y_per), 2)},
        "per_article_control": {
            "art_258": art258_meta,
            "art_258_3": art258_3_meta,
            "in_absentia_by_article": in_abs_by_art_meta,
        },
        "reward_usd_2022_2026": {
            "n": len(w2_rewards),
            "median": round(statistics.median(w2_rewards), 2) if w2_rewards else None,
            "mean": round(statistics.mean(w2_rewards), 2) if w2_rewards else None,
            "min": round(min(w2_rewards), 2) if w2_rewards else None,
            "max": round(max(w2_rewards), 2) if w2_rewards else None,
        },
        "life_imprisonment_count": len(life_verdicts),
        "life_imprisonment_ids": life_verdicts,
        "domestic_terrorism_count": len(domestic_verdicts),
        "domestic_terrorism_pct": round(len(domestic_verdicts) / len(rows) * 100, 2),
        "full_acquittals_count": len(full_acq),
        "partial_acquittals_count": len(part_acq),
        "missing_real_prison_years_count": len(missing_prison),
    }
    (TABLES_DIR / "stats_tests_summary.json").write_text(json.dumps(stats_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Figure 1: Yearly verdicts by adjudication_date (2012-2026)
    # ------------------------------------------------------------------
    years = list(range(2012, 2027))
    waves_order = ["хвиля_2014_2021", "хвиля_2022_2026", "триваючий_2014_2026", "інше"]
    wave_labels = {
        "хвиля_2014_2021": "Хвиля 2014–2021 (злочини до 24.02.2022)",
        "хвиля_2022_2026": "Хвиля 2022–2026 (нова хвиля)",
        "триваючий_2014_2026": "Триваючі злочини 2014–2026",
        "інше": "До 2014 / не вказано",
    }
    wave_colors = {
        "хвиля_2014_2021": "#355C7D",
        "хвиля_2022_2026": "#C0392B",
        "триваючий_2014_2026": "#E67E22",
        "інше": "#95A5A6",
    }
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    bottom = np.zeros(len(years))
    for wk in waves_order:
        vals = []
        for yr in years:
            if wk == "інше":
                cnt = sum(1 for r in rows if adj_year(r) == yr and r["crime_wave"] not in ("хвиля_2014_2021", "хвиля_2022_2026", "триваючий_2014_2026"))
            else:
                cnt = sum(1 for r in rows if adj_year(r) == yr and r["crime_wave"] == wk)
            vals.append(cnt)
        vals_arr = np.array(vals)
        ax.bar(years, vals_arr, bottom=bottom, label=wave_labels[wk], color=wave_colors[wk], width=0.72, edgecolor="white", linewidth=0.5)
        bottom += vals_arr

    for x, tot in zip(years, bottom):
        if tot > 0:
            ax.text(x, tot + 1.3, str(int(tot)), ha="center", va="bottom", fontsize=8.5, color="#222222")

    ax.axvline(2021.5, color="#444444", linestyle="--", linewidth=1.1)
    pct_str = f"{v22_w1_pct:.1f}".replace(".", ",")
    annot_txt = (
        f"«Ефект хвоста» у 2022–2026 рр.:\n"
        f"{pct_str}% вироків ({v22_w1} із {len(v22)})\n"
        f"стосуються хвилі 2014–2021"
    )
    ax.text(
        2012.0,
        max(bottom) * 0.56,
        annot_txt,
        fontsize=8.8,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
    )
    ax.set_title(
        f"Розподіл очищеного корпусу вироків (N = {len(rows)}) за роком ухвалення (adjudication_date)\nта фактичною хвилею вчинення злочину",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Рік ухвалення вироку (adjudication_date)", fontsize=10)
    ax.set_ylabel("Кількість унікальних вироків", fontsize=10)
    ax.set_xticks(years)
    ax.set_ylim(0, max(bottom) * 1.18)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fig1_yearly_dynamics_and_tail_effect.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Structural mutation (2014-2021 vs 2022-2026)
    # ------------------------------------------------------------------
    chart2_keys = [
        "ст. 258 (Терористичний акт)",
        "Канал вербування: Telegram",
        "Мотив (за вироком): корисливий",
        "Спосіб: вибух / СВП",
        "Афіліація: замовника/організацію не вказано",
        "Афіліація: спецслужби РФ (прямо у вироку)",
        "Стадія: готування / замах (ст. 14/15)",
        "Угода про визнання винуватості",
        "Обвинувачені: жінки (виключно)",
        "Обвинувачені: неповнолітні",
        "Раніше судимі обвинувачені",
        "Заочне провадження (in absentia)",
        "Афіліація: ДНР / ЛНР",
    ]
    t2_map = {r["indicator"]: r for r in t2_rows}
    labels2 = list(reversed(chart2_keys))
    v1 = [t2_map[k]["w1_pct"] for k in labels2]
    v2 = [t2_map[k]["w2_pct"] for k in labels2]

    fig, ax = plt.subplots(figsize=(10.8, 7.0), dpi=300)
    y = np.arange(len(labels2))
    h = 0.36
    ax.barh(y - h / 2, v1, height=h, color="#355C7D", label=f"Хвиля 2014–2021 (n = {len(w1)})")
    ax.barh(y + h / 2, v2, height=h, color="#C0392B", label=f"Хвиля 2022–2026 (n = {len(w2)})")

    for i_idx, (a_val, b_val) in enumerate(zip(v1, v2)):
        ax.text(a_val + 1.0, i_idx - h / 2, f"{a_val:.1f}%".replace(".", ","), va="center", fontsize=8, color="#2C3E50")
        ax.text(b_val + 1.0, i_idx + h / 2, f"{b_val:.1f}%".replace(".", ","), va="center", fontsize=8, fontweight="bold", color="#922B21")

    ax.set_yticks(y)
    ax.set_yticklabels(labels2, fontsize=9)
    ax.set_xlim(0, 102)
    ax.set_xlabel("Частка серед усіх вироків відповідної хвилі (%)", fontsize=10)
    ax.set_title(
        f"Еволюція тероризму в Україні: хвиля 2014–2021 (n = {len(w1)}) vs хвиля 2022–2026 (n = {len(w2)})\n"
        f"(очищений корпус N = {len(rows)} унікальних вироків)",
        fontsize=10.8,
        fontweight="bold",
        pad=28,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.055),
        ncol=2,
    )
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fig2_evolution_2014_2021_vs_2022_2026.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Sentencing distribution (dynamic medians, clean commas!)
    # ------------------------------------------------------------------
    med_w1 = statistics.median(y_w1)
    med_w2 = statistics.median(y_w2)
    med_abs = statistics.median(y_abs)
    med_per = statistics.median(y_per)

    def fmt_num(v: float) -> str:
        return f"{v:.1f}".replace(".", ",")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=300, sharey=True)
    bp1 = axes[0].boxplot(
        [y_w1, y_w2],
        tick_labels=[
            f"Хвиля 2014–2021\n(n={len(y_w1)}, мед. {fmt_num(med_w1)} р.)",
            f"Хвиля 2022–2026\n(n={len(y_w2)}, мед. {fmt_num(med_w2)} р.)",
        ],
        patch_artist=True,
        widths=0.45,
    )
    for patch, col in zip(bp1["boxes"], ["#355C7D", "#C0392B"]):
        patch.set_facecolor(col); patch.set_alpha(0.8)
    for med in bp1["medians"]:
        med.set_color("white"); med.set_linewidth(2)
    axes[0].set_title(f"А. За хвилею злочину\n(Mann–Whitney p {fmt_p(p_waves)})", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Строк реального позбавлення волі (роки)", fontsize=10)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)
    axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

    bp2 = axes[1].boxplot(
        [y_abs, y_per],
        tick_labels=[
            f"Заочні (in absentia)\n(n={len(y_abs)}, мед. {fmt_num(med_abs)} р.)",
            f"Очні вироки\n(n={len(y_per)}, мед. {fmt_num(med_per)} р.)",
        ],
        patch_artist=True,
        widths=0.45,
    )
    for patch, col in zip(bp2["boxes"], ["#6C5B7B", "#2E86AB"]):
        patch.set_facecolor(col); patch.set_alpha(0.8)
    for med in bp2["medians"]:
        med.set_color("white"); med.set_linewidth(2)
    axes[1].set_title(f"Б. За процесуальним режимом\n(Mann–Whitney p {fmt_p(p_abs)})", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)

    tot_real = len(real_years(rows))
    fig.suptitle(f"Розподіл строків реального позбавлення волі в очищеному корпусі (n = {tot_real})", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "fig3_sentencing_distribution_by_wave_mode.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps(stats_summary, ensure_ascii=False, indent=2))
    print("\n=== TABLE 2 ===")
    for r in t2_rows:
        print(f"{r['indicator']:40s} | W1: {r['w1_pct']:5.1f}% ({r['w1_n']:3d}) | W2: {r['w2_pct']:5.1f}% ({r['w2_n']:2d}) | chi2={r['chi2']:6.2f} | p={r['p_value']}")
    print("\n=== TABLE 3 ===")
    for r in t3_rows:
        print(f"{r['group']:34s} | tot={r['total_verdicts']:3d} | real={r['real_prison_n']:3d} | med={r['median_years']} | mean={r['mean_years']} | conf={r['confiscation_pct']}% | art69={r['art69_pct']}%")


if __name__ == "__main__":
    main()
