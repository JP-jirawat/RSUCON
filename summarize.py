"""สรุปผลทุกรอบใน runs/: ค่าเฉลี่ย ± SD ข้าม seed (ตารางแบบหัวข้อ 06 ของแผน) + McNemar ระหว่างการตั้งค่า

  python summarize.py                       # threshold จาก val (F1 สูงสุด)
  python summarize.py --threshold 0.5
  python summarize.py --runs-dir runs --pattern "r18_*"

ชื่อรอบต้องเป็น <ชื่อการตั้งค่า>_s<seed> เช่น r18_mix_s1 (รอบที่มี seed ต่างกันแต่ชื่อเดียวกันถูกรวมเป็นแถวเดียว)
ผล: runs/summary.md, runs/summary_runs.csv, runs/mcnemar.csv
"""
import argparse
import fnmatch
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score

from common import P, load_config

# (ชื่อคอลัมน์, เงื่อนไขแถว, ชนิด) ชนิด recall = สัดส่วน p>=thr ในแถว label 1, fpr = สัดส่วน p>=thr ในแถว label 0
METRICS = [
    ("unseen_recall_raw", lambda d: (d.source == "rfuav") & (d.split == "test"), "recall"),
    ("unseen_recall_mix", lambda d: (d.source == "mix") & (d.split == "test"), "recall"),
    ("unseen_recall_mix2", lambda d: (d.source == "mix2") & (d.split == "test"), "recall"),
    ("fpr_pasted2", lambda d: (d.source == "paste2") & (d.split == "test"), "fpr"),
    ("d1_recall", lambda d: (d.source == "d1") & (d.split == "test") & (d.label == 1), "recall"),
    ("fpr_real_wifi_bt", lambda d: (d.source == "d1") & (d.split == "test") & (d.label == 0), "fpr"),
    ("fpr_wifi", lambda d: (d.source == "d1") & (d.split == "test") & (d.label == 0) & (d.subtype == "wifi"), "fpr"),
    ("fpr_bt", lambda d: (d.source == "d1") & (d.split == "test") & (d.label == 0) & (d.subtype == "bluetooth"), "fpr"),
    ("fpr_wifi+bt", lambda d: (d.source == "d1") & (d.split == "test") & (d.label == 0) & (d.subtype == "wifi+bluetooth"), "fpr"),
    ("fpr_pasted", lambda d: (d.source == "paste") & (d.split == "test"), "fpr"),
    ("fpr_noise_rf", lambda d: (d.source == "noise") & (d.subtype == "rfnoise"), "fpr"),
    ("fpr_noise_gauss", lambda d: (d.source == "noise") & (d.subtype == "gauss"), "fpr"),
    ("session_probe_fpr", lambda d: (d.source == "d1") & (d.split == "probe"), "fpr"),
]
MAIN = ["unseen_recall_raw", "unseen_recall_mix", "unseen_recall_mix2", "fpr_real_wifi_bt", "fpr_pasted", "fpr_pasted2",
        "session_probe_fpr", "fpr_noise_rf", "d1_recall"]
PAIRED = lambda d: d.split.eq("test") & d.source.isin(["d1", "mix", "paste"])     # ชุดที่ใช้ทดสอบ McNemar


def best_f1_threshold(val):
    y, p = val.y_true.to_numpy(), val.p_pos.to_numpy()
    cands = np.unique(np.r_[p, 0.5])
    f1 = [f1_score(y, p >= t, zero_division=0) for t in cands]
    return float(cands[int(np.argmax(f1))])


def load_runs(runs_dir, pattern):
    out = []
    for d in sorted(runs_dir.iterdir()):
        if not (d / "summary.json").exists() or not fnmatch.fnmatch(d.name, pattern):
            continue
        s = json.loads((d / "summary.json").read_text())
        m = re.match(r"(.+)_s(\d+)$", d.name)
        out.append(dict(dir=d, exp=d.name, cfg=m.group(1) if m else d.name, seed=int(m.group(2)) if m else 0, summ=s))
    return out


def run_metrics(r, thr_mode):
    ev = pd.read_csv(r["dir"] / "eval_pred.csv")
    val = pd.read_csv(r["dir"] / "val_pred.csv")
    thr = best_f1_threshold(val) if thr_mode == "val-f1" else float(thr_mode)
    row = dict(exp=r["exp"], cfg=r["cfg"], seed=r["seed"], arch=r["summ"].get("arch"), threshold=thr)
    for name, cond, kind in METRICS:
        d = ev[cond(ev)]
        row[name] = float((d.p_pos >= thr).mean()) if len(d) else np.nan
        row[f"n_{name}"] = len(d)
    d = ev[(ev.source == "d1") & (ev.split == "test")]
    row["d1_auc"] = float(roc_auc_score(d.y_true, d.p_pos)) if d.y_true.nunique() == 2 else np.nan
    ev["correct"] = (ev.p_pos >= thr).astype(int) == ev.y_true
    return row, ev


def fmt(m, s, n):
    if np.isnan(m):
        return "–"
    return f"{m:.3f}" if n < 2 or np.isnan(s) else f"{m:.3f} ± {s:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", default="val-f1")
    ap.add_argument("--pattern", default="*")
    ap.add_argument("--runs-dir")
    a = ap.parse_args()
    cfg = load_config()
    runs_dir = P(cfg, "runs") if not a.runs_dir else P({"paths": {"x": a.runs_dir}}, "x")
    runs = load_runs(runs_dir, a.pattern)
    lab = [r for r in runs if r["summ"].get("target") == "label"]
    src = [r for r in runs if r["summ"].get("target") == "source"]
    rows, evs = [], {}
    for r in lab:
        row, ev = run_metrics(r, a.threshold)
        rows.append(row)
        evs[r["exp"]] = ev
    per = pd.DataFrame(rows)
    lines = [f"# สรุปผล (threshold: {a.threshold})", ""]
    if len(per):
        per.to_csv(runs_dir / "summary_runs.csv", index=False)
        g = per.groupby("cfg")
        lines += ["| การตั้งค่า | seeds | " + " | ".join(MAIN + ["d1_auc"]) + " |", "|---|---:|" + "---:|" * (len(MAIN) + 1)]
        for cfg_name, d in g:
            cells = [fmt(d[m].mean(), d[m].std(), len(d)) for m in MAIN + ["d1_auc"]]
            lines.append(f"| {cfg_name} | {len(d)} | " + " | ".join(cells) + " |")
        lines += ["", "FPR แยกชนิดสัญญาณ (D1 test):", "",
                  "| การตั้งค่า | Wi-Fi | BT | Wi-Fi+BT | noise (gauss) |", "|---|---:|---:|---:|---:|"]
        for cfg_name, d in g:
            lines.append(f"| {cfg_name} | " + " | ".join(fmt(d[m].mean(), d[m].std(), len(d)) for m in
                                                         ("fpr_wifi", "fpr_bt", "fpr_wifi+bt", "fpr_noise_gauss")) + " |")
        n0 = per.iloc[0]
        lines += ["", "จำนวนภาพต่อชุดประเมิน: " + ", ".join(f"{m}={int(n0['n_' + m])}" for m, *_ in METRICS)]

    # McNemar: คู่การตั้งค่าที่ arch เดียวกัน seed เดียวกัน บนแถวเดียวกัน
    mc = []
    for (c1, c2) in [(x, y) for x in per.cfg.unique() for y in per.cfg.unique() if x < y] if len(per) else []:
        for seed in sorted(set(per[per.cfg == c1].seed) & set(per[per.cfg == c2].seed)):
            e1 = evs[f"{c1}_s{seed}"]
            e2 = evs[f"{c2}_s{seed}"]
            m = e1[PAIRED(e1)][["id", "correct"]].merge(e2[PAIRED(e2)][["id", "correct"]], on="id", suffixes=("_1", "_2"))
            b = int((m.correct_1 & ~m.correct_2).sum())
            c = int((~m.correct_1 & m.correct_2).sum())
            p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
            mc.append(dict(cfg1=c1, cfg2=c2, seed=seed, n=len(m), only1_correct=b, only2_correct=c, p_value=p))
    if mc:
        mcd = pd.DataFrame(mc)
        mcd.to_csv(runs_dir / "mcnemar.csv", index=False)
        lines += ["", "## McNemar (exact) บน D1 test + mix test + paste test", "",
                  "| cfg1 | cfg2 | seed | n | ถูกเฉพาะ cfg1 | ถูกเฉพาะ cfg2 | p |", "|---|---|---:|---:|---:|---:|---:|"]
        lines += [f"| {r.cfg1} | {r.cfg2} | {r.seed} | {r.n} | {r.only1_correct} | {r.only2_correct} | {r.p_value:.3g} |" for r in mcd.itertuples()]
    if src:
        lines += ["", "## Source probe (ทายว่าภาพมาจากชุดไหน: 0.5 = แยกไม่ได้, 1.0 = แยกได้สมบูรณ์)", "",
                  "| รอบ | train sources | test accuracy |", "|---|---|---:|"]
        lines += [f"| {r['exp']} | {' '.join(r['summ']['train_sources'])} | {r['summ'].get('test_acc', float('nan')):.4f} |" for r in src]
    (runs_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nเขียน", runs_dir / "summary.md")


if __name__ == "__main__":
    main()
