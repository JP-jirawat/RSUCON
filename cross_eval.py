"""ประเมินโมเดลที่เทรนไปแล้วบนชุดทดสอบที่เกิดทีหลัง (เช่น โมเดล mix รุ่น 1 บน mix2/paste2 test) เพื่อเทียบแบบแฟร์

  python cross_eval.py --runs r18_mix_s1 r18_mix_s2 --sources mix2 paste2

ใช้ threshold จาก val_pred.csv ของรอบนั้น (F1 สูงสุด) เหมือน summarize.py
ผล: runs/<exp>/cross_pred.csv และ runs/cross_eval.md
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import ROOT, P, load_config
from summarize import best_f1_threshold
from train import build_model, dataset_for_run, pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sources", nargs="+", default=["mix2", "paste2"])
    ap.add_argument("--splits-file", default="data/mixsplits2_wb.csv")
    a = ap.parse_args()
    cfg = load_config()
    data_root, runs = P(cfg, "data"), P(cfg, "runs")
    df = pd.read_csv(ROOT / a.splits_file)
    df = df[df.source.isin(a.sources) & (df.split == "test")].reset_index(drop=True)
    device = pick_device()
    rows = []
    for exp in a.runs:
        run = runs / exp
        s = json.loads((run / "summary.json").read_text())
        m = build_model(s["arch"], pretrained=False)
        m.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
        m = m.to(device).eval()
        ps = []
        with torch.no_grad():
            for x, _ in DataLoader(dataset_for_run(s, df, data_root, df.label), batch_size=64, num_workers=0):
                ps.append(torch.softmax(m(x.to(device)), 1)[:, 1].cpu().numpy())
        d = df[["id", "source", "label", "group"]].assign(p_pos=np.concatenate(ps))
        d.to_csv(run / "cross_pred.csv", index=False)
        thr = best_f1_threshold(pd.read_csv(run / "val_pred.csv"))
        for src, g in d.groupby("source"):
            rows.append(dict(exp=exp, cfg=exp.rsplit("_s", 1)[0], source=src, label=int(g.label.iloc[0]), n=len(g),
                             rate=float((g.p_pos >= thr).mean())))
        print(exp, "เสร็จ")
    r = pd.DataFrame(rows)
    r["metric"] = np.where(r.label == 1, "recall", "FPR")
    g = r.groupby(["cfg", "source", "metric"]).rate.agg(["mean", "std", "count"]).reset_index()
    lines = ["# Cross-eval บนชุดทดสอบ " + " / ".join(a.sources) + " (threshold val-F1 ของแต่ละรอบ)", "",
             "| การตั้งค่า | ชุด | ตัวชี้วัด | ค่าเฉลี่ย ± SD | seeds |", "|---|---|---|---:|---:|"]
    lines += [f"| {x.cfg} | {x.source} | {x.metric} | {x['mean']:.3f} ± {0 if np.isnan(x['std']) else x['std']:.3f} | {x['count']} |"
              for _, x in g.iterrows()]
    (runs / "cross_eval.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
