"""ผลเพิ่มสำหรับ RSUCON ตามรีวิว (1 ธ.ค. 2026) จากผลทำนายที่มีอยู่แล้ว ไม่เทรนใหม่

  python rsucon_extra.py      # -> runs/rsucon_extra.md + runs/rsucon_permodel.csv + runs/rsucon_bylevel.csv

E3  recall แยกตามรุ่นที่กันไว้ทดสอบ 5 รุ่น (ภาพผสม v1 และหน้าต่างดิบ) ต่อการตั้งค่า (mean ± SD ข้าม 3 seed)
E4  recall บนภาพผสม v1 แยกตามระดับการผสม 6–10 / 10–20 / 20–30 dB
H1  exact McNemar แบบจับคู่: หน้าต่างดิบ vs ภาพผสมที่สร้างจากหน้าต่างเดียวกัน (2,000 คู่) ของโมเดลแบบ pooled
อื่นๆ จำนวนพื้นหลัง/สัญญาณที่ไม่ซ้ำในชุดทดสอบ (ข้อจำกัดเรื่องความเป็นอิสระของภาพ)
threshold = F1 สูงสุดบน validation (เหมือน summarize.py)
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common import ROOT
from summarize import best_f1_threshold

CFGS = [f"{a}_{c}" for c in ("d1", "pool", "mix", "mix2") for a in ("r18", "mnv3")]
NAMES = {"d1": "D1 only", "pool": "D1 + D2 pooled", "mix": "Signal mixing", "mix2": "Mixing v2"}
ARCH = {"r18": "ResNet18", "mnv3": "MobileNetV3-Small"}
BINS = [(6, 10), (10, 20), (20, 30.01)]


def load(cfg, seed):
    d = ROOT / "runs" / f"{cfg}_s{seed}"
    ev = pd.read_csv(d / "eval_pred.csv")
    thr = best_f1_threshold(pd.read_csv(d / "val_pred.csv"))
    ev["pos"] = ev.p_pos >= thr
    return ev, thr


def ms(x):
    x = np.asarray(x, float)
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}"


def main():
    mixmeta = pd.read_csv(ROOT / "data" / "mixsplits_wb.csv")
    mt = mixmeta[(mixmeta.source == "mix") & (mixmeta.split == "test")].set_index("id")
    models = sorted(mt.group.unique())
    per, lev, mc = [], [], []
    for cfg in CFGS:
        for seed in (1, 2, 3):
            ev, thr = load(cfg, seed)
            mix = ev[(ev.source == "mix") & (ev.split == "test")].copy()
            mix["snr_db"] = mt.loc[mix.id, "snr_db"].to_numpy()
            mix["sig_id"] = mt.loc[mix.id, "sig_id"].to_numpy()
            raw = ev[(ev.source == "rfuav") & (ev.split == "test")]
            for g in models:
                per.append(dict(cfg=cfg, seed=seed, model=g, recall_mix=mix[mix.group == g].pos.mean(),
                                n_mix=int((mix.group == g).sum()), recall_raw=raw[raw.group == g].pos.mean(),
                                n_raw=int((raw.group == g).sum())))
            for lo, hi in BINS:
                s = mix[(mix.snr_db >= lo) & (mix.snr_db < hi)]
                lev.append(dict(cfg=cfg, seed=seed, level=f"{lo}–{int(hi)} dB", recall=s.pos.mean(), n=len(s)))
            if cfg.endswith("_pool"):
                rp = raw.set_index("id").pos
                a = rp.loc[mix.sig_id].to_numpy()          # หน้าต่างดิบตรวจพบ
                b = mix.pos.to_numpy()                      # ภาพผสมจากหน้าต่างเดียวกันตรวจพบ
                n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
                p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
                mc.append(dict(cfg=cfg, seed=seed, pairs=len(b), raw_only=n10, mixed_only=n01, p_value=p))
    per, lev, mc = pd.DataFrame(per), pd.DataFrame(lev), pd.DataFrame(mc)
    per.to_csv(ROOT / "runs" / "rsucon_permodel.csv", index=False)
    lev.to_csv(ROOT / "runs" / "rsucon_bylevel.csv", index=False)

    L = ["# ผลเพิ่มสำหรับ RSUCON (จากผลทำนายเดิม, threshold F1 สูงสุดบน val, mean ± SD ข้าม 3 seed)", ""]
    L += ["## E3 recall แยกรุ่นที่กันไว้ทดสอบ", "", "### ภาพผสม v1 (400 ภาพ/รุ่น)", "",
          "| การตั้งค่า | " + " | ".join(models) + " |", "|---|" + "---:|" * len(models)]
    for cfg in CFGS:
        q = per[per.cfg == cfg]
        L.append(f"| {cfg} | " + " | ".join(ms(q[q.model == g].recall_mix) for g in models) + " |")
    L += ["", "### หน้าต่างดิบ", "", "| การตั้งค่า | " + " | ".join(
        f"{g} (n={int(per[per.model == g].n_raw.iloc[0])})" for g in models) + " |", "|---|" + "---:|" * len(models)]
    for cfg in CFGS:
        q = per[per.cfg == cfg]
        L.append(f"| {cfg} | " + " | ".join(ms(q[q.model == g].recall_raw) for g in models) + " |")
    L += ["", "## E4 recall บนภาพผสม v1 ตามระดับการผสม", "",
          "| การตั้งค่า | " + " | ".join(f"{lo}–{int(hi)} dB (n={int(lev[lev.level == f'{lo}–{int(hi)} dB'].n.iloc[0])})"
                                           for lo, hi in BINS) + " |", "|---|---:|---:|---:|"]
    for cfg in CFGS:
        q = lev[lev.cfg == cfg]
        L.append(f"| {cfg} | " + " | ".join(ms(q[q.level == f"{lo}–{int(hi)} dB"].recall) for lo, hi in BINS) + " |")
    L += ["", "## H1 McNemar แบบจับคู่ (โมเดล pooled): หน้าต่างดิบ vs ภาพผสมจากหน้าต่างเดียวกัน", "",
          "| cfg | seed | คู่ | ตรวจพบเฉพาะดิบ | ตรวจพบเฉพาะผสม | p |", "|---|---:|---:|---:|---:|---:|"]
    L += [f"| {r.cfg} | {r.seed} | {r.pairs} | {r.raw_only} | {r.mixed_only} | {r.p_value:.3g} |" for r in mc.itertuples()]
    pt = mixmeta[(mixmeta.source == "paste") & (mixmeta.split == "test")]
    L += ["", "## ความเป็นอิสระของภาพทดสอบ", "",
          f"- ภาพผสม v1 test: {len(mt)} ภาพ จาก {mt.group.nunique()} รุ่น, หน้าต่างสัญญาณไม่ซ้ำ {mt.sig_id.nunique()}, "
          f"พื้นหลัง D1 ไม่ซ้ำ {mt.bg_id.nunique()} (ใช้ซ้ำเฉลี่ย {len(mt) / mt.bg_id.nunique():.1f} ครั้ง)",
          f"- paste test: {len(pt)} ภาพ, พื้นหลังไม่ซ้ำ {pt.bg_id.nunique()} (เฉลี่ย {len(pt) / pt.bg_id.nunique():.1f} ครั้ง)"]
    # ข้อ 4: session probe 32 ภาพ: สัดส่วนโมเดล (24 = 8 การตั้งค่า x 3 seed) ที่เตือนแต่ละภาพ
    fl = {}
    for cfg in CFGS:
        for seed in (1, 2, 3):
            ev, _ = load(cfg, seed)
            for r in ev[ev.split == "probe"].itertuples():
                fl.setdefault((int(r.num), r.subtype), []).append(int(r.pos))
    pf = pd.DataFrame([dict(frame=k[0], subtype=k[1], models=len(v), flagged=float(np.mean(v))) for k, v in fl.items()])
    pf = pf.sort_values("frame")
    pf.to_csv(ROOT / "runs" / "rsucon_session_probe.csv", index=False)
    hi = pf[pf.flagged >= 0.7]
    L += ["", "## Session probe: สัดส่วนโมเดลที่เตือนแต่ละภาพ (24 โมเดล)", "",
          f"- ภาพที่ >= 70% ของโมเดลเตือน: {len(hi)} ภาพ เฟรม {hi.frame.min()}–{hi.frame.max()} "
          f"(สัดส่วน {hi.flagged.min():.2f}–{hi.flagged.max():.2f}) = {hi.flagged.sum() / pf.flagged.sum():.0%} ของการเตือนผิดทั้งหมดใน probe",
          f"- อีก {len(pf) - len(hi)} ภาพ: สูงสุด {pf[pf.flagged < 0.7].flagged.max():.2f}, มัธยฐาน {pf[pf.flagged < 0.7].flagged.median():.2f}",
          "- ตรวจด้วยตา: ภาพกลุ่มแรกมีเส้นกว้างทั้งแถบเรียงห่างเท่ากันแบบเดียวกับภาพที่มีโดรนใน D1 แต่ไม่มีก้อนวิดีโอของโดรน",
          "", "| เฟรม | ชนิด | สัดส่วนโมเดลที่เตือน |", "|---:|---|---:|"]
    L += [f"| {r.frame} | {r.subtype} | {r.flagged:.2f} |" for r in pf.itertuples()]
    # รีวิวรอบ 2 (14 ธ.ค. 2026): FPR บน 21 ภาพที่เหลือ (ไม่รวม 11 ภาพที่น่าจะมีโดรนที่ไม่ได้ติดป้าย) ต่อการตั้งค่า
    rest = set(pf[pf.flagged < 0.7].frame)
    rr = []
    for cfg in CFGS:
        for seed in (1, 2, 3):
            ev, _ = load(cfg, seed)
            pr = ev[ev.split == "probe"]
            pr = pr[pr.num.astype(int).isin(rest)]
            rr.append(dict(cfg=cfg, seed=seed, n=len(pr), fpr=pr.pos.mean()))
    rr = pd.DataFrame(rr)
    L += ["", f"## Session probe: FPR บน {len(rest)} ภาพที่เหลือ (mean ± SD ข้าม 3 seed)", "",
          f"- ทุก 24 โมเดล: {rr.fpr.mean():.3f} (ช่วงต่อการตั้งค่า "
          f"{rr.groupby('cfg').fpr.mean().min():.3f}–{rr.groupby('cfg').fpr.mean().max():.3f})", "",
          "| การตั้งค่า | n | FPR |", "|---|---:|---:|"]
    L += [f"| {cfg} | {int(rr[rr.cfg == cfg].n.iloc[0])} | {ms(rr[rr.cfg == cfg].fpr)} |" for cfg in CFGS]
    (ROOT / "runs" / "rsucon_extra.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
