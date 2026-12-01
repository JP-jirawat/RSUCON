"""Signal mixing รุ่น 2 (mix2): ตัดลาย noise ของ RFUAV ออกจากสัญญาณที่ผสม + เพิ่มภาพ noise ล้วนของ RFUAV เป็น label 0

ปัญหาที่พบ (ผล Colab 25 พ.ย. 2026): โมเดล mixing เตือนว่าเป็นโดรนกับภาพ noise ล้วนของ RFUAV 91-100%
เพราะพิกเซลที่ผสมลงไป (ในบริเวณ mask) มีทั้งสัญญาณและ noise ของเครื่องรับ RFUAV -> ลาย noise ของ RFUAV กลายเป็นตัวบอก label 1

แก้ 2 ชั้น:
  mix2    ผสมเฉพาะ "กำลังส่วนที่เกิน noise floor ของหน้าต่าง RFUAV" (ลบกำลังของ noise floor ออกในโดเมนเชิงเส้นก่อนบวก)
          บริเวณที่เป็นแค่ noise ของ RFUAV จึงแทบไม่เพิ่มอะไรลงในภาพ เหลือแต่ตัวสัญญาณบนพื้นหลัง D1
  paste2  ชุดควบคุม Wi-Fi/BT ของ D1 ผสมด้วยวิธีเดียวกันทุกอย่าง (label 0)
  rfneg   หน้าต่าง RFUAV ที่ลบสัญญาณออกเหลือแต่ noise (label 0, จากรุ่นใน train/val) สอนว่าลายนี้ไม่ใช่โดรน
(ลองแบบ "แปะก้อน noise ของ RFUAV เป็น label 0" แล้ว ภาพที่ได้บางภาพเหมือนภาพ mix จน label ขัดกัน จึงไม่ใช้)

  python texture_controls.py          # -> data/harm_wb/{mix2,paste2,rfneg}/ + data/mixsplits2_wb.csv
เทรน: python run_paper.py --groups mix2   (train sources: d1 mix2 paste2 rfneg)
"""
import argparse
import json
import shutil

import numpy as np
import pandas as pd
from scipy import ndimage

import rfharm as H
from common import P, load_config
from mix import R_DB, box_mask, signal_mask


def blend_sub(bg, sig, mask, snr_db, shift):
    """เหมือน mix.blend (ยอด p90 ของสัญญาณ = median ของ bg + snr) แต่บวกเฉพาะกำลังที่เกิน noise floor ของ sig"""
    bg_db = bg * R_DB
    s = np.roll(sig, shift, axis=1)
    m = np.roll(mask, shift, axis=1)
    off = -np.percentile(s[m], 90) * R_DB + np.median(bg_db) + snr_db
    s_db = s * R_DB + off
    floor_db = np.median(s[~m]) * R_DB + off                         # noise floor ของหน้าต่างเดิม หลังสเกลแบบเดียวกัน
    excess = np.clip(10 ** (s_db / 10) - 10 ** (floor_db / 10), 0, None)
    p = 10 ** (bg_db / 10) + np.where(m, excess, 0.0)
    return np.clip(10 * np.log10(p) / R_DB, 0, 1).astype(np.float32)


def fill_noise(v, m, rng):
    out = v.copy()
    pool = v[~ndimage.binary_dilation(m, iterations=2)]
    out[m] = rng.choice(pool, int(m.sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--span", default="wb")
    ap.add_argument("--n-mix", type=int, nargs=3, default=[6000, 1000, 2000], help="train val test")
    ap.add_argument("--paste-ratio", type=float, default=0.5)
    ap.add_argument("--n-rfneg", type=int, nargs=2, default=[1500, 250], help="train val")
    ap.add_argument("--snr", type=float, nargs=2, default=[6.0, 30.0])
    ap.add_argument("--seed", type=int, default=2)
    a = ap.parse_args()
    cfg = load_config()
    data = P(cfg, "data")
    sp = pd.read_csv(data / f"splits_{a.span}.csv")
    boxes = json.loads((data / "d1_boxes.json").read_text())
    rng = np.random.default_rng(a.seed)
    for s in ("mix2", "paste2", "rfneg", "npaste"):
        shutil.rmtree(data / f"harm_{a.span}" / s, ignore_errors=True)
    for s in ("mix2", "paste2", "rfneg"):
        (data / f"harm_{a.span}" / s).mkdir(parents=True, exist_ok=True)
    rows = []
    for split, n_mix, n_rf in zip(("train", "val", "test"), a.n_mix, a.n_rfneg + [0]):
        bg = sp[(sp.source == "d1") & (sp.label == 0) & (sp.split == split)]
        rf = sp[(sp.source == "rfuav") & (sp.split == split)]
        per = int(np.ceil(n_mix / rf.group.nunique()))
        cnt, made, made_rf = {}, 0, 0
        for r in rf.sample(frac=1, random_state=a.seed).itertuples():
            if made >= n_mix and made_rf >= n_rf:
                break
            v = H.load_png(data / r.path)
            m, _ = signal_mask(v)
            if m.mean() < 0.002:
                continue
            if made < n_mix and cnt.get(r.group, 0) < per:
                b = bg.iloc[int(rng.integers(len(bg)))]
                snr_db, shift = float(rng.uniform(*a.snr)), int(rng.integers(H.SIZE))
                rid = f"mix2_{split}_{made}"
                rel = f"harm_{a.span}/mix2/{rid}.png"
                H.save_png(blend_sub(H.load_png(data / b.path), v, m, snr_db, shift), data / rel)
                rows.append(dict(id=rid, source="mix2", label=1, subtype=r.subtype, group=r.group, split=split, path=rel,
                                 bg_id=b.id, sig_id=r.id, snr_db=round(snr_db, 1), shift=shift, mask_frac=round(float(m.mean()), 4)))
                made += 1
                cnt[r.group] = cnt.get(r.group, 0) + 1
            elif made_rf < n_rf and m.mean() <= 0.4:
                rid = f"rfneg_{split}_{made_rf}"
                rel = f"harm_{a.span}/rfneg/{rid}.png"
                H.save_png(fill_noise(v, ndimage.binary_dilation(m, iterations=2), rng), data / rel)
                rows.append(dict(id=rid, source="rfneg", label=0, subtype="rfnoise", group=r.group, split=split, path=rel,
                                 bg_id="", sig_id=r.id, snr_db=np.nan, shift=0, mask_frac=round(float(m.mean()), 4)))
                made_rf += 1
        n_p, made_p, tries = int(round(made * a.paste_ratio)), 0, 0
        while made_p < n_p and tries < n_p * 20:
            tries += 1
            src, b = bg.iloc[int(rng.integers(len(bg)))], bg.iloc[int(rng.integers(len(bg)))]
            if src.id == b.id:
                continue
            sig = H.load_png(data / src.path)
            m = box_mask(boxes.get(src.id, []), {1, 2}, a.span) & signal_mask(sig, k=2.0, smooth=3)[0]
            if m.mean() < 0.002:
                continue
            snr_db, shift = float(rng.uniform(*a.snr)), int(rng.integers(H.SIZE))
            rid = f"paste2_{split}_{made_p}"
            rel = f"harm_{a.span}/paste2/{rid}.png"
            H.save_png(blend_sub(H.load_png(data / b.path), sig, m, snr_db, shift), data / rel)
            rows.append(dict(id=rid, source="paste2", label=0, subtype=src.subtype, group=src.id, split=split, path=rel,
                             bg_id=b.id, sig_id=src.id, snr_db=round(snr_db, 1), shift=shift, mask_frac=round(float(m.mean()), 4)))
            made_p += 1
        print(f"{split}: mix2 {made} ({len(cnt)} รุ่น), paste2 {made_p}, rfneg {made_rf}")
    df = pd.DataFrame(rows)
    sid = sp.set_index("id")
    bad = [r.id for r in df.itertuples()
           if sid.loc[r.sig_id, "split"] != r.split or (isinstance(r.bg_id, str) and r.bg_id and sid.loc[r.bg_id, "split"] != r.split)]
    assert not bad, f"รั่วข้ามชุด: {bad[:5]}"
    dst = data / f"mixsplits2_{a.span}.csv"
    df.to_csv(dst, index=False)
    print(df.pivot_table(index=["source", "label"], columns="split", values="id", aggfunc="count", fill_value=0).to_string())
    print("ตรวจไม่รั่วข้ามชุด: ผ่าน | เขียน", dst)


if __name__ == "__main__":
    main()
