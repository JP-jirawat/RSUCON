"""Signal mixing และชุดควบคุม (สร้างจากภาพ harm ที่ได้จาก harmonise.py + lmo_split.py)

  python mix.py [--span wb]          # -> data/harm_<span>/{mix,paste,noise}/*.png + data/mixsplits_<span>.csv
  python mix.py --selfcheck          # ตรวจผลลัพธ์ที่สร้างแล้ว

แหล่งที่สร้าง (คอลัมน์ source):
  mix    (label 1) สัญญาณโดรน/รีโมตจากหน้าต่าง RFUAV (เฉพาะพิกเซลที่สูงกว่า noise floor) ผสมลงบนพื้นหลัง No-Drone ของ D1
                   (มี Wi-Fi/BT จริง) ในโดเมนกำลัง รุ่นของ RFUAV และพื้นหลังมาจาก split เดียวกันเสมอ
  paste  (label 0) ชุดควบคุม: ส่วน Wi-Fi/BT (ตามกล่อง YOLO) จากภาพ No-Drone อีกภาพ ผสมด้วยวิธีเดียวกันทุกอย่าง
                   ถ้าโมเดลเตือนกับภาพนี้ แปลว่ามันจับ "ร่องรอยการผสม" ไม่ใช่โดรน
  noise  (label 0) ชุดควบคุมเฉพาะ test: rfnoise = หน้าต่าง RFUAV ที่ลบสัญญาณออกเหลือแต่ noise (สไตล์ RFUAV ไม่มีโดรน)
                   และ gauss = noise floor สังเคราะห์

การผสม: ค่า harm v (0..1) แปลงเป็น dB ด้วยช่วงไดนามิกสมมติ R dB (ค่าเริ่มต้น 40) สัญญาณถูกวางให้ percentile 90 ของมัน
สูงกว่า median ของพื้นหลัง snr ~ U(snr_lo, snr_hi) dB บวกกันเป็นกำลัง แล้วสเกลกลับด้วยช่วงสีเดิมของพื้นหลัง สุ่มเลื่อนเวลาแบบวน
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy import ndimage

import rfharm as H
from common import P, load_config

R_DB = 40.0


def signal_mask(v, k=3.0, smooth=5):
    """บริเวณที่สูงกว่า noise floor: ทำภาพให้เรียบ (ค่าเฉลี่ย smooth x smooth) ก่อน เพราะ noise ของ RFUAV เป็นจุดๆ
    แล้วเลือกพิกเซลที่ > median + k*1.4826*MAD ตัดจุดเดี่ยว แล้วขยายขอบ 2 พิกเซล คืน (mask, median ของภาพเดิม)"""
    sm = ndimage.uniform_filter(v, smooth)
    med = np.median(sm)
    mad = np.median(med - sm[sm <= med]) * 1.4826 + 1e-3    # ใช้ครึ่งล่าง (noise ล้วน) ไม่ให้สัญญาณกว้างๆ ทำให้ประมาณ noise สูงเกิน
    m = ndimage.binary_opening(sm > med + k * mad, iterations=1)
    return ndimage.binary_dilation(m, iterations=2), float(np.median(v))


def box_mask(boxes, classes, span, size=H.SIZE):
    """กล่อง YOLO (สัดส่วนของภาพเต็ม 640x480) -> mask บนกริด harm"""
    W, Hh = H.D1_IMG_WH
    l, t, r, b = H.D1_PLOT_BOX
    pw, ph = r - l, b - t
    r0, r1 = H.freq_rows(ph, H.D1_CENTER, H.D1_SPAN, *H.SPANS[span])
    m = np.zeros((size, size), bool)
    for c, x, y, w, h in boxes:
        if c not in classes:
            continue
        x0, x1 = ((x - w / 2) * W - l) / pw, ((x + w / 2) * W - l) / pw
        y0, y1 = ((y - h / 2) * Hh - t - r0) / (r1 - r0), ((y + h / 2) * Hh - t - r0) / (r1 - r0)
        cx0, cx1 = int(np.clip(np.floor(x0 * size), 0, size)), int(np.clip(np.ceil(x1 * size), 0, size))
        cy0, cy1 = int(np.clip(np.floor(y0 * size), 0, size)), int(np.clip(np.ceil(y1 * size), 0, size))
        m[cy0:cy1, cx0:cx1] = True
    return m


def blend(bg, sig, mask, snr_db, shift):
    """ผสม sig (เฉพาะใน mask) ลงบน bg ในโดเมนกำลัง
    ระดับสัญญาณ: percentile 90 ของสัญญาณใน mask อยู่สูงกว่า median ของ bg = snr_db (คงรูปร่างของสัญญาณไว้)
    สเกลผลลัพธ์: ใช้ช่วงสีเดิมของ bg (ส่วนที่แรงกว่าเพดานจะอิ่มตัวที่ 1) พื้นหลังจึงเหมือนภาพจริงทุกพิกเซลนอกสัญญาณ
    ไม่เกิดร่องรอย "ทั้งภาพมืดลง" ที่โมเดลอาจใช้แทนการดูโดรน"""
    bg_db = bg * R_DB
    s = np.roll(sig, shift, axis=1)
    m = np.roll(mask, shift, axis=1)
    s_db = (s - np.percentile(s[m], 90)) * R_DB + np.median(bg_db) + snr_db
    p = 10 ** (bg_db / 10) + np.where(m, 10 ** (s_db / 10), 0.0)
    out = 10 * np.log10(p)
    return np.clip(out / R_DB, 0, 1).astype(np.float32)          # สเกลเดิมของ bg (นอก mask ได้ค่าเดิมทุกพิกเซล)


def build(cfg, span, n_mix, paste_ratio, n_noise, snr, seed):
    data = P(cfg, "data")
    sp = pd.read_csv(data / f"splits_{span}.csv")
    boxes = json.loads((data / "d1_boxes.json").read_text())
    rng = np.random.default_rng(seed)
    for s in ("mix", "paste", "noise"):
        (data / f"harm_{span}" / s).mkdir(parents=True, exist_ok=True)
    rows = []
    cache = {}

    def load(path):
        if path not in cache:
            cache[path] = H.load_png(data / path)
        return cache[path]

    bgs = {s: sp[(sp.source == "d1") & (sp.label == 0) & (sp.split == s)] for s in ("train", "val", "test")}
    for split, n in n_mix.items():
        bg = bgs[split]
        rf = sp[(sp.source == "rfuav") & (sp.split == split)]
        # สุ่มหน้าต่างให้แต่ละรุ่นได้จำนวนใกล้กัน
        per = int(np.ceil(n / rf.group.nunique()))
        picked = pd.concat([g.sample(frac=1, random_state=int(rng.integers(1 << 31))) for _, g in rf.groupby("group")])
        made, no_sig = 0, 0
        cnt = {}
        for r in picked.itertuples():
            if made >= n:
                break
            if cnt.get(r.group, 0) >= per:
                continue
            sig = load(r.path)
            m, _ = signal_mask(sig)
            if m.mean() < 0.002:                                # หน้าต่างนี้ไม่มีสัญญาณที่เห็นได้ ข้าม
                no_sig += 1
                continue
            b = bg.iloc[int(rng.integers(len(bg)))]
            snr_db = float(rng.uniform(*snr))
            shift = int(rng.integers(H.SIZE))
            out = blend(load(b.path), sig, m, snr_db, shift)
            rid = f"mix_{split}_{made}"
            rel = f"harm_{span}/mix/{rid}.png"
            H.save_png(out, data / rel)
            rows.append(dict(id=rid, source="mix", label=1, subtype=r.subtype, group=r.group, split=split, path=rel,
                             bg_id=b.id, sig_id=r.id, snr_db=round(snr_db, 1), shift=shift, mask_frac=round(float(m.mean()), 4)))
            made += 1
            cnt[r.group] = cnt.get(r.group, 0) + 1
        print(f"mix {split}: {made} ภาพ (ข้ามหน้าต่างที่ไม่มีสัญญาณ {no_sig})")

        # paste: Wi-Fi/BT จากภาพ No-Drone อื่นใน split เดียวกัน (label 0)
        n_p = int(round(made * paste_ratio))
        made_p, tries = 0, 0
        while made_p < n_p and tries < n_p * 20:
            tries += 1
            src, b = bg.iloc[int(rng.integers(len(bg)))], bg.iloc[int(rng.integers(len(bg)))]
            if src.id == b.id:
                continue
            sig = load(src.path)
            m = box_mask(boxes.get(src.id, []), {1, 2}, span) & signal_mask(sig, k=2.0, smooth=3)[0]
            if m.mean() < 0.002:
                continue
            snr_db = float(rng.uniform(*snr))
            shift = int(rng.integers(H.SIZE))
            out = blend(load(b.path), sig, m, snr_db, shift)
            rid = f"paste_{split}_{made_p}"
            rel = f"harm_{span}/paste/{rid}.png"
            H.save_png(out, data / rel)
            rows.append(dict(id=rid, source="paste", label=0, subtype=src.subtype, group=src.id, split=split, path=rel,
                             bg_id=b.id, sig_id=src.id, snr_db=round(snr_db, 1), shift=shift, mask_frac=round(float(m.mean()), 4)))
            made_p += 1
        print(f"paste {split}: {made_p} ภาพ")
        cache.clear()

    # noise-only controls (test เท่านั้น)
    rf = sp[(sp.source == "rfuav") & (sp.split == "test")]
    k = 0
    while k < n_noise:
        r = rf.iloc[int(rng.integers(len(rf)))]
        v = H.load_png(data / r.path)
        m, med = signal_mask(v, k=3.0)
        m = ndimage.binary_dilation(m, iterations=2)
        if m.mean() > 0.4 or v[~m].std() < 0.01:                # สัญญาณกินพื้นที่มากหรือ noise แบนเกินไป เติมไม่ได้
            continue
        noise_px = v[~m]
        out = v.copy()
        out[m] = rng.choice(noise_px, int(m.sum())) if len(noise_px) else med
        rid = f"noise_rf_{k}"
        rel = f"harm_{span}/noise/{rid}.png"
        H.save_png(out, data / rel)
        rows.append(dict(id=rid, source="noise", label=0, subtype="rfnoise", group=r.group, split="test", path=rel,
                         bg_id="", sig_id=r.id, snr_db=np.nan, mask_frac=round(float(m.mean()), 4)))
        k += 1
    for k in range(n_noise):
        v = np.clip(rng.normal(0.45, 0.04, (H.SIZE, H.SIZE)), 0, 1)
        v = (v - v.min()) / (v.max() - v.min())
        rid = f"noise_g_{k}"
        rel = f"harm_{span}/noise/{rid}.png"
        H.save_png(v, data / rel)
        rows.append(dict(id=rid, source="noise", label=0, subtype="gauss", group="gauss", split="test", path=rel,
                         bg_id="", sig_id="", snr_db=np.nan, mask_frac=0.0))
    print(f"noise test: {2 * n_noise} ภาพ")
    out = pd.DataFrame(rows)
    dst = data / f"mixsplits_{span}.csv"
    out.to_csv(dst, index=False)
    print("เขียน", dst)


def selfcheck(cfg, span):
    data = P(cfg, "data")
    sp = pd.read_csv(data / f"splits_{span}.csv").set_index("id")
    mx = pd.read_csv(data / f"mixsplits_{span}.csv")
    errs = []
    for r in mx.itertuples():
        if r.bg_id and isinstance(r.bg_id, str) and sp.loc[r.bg_id, "split"] != r.split:
            errs.append(f"{r.id}: พื้นหลังอยู่ชุด {sp.loc[r.bg_id, 'split']} แต่ภาพอยู่ชุด {r.split}")
        if r.source == "mix" and sp.loc[r.sig_id, "split"] != r.split:
            errs.append(f"{r.id}: รุ่น RFUAV อยู่ชุด {sp.loc[r.sig_id, 'split']} แต่ภาพอยู่ชุด {r.split}")
        if r.source == "mix" and r.label != 1 or r.source in ("paste", "noise") and r.label != 0:
            errs.append(f"{r.id}: label ผิด")
    models = {s: set(mx[(mx.source == "mix") & (mx.split == s)].group) for s in ("train", "val", "test")}
    for a in models:
        for b in models:
            if a < b and models[a] & models[b]:
                errs.append(f"รุ่นซ้ำระหว่าง {a} กับ {b}: {models[a] & models[b]}")
    for r in mx.sample(min(200, len(mx)), random_state=0).itertuples():
        v = H.load_png(data / r.path)
        if v.shape != (H.SIZE, H.SIZE) or not (0 <= v.min() and v.max() <= 1) or v.std() < 1e-3:
            errs.append(f"{r.id}: ภาพผิดรูป/ว่าง")
    print(mx.pivot_table(index=["source", "label"], columns="split", values="id", aggfunc="count", fill_value=0).to_string())
    print("mask_frac (mix) median %.4f" % mx[mx.source == "mix"].mask_frac.median())
    print("รุ่นใน mix:", {s: len(v) for s, v in models.items()})
    if errs:
        print(f"!! พบปัญหา {len(errs)} ข้อ:", *errs[:10], sep="\n  ")
        raise SystemExit(1)
    print("selfcheck ผ่าน")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--span", default="wb")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--paste-ratio", type=float, default=0.5)
    ap.add_argument("--n-noise", type=int, default=500)
    ap.add_argument("--snr", type=float, nargs=2, default=[6.0, 30.0])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config()
    if a.selfcheck:
        selfcheck(cfg, a.span)
    else:
        build(cfg, a.span, {"train": a.n_train, "val": a.n_val, "test": a.n_test}, a.paste_ratio, a.n_noise, tuple(a.snr), a.seed)
        selfcheck(cfg, a.span)
