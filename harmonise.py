"""สร้างภาพ harm (กำลังสัมพัทธ์ 224x224 ช่วงความถี่/เวลาเดียวกัน) จากชุดข้อมูลสาธารณะ D1 (Mendeley) และ D2 (RFUAV)

  python harmonise.py preview            # ภาพเทียบก่อน/หลัง -> runs/preview_harm_<span>.png
  python harmonise.py run [--span wb]    # สร้างภาพทั้งหมด -> data/harm_<span>/{d1,rfuav}/*.png + data/manifest_<span>.csv
  python harmonise.py run --limit 50     # ลองกับข้อมูลย่อย

ข้อมูลดิบอ่านจาก paths.raw ใน config.yaml (โฟลเดอร์ของโปรเจ็คเดิม) แบบอ่านอย่างเดียว
"""
import argparse
import hashlib
import json
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import rfharm as H
from common import ROOT, P, load_config


# ------------------------------------------------------------------ รายการภาพ
def read_yolo(lp):
    """คืนรายการกล่อง [cls, x, y, w, h] ที่ถูกต้อง และจำนวนบรรทัดเสีย"""
    boxes, bad = [], 0
    for line in Path(lp).read_text(errors="replace").splitlines():
        t = line.split()
        if not t:
            continue
        try:
            ok = len(t) == 5 and t[0].isdigit() and all(0 <= float(x) <= 1 for x in t[1:])
        except ValueError:
            ok = False
        if ok:
            boxes.append([int(t[0])] + [float(x) for x in t[1:]])
        else:
            bad += 1
    return boxes, bad


def list_d1(cfg):
    raw = P(cfg, "raw") / cfg["d1"]["dir"]
    names = cfg["d1"]["classes"]
    rows, boxes, skipped = [], {}, []
    for p in sorted((raw / "images").glob("*.png")):
        num = int(re.search(r"_(\d+)\.png$", p.name).group(1))
        lp = raw / "labels" / (p.stem + ".txt")
        b, bad = read_yolo(lp) if lp.exists() else ([], 1)
        found = sorted({c for c, *_ in b if c in names})
        if not found:
            skipped.append(p.name)
            continue
        label = int(0 in found)
        sub = "+".join(names[c] for c in found)
        rid = f"d1_{num}"
        rows.append(dict(id=rid, source="d1", label=label, subtype=sub, group=f"d1_{num}", num=num,
                         raw=str(p.relative_to(P(cfg, "raw"))), md5=hashlib.md5(p.read_bytes()).hexdigest()))
        boxes[rid] = b
    print(f"D1: {len(rows)} ภาพ, ข้าม {len(skipped)} ภาพที่ไม่มี label ที่อ่านได้: {skipped[:5]}")
    return rows, boxes


def list_d2(cfg):
    raw = P(cfg, "raw") / cfg["d2"]["dir"]
    excl = set(cfg["d2"]["exclude_models"])
    rows, k = [], 0
    for part in ("train", "valid"):
        for d in sorted((raw / part).iterdir()):
            if not d.is_dir() or d.name in excl:
                continue
            for p in sorted(d.glob("*.jpg")):
                rows.append(dict(id=f"rf_{k}", source="rfuav", label=1, subtype=d.name, group=d.name,
                                 num=k, raw=str(p.relative_to(P(cfg, "raw"))), md5=""))
                k += 1
    print(f"D2: {len(rows)} ภาพ จาก {len({r['subtype'] for r in rows})} รุ่น (ตัด {sorted(excl)})")
    return rows


# ------------------------------------------------------------------ ประมวลผล
def _work(args):
    row, raw_root, out_dir, span, nwin = args
    src = Path(raw_root) / row["raw"]
    out = []
    try:
        if row["source"] == "d1":
            v = [H.d1_harm(src, span)]
        else:
            allw = H.d2_harm_windows(src, span, n_windows=5)
            pick = np.unique(np.linspace(0, len(allw) - 1, nwin).round().astype(int)) if nwin < len(allw) else range(len(allw))
            v = [(j, allw[j]) for j in pick]
    except Exception as e:                                         # ภาพเสีย: รายงาน ไม่หยุดทั้งงาน
        return [dict(row, error=str(e))]
    if row["source"] == "d1":
        rel = f"harm_{span}/d1/{row['id']}.png"
        H.save_png(v[0], Path(out_dir) / rel)
        out.append(dict(row, path=rel, window=0))
    else:
        for j, w in v:
            rid = f"{row['id']}_w{j}"
            rel = f"harm_{span}/rfuav/{rid}.png"
            H.save_png(w, Path(out_dir) / rel)
            out.append(dict(row, id=rid, path=rel, window=int(j)))
    return out


def run(cfg, span, limit=None, workers=8):
    data = P(cfg, "data")
    for s in ("d1", "rfuav"):
        (data / f"harm_{span}" / s).mkdir(parents=True, exist_ok=True)
    d1, boxes = list_d1(cfg)
    d2 = list_d2(cfg)
    if limit:
        d1, d2 = d1[:: max(1, len(d1) // limit)][:limit], d2[:: max(1, len(d2) // limit)][:limit]
    jobs = [(r, str(P(cfg, "raw")), str(data), span, cfg["d2"]["windows_per_image"]) for r in d1 + d2]
    rows, errs = [], []
    with Pool(workers) as pool:
        for i, res in enumerate(pool.imap(_work, jobs, chunksize=16), 1):
            for r in res:
                (errs if "error" in r else rows).append(r)
            if i % 2000 == 0:
                print(f"  {i}/{len(jobs)}")
    df = pd.DataFrame(rows)
    dst = data / f"manifest_{span}.csv"
    df.to_csv(dst, index=False)
    (data / "d1_boxes.json").write_text(json.dumps(boxes))
    print(f"เสร็จ: {len(df)} ภาพ ({df.source.value_counts().to_dict()}) -> {dst}")
    if errs:
        print(f"!! ภาพที่ประมวลผลไม่ได้ {len(errs)} ภาพ เช่น {errs[0]['raw']}: {errs[0]['error']}")


def preview(cfg, span):
    """ซ้าย = ภาพต้นฉบับ (ย่อ), ขวา = harm (ขาวดำ = กำลังสัมพัทธ์) 3 ภาพต่อกลุ่ม"""
    d1, _ = list_d1(cfg)
    d2 = list_d2(cfg)
    rng = np.random.default_rng(0)
    pick = [r for lab in (0, 1) for r in rng.choice([x for x in d1 if x["label"] == lab], 3, replace=False)]
    pick += list(rng.choice(d2, 4, replace=False))
    S = 224
    sheet = Image.new("RGB", (S * 2 + 10, (S + 20) * len(pick)), "white")
    from PIL import ImageDraw
    dr = ImageDraw.Draw(sheet)
    for k, r in enumerate(pick):
        src = P(cfg, "raw") / r["raw"]
        orig = Image.open(src).convert("RGB").resize((S, S))
        v = H.d1_harm(src, span) if r["source"] == "d1" else H.d2_harm_windows(src, span, 1)[0]
        y = k * (S + 20)
        sheet.paste(orig, (0, y + 18))
        sheet.paste(Image.fromarray((v * 255).astype(np.uint8)).convert("RGB"), (S + 10, y + 18))
        dr.text((2, y + 2), f"{r['source']} label={r['label']} {r['subtype']}", fill="black")
    dst = P(cfg, "runs") / f"preview_harm_{span}.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dst)
    print("บันทึก", dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preview", "run"])
    ap.add_argument("--span", choices=list(H.SPANS), default="wb")
    ap.add_argument("--limit", type=int, help="ใช้ภาพแค่นี้ต่อชุด (ทดสอบ)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config()
    preview(cfg, a.span) if a.cmd == "preview" else run(cfg, a.span, a.limit, a.workers)
