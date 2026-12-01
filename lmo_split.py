"""แบ่งชุดข้อมูลสำหรับเปเปอร์ -> data/splits_<span>.csv

D1 (Mendeley): เลขไฟล์เรียงตามลำดับการบันทึก มี 2 session ใหญ่ (เฟรม 1-3010 ไม่มีโดรน, 3011-6000 มีโดรน)
  - suspect (น่าจะ label ผิด): เฟรมเดี่ยวที่ label ต่างจากเพื่อนบ้านทั้งสองข้าง -> split = suspect (ไม่ใช้ทุกที่ รายงานแยก)
  - session probe: เฟรม No-Drone ที่เหลือใน session โดรน -> split = probe (ใช้วัดว่าโมเดลไวต่อสภาพการบันทึกแค่ไหน)
  - ที่เหลือ: ก้อนภาพติดกัน 200 ภาพ สุ่มเป็น train/val/test 70/15/15 แยกตาม session แล้วเว้นภาพที่รอยต่อ (drop)
  - ภาพที่ไฟล์เหมือนกันเป๊ะแต่อยู่คนละชุด -> drop ตัวที่ไม่อยู่ชุดเดียวกับตัวแรก
D2 (RFUAV 33 รุ่น): leave-models-out แบ่งตามรุ่น train 25 / val 3 / test 5 (กำหนดเองได้ใน config: split.rfuav_test_models)

  python lmo_split.py [--span wb]
"""
import argparse

import numpy as np
import pandas as pd

from common import P, load_config

D2_DRONE_SESSION_START = 3011


def d1_split(d, sc):
    d = d.sort_values("num").reset_index(drop=True)
    y = d.label.to_numpy()
    split = np.array([""] * len(d), dtype=object)
    iso = np.zeros(len(d), bool)
    iso[1:-1] = (y[1:-1] != y[:-2]) & (y[1:-1] != y[2:])
    split[iso] = "suspect"
    probe = (d.num.to_numpy() >= D2_DRONE_SESSION_START) & (y == 0) & ~iso
    split[probe] = "probe"

    rng = np.random.default_rng(sc["seed"])
    fr = sc["d1_frac"]
    sess = (d.num.to_numpy() >= D2_DRONE_SESSION_START).astype(int)
    pos = np.arange(len(d))
    block = np.empty(len(d), int)
    for s in (0, 1):                                           # ก้อนขนาดเท่ากัน (~d1_chunk ภาพ) นับแยกตาม session
        idx = pos[sess == s]
        nb = max(1, int(round(len(idx) / sc["d1_chunk"])))
        for b, part in enumerate(np.array_split(idx, nb)):
            block[part] = s * 10000 + b
    for s in (0, 1):
        ids = np.unique(block[sess == s])
        rng.shuffle(ids)
        n = len(ids)
        n_te = max(1, int(round(n * fr["test"])))
        n_va = max(1, int(round(n * fr["val"])))
        for k, b in enumerate(ids):
            name = "test" if k < n_te else ("val" if k < n_te + n_va else "train")
            m = (block == b) & (split == "")
            split[m] = name
    # เว้นภาพรอบรอยต่อระหว่างก้อนคนละชุด (เฉพาะ train/val/test)
    main = np.isin(split, ["train", "val", "test"])
    drop = np.zeros(len(d), bool)
    prev = None
    for i in pos:
        if not main[i]:
            continue
        if prev is not None and split[i] != split[prev]:
            lo, hi = max(0, i - sc["d1_purge"]), min(len(d), i + sc["d1_purge"])
            drop[lo:hi] = True
        prev = i
    split[drop & main] = "drop"
    d["split"] = split
    # ภาพซ้ำ (md5 เดียวกัน) ข้ามชุด -> drop ตัวที่อยู่คนละชุดกับตัวแรก
    n_dup = 0
    for _, g in d[d.md5.duplicated(keep=False)].groupby("md5"):
        first = g.split.iloc[0]
        bad = g.index[(g.split != first) & g.split.isin(["train", "val", "test"])]
        d.loc[bad, "split"] = "drop"
        n_dup += len(bad)
    print(f"D1: ภาพซ้ำข้ามชุดที่ถูก drop {n_dup}")
    return d


def d2_split(d, sc):
    models = sorted(d.group.unique())
    if sc.get("rfuav_test_models"):
        test = list(sc["rfuav_test_models"])
        rest = [m for m in models if m not in test]
    else:
        rng = np.random.default_rng(sc["seed"])
        perm = list(rng.permutation(models))
        test, rest = perm[:sc["rfuav_models"]["test"]], perm[sc["rfuav_models"]["test"]:]
    val = rest[:sc["rfuav_models"]["val"]] if not sc.get("rfuav_val_models") else list(sc["rfuav_val_models"])
    m2s = {m: "test" if m in test else ("val" if m in val else "train") for m in models}
    d = d.copy()
    d["split"] = d.group.map(m2s)
    return d, sorted(map(str, test)), sorted(map(str, val))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--span", default="wb")
    a = ap.parse_args()
    cfg = load_config()
    sc = cfg["split"]
    data = P(cfg, "data")
    man = pd.read_csv(data / f"manifest_{a.span}.csv")
    d1 = d1_split(man[man.source == "d1"], sc)
    d2, test, val = d2_split(man[man.source == "rfuav"], sc)
    out = pd.concat([d1, d2], ignore_index=True)
    dst = data / f"splits_{a.span}.csv"
    out.to_csv(dst, index=False)
    (data / "rfuav_models.txt").write_text("test: " + ", ".join(test) + "\nval: " + ", ".join(val) + "\n")

    print(out.pivot_table(index=["source", "label"], columns="split", values="id", aggfunc="count", fill_value=0).to_string())
    print("\nD1 suspect (label น่าจะผิด):", sorted(d1[d1.split == "suspect"].num.tolist()))
    print("RFUAV test models:", test)
    print("RFUAV val models:", val)
    for s in ("train", "val", "test"):
        got = set(d1[d1.split == s].label)
        if got != {0, 1}:
            print(f"!! D1 ชุด {s} มีคลาส {sorted(got)} ไม่ครบ")
    print("เขียน", dst)


if __name__ == "__main__":
    main()
