"""Split file for the background-only source probe (no drone on either side):
D1 No-Drone images (train/val/test) vs. RFUAV noise-only windows (rfneg: train/val models, noise/rfnoise: held-out models).

  python make_probe_bg.py     # -> data/probe_bg_wb.csv
  python train.py --arch resnet18 --exp r18_bgprobe --splits data/probe_bg_wb.csv --target source \
      --train-sources d1 rfuav_noise --only-label 0 --seed 1
"""
import pandas as pd

from common import ROOT


def main():
    s = pd.read_csv(ROOT / "data/splits_wb.csv")
    m = pd.read_csv(ROOT / "data/mixsplits_wb.csv")
    m2 = pd.read_csv(ROOT / "data/mixsplits2_wb.csv")
    d1 = s[(s.source == "d1") & (s.label == 0) & (s.split.isin(["train", "val", "test"]))]
    rn = m2[m2.source == "rfneg"].copy()
    rt = m[(m.source == "noise") & (m.subtype == "rfnoise")].copy()
    for x in (rn, rt):
        x["source"] = "rfuav_noise"
    out = pd.concat([d1, rn, rt], ignore_index=True)
    out.to_csv(ROOT / "data/probe_bg_wb.csv", index=False)
    print(out.groupby(["source", "split"]).size())


if __name__ == "__main__":
    main()
