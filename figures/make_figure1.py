"""Figure 1 ของเปเปอร์: ภาพ input หลัง harmonise 5 แบบ (ใช้รุ่นที่ถูกกันไว้ทดสอบจริงในภาพ c–d)

  python figures/make_figure1.py     # -> figures/figure1_inputs.png
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rfharm as H  # noqa: E402

HELD_OUT = "RadioMaster BOXER"          # หนึ่งใน 5 รุ่นที่กันไว้ทดสอบ (data/rfuav_models.txt)


def main():
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})
    data = ROOT / "data"
    sp = pd.read_csv(data / "splits_wb.csv").set_index("id")
    mx = pd.read_csv(data / "mixsplits_wb.csv")
    c = mx[(mx.source == "mix") & (mx.group == HELD_OUT) & (mx.split == "test")]
    r = c.loc[(c.snr_db - 18).abs().idxmin()]                         # SNR กลางๆ ของช่วง 6–30 dB
    assert sp.loc[r.sig_id, "split"] == "test"
    p = mx[(mx.source == "paste") & (mx.split == "test")].sample(1, random_state=1).iloc[0]
    d1n = sp[(sp.source == "d1") & (sp.label == 0) & (sp.subtype == "wifi+bluetooth") & (sp.split == "test")].iloc[5]
    d1d = sp[(sp.source == "d1") & (sp.label == 1) & (sp.split == "test")].iloc[10]
    panels = [("(a) D1 No-Drone\n(Wi-Fi + Bluetooth)", d1n.path), ("(b) D1 Drone\n(Phantom 4 Pro)", d1d.path),
              (f"(c) Held-out RFUAV\n({HELD_OUT})", sp.loc[r.sig_id, "path"]),
              (f"(d) (c) on Wi-Fi/BT,\nSNR {r.snr_db:.0f} dB", r.path),
              ("(e) Pasted Wi-Fi/BT\ncontrol (label 0)", p.path)]
    fig, ax = plt.subplots(1, 5, figsize=(7.2, 1.95))
    for a, (t, pth) in zip(ax, panels):
        a.imshow(H.load_png(data / pth), cmap="gray", vmin=0, vmax=1, extent=[0, 19.6, 2410, 2466], aspect="auto")
        a.set_title(t, fontsize=8)
        a.set_xticks([0, 10, 19.6])
        a.set_xticklabels(["0", "10", "19.6"], fontsize=7)
        a.set_xlabel("Time (ms)", fontsize=7)
        if a is ax[0]:
            a.set_ylabel("Frequency (MHz)", fontsize=7)
            a.tick_params(axis="y", labelsize=7)
        else:
            a.set_yticks([])
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(ROOT / "figures" / "figure1_inputs.png", dpi=300)
    print("mixed:", r.id, "signal:", r.sig_id, "SNR", r.snr_db)


if __name__ == "__main__":
    main()
