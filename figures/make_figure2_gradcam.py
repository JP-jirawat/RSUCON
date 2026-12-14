"""Figure 2 ของ RSUCON: Grad-CAM ของ ResNet18 แบบ mixing v2 (r18_mix2_s1, รุ่นที่บทความเสนอ · ตัวเลขในหัวข้อ 4.1)
บนภาพโดรนของ D1 2 ภาพ (กรอบ = กล่อง YOLO ของโดรน) และภาพผสมของรุ่นที่กันไว้ทดสอบ 2 ภาพ (กรอบ = mask ของสัญญาณ)
ภาพมาจากชุดเดียวกับที่ใช้คำนวณ enrichment ใน gradcam.py (สุ่มด้วย random_state=0) เลือก 2 ภาพแรกของแต่ละชนิด

  python figures/make_figure2_gradcam.py    # -> figures/figure2_gradcam.png
"""
import json
import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import load_config  # noqa: E402
from gradcam import evaluate, items  # noqa: E402
from train import build_model  # noqa: E402

EXP = "r18_mix2_s1"


def main():
    cfg = load_config()
    arch = json.loads((ROOT / "runs" / EXP / "summary.json").read_text())["arch"]
    torch.manual_seed(0)
    model = build_model(arch, pretrained=False)
    model.load_state_dict(torch.load(ROOT / "runs" / EXP / "best.pt", map_location="cpu"))
    model.eval()
    its = items(cfg, "wb", 200)
    pick = [it for it in its if it[0] == "d1"][:2] + [it for it in its if it[0] == "mix"][:2]
    D, ex = evaluate(model, arch, pick)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.05))
    names = ["(a) D1 drone", "(b) D1 drone", "(c) Mixed, held-out model", "(d) Mixed, held-out model"]
    for a, name, (kind, v, cam, m, p), (_, row) in zip(ax, names, ex, D.iterrows()):
        ext = [0, 19.6, 2410, 2466]
        a.imshow(v, cmap="gray", vmin=0, vmax=1, extent=ext, aspect="auto")
        a.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1, extent=ext, aspect="auto")
        a.contour(m.astype(float), levels=[0.5], colors=["red"], linewidths=0.8, extent=ext, origin="upper")
        a.set_title(f"{name}\nP = {p:.2f}, enrichment {row.enrichment:.1f}", fontsize=8)
        a.set_xticks([0, 10, 19.6])
        a.set_xticklabels(["0", "10", "19.6"], fontsize=7)
        a.set_xlabel("Time (ms)", fontsize=7)
        if a is ax[0]:
            a.set_ylabel("Frequency (MHz)", fontsize=7)
            a.tick_params(axis="y", labelsize=7)
        else:
            a.set_yticks([])
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(HERE / "figure2_gradcam.png", dpi=300)
    print(D.to_string())


if __name__ == "__main__":
    main()
