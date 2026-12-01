"""Grad-CAM: โมเดลมองที่สัญญาณโดรนจริงหรือไม่ (เขียนใหม่จาก analysis_gradcam.py ของโปรเจ็คเดิม)

ตัววัดต่อภาพโดรนที่ทายถูก:
  mass_in_signal = สัดส่วนพลังงาน Grad-CAM ที่อยู่ในบริเวณสัญญาณโดรน
  enrichment     = mass_in_signal / สัดส่วนพื้นที่บริเวณนั้น (1 = มองกระจาย, >1 = มองที่สัญญาณ)
บริเวณสัญญาณ: D1 = กล่อง YOLO คลาส drone, mix = mask ของสัญญาณ RFUAV ที่ผสมลงไป (ทราบตำแหน่งแน่นอน)
มีโมเดลสุ่มน้ำหนัก (random_init) เป็นตัวเทียบ (ควรได้ enrichment ราว 1)

  python gradcam.py --exps r18_mix_s1 r18_d1_s1 r18_pool_s1
ผล: runs/gradcam/summary.csv, runs/gradcam/<exp>.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import rfharm as H
from common import P, load_config
from mix import box_mask, signal_mask
from train import build_model


def target_layer(model, arch):
    return model.layer4 if arch == "resnet18" else model.features[-1]


def gradcam(model, arch, x):
    store = {}
    h = target_layer(model, arch).register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    with torch.enable_grad():
        out = model(x)
        g = torch.autograd.grad(out[:, 1].sum(), store["a"])[0]
    h.remove()
    a = store["a"]
    cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(H.SIZE, H.SIZE), mode="bilinear", align_corners=False)[:, 0]
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
    return cam.detach().numpy(), torch.softmax(out, 1)[:, 1].detach().numpy()


def items(cfg, span, n):
    data = P(cfg, "data")
    sp = pd.read_csv(data / f"splits_{span}.csv")
    boxes = json.loads((data / "d1_boxes.json").read_text())
    out = []
    d1 = sp[(sp.source == "d1") & (sp.split == "test") & (sp.label == 1)]
    for r in d1.sample(min(n, len(d1)), random_state=0).itertuples():
        out.append(("d1", H.load_png(data / r.path), box_mask(boxes.get(r.id, []), {0}, span)))
    mxf = data / f"mixsplits_{span}.csv"
    if mxf.exists():
        mx = pd.read_csv(mxf)
        mx = mx[(mx.source == "mix") & (mx.split == "test")]
        sid = sp.set_index("id")
        for r in mx.sample(min(n, len(mx)), random_state=0).itertuples():
            m, _ = signal_mask(H.load_png(data / sid.loc[r.sig_id, "path"]))
            out.append(("mix", H.load_png(data / r.path), np.roll(m, int(r.shift), axis=1)))
    return out


def evaluate(model, arch, its):
    rows, ex = [], []
    for s in range(0, len(its), 32):
        chunk = its[s:s + 32]
        x = torch.from_numpy(np.stack([H.to_input(v) for _, v, _ in chunk]))
        cam, p = gradcam(model, arch, x)
        for k, (kind, v, m) in enumerate(chunk):
            area = m.mean()
            mass = float((cam[k] * m).sum() / (cam[k].sum() + 1e-8))
            rows.append(dict(kind=kind, p=float(p[k]), area=area, mass_in_signal=mass, enrichment=mass / area if area > 0 else np.nan))
            ex.append((kind, v, cam[k], m, float(p[k])))
    return pd.DataFrame(rows), ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--span", default="wb")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    cfg = load_config()
    runs = P(cfg, "runs")
    out = runs / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    its = items(cfg, a.span, a.n)
    summ = []
    for exp in a.exps + ["random_init"]:
        arch = json.loads((runs / a.exps[0] / "summary.json").read_text())["arch"] if exp == "random_init" else \
            json.loads((runs / exp / "summary.json").read_text())["arch"]
        torch.manual_seed(0)
        model = build_model(arch, pretrained=False)
        if exp != "random_init":
            model.load_state_dict(torch.load(runs / exp / "best.pt", map_location="cpu"))
        model.eval()
        D, ex = evaluate(model, arch, its)
        for kind, d in D.groupby("kind"):
            tp = d[d.p >= 0.5]
            summ.append(dict(model=exp, images=kind, n=len(d), n_tp=len(tp), mass_in_signal=tp.mass_in_signal.mean(),
                             area=tp.area.mean(), enrichment_median=tp.enrichment.median()))
            print(f"[{exp}] {kind}: ทายถูก {len(tp)}/{len(d)}  CAM ในสัญญาณ {tp.mass_in_signal.mean():.3f} "
                  f"(พื้นที่ {tp.area.mean():.3f})  enrichment กลาง {tp.enrichment.median():.2f}")
        if exp != "random_init":
            pick = [e for e in ex if e[0] == "d1"][:4] + [e for e in ex if e[0] == "mix"][:4]
            fig, axes = plt.subplots(2, 4, figsize=(13, 7))
            for ax, (kind, v, cam, m, p) in zip(axes.ravel(), pick):
                ax.imshow(v, cmap="gray", vmin=0, vmax=1)
                ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
                if m.any():
                    ax.contour(m.astype(float), levels=[0.5], colors=["red"], linewidths=1)
                ax.set_title(f"{kind}  P(drone)={p:.2f}", fontsize=9)
                ax.axis("off")
            fig.suptitle(f"Grad-CAM {exp} (heat = where the model looks, red = drone signal)", fontsize=10)
            fig.tight_layout()
            fig.savefig(out / f"{exp}.png", dpi=110)
            plt.close(fig)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    print("บันทึก", out)


if __name__ == "__main__":
    main()
