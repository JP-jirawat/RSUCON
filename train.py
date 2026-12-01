"""เทรน 1 รอบ: 2D-CNN (MobileNetV3-small / ResNet18, ImageNet-pretrained) บนภาพ harm (z-score ต่อภาพ)

  # D1 อย่างเดียว
  python train.py --arch resnet18 --exp r18_d1_s1 --train-sources d1 --seed 1
  # รวม D1 + RFUAV ดิบ (pooled)
  python train.py --arch resnet18 --exp r18_pool_s1 --train-sources d1 rfuav --seed 1
  # signal mixing (D1 + mix + paste)
  python train.py --arch resnet18 --exp r18_mix_s1 --train-sources d1 mix paste --seed 1
  # ตัวตรวจ shortcut: ทายว่าภาพโดรนมาจากชุดไหน
  python train.py --arch resnet18 --exp r18_srcprobe --target source --train-sources d1 rfuav --only-label 1

ข้อมูลที่ใช้: แถวใน --splits ที่ source อยู่ใน --train-sources และ split = train/val (เลือก checkpoint ด้วย val F1)
หลังเทรน ทำนาย "ทุกแถว" ที่ split เป็น test / probe / suspect (ทุก source) ลง eval_pred.csv เพื่อให้ summarize.py คิดตัวชี้วัด
ห้ามเลือก threshold จาก test: ใช้ val_pred.csv
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models

import rfharm as H
from common import ROOT, P, load_config

EVAL_SPLITS = ("test", "probe", "suspect")


class HarmDataset(Dataset):
    """norm: zscore = z-score ต่อภาพ (ค่าเริ่มต้นของงานวิจัย) | global = ใช้ค่าเฉลี่ย/SD ของชุดฝึกทั้งชุด (ablation)
    mask_dc: ลบเส้น DC ที่ 2438 MHz ก่อน normalise (ablation)"""
    def __init__(self, df, data_root, y, augment, norm="zscore", stats=None, mask_dc=False):
        self.paths = [str(data_root / p) for p in df.path]
        self.y = np.asarray(y, dtype=np.int64)
        self.augment = augment
        self.norm, self.stats, self.mask_dc = norm, stats, mask_dc

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        v = np.asarray(Image.open(self.paths[i]).convert("L"), dtype=np.float32) / 255.0
        if self.augment:                                           # เลื่อนเวลาแบบวน (ไม่พลิก/ไม่เลื่อนความถี่ เพราะความถี่มีความหมาย)
            v = np.roll(v, np.random.randint(v.shape[1]), axis=1)
        if self.mask_dc:
            v = H.mask_dc(v)
        if self.norm == "global":
            x = np.repeat(((v - self.stats[0]) / self.stats[1]).astype(np.float32)[None], 3, axis=0)
        else:
            x = H.to_input(v)
        return torch.from_numpy(x), int(self.y[i])


def dataset_for_run(summary, df, data_root, y):
    """ชุดข้อมูลสำหรับประเมินที่ใช้ normalise/mask แบบเดียวกับตอนเทรนของรอบนั้น (อ่านจาก summary.json; รอบเก่า = zscore)"""
    return HarmDataset(df, data_root, y, False, norm=summary.get("input", "zscore"), stats=summary.get("norm_stats"),
                       mask_dc=bool(summary.get("mask_dc", False)))


def build_model(arch, pretrained, n_classes=2):
    ctor = {"mobilenet_v3_small": models.mobilenet_v3_small, "resnet18": models.resnet18}[arch]
    try:
        m = ctor(weights="DEFAULT" if pretrained else None)
    except Exception as e:
        print(f"!! โหลดน้ำหนัก pretrained ไม่ได้ ({e}) -> เทรนจากศูนย์")
        m = ctor(weights=None)
    if arch == "resnet18":
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    else:
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    return m


def pick_device(prefer=None):
    for d in ([prefer] if prefer else ["cuda", "mps", "cpu"]):
        try:
            torch.zeros(1, device=d)
            nn.Conv2d(1, 1, 1).to(d)
            return d
        except Exception:
            continue
    return "cpu"


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ps = []
    for x, _ in loader:
        ps.append(torch.softmax(model(x.to(device)), 1)[:, 1].cpu().numpy())
    return np.concatenate(ps) if ps else np.zeros(0)


def load_splits(files):
    dfs = []
    for f in files:
        d = pd.read_csv(ROOT / f)
        d["splits_file"] = str(f)
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["mobilenet_v3_small", "resnet18"], required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--span", default="wb")
    ap.add_argument("--splits", nargs="+", help="ไฟล์ splits (ค่าเริ่มต้น data/splits_<span>.csv + data/mixsplits_<span>.csv ถ้ามี)")
    ap.add_argument("--train-sources", nargs="+", required=True, help="source ที่ใช้เทรน/val เช่น d1 rfuav mix paste")
    ap.add_argument("--target", choices=["label", "source"], default="label")
    ap.add_argument("--only-label", type=int, choices=[0, 1])
    ap.add_argument("--max-per-source", type=int, help="สุ่มแถว train ต่อ source ไม่เกินเท่านี้")
    ap.add_argument("--init", help="checkpoint เริ่มต้น (fine-tune)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--norm", choices=["zscore", "global"], default="zscore", help="ablation: global = ค่าเฉลี่ย/SD ของชุดฝึก")
    ap.add_argument("--mask-dc", action="store_true", help="ablation: ลบเส้น DC ที่ 2438 MHz ทั้งตอนเทรนและประเมิน")
    a = ap.parse_args()

    cfg = load_config()
    tc = cfg["train"]
    epochs, lr = a.epochs or tc["epochs"], a.lr or tc["lr"]
    bs, nw = a.batch_size or tc["batch_size"], tc["num_workers"] if a.workers is None else a.workers
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    data_root = P(cfg, "data")

    files = a.splits or [f for f in (f"data/splits_{a.span}.csv", f"data/mixsplits_{a.span}.csv", f"data/mixsplits2_{a.span}.csv")
                         if (ROOT / f).exists()]
    df = load_splits(files)
    sel = df[df.source.isin(a.train_sources)]
    if a.only_label is not None:
        sel = sel[sel.label == a.only_label]
    classes = sorted(sel[a.target].unique().tolist()) if a.target == "source" else [0, 1]
    if len(classes) != 2:
        raise SystemExit(f"ต้องมี 2 คลาสใน '{a.target}' แต่พบ {classes}")
    cmap = {c: i for i, c in enumerate(classes)}
    tr = sel[sel.split == "train"]
    if a.max_per_source:
        tr = pd.concat([g.sample(min(len(g), a.max_per_source), random_state=a.seed) for _, g in tr.groupby("source")])
    va = sel[sel.split == "val"]
    for name, d in (("train", tr), ("val", va)):
        if d[a.target].nunique() < 2:
            raise SystemExit(f"ชุด {name} มีไม่ครบ 2 คลาส: {d[a.target].unique()}")
    if a.target == "label":
        ev = df[df.split.isin(EVAL_SPLITS)]
    else:
        ev = sel[sel.split == "test"]

    stats = None
    if a.norm == "global":                                         # ค่าเฉลี่ย/SD จากภาพชุดฝึก (สุ่มไม่เกิน 2,000 ภาพ, หลัง mask DC ถ้าเปิด)
        smp = tr.sample(min(len(tr), 2000), random_state=a.seed)
        vs = [np.asarray(Image.open(data_root / q).convert("L"), dtype=np.float32) / 255.0 for q in smp.path]
        vs = np.stack([H.mask_dc(v) if a.mask_dc else v for v in vs])
        stats = [float(vs.mean()), float(vs.std() + 1e-6)]
        print("global norm stats", stats)

    def loader(d, aug, shuf):
        return DataLoader(HarmDataset(d, data_root, d[a.target].map(cmap), aug, a.norm, stats, a.mask_dc), batch_size=bs, shuffle=shuf,
                          num_workers=nw, pin_memory=torch.cuda.is_available())

    dl_tr, dl_va = loader(tr, True, True), loader(va, False, False)
    device = pick_device(a.device)
    model = build_model(a.arch, tc["pretrained"] and not a.no_pretrained and not a.init)
    if a.init:
        model.load_state_dict(torch.load(ROOT / a.init, map_location="cpu"))
    model = model.to(device)
    cnt = np.bincount(dl_tr.dataset.y, minlength=2)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    run = P(cfg, "runs") / a.exp
    run.mkdir(parents=True, exist_ok=True)
    meta = dict(vars(a), files=files, classes=[str(c) for c in classes], device=device, epochs_used=epochs, lr_used=lr,
                n_train=len(tr), n_val=len(va), train_counts=tr.groupby(["source", "label"]).size().astype(int).to_dict().__repr__())
    (run / "args.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"device={device} classes={classes} train={len(tr)} {cnt.tolist()} val={len(va)} eval={len(ev)}")

    best, hist = -1.0, []
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        sched.step()
        p = predict(model, dl_va, device)
        yv = dl_va.dataset.y
        f1 = f1_score(yv, p >= 0.5, zero_division=0)
        hist.append(dict(epoch=ep, train_loss=tot / len(tr), val_acc=accuracy_score(yv, p >= 0.5), val_f1=f1))
        print(f"epoch {ep:2d}  loss {hist[-1]['train_loss']:.4f}  val_acc {hist[-1]['val_acc']:.4f}  val_f1 {f1:.4f}  ({time.time() - t0:.0f}s)")
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), run / "best.pt")
    pd.DataFrame(hist).to_csv(run / "history.csv", index=False)

    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    cols = [c for c in ("id", "source", "label", "subtype", "group", "split", "num", "session", "condition", "distance") if c in df.columns]
    pv = predict(model, dl_va, device)
    va[cols].assign(y_true=dl_va.dataset.y, p_pos=pv).to_csv(run / "val_pred.csv", index=False)
    pe = predict(model, loader(ev, False, False), device)
    ev[cols].assign(y_true=ev[a.target].map(cmap).to_numpy(), p_pos=pe).to_csv(run / "eval_pred.csv", index=False)
    summ = dict(exp=a.exp, arch=a.arch, target=a.target, train_sources=a.train_sources, seed=a.seed, best_val_f1=best,
                span=a.span, repr="harm", input=a.norm, norm_stats=stats, mask_dc=a.mask_dc)
    if a.target == "source":
        yt = ev[a.target].map(cmap).to_numpy()
        summ["test_acc"] = float(accuracy_score(yt, pe >= 0.5))
    (run / "summary.json").write_text(json.dumps(summ, indent=1))
    print("เสร็จ:", summ)


if __name__ == "__main__":
    main()
