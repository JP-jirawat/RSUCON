"""All training runs of the RSUCON paper (skips runs that already have summary.json).

  python run_rsucon.py --dry-run
  python run_rsucon.py --groups main mix2 probe
"""
import argparse
import subprocess
import sys

from common import ROOT, P, load_config

ARCH = {"r18": "resnet18", "mnv3": "mobilenet_v3_small"}
CFGS = {"d1": ["d1"], "pool": ["d1", "rfuav"], "mix": ["d1", "mix", "paste"]}


def plan(groups, seeds, archs):
    jobs = []
    for g in groups:
        for ak in archs:
            if g == "main":                     # D1 only / pooled / signal mixing (v1)
                for c, srcs in CFGS.items():
                    for s in range(1, seeds + 1):
                        jobs.append((f"{ak}_{c}_s{s}", ["--arch", ARCH[ak], "--train-sources", *srcs, "--seed", str(s)]))
            elif g == "mix2":                   # mixing v2 (texture_controls.py)
                for s in range(1, seeds + 1):
                    jobs.append((f"{ak}_mix2_s{s}", ["--arch", ARCH[ak], "--train-sources", "d1", "mix2", "paste2", "rfneg",
                                                     "--seed", str(s)]))
            elif g == "probe":                  # source probes, one seed each
                base = ["--arch", ARCH[ak], "--target", "source", "--seed", "1"]
                jobs.append((f"{ak}_srcprobe", base + ["--train-sources", "d1", "rfuav", "--only-label", "1"]))
                jobs.append((f"{ak}_mixprobe", base + ["--train-sources", "d1", "mix", "--only-label", "1"]))
                jobs.append((f"{ak}_mix2probe", base + ["--train-sources", "d1", "mix2", "--only-label", "1"]))
                jobs.append((f"{ak}_bgprobe", base + ["--splits", "data/probe_bg_wb.csv", "--train-sources", "d1",
                                                      "rfuav_noise", "--only-label", "0"]))
            else:
                raise SystemExit(f"unknown group {g}")
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["main", "mix2", "probe"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--archs", nargs="+", default=["r18", "mnv3"], choices=list(ARCH))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    runs = P(load_config(), "runs")
    for k, (exp, args) in enumerate(plan(a.groups, a.seeds, a.archs), 1):
        if a.workers is not None:
            args = args + ["--workers", str(a.workers)]
        done = (runs / exp / "summary.json").exists()
        print(f"[{k}] {exp}{' (done)' if done else ''}")
        if a.dry_run:
            print("   python train.py --exp", exp, " ".join(f'"{x}"' if " " in x else x for x in args))
            continue
        if not done:
            subprocess.run([sys.executable, str(ROOT / "train.py"), "--exp", exp] + args, cwd=ROOT, check=False)


if __name__ == "__main__":
    main()
