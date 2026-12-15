# Mitigating Dataset Shortcut Learning in RF-Based Drone Detection through Signal Mixing

Code, data splits and results for the paper

> J. Nopchaiaumnouychock and K. Yongsiriwit, "Mitigating Dataset Shortcut Learning in RF-Based Drone Detection through Signal Mixing of Heterogeneous Public Spectrogram Datasets," 12th RSU International Research Conference (RSUCON 2027), Pathum Thani, Thailand, 2027.

Only public data are used: the Mendeley coexistence dataset (D1; Aloui et al., 2026, doi:10.17632/y4w96kzsb5.1) and RFUAV (D2; Shi et al., 2025, arXiv:2503.09033). The images of both datasets are not redistributed here. Download them and set `paths.raw` in `config.yaml`.

## Steps

```bash
pip install torch torchvision numpy pandas scipy scikit-learn pillow pyyaml matplotlib

python harmonise.py run          # D1 and RFUAV -> 224 x 224 relative-power images, data/harm_wb/
python lmo_split.py              # D1 block split and RFUAV leave-models-out split -> data/splits_wb.csv
python mix.py                    # signal mixing v1, pasted controls, noise-only test sets -> data/mixsplits_wb.csv
python texture_controls.py       # mixing v2 and RFUAV noise-only negatives -> data/mixsplits2_wb.csv
python make_probe_bg.py          # background-only probe split -> data/probe_bg_wb.csv

python run_rsucon.py             # all training runs: D1 only, pooled, mixing v1/v2 x ResNet18/MobileNetV3-Small x 3 seeds, probes
python summarize.py              # Tables 2-3 and McNemar tests -> runs/summary.md, runs/mcnemar.csv
python cross_eval.py --runs r18_mix_s1 r18_mix_s2 r18_mix_s3 mnv3_mix_s1 mnv3_mix_s2 mnv3_mix_s3
python rsucon_extra.py           # Table 4, recall by mixing level, paired McNemar for H1, session-probe frames
python gradcam.py --exps r18_mix_s1 r18_d1_s1 r18_pool_s1 r18_mix2_s1
python bench_cnn.py              # CPU inference time
python figures/make_figure1.py
python figures/make_figure2_gradcam.py
```

The split files in `data/` are the ones used in the paper, so the image sets can be rebuilt exactly (`md5` of every D1 source image is included). `harmonise.py`, `mix.py` and `texture_controls.py` are seeded.

## Results

`results/` holds the outputs used in the paper, without model checkpoints:

- `summary.md`, `summary_runs.csv`, `mcnemar.csv`: Tables 2 and 3 and the McNemar tests
- `rsucon_extra.md` and its CSV files: per-model recall (Table 4), recall by mixing level, paired McNemar for H1, session-probe frames
- `cross_eval.md`: first-version models on the mixing v2 test sets
- `gradcam/summary.csv`: Grad-CAM enrichment
- `runs/<run>/`: arguments, training history and predictions of every run (`eval_pred.csv`, `val_pred.csv`); probe accuracies are in `summary.json`

Thresholds are chosen on the validation set (maximum F1 score). Comments in the code are partly in Thai.

## Licence

Code: MIT licence. The derived split files follow the licences of the original datasets.
