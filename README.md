# FreqSegMamba

**Frequency-Prior-Guided Asymmetric Dual-Branch Visual State Space Network for Crack Segmentation**

FreqSegMamba is a topology-aware state space model for industrial structural crack segmentation. It addresses three challenges of applying Mamba/SSM to crack images: (1) weak crack signals drowned by strong background noise, (2) fine boundary degradation caused by exponential state decay of SSMs, and (3) topological discontinuity introduced by fixed-direction serialized scanning.

## Release Status

This repository is a partial release for review purposes. The current version includes the WAVSS backbone (with the wavelet-aware visual state space module), the TPAS adaptive scanning, and the training / evaluation / single-image inference pipeline. The Freq-ADB edge-prior branch and the auxiliary boundary loss are **not included** in this version; their implementation, the ablation scripts, and the pretrained checkpoints are withheld. The complete code, training configurations, and checkpoints will be released upon acceptance of the paper.

---

## Method Overview

The network consists of three complementary pathways:

| Component | Role | In this release |
|---|---|---|
| **WAMamba backbone** | An isotropic visual state space encoder built on the **WAVSS** (Wavelet-Aware Visual State Space) module. WAVSS decomposes features into low-/high-frequency subbands via the discrete wavelet transform (DWT), processes the LL subband with the selective scanning engine, and enhances the LH/HL/HH detail subbands with bottleneck convolutions, before reconstructing via the inverse DWT. | yes |
| **TPAS** | **Topology-Preserving Anisotropic Scanning.** Four canonical serpentine anchors that are turned into adaptive scan paths which *locally bend along the crack orientation field*, so that physically adjacent crack pixels remain contiguous in the serialized sequence and the SSM state decay does not break crack topology. | yes |
| **Freq-ADB** | **Frequency-Aware Adaptive Directional Branch** — an asymmetric detail branch composed of an Edge Prior Extractor (EPE), a Detail Pyramid (DP), and Cross-Feature Alignment Fusion (**CFAF**) modules, which injects explicit geometric edge priors into the backbone to sharpen crack boundaries. | withheld |

TPAS works on the LL subband: a structure tensor estimated from the input image gives the local crack orientation and coherence; each of the four canonical serpentine orders is then followed adaptively, allowing a step to a neighbouring unvisited pixel only when it stays within a window `tau_win` ahead on the anchor and its coherence is at least `tau_coh`, otherwise falling back to the next unvisited anchor pixel. This keeps full coverage while letting the paths follow curved cracks.

---

## Requirements

- Python 3.10
- PyTorch (CUDA build)
- [mamba-ssm](https://github.com/state-spaces/mamba)
- mmcv / mmengine
- timm, transformers
- opencv-python, numpy, tqdm

A conda environment is recommended. The code has been tested with Python 3.10.6 and PyTorch on NVIDIA A6000 GPUs.

---

## Datasets

Prepare the dataset in the following layout:

```
data/<DatasetName>/
├── train_img/    train_lab/
├── val_img/      val_lab/
└── test_img/     test_lab/
```

Supported datasets: **Crack500**, **CrackMap**, **DeepCrack**, **TUT**. Pass the dataset root via `--dataset_path`.

---

## Training

```bash
python main.py \
  --dataset_path /path/to/Crack500 \
  --epochs 50 \
  --seed 42 \
  --BCELoss_ratio 0.1 --DiceLoss_ratio 0.9 \
  --tag my_run \
  --device cuda
```

Key defaults: AdamW optimizer, initial LR 5×10⁻⁴, PolyLR scheduler, batch size 1, input size 512×512, GroupNorm normalization. The best checkpoint (selected on the validation set) is saved to `checkpoints/weights/<timestamp>_<tag>_Dataset-><Dataset>/checkpoint_best.pth`.

TPAS is always enabled; its two gates can be adjusted with `--tpas_tau_coh` (default 0.35) and `--tpas_tau_win` (default 12). The segmentation loss is a weighted combination `0.1 · L_BCE + 0.9 · L_Dice`; the Dice-to-BCE ratio was determined by sensitivity-ablation experiments.

## Evaluation

```bash
python final_test.py \
  --checkpoint checkpoints/weights/<dir>/checkpoint_best.pth \
  --dataset_path /path/to/Crack500 \
  --device cuda
```

The script prints `mIoU / ODS / OIS / F1 / Precision / Recall`.

## Single-Image Inference

```bash
python inference_one.py \
  --img /path/to/image.png \
  --checkpoint checkpoints/weights/<dir>/checkpoint_best.pth \
  --device cuda
```

The binary segmentation mask (white crack on black background) is saved to `results/single_test/`.

---

## Ablation

This release keeps the `--no_wavelet` switch, which disables the WAVSS wavelet path so that the SSM scans at full resolution. The Freq-ADB branch, the component ablations involving TPAS and Freq-ADB, the scan-strategy comparison, and the loss ablation are part of the full release.

---

## Directory Structure

```
FreqSegMamba/
├── main.py               # training entry point
├── engine.py             # single-epoch training loop
├── test.py               # test-set evaluation
├── final_test.py         # final evaluation (prints mIoU/ODS/OIS/F1/P/R)
├── inference_one.py      # single-image inference
├── eval_compute.py       # FLOPs / parameter counting
├── models/               # model definitions
│   ├── decoder.py        # decoder + loss + model assembly
│   ├── tpas.py           # TPAS adaptive scanning
│   └── MFS.py / GBC.py / PAF.py / DySample.py / wavelet_utils.py
├── mmcls/WAVSS_dev/      # WAVSS backbone
├── datasets/             # data loading
├── util/                 # utility functions
└── eval/                 # evaluation metrics
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{freQsegmamba,
  title={{FreqSegMamba}: Topology-Aware State Space Modeling for Crack Segmentation},
  author={},
  journal={IEEE Transactions on Industrial Informatics},
  year={2026},
  note={under review}
}
```

---

## License

See [LICENSE](LICENSE).
