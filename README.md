# ATR-UAP

[Paper](https://doi.org/10.1109/TPAMI.2026.3720232)

Official PyTorch implementation of **ATR-UAP: Enhancing the Transferability
of Data-Free Universal Adversarial Perturbation via Adaptive Truncated Ratio
Maximization** by Di Ming, Peng Ren, Yuanchengzhi Liu, Yunlong Wang, and Xin Feng
(IEEE Transactions on Pattern Analysis and Machine Intelligence, 2026).

## Dependencies

The original experiment environment uses Python 3.6. Install the packages
listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the commands below from the repository root.

### 1. Preparation

Download the [ILSVRC 2012 validation set](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php)
and organize all 50,000 images in class folders:

```text
dataset/
└── val/
    ├── n01440764/
    ├── n01443537/
    └── ...
```

- `TorchHub/` caches the pretrained model weights downloaded by PyTorch.
- `perturbations/` contains the five precomputed ATR-UAP files.
- `outputs/` holds the results from new runs and is created automatically.

The optimization uses synthetic inputs. The training script uses a seeded
subset of 1,000 validation images to select the best UAP and for early stopping.
The final fooling rate is reported on the full validation set.

### 2. Training

```bash
python train.py --surrogate_model vgg16 --target_model vgg19 --dev 0
```

Choose one of `alexnet`, `vgg16`, `vgg19`, `resnet152`, or `googlenet` as the
surrogate model. Each model loads its defaults from [`presets.py`](presets.py).
Explicit command-line options override those defaults.

The best and final UAPs are saved in `outputs/best/` and `outputs/last/`,
respectively, if their target-model fooling rates exceed `li_rate`. The
evaluation CSV is written to `outputs/`. Use `--li_rate` to override the
save threshold for a single run.

### 3. Testing

```bash
python attack_test.py --test_model vgg19 --uap_path perturbations/UAP_vgg16_Plam1.35_Nlam0.1_Pn0.3_seed=6564_ASR=0.95576.npy --dev 0
```

The example evaluates the supplied VGG16 UAP on VGG19. The script reports
the fraction of images whose predicted class changes. The `ASR` field in the
filenames records this fooling rate for the run that saved the file.

## Acknowledgements

This implementation builds on [TRM-UAP](https://github.com/MILO-GRP/TRM-UAP)
by Liu et al. (ICCV 2023). We thank the authors of TRM-UAP, GD-UAP, and
pytorch-gd-uap for sharing their work.

## Citation

If you use ATR-UAP in your research, please cite:

```bibtex
@article{Ming2026ATRUAP,
  author  = {Ming, Di and Ren, Peng and Liu, Yuanchengzhi and Wang, Yunlong and Feng, Xin},
  title   = {{ATR-UAP}: Enhancing the Transferability of Data-Free Universal Adversarial Perturbation via Adaptive Truncated Ratio Maximization},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026},
  doi     = {10.1109/TPAMI.2026.3720232}
}
```
