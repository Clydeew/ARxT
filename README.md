# ARxT(Adaptive RxT)

Monotonic and Adaptive RxT for polyp segmentation. Both methods fit EMCAD-B0 on Kvasir-SEG and select checkpoints with the same 100-view validation panel. Evaluation uses held-out Kvasir-SEG and external CVC-ClinicDB frames under Clean, R2T, R5T, and R10T.

## Methods

| Method | Sampling rule |
| --- | --- |
| Monotonic RxT | Start with clean views and decrease the Clean probability on a quadratic schedule over 200 epochs. Split the corruption probability equally between R2T and R5T. |
| Adaptive RxT | Start with equal probabilities for 10 epochs. Use relative loss improvement across two five-epoch windows to update the next epoch’s probabilities, with a 0.10 floor per condition. |

Each seed uses one view per training source per epoch, for 800 views. The five model seeds are 2222–2226. Validation uses one fixed view for each of 100 held-out sources and selects checkpoints by mean Dice across those views.

## Repository layout

| Path | Purpose |
| --- | --- |
| `prepare_rxt_val100.py`, `rxt/` | RxT generation for Kvasir-SEG and CVC-ClinicDB |
| `train_polyp_monotonic.py` | Monotonic RxT schedule and training entry point |
| `train_polyp_adaptive.py` | Adaptive RxT feedback sampler and training entry point |
| `test_polyp_val100.py` | CVC-ClinicDB inference on the five selected checkpoints |
| `utils/` | Shared data loading, training, and scoring for both methods |

## Inputs

Point `--emcad-source` to the EMCAD source directory containing `lib/networks.py`. Use `--emcad-source .` when running inside a checkout that already has that library. The original ImageNet PVT-v2 B0 checkpoint is required for training. The experiment environment used Python 3.10, PyTorch 2.7.1 with CUDA 12.6, torchvision 0.22.1, timm 0.6.12, and Albumentations 1.1.0, with NumPy, OpenCV, Pillow, and W&B. RxT generation uses the Jaspers operators, Wand, and ImageMagick. [Official EMCAD implementation and license](https://github.com/SLDGroup/EMCAD) · [Jaspers corruption operators](https://github.com/BONS-AI-VCA-AMC/Robustness/tree/df4f98ec3ec2b38ce7449921e9e81bcb934407fe)

Place the data outside this repository.

```text
data/polyp/
├── author_lists/
│   ├── train_list_kvasir.txt
│   ├── val_list_kvasir.txt
│   └── test_list_kvasir.txt
├── source/Kvasir-SEG/{images,masks}/
├── Kvasir_SEG_EMCAD_Split_R2T_R5T/
│   └── {R2T,R5T,R10T}/v{1..5}/{images,masks}/
└── CVC - CLinicDB_SEG_EMCAD/
    ├── Clean/test/{images,masks}/
    ├── Augmented/{R2T,R5T,R10T}/v{1..5}/{images,masks}/
    ├── test_manifest.csv
    └── robustness_manifest.csv
```

Kvasir clean pairs use `<source_id>.jpg`. Each corrupted pair uses `<source_id>__v01.png` through `<source_id>__v05.png`. Use the original 800/100/100 source lists for the Val100 split. When the five saved split CSVs are available under `Kvasir_SEG_EMCAD_Split_R2T_R5T/tracking/rxt_rebuild_20261118/`, the trainer checks their validation and test IDs against those lists.

### Generate views

Use a fresh data root for generation. The CVC source ZIP contains `metadata.csv` with `frame_id`, `sequence_id`, `png_image_path`, and `png_mask_path`.

```bash
python prepare_rxt_val100.py kvasir --archive /data/kvasir-seg.zip \
  --data-root /data/polyp --corruption-source /src/Robustness

python prepare_rxt_val100.py clinicdb --archive /data/clinicdb.zip \
  --data-root /data/polyp --corruption-source /src/Robustness
```

### Train and evaluate

Run from the repository root. Each script trains seeds 2222–2226 and evaluates its selected checkpoints on the held-out Kvasir-SEG views.

```bash
python train_polyp_monotonic.py --data-root /data/polyp \
  --emcad-source . --encoder-weights /weights/pvt_v2_b0.pth \
  --output /runs/monotonic-rxt --wandb-mode online

python train_polyp_adaptive.py --data-root /data/polyp \
  --emcad-source . --encoder-weights /weights/pvt_v2_b0.pth \
  --output /runs/adaptive-rxt --wandb-mode online
```

Run CVC-ClinicDB evaluation for each training output. For Adaptive RxT, use `/runs/adaptive-rxt` in both output paths.

```bash
python test_polyp_val100.py \
  --clinicdb-root '/data/polyp/CVC - CLinicDB_SEG_EMCAD' \
  --emcad-source . --training-results /runs/monotonic-rxt \
  --output /runs/monotonic-rxt/cvc-clinicdb
```

Training writes metrics, checkpoints, and Kvasir test predictions to the chosen output directory. CVC inference writes per-image Dice, per-seed scores, across-seed summaries, and prediction masks to its output directory. Use W&B’s normal account authentication for online tracking.

## References

- Rahman, Munir, and Marculescu. *EMCAD: Efficient Multi-scale Convolutional Attention Decoding for Medical Image Segmentation*. CVPR 2024. [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Rahman_EMCAD_Efficient_Multi-scale_Convolutional_Attention_Decoding_for_Medical_Image_Segmentation_CVPR_2024_paper.html)
- Jaspers et al. *Robustness evaluation of deep neural networks for endoscopic image analysis*. Medical Image Analysis, 2024. [Paper](https://doi.org/10.1016/j.media.2024.103157)
- Hou, Zhang, and Zhou. *When to Learn What: Model-Adaptive Data Augmentation Curriculum*. ICCV 2023. [Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Hou_When_to_Learn_What_Model-Adaptive_Data_Augmentation_Curriculum_ICCV_2023_paper.html)
- Graves et al. *Automated Curriculum Learning for Neural Networks*. ICML 2017. [Paper](https://proceedings.mlr.press/v70/graves17a.html)
