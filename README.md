# Plant Health Transfer

A DDA4220 computer vision project studying transfer from plant species recognition to plant health and disease recognition. This is a work in progress: the code supports the full experiment matrix, while the completed experiments are single-seed preliminary runs.

## Method

1. Adapt DINOv2 ViT-S/14 on the 1,081 Pl@ntNet species using Q/V LoRA and a species classifier, then merge and export a species base.
2. Freeze that base and train disease LoRA and a global–local classifier on PlantWild. The full local head uses a neighborhood convolution followed by CLS-guided attention pooling.
3. Predict 89 original classes. Merge the 30 healthy classes for evaluation in a 60-class space. Inference never filters candidates using ground-truth host labels.

The Full configuration combines health BCE with conditional disease CE and host/status-balanced sampling. Its disease weight is selected from 0.25, 0.5, 1 and 2 using seed0 validation flat Macro-F1. The health threshold is selected on validation data and fixed for independent evaluation.

The published DINO checkpoints use the later **CLS + mean patch** head, ordinary CE, random sampling and a disease LoRA learning rate of `2e-5`. They are not completed Full-model experiments. Mean pooling removes both the convolution and attention; differences cannot be attributed to attention alone.

## Repository

```text
src/plant_health/
  models/        Backbones, LoRA, heads, checkpoint loading and species export
  datasets/      Manifests, taxonomy, sampling, preparation and recorded audits
  training/      Training, losses, resume and logging
  evaluation/    Prediction, metrics, external evaluation and occlusion analysis
  experiments/   Shared planning, independent GPU task scheduling and smoke checks
  _vendor/      Required upstream components and their licenses
  paths.py       Repository-relative paths
configs/         Common settings, stages and experiment overrides
scripts/         Portable shell entrypoints
  slurm/         Optional Slurm submission adapters
tests/           Existing CPU tests
examples/        External/campus manifest and review formats
artifacts/       Selected checkpoints and frozen data manifests/audit records
```

Run commands from the repository root. Python code does not require Slurm. On a shared cluster, run Python, downloads, tests and training inside allocated compute resources.

## Setup and data

Python 3.12 was used for the published runs. Package versions are recorded in `requirements-tested.txt`; install the Torch/Torchvision build appropriate for your hardware.

```bash
mkdir -p .cache/pip tmp logs
export PIP_CACHE_DIR="$PWD/.cache/pip" TMPDIR="$PWD/tmp"
python -m venv .venv
.venv/bin/pip install -c requirements-tested.txt -e .
source scripts/env.sh

# Restore fixed manifests, labels and recorded audit decisions (no images).
tar -xzf artifacts/data_release.tar.gz

# Download official archives and initial backbone weights, then extract images.
bash scripts/download.sh
.venv/bin/python -m plant_health.datasets.extract --workers 4
.venv/bin/python -m plant_health.datasets.audit
```

The fixed data release contains 305,074 Pl@ntNet images and 17,651 PlantWild images. Images are downloaded separately and retain the original dataset terms. Preparation replays recorded exclusion decisions; it does not discover new duplicate relationships or relabel images.

PlantDoc is optional external data and is not downloaded by `download.sh`. To run its preparation/evaluation, obtain the official PlantDoc test images separately under `data/raw/plantdoc/test/`. The preserved mapping retains 206 images, 193 of which have matched, unambiguous labels. Campus images have not been provided. `scripts/prepare.sh` and the complete experiment workflow expect PlantDoc to be present.

## Training and evaluation

The configured budget is 224-pixel inputs, effective batch32, AMP, 10 species epochs and 20 disease epochs. Independent experiments can run on separate visible GPUs, with one training process per GPU. Interrupted runs resume from `last.pt`.

```bash
source scripts/env.sh

# Species adaptation and export.
.venv/bin/plant-train --config configs/species.yaml --experiment species_dino

# A disease baseline after its required species base has been exported.
.venv/bin/plant-train --config configs/disease.yaml --experiment lora_mean_low_lr
.venv/bin/plant-train --resume runs/lora_mean_low_lr_seed0/last.pt

# Evaluate a published disease checkpoint; CPU is also supported.
.venv/bin/plant-eval \
  --checkpoint artifacts/checkpoints/direct_dino/best.pt \
  --manifest data/manifests/plantwild.csv --root data/raw \
  --out runs/eval/published_direct --device cuda

# Existing CPU checks.
.venv/bin/python -m unittest discover -s tests -v
```

On a machine where the required datasets are prepared, `CUDA_VISIBLE_DEVICES=0,1 CPU_WORKERS=8 bash scripts/experiment.sh` runs the complete workflow: real-image GPU smoke checks, three species backbones, validation-only weight selection, 11 methods with seeds 0/1/2, evaluation and Full occlusion analysis. Slurm users can instead submit `scripts/slurm/experiment.sbatch` after choosing resources suitable for their cluster. On network filesystems that cannot support loader worker IPC, set `train.workers=0` for individual training runs.

The planned methods are `linear_probe`, `lora_global`, `direct_lora_global`, `full`, `global_only`, `mean_local`, `standard_ce`, `random_sampling`, `no_species`, `resnet50`, and `convnext_tiny`. The complete three-seed comparison, Full weight search and occlusion/external results have not been completed.

## Published checkpoints

Only selected `best.pt` files are included. They contain model state, configuration, taxonomy, threshold and provenance, and load without the original initialization weight files.

| Checkpoint | Training data / selection | Best epoch |
|---|---|---:|
| [Direct DINO](artifacts/checkpoints/direct_dino/best.pt) | Original train / original validation | 18 |
| [ResNet50](artifacts/checkpoints/resnet50/best.pt) | Original train / original validation | 17 |
| [Species-adapted DINO](artifacts/checkpoints/adapted_dino_train_test_overlap/best.pt) | Original train + test / original test | 18 |

The third checkpoint is a development run with 3,519 images shared between training and selection; it has no independent test result. Its data setup and manifests are included in the data archive under `artifacts/overlap_protocol/`. The normal-split species-adapted DINO checkpoint and the overlap-run Direct DINO checkpoint are not included.

`plant-eval` supports disease-only evaluation for all three files. `plant-predict` also requests a species prediction: Direct DINO has no trained species head, and ResNet50 requires its separately exported species base for that joint interface. The species-adapted DINO supports the joint interface directly.

Independent PlantWild test results for the two published normal-split disease models (seed0 only):

| Model | Flat Macro-F1 | Threshold Macro-F1 | Healthy false-positive rate | Diseased false-negative rate | Disease accuracy, all diseased images |
|---|---:|---:|---:|---:|---:|
| Direct DINO, mean pooling | 0.682358 | 0.681739 | 0.070964 | 0.055472 | 0.711044 |
| ResNet50 | 0.586996 | 0.583798 | 0.091146 | 0.078669 | 0.621281 |

These runs use different backbones and adaptation conditions and are not a controlled estimate of the effect of species adaptation. No three-seed mean or standard deviation is available.

Upstream source attribution and licenses are preserved in [THIRD_PARTY.md](THIRD_PARTY.md) and the vendored license files. Dataset and pretrained model terms remain those of their original releases.
