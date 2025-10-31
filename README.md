# HyMoENet

A professional PyTorch implementation of **HyMoENet**: Mixture-of-Experts Enhanced CNN-Transformer
Hybrid Framework for Classifying Anatomical Sites in
Endoscopic ENT Images

## Architecture
The system employs a hybrid CNN-Transformer architecture, enhanced by a mixture of experts module and a semantic preserving skip connection, enabling multi perspective
feature specialization and achieving superior accuracy and
generalization over baseline methods.
<p align="center">
  <img src="assets/HyMoENet.jpg" alt="HyMoENet Architecture" width="700"/>
</p>

## Features

* Modular codebase: data, models, training, evaluation separated
* Supports ResNet, Swin Transformer, SimSiam, MoE, and hybrid architectures
* Easy to extend and experiment with

## Project Structure

```
HyMoENet/
  data/
    data_ent/
      train/
        train.csv
        val.csv
        train/   # image folder for train/val
      test/
        test.csv
        test/    # image folder for test
    dataset.py         # Data loading, augmentation, mixup
  models/
    resnet.py          # ResNet152Classifier
    swin.py            # SwinV2Tiny
    simsiam.py         # SimSiam and MLPs
    moe.py             # MoE, Expert, Router
    hymoenet.py        # HyMoENet main model
  utils/
    seed.py            # Seed setting
    metrics.py         # Metrics, evaluation
  checkpoint/
    ssl_resnet152.pth
    skipconnection_swinv2t.pth
    skipconnection_resnet152.pth
  train.py             # Training and tuning script
  requirements.txt     # Dependencies
  README.md            # This file
```

## Dataset & Checkpoints Download

### Download Dataset

You can download the full dataset (`train/`, `val/`, `test/` images and CSVs) from this Google Drive link:

📅 [Download Dataset](https://drive.google.com/file/d/1HplONTBY39m-LqSVS_-cOiJ93-sPj-JZ/view?usp=drive_link)

* After downloading, extract and place the folder contents into:

  ```
  HyMoENet/data/data_ent/
  ```

Your directory structure should look like:

```
HyMoENet/data/data_ent/
  └── train/
      ├── train.csv
      ├── val.csv
      └── train/   # image folder
  └── test/
      ├── test.csv
      └── test/    # image folder
```

### Download Pretrained Checkpoints

Get the pretrained models from this folder:

📅 [Download Checkpoints](https://drive.google.com/drive/folders/14rV6v4vj2pQ-c_n5zVF58lsYGV8swxnN?usp=drive_link)

* After downloading, place all `.pth` files into:

  ```
  HyMoENet/checkpoint/
  ```

Example contents:

```
HyMoENet/checkpoint/
  ├── ssl_resnet152.pth
  ├── skipconnection_swinv2t.pth
  └── skipconnection_resnet152.pth
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Clone the Repository

```bash
git clone <this-repo-url>
cd HyMoENet
```

### 2. Prepare Data and Checkpoints

* Follow the instructions above to download and place dataset and checkpoints correctly.

### 3. Train and Tune

```bash
python train.py
```

### 4. Evaluation

You can use the evaluation functions in `utils/metrics.py` or add an `eval.py` script for custom evaluation.

## Model

**HyMoENet** combines a backbone encoder (e.g., ResNet, SimSiam-pretrained) with a skip connection (e.g., Swin Transformer), and a Mixture-of-Experts (MoE) module for robust image classification.

<!-- ## Citation

## License -->
