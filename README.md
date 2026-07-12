# COMP3065 - Computer Vision Coursework

**Author:** Zibo Zheng (Student ID: 20515130)  
**Task:** Image Classification using CNNs and Transfer Learning (Oxford-IIIT Pet Dataset)

## Overview
This repository contains the complete source code, experimental results, and trained model weights for the COMP3065 Image Classification coursework. The project investigates two main approaches:
1.  **Task 1: Transfer Learning:** Comparative analysis of 6 pre-trained architectures (MobileNetV2, MobileNetV3, ResNet18, ResNet34, ResNet50, VGG16) fine-tuned on the dataset. This includes a rigorous comparison between Feature Extraction (frozen backbone) and Full Fine-Tuning protocols using differential learning rates.
2.  **Task 2: Custom CNN from Scratch:** A novel multi-scale CNN architecture design. The evaluation features a 4-layer shallow architectural baseline, an unoptimized custom baseline, a fully optimized SOTA configuration, and comprehensive ablation studies isolating the impacts of data augmentation, dropout regularization, and learning rate scheduling.

## Environment Setup
To ensure full reproducibility, please install the required dependencies before running the scripts.
```bash
pip install -r requirements.txt
```

*Note: The Oxford-IIIT Pet dataset will be automatically downloaded via `torchvision.datasets` upon executing any of the training scripts. You do not need to manually download or configure the data directories.*

## Repository Structure

The repository is organized by specific tasks and documentation:
```text
.
├── CW/
│   ├── Report/               # LaTeX source files, figures, and PDF report
│   │   └── Report_20515130_final.pdf
│   ├── Task1/
│   │   ├── scripts/          # Two-phase training & inference scripts for pre-trained models
│   │   └── results/          # Weights, logs, curves, and confusion matrices per model
│   └── Task2/
│       ├── scripts/          # Shallow baseline, custom SOTA, and Ablation study scripts
│       └── results/          # Experimental outputs for the custom architecture
├── requirements.txt
└── README.md
```

## How to Run the Code

All scripts are standalone and include data loading, training loops, evaluation, and the generation of visualization metrics (Confusion Matrices and Training Curves). 

Please ensure you are in the project's root directory before executing the scripts.

### Task 1: Transfer Learning Models
To run or re-train a specific pre-trained model, navigate to the Task 1 scripts directory and execute the desired python file. The scripts automatically execute the two-phase protocol (Feature Extraction followed by Full Fine-Tuning). For example, to run the ResNet50 experiment:
```bash
python CW/Task1/scripts/Task1_with_Resnet50.py
```
*Available scripts in `CW/Task1/scripts/`:*
* `Task1_with_MobileNetV2.py`
* `Task1_with_MobileNetV3.py`
* `Task1_with_Resnet18.py`
* `Task1_with_Resnet34.py`
* `Task1_with_Resnet50.py`
* `Task1_with_VGG16.py`
* `Task1_without_full_finetune.py`

### Task 2: Custom CNN & Ablation Studies (Experimental Requirement)
Task 2 contains the proposed Custom CNN alongside extensive ablation experiments and architectural baselines to satisfy the experimental requirement of the coursework. 

To run the fully optimized Custom CNN (SOTA):
```bash
python CW/Task2/scripts/Task2_SOTA.py
```

To run the baselines or ablation experiments:
```bash
python CW/Task2/scripts/Task2_ShallowCNN_4Layer.py   # 4-Layer architectural baseline
python CW/Task2/scripts/Task2_baseline.py           # Unoptimized custom CNN baseline
python CW/Task2/scripts/Task2_ablation_no_aug.py
python CW/Task2/scripts/Task2_ablation_no_dropout.py
python CW/Task2/scripts/Task2_ablation_no_scheduler.py
```

## Saved Model Weights & Results

All generated artifacts are automatically saved in their respective `results/` subdirectories. For every experiment executed, the following files are provided:
1.  **`best_..._model.pth`:** The model weights achieving the highest validation accuracy.
2.  **`Confusion_Matrix.png`:** Per-class classification performance visualization.
3.  **`Training_Curves.png`:** Plots of Training/Validation Accuracy and Loss across epochs.
4.  **`training_log.txt`:** Detailed console output for every epoch.

For instance, the optimal weights for the custom CNN can be found at:  
`CW/Task2/results/Task2_SOTA/best_custom_model.pth`
