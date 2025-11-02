# Multi-Organ Tumour Detection using Deep Learning

**MSc Computing and Informatics - First Class Honours Project**

A deep learning approach to unified multi-organ tumour segmentation, achieving 93.15% Dice score for brain and kidney detection.

## Project Overview

Medical image segmentation models typically focus on single organs, but clinical practice requires radiologists to analyze multiple structures simultaneously. This project develops a unified model capable of detecting tumours across brain, kidney, and liver tissue from individual scans.

The research identified key challenges in multi-organ learning and provides insights into organ compatibility for unified segmentation architectures.

## Performance Summary

| Model Configuration | Brain Dice | Kidney Dice | Liver Dice | Average |
|--------------------|------------|-------------|------------|---------|
| Tri-organ model | 93.90% | 93.70% | 75.80% | 87.80% |
| Brain-kidney model | 92.51% | 93.78% | N/A | 93.15% |
| Single-organ baseline | 85.06% | 89.56% | 81.95% | 85.52% |

The brain-kidney configuration achieved superior performance and faster convergence (9 epochs vs 90+ for tri-organ), suggesting fundamental incompatibility when including liver tissue.

## Key Findings

### Liver as Performance Bottleneck
Despite multiple optimization strategies including aggressive loss weighting (3.5x), specialized training phases, and gradient amplification, liver segmentation remained problematic. Removing liver from the unified model improved overall convergence time by an order of magnitude while increasing average Dice score by 5.35%.

### Organ-Specific Feature Learning
Few-shot evaluation on unseen organs (pancreas, prostate, spleen) revealed that the model learns organ-specific tumour characteristics rather than generalizable tumour features. Strong correlation (r=-0.94) between tissue homogeneity and brain tumour misclassification indicates the model associates homogeneous "blob" patterns with brain tumours specifically.

### Boundary Uncertainty Discrepancy  
Test-time augmentation analysis showed vastly different uncertainty profiles despite similar Dice scores. Brain tumours exhibited 1.86% boundary uncertainty compared to 59.77% for kidney tumours, suggesting different detection strategies per organ (boundary-focused for brain vs region-focused for kidney).

## Methodology

### Architecture
Built on nnU-Net 3D full-resolution U-Net with 6 encoder-decoder levels, instance normalization, and LeakyReLU activations. The architecture uses a patch size of 128x160x112 for 3D volumetric processing.

### Training Strategy
Progressive 8-phase training approach with checkpoint loading between phases:

1. **NoUnpackFixed2** (lr=0.01, SGD): Baseline training with standard nnU-Net configuration
2. **LiverFocus** (lr=0.001, SGD): Aggressive liver weighting (3.5x) to address poor performance
3. **GentleResume** (lr=0.001, SGD): Balanced organ weights with CT channel replication
4. **LiverSpecialised** (lr=0.015, SGD): 3x gradient amplification for liver regions
5. **LiverOnly** (lr=0.005, SGD): Isolated liver-only training to improve representations
6. **Gentle85** (lr=1e-4, AdamW): Stability-focused with cosine annealing
7. **Balanced85** (lr=5e-5, AdamW): Ultra-low learning rate with ReduceLROnPlateau
8. **Capture89** (lr=5e-5, AdamW): Final configuration with automatic checkpoint saving at Dice threshold 0.85

The final configuration uses learning rates 200x lower than standard nnU-Net defaults, which proved critical for stable multi-organ convergence.

### Datasets
- **Brain**: BraTS 2019/2023 (1,251 multi-modal MRI cases with T1, T1ce, T2, FLAIR sequences)
- **Kidney**: KiTS19 (210 contrast-enhanced CT scans)  
- **Liver**: LiTS 2017 (131 contrast-enhanced CT scans)
- **Few-shot evaluation**: Medical Segmentation Decathlon (pancreas, spleen, prostate samples)

Data splits: 160:168:104 (train) and 42:42:27 (validation) for brain:kidney:liver respectively.

### Loss Function
Combined Dice and cross-entropy loss with equal weighting:
```
L_total = L_dice + L_ce
```
where Dice loss measures overlap and cross-entropy provides pixel-wise classification supervision.

## Implementation Details

**3D Grad-CAM**: Extended standard Grad-CAM to volumetric medical imaging by adding hooks to the final encoder layer, computing class-specific gradients, applying global average pooling for importance weights, and using trilinear interpolation to match original resolution. Maximum intensity projections used for 3D visualization.

**Test-Time Augmentation**: Applied 8 standard augmentations (rotations, flips, scaling) and computed voxel-wise prediction variance as uncertainty measure. Separate analysis performed for overall volume and tumour boundary regions.

**Few-Shot Learning**: Zero-shot inference on unseen organs followed by texture analysis using coefficient of variation to quantify tissue homogeneity. Correlation analysis performed between homogeneity metrics and misclassification patterns.

## Repository Structure
```
medical-image-segmentation/
├── src/
│   ├── trainers/                    # 8 progressive training configurations
│   │   ├── nnUNetTrainerCapture89.py
│   │   ├── nnUNetTrainerBalanced85.py
│   │   ├── nnUNetTrainerNoUnpackFixed2.py
│   │   └── ...
│   ├── gradcam/
│   │   └── 3dgradcam.py            # 3D Grad-CAM implementation
│   ├── evaluation/
│   │   ├── tta.py                  # Test-time augmentation
│   │   └── fewshot/
│   │       └── fewshot.py          # Few-shot experiments
│   └── preprocessing/              # Data preprocessing utilities
├── results/
│   ├── figures/                    # Visualization outputs (9 images)
│   ├── logs/                       # Training logs for all phases
│   ├── checkpoints/                # Model weights (external link)
│   └── fewshot_detailed_results.csv
├── data/
│   └── splits/                     # Train/validation split definitions
├── docs/                           # Full thesis and documentation
├── requirements.txt
└── README.md
```

## Model Checkpoints

Pre-trained weights and complete experimental results available via Dropbox: https://www.dropbox.com/scl/fi/374ydp60cf6yc5rz6nbhe/supporting-evidence-20250823T060908Z-1-001.zip?rlkey=bc7s6w8w4hwokuf4y88knv9kh&st=tc48exru&dl=0

Includes trained checkpoints for Capture89 (tri-organ) and final brain-kidney models, along with all supporting evidence.

See `results/checkpoints/README.md` for loading instructions.

## Running the Code

### Installation
```bash
git clone https://github.com/MukhtarIssa/medical-image-segmentation
cd medical-image-segmentation
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### Usage
```bash
# Run training with Capture89 configuration
python src/trainers/nnUNetTrainerCapture89.py

# Generate 3D Grad-CAM visualizations
python src/gradcam/3dgradcam.py

# Perform TTA uncertainty analysis
python src/evaluation/tta.py

# Run few-shot evaluation
python src/evaluation/fewshot/fewshot.py
```

## Visualizations

### Training Progression
![Training curves](results/figures/capture89_progress.png)
*Capture89 training showing convergence over 100 epochs*

### 3D Grad-CAM Analysis
![Grad-CAM visualization](results/figures/real_3d_gradcam_final.png)
*Attention maps showing organ-specific detection patterns*

### Uncertainty Quantification
![TTA uncertainty](results/figures/tta_uncertainty_comprehensive.png)
*Test-time augmentation uncertainty correlation with performance*

### Few-Shot Generalization
![Few-shot results](results/figures/fewshot_final_insights.png)
*Texture homogeneity vs misclassification analysis*

## Technical Contributions

This work provides several contributions to medical image segmentation:

1. **Quantitative organ compatibility analysis**: First demonstration that certain organ combinations fundamentally limit unified model performance due to tissue characteristics.

2. **Extended 3D Grad-CAM**: Adaptation of Grad-CAM for volumetric medical imaging with organ-specific attention visualization.

3. **Uncertainty-performance relationship**: Characterization of boundary uncertainty patterns across organs, revealing detection strategy differences despite similar accuracy.

4. **Few-shot generalization limitations**: Identification of texture-based misclassification patterns indicating organ-specific rather than tumour-general feature learning.

## Future Directions

- Development of quantitative metrics for organ compatibility assessment prior to unified training
- Architectural modifications to encourage generalizable tumour feature learning across organs
- Clinical validation studies with radiologist evaluation of uncertainty-guided case prioritization
- Extension to additional organ systems and rare tumour types

## About

This project was completed as my MSc dissertation in Computing and Informatics (Conversion) at Queen Mary, University of London. The dissertation received First Class Honours grading.

The work represents a transition from finance to machine learning, demonstrating capability to master complex technical domains and produce research-quality implementations.

**Background**:
- MSc Computing and Informatics (in progress, expected completion 2026)
- Dissertation: First Class Honours
- BSc Business Management - 2:1  
- 3.5 years professional experience in finance sector

Currently completing remaining MSc modules and seeking ML engineering positions. Available to start immediately.

**Contact**: Mukhtarissa27@outlook.com

## Citation
```bibtex
@mastersthesis{Issa2025,
  title={How can machine learning algorithms be enhanced to improve 
         the detection of tumours},
  author={Mukhtar Issa},
  year={2025},
  school={Queen Mary, University of London},
  type={MSc Thesis},
  note={Dissertation graded First Class Honours}
}
```

## License

This project is released under the MIT License. See LICENSE file for details.

## Acknowledgments

Built using the nnU-Net framework (Isensee et al., 2020). Datasets provided by BraTS challenge, KiTS19 challenge, and LiTS challenge organizers. Medical Segmentation Decathlon provided few-shot evaluation data.