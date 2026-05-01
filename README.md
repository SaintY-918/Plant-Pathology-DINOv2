# Plant Pathology 2021 - Apple Leaf Disease Classification

Multi-label classification of foliar diseases in apple leaves using transfer learning.

**Validation Accuracy: 96.87% | Macro F1: 0.9093 | Kaggle Public Score: 0.797**

## 📊 Dataset Overview

**Source**: [Plant Pathology 2021 - FGVC8](https://www.kaggle.com/competitions/plant-pathology-2021-fgvc8)

**Scale**: 18,632 training images (80/20 train-val split)

**Classes** (Multi-label):
| Class | Samples | F1 Score | Notes |
|-------|---------|----------|-------|
| scab | 4,826 | 0.9266 | Fungal infection |
| healthy | 4,624 | 0.9788 | No disease |
| frog_eye_leaf_spot | 3,181 | 0.8904 | Fungal disease |
| rust | 1,860 | 0.9396 | Rust infection |
| complex | 1,602 | 0.7548 | Multiple diseases |
| powdery_mildew | 1,184 | 0.9631 | Fungal disease (rare) |

Note: `complex` represents images with multiple simultaneous diseases, resulting in lower classification performance due to label ambiguity.

## 🖼️ Data Preprocessing

**Image Format**:
- Original resolution: 5184 × 3456 pixels
- Processed to: 224 × 224 pixels (standard ViT input size)
- Pre-loaded into RAM as uint8 arrays during dataset initialization

**RAM Caching**:
- All 18,632 images (~2.8GB) cached in memory before training
- Eliminates repeated disk I/O during epoch iterations
- Dataset class returns PIL Image objects for transform application

## 🔄 Data Augmentation

**Training Transform**:
```
RandomHorizontalFlip
RandomVerticalFlip
RandomRotation(15°)
ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
RandAugment(num_ops=2, magnitude=9)
ToTensor + Normalize (ImageNet stats)
```

**Validation Transform**:
```
Resize(224, 224)
ToTensor + Normalize (ImageNet stats)
```

Training augmentation provides regularization for the relatively small dataset. Validation uses only normalization to maintain image integrity for evaluation.

## 🏗️ Model Architecture

```
DINOv2 ViT-B/14 (pretrained on 1.4B images)
    └── 768-dimensional feature output
        └── Dropout(0.3)
            └── Linear(768 → 6 classes)
                └── Sigmoid + threshold 0.5
                    └── Multi-hot labels
```

**Model**: DINOv2 (self-supervised ViT-B/14)
- Pre-trained backbone provides strong feature extraction
- Transfer learning from large-scale unlabeled data
- Fine-tuned with class-weighted loss for imbalanced classes

**Loss Function**: BCEWithLogitsLoss with `pos_weight = √(neg_samples / pos_samples)`
- Handles multi-label classification
- Weighted by class frequency to address imbalance
- Sqrt scaling prevents extreme weights for rare classes

## 📈 Results

**Validation Performance**:
- Overall Accuracy: 96.87%
- Macro F1 Score: 0.9093
- Per-class F1: See table above

**Training Characteristics**:
- Training time: ~37 minutes (24 GPU hours across all stages)
- Batch size: 32
- Validation loss: 0.1084 (best epoch)

## 🚀 Quick Start

### Requirements
```bash
pip install -r requirements.txt
```

### Training
```bash
jupyter notebook plant_pathology.ipynb
```
Run all cells. The notebook:
1. Loads and preprocesses image data
2. Applies augmentation during training
3. Trains DINOv2 model with weighted loss
4. Saves best model checkpoint to `best_model.pth`

### Inference
```python
import torch
from PIL import Image
from torchvision import transforms

model.load_state_dict(torch.load('best_model.pth'))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

with torch.no_grad():
    output = model(transform(image).unsqueeze(0))
    probs = torch.sigmoid(output)
    labels = [CLASSES[i] for i, p in enumerate(probs[0]) if p > 0.5]
```

## 📁 Project Files

```
├── plant_pathology.ipynb      # Complete training pipeline
├── README.md                  # This file
├── requirements.txt           # Dependencies
├── .gitignore                 # Git ignore patterns
└── data/
    ├── train.csv              # Training labels
    ├── train_images_224/      # Preprocessed images (224×224)
    └── test_images/           # Test images (original resolution)
```

## 🔗 References

- [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)
- [Plant Pathology 2021 - FGVC8 Competition](https://www.kaggle.com/competitions/plant-pathology-2021-fgvc8)
- Implementation details: See `plant_pathology.ipynb`
