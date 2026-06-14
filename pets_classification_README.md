# 🐾 Pet Breed Classification (37 Classes)
> Transfer Learning with MobileNetV2 | TensorFlow, Keras

---

## 📌 Overview
A deep learning image classification model that identifies **37 cat and dog breeds** from the Oxford-IIIT Pet Dataset. Uses **transfer learning** with a pre-trained MobileNetV2 backbone (ImageNet weights) and a custom classification head, achieving strong accuracy with minimal training time.

---

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| TensorFlow / Keras | Model building & training |
| TensorFlow Datasets | Oxford-IIIT Pet dataset loader |
| MobileNetV2 | Pre-trained backbone (ImageNet) |
| Matplotlib | Training curve visualization |
| NumPy | Array operations |

---

## 📂 Dataset
- **Name:** Oxford-IIIT Pet Dataset
- **Classes:** 37 pet breeds (cats & dogs)
- **Source:** Loaded via `tensorflow_datasets`
- **Split:** 80% train / 20% validation / official test set

---

## 🏗️ Model Architecture

```
Input (128×128×3)
    ↓
MobileNetV2 (frozen, ImageNet weights)
    ↓
GlobalAveragePooling2D
    ↓
Dropout (0.2)
    ↓
Dense (37, softmax)
```

### Why MobileNetV2?
Lightweight, fast, and achieves excellent accuracy on image classification tasks — ideal for fine-tuning without a GPU cluster.

---

## ⚙️ Training Configuration

| Parameter | Value |
|-----------|-------|
| Image Size | 128 × 128 |
| Batch Size | 32 |
| Epochs | 20 (with EarlyStopping) |
| Learning Rate | 0.0001 (Adam) |
| Loss | Categorical Crossentropy |

### Data Augmentation (training only)
- Random horizontal flip
- Random rotation (±10%)
- Random brightness (±10%)
- Random contrast (0.9–1.1)

---

## 🚀 How to Run

```bash
pip install tensorflow tensorflow-datasets matplotlib numpy
jupyter notebook PETS_CLASSIFICATION_.ipynb
```

---

## 📊 Results
- ✅ Model trained with EarlyStopping (patience=3) on val_loss
- ✅ Best weights saved via ModelCheckpoint → `best_pet_classifier.h5`
- ✅ Training history plotted: accuracy & loss curves saved as `training_history.png`

---

## 🔧 Callbacks Used
```python
EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
ModelCheckpoint('best_pet_classifier.h5', monitor='val_accuracy', save_best_only=True)
```

---

## 👤 Author
**Maitreya Rajesh Tarmale**  
B.Tech Mechatronics & Automation, MIT Manipal  
tarmalemaitreya@gmail.com
