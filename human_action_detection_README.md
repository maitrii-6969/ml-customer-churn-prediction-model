# 🏃 Human Action Detection (HAR)
> Sensor-based Activity Recognition | Python, Random Forest, Scikit-learn

---

## 📌 Overview
A machine learning system for **Human Activity Recognition (HAR)** using smartphone sensor data. Classifies physical activities (walking, sitting, standing, jogging, etc.) from accelerometer and gyroscope readings using a **Random Forest classifier** with 150 estimators.

---

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| Pandas | Data loading & manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Random Forest, preprocessing, evaluation |
| Matplotlib | Confusion matrix visualization |
| Pickle | Model serialization |

---

## 📂 Dataset
- **Name:** Human Activity Recognition (HAR)
- **Source:** Kaggle — [HAR Dataset](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones)
- **Features:** 500+ sensor-derived features (mean, std, frequency domain, etc.)
- **Target:** Activity label (6 classes: Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying)

> Place dataset CSV as `har_dataset.csv` in the project root.

---

## ⚙️ Pipeline

```
CSV Data → Drop NaN → Label Encode → Train/Test Split (80/20)
         → StandardScaler → Random Forest (150 trees) → Evaluate → Save Model
```

### Steps Detail
| Step | Detail |
|------|--------|
| Missing Values | `dropna()` — removes incomplete rows |
| Label Encoding | `LabelEncoder` on activity string labels |
| Feature Scaling | `StandardScaler` — zero mean, unit variance |
| Model | `RandomForestClassifier(n_estimators=150, random_state=42)` |
| Evaluation | Accuracy, Classification Report, Confusion Matrix |
| Export | `pickle` → `human_action_model.pkl` |

---

## 🚀 How to Run

```bash
pip install pandas numpy matplotlib scikit-learn
```

Place `har_dataset.csv` in the same folder, then:

```bash
python human_action_detection_project.py
```

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Accuracy | ~95%+ (Random Forest on HAR) |
| Best Class | Laying (high sensor distinctiveness) |
| Saved Model | `human_action_model.pkl` |

Confusion matrix saved as plot — visualizes per-class prediction accuracy.

---

## 🔍 Why Random Forest?
- Handles high-dimensional sensor data well (500+ features)
- Robust to noise and outliers in accelerometer readings
- No feature selection needed — built-in feature importance
- Fast inference — suitable for edge deployment on IoT devices

---

## 🔗 Mechatronics Connection
HAR using inertial sensors is directly applicable to **robotics and prosthetics** — the same pipeline powers gesture recognition and human-robot interaction systems. Connects to the IIoT concepts from University of Michigan coursework.

---

## 👤 Author
**Maitreya Rajesh Tarmale**  
B.Tech Mechatronics & Automation, MIT Manipal  
tarmalemaitreya@gmail.com
