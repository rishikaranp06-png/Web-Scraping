# Iris Flower Classification — Machine Learning Project

## 🌸 Overview
This project classifies Iris flowers into three species (**Setosa**, **Versicolor**, **Virginica**)
using machine learning with Python and Scikit-learn.

## 📁 Project Structure
```
iris_classification/
│
├── data/
│   └── iris.csv               # The Iris dataset (from Kaggle)
│
├── src/
│   ├── 01_load_data.py        # Step 1: Load & inspect the dataset
│   ├── 02_eda.py              # Step 2: Exploratory Data Analysis
│   ├── 03_preprocess.py       # Step 3: Preprocessing & train/test split
│   ├── 04_train_model.py      # Step 4: Train & select the best ML model
│   ├── 05_evaluate.py         # Step 5: Evaluate the model on test data
│   └── 06_predict.py          # Step 6: Predict new flower species
│
├── outputs/
│   └── plots/                 # All generated charts and plots
│
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## ⚙️ Setup & Installation

### 1. Clone / Download this project

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download dataset
Download `iris.csv` from [Kaggle](https://www.kaggle.com/datasets/saurabh00007/iriscsv)
and place it in the `data/` folder.

## 🚀 Run the Project (Step by Step)

> **Important**: All scripts must be run from the `iris_classification/` directory!

```bash
cd iris_classification

# Step 1: Load and inspect data
python src/01_load_data.py

# Step 2: Exploratory Data Analysis
python src/02_eda.py

# Step 3: Preprocess data
python src/03_preprocess.py

# Step 4: Train models
python src/04_train_model.py

# Step 5: Evaluate the best model
python src/05_evaluate.py

# Step 6: Predict new flowers
python src/06_predict.py
```

## 📊 Models Compared
| Model | Type |
|---|---|
| Logistic Regression | Linear Classifier |
| Decision Tree | Rule-based Classifier |
| Random Forest | Ensemble (100 trees) |
| SVM (RBF Kernel) | Margin-based Classifier |
| K-Nearest Neighbors | Distance-based Classifier |

## 🎯 Features
- **sepal_length** — Sepal length in cm
- **sepal_width** — Sepal width in cm
- **petal_length** — Petal length in cm
- **petal_width** — Petal width in cm

## 🌺 Target Classes
| Code | Species |
|---|---|
| 0 | Iris-setosa |
| 1 | Iris-versicolor |
| 2 | Iris-virginica |

## 📦 Requirements
```
pandas==2.2.2
numpy==1.26.4
matplotlib==3.9.0
seaborn==0.13.2
scikit-learn==1.5.0
```
