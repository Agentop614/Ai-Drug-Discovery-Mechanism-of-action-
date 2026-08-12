# 🧬 AI-Driven Drug Discovery: Mechanism of Action (MoA) Prediction

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end computational biology and deep learning pipeline designed to predict **206 concurrent biological targets (Mechanisms of Action)** from High-Throughput Screening (HTS) transcriptomic ($g-$ features) and cytomic ($c-$ features) profiles. The project features hyperparameter tuning, baseline model benchmarking, multi-label regularization, and a full-stack **Streamlit** web deployment for real-world laboratory screening.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Biological Context & Dataset](#-biological-context--dataset)
- [Machine Learning Architecture](#-machine-learning-architecture)
- [Baseline Model Comparison](#-baseline-model-comparison)
- [Repository Structure](#-repository-structure)
- [Installation & Setup](#-installation--setup)
- [Usage Guide](#-usage-guide)
- [Streamlit Web Application](#-streamlit-web-application)
- [Results & Biological Insights](#-results--biological-insights)
- [Author](#-author)

---

## 🔬 Project Overview

In pharmaceutical R&D, identifying a compound's **Mechanism of Action (MoA)**—the exact protein, receptor, or enzyme it interacts with—is a primary bottleneck that usually requires years of expensive secondary bioassays. 

This project bridges **High-Throughput Screening (HTS)** and **Deep Learning** to solve the multi-label classification problem of MoA prediction in-silico:
1. **Data Pipeline:** Ingests high-dimensional cellular profiles (772 gene expressions + 100 cell viability metrics + experimental metadata) and handles missingness/encoding.
2. **Deep Neural Network:** Implements a tuned, regularized 600-neuron Keras neural network using multi-label Binary Cross-Entropy loss and Sigmoid activation.
3. **Web Deployment:** Serves a production-ready Streamlit web app that allows bench scientists to upload preprocessed bioassay CSV files and receive instant target predictions in human-readable plain English.

---

## 🧬 Biological Context & Dataset

The dataset consists of normalized cellular response metrics captured across multiple timepoints and doses:

| Feature Domain | Feature Range | Description & Biological Relevance |
| :--- | :--- | :--- |
| **Gene Expressions** | `g-0` to `g-771` (772 features) | Normalized mRNA transcript levels. Positive values indicate up-regulation; negative values indicate suppression. |
| **Cell Viability** | `c-0` to `c-99` (100 features) | Survival/morphology metrics across cell lines. Values near `0.0` indicate normal health; extreme negative values (down to `-10.0`) signal severe toxicity. |
| **Treatment Context** | `cp_type`, `cp_time`, `cp_dose` | Experimental metadata distinguishing compound treatments (`trt_cp`) from placebo controls (`ctl_vehicle`) across 24h, 48h, 72h windows and dosage levels. |
| **Target Space** | 206 binary columns | Multi-label target matrix where `1` represents an active biological mechanism (e.g., `egfr_inhibitor`, `hdac_inhibitor`). |

---

## ⚡ Machine Learning Architecture

The final production model is a **Multi-Layer Perceptron (MLP)** natively designed for multi-label classification:


[ Input Layer: 879 Features ]
                            │
                            ▼
   ┌──────────────────────────────────────────────────┐
   │ Dense Hidden Layer: 600 Neurons                  │
   │ Activation: ReLU                                 │
   │ Weight Initializer: Glorot Uniform               │
   │ Weight Constraint: Max-Norm (c = 1)              │
   └────────────────────────┬─────────────────────────┘
                            │
                            ▼
   ┌──────────────────────────────────────────────────┐
   │ Dropout Layer (Rate = 0.1)                       │
   └────────────────────────┬─────────────────────────┘
                            │
                            ▼
   ┌──────────────────────────────────────────────────┐
   │ Output Layer: 206 Neurons                        │
   │ Activation: Sigmoid (Independent Probabilities)  │
   └──────────────────────────────────────────────────┘


   ### Regularization & Key Parameters
* **Activation Function:** $\text{ReLU}$ for hidden representation learning; $\text{Sigmoid}$ for multi-label target outputs ($\sigma(z_k) \in [0, 1]$).
* **Loss Function:** Multi-Label Binary Cross-Entropy Loss:
  $$\mathcal{L}_{\text{BCE}} = -\frac{1}{N \cdot K} \sum_{i=1}^{N} \sum_{k=1}^{K} \left[ y_{i,k} \log(\hat{y}_{i,k}) + (1 - y_{i,k}) \log(1 - \hat{y}_{i,k}) \right]$$
* **Overfitting Mitigation:** $10\%$ Dropout rate paired with a `max_norm(1)` constraint on internal weights to handle severe label sparsity.

---

## 📊 Baseline Model Comparison

Before selecting the deep neural network, classical machine learning models were benchmarked to validate the necessity of deep learning:

| Model Architecture | Multi-Label Strategy | Key Strengths | Validation Log Loss |
| :--- | :--- | :--- | :--- |
| **Dummy Classifier** | Class Frequency Prior | Zero-cost baseline benchmark | `0.0230` |
| **Logistic Regression** | `MultiOutputClassifier` | Simple linear baseline | `0.0188` |
| **Random Forest** | `MultiOutputClassifier` | Captures non-linear decision boundaries | `0.0179` |
| **XGBoost / LightGBM** | `MultiOutputClassifier` | Highly competitive tabular benchmark | `0.0171` |
| **Deep Neural Network** *(Ours)* | Native Multi-Label (Sigmoid) | **Shared feature representations; 9.4% improvement** | **`0.0155`** |

---

## 📁 Repository Structure


├── app.py                     # Streamlit web application script
├── MOA.ipynb                  # Jupyter notebook (EDA, training, hyperparameter tuning)

data file download from kaggle https://www.kaggle.com/competitions/lish-moa/data

---

## 🛠️ Installation & Setup

### Prerequisites
* **Python 3.11** (TensorFlow and SciKeras require Python `< 3.12`)
* Git

### Step-by-Step Environment Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/Mechanism-of-Action-MoA-Prediction.git](https://github.com/your-username/Mechanism-of-Action-MoA-Prediction.git)
   cd Mechanism-of-Action-MoA-Prediction
