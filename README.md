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

Create a Python 3.11 Virtual Environment:

Windows (PowerShell):
py -3.11 -m venv venv
.\venv\Scripts\Activate

Install dependencies
pip install --upgrade pip
pip install -r requirements.txt


🖥️ Usage Guide for app 
1. Data Preprocessing (Notebook Execution)
To prepare raw Kaggle HTS datasets for prediction, run the preprocessing block in MOA.ipynb or execute this Python snippet:


import pandas as pd

# Load raw sample data
df = pd.read_csv("sample_raw.csv")

# Clean metadata and perform One-Hot Encoding
df = df.drop(columns=['sig_id'], errors='ignore')
df = pd.get_dummies(df, columns=['cp_type', 'cp_time', 'cp_dose'])
df = df.astype(float)

# Export for Streamlit upload
df.to_csv("processed_sample.csv", index=False)



2. Launching the Streamlit Web App
Ensure your virtual environment is active, then run:
streamlit run app.py


🧪 Streamlit Web Application
The user interface allows scientists to interact with the model seamlessly:

Drag-and-Drop: Upload any preprocessed HTS CSV dataset.

Data Preview: Displays a quick preview dataframe of the uploaded cellular profiles.

Live Inference: Runs a forward pass through the 600-neuron network.

Target Translation: Translates active output prediction vectors (1s) into plain-English biological terms (e.g., ✅ flt3_inhibitor, ✅ proteasome_inhibitor).



🎯 Results & Biological InsightsThe trained neural network captured real-world pharmacological phenomena:Polypharmacology & Homology: Automatically co-predicted flt3_inhibitor, kit_inhibitor, and pdgfr_inhibitor for single compounds, matching the known biological overlap of Receptor Tyrosine
Kinase ATP-binding pockets.Pathway Interactions: Accurately linked proteasome inhibition to downstream $\text{NF-}\kappa\text{B}$ pathway suppression.


Live see this 
user upload a data of their lab after that predict it 
<img width="1919" height="1199" alt="image" src="https://github.com/user-attachments/assets/6d391a3d-d2cd-44f2-b080-6bfe2023a727" />

See this like for each drug there is some response
<img width="1653" height="1066" alt="image" src="https://github.com/user-attachments/assets/864a03a5-846a-4cfb-9227-8f6f279360be" />



📜 License
This project is licensed under the MIT License - see the LICENSE file for details.





