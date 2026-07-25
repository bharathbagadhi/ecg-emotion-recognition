# Emotion Recognition Using ECG Signals

Classifies human emotional states from ECG (electrocardiogram) physiological
signals using classical machine learning and deep learning models.

## Overview

Physiological signals like ECG capture the autonomic nervous system's
response to emotional stimuli, making them a robust, non-invasive channel for
emotion detection — with applications in healthcare, affective computing, and
human-computer interaction.

This project uses a publicly available dataset of 25 participants, each
exposed to 21 stimulus videos across three sessions and annotated for **seven
emotional states** (surprise, anger, fear, happiness, sadness, disgust, plus
a neutral/baseline class) at varying intensity levels. ECG signals were
processed and used to train and evaluate:

- **Random Forest**
- **XGBoost**
- **Convolutional Neural Networks (CNNs)**

**Result:** Random Forest and XGBoost achieved the strongest performance
(AUC of 0.672 and 0.69 respectively), outperforming the CNN approach, which
showed signs of overfitting and lower recall — a finding discussed in the
report along with directions for improving deep learning performance on this
type of physiological time-series data.

## Data

[Young Adults' Affective Data: ECG and GSR Signals](https://www.kaggle.com/datasets/danielfesalbon/young-adults-affective-data-ecg-and-gsr-signals)
(Kaggle) — ECG and GSR recordings from 25 participants collected via Shimmer3
wearable sensors during emotion-eliciting video stimuli. Not included in this
repo; download from the link above before running the notebook.

A hosted, runnable version of this notebook is also available on Kaggle:
[ECG Signals Emotion Recognition](https://www.kaggle.com/code/bharathbagadhi/ecg-signals-emotion-recognition-bharath-bagadhi).

## Repository Structure

```
├── notebook/
│   └── ecg_signals_emotion_recognition.ipynb   # Preprocessing, feature extraction, model training & evaluation
└── report/
    └── Project_Report.docx                     # Full write-up: literature review, methodology, results
```

## Tech Stack

Python, Pandas, NumPy, scikit-learn, XGBoost, TensorFlow/Keras

## Setup

```bash
pip install pandas numpy scikit-learn xgboost tensorflow matplotlib seaborn
```

Download the dataset from the Kaggle link above and place it in the working
directory before running the notebook.

## Authors

Bharath Bagadhi, Tanuja Nellivada — Master of Information Science, AI & Data Analytics, SUNY University at Albany
