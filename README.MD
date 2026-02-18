# Anomaly Detection in CAN Bus Traffic

This repository contains exploratory machine learning work on detecting anomalies in in-vehicle CAN bus traffic using unsupervised learning.

## Project overview
- Dataset: CAN-MIRGU (≈6GB, not included)
- Approach: Window-based feature extraction + Isolation Forest
- Goal: Distinguish benign from malicious CAN traffic without labeled attack data

## Contents
- `01_data_exploration_and_preparation.ipynb` – data processing and feature design
- `02_training_and_evaluation.ipynb` – model training and evaluation
- `03_training_and_evaluation.ipynb` – extended / alternative experiments
- `utils.py` – shared helper functions
- `report.pdf` – full project report with methodology and results

## Dataset
The dataset is not included due to size.
Download CAN-MIRGU and place the files in `Dataset/` as described in the report.

## Notes
This repository represents experimental and academic ML work.
