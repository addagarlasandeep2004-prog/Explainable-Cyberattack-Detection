# Explainable Cyberattack Detection

Research implementation for **An Explainable Artificial Intelligence Framework for Cyberattack Detection Using Hybrid Ensemble Machine Learning**.

## What is included
- cyberattack.py: original supplied offline UNSW-NB15 binary classification implementation.
- requirements.txt: dependencies to install. Package versions should be recorded after successful execution.

## Dataset
Get the official prepared training and testing CSV files from the [UNSW-NB15 dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset). Retain the source files without modification. The script expects the 'label' column, removes 'id' and 'attack_cat', and uses the official test set separately.

## Setup and run
```bash
python -m venv .venv
# On Windows PowerShell: .venv\Scripts\Activate.ps1
# On Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python cyberattack.py UNSW_NB15_training-set.csv UNSW_NB15_testing-set.csv --out results
```
Use the exact filenames of the downloaded CSV files.

## Expected outputs
- metrics.csv: accuracy, precision, recall, F1, ROC-AUC and false-positive rate
- models.joblib: preprocessing, fitted models, selected fusion weight and threshold
- comparison.png: accuracy and F1 comparison
- shap_values.npy: permutation SHAP values for five test rows
- lime.html: local explanation for the first test row

No benchmark output is included; actual execution, data audit and environment-specific compatibility need to be verified before submission. The original script has passed a Python syntax check only.

## Publish on GitHub
Create a repository at https://github.com/new (a GitHub account is required). Upload cyberattack.py, README.md and requirements.txt to the repository. Do not upload dataset files, private network logs, credentials, or joblib model artifacts unless permitted. Copy the repository URL into the dissertation's Appendix A.
