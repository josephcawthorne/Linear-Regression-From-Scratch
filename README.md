# Linear Regression From Scratch

This repository is an end-to-end machine learning workflow: implementing and training a **linear regression model** entirely from scratch in Python, without using high-level ML frameworks.  

It applies key ML skills:  
- **Model implementation** - Linear regression built with only Python and core libraries.  
- **Matrix algebra** - Explicit construction of the Gram matrix (XᵀX) and vector (Xᵀy).  
- **Training** - Two training methods: solving the Normal Equations via Gauss-Jordan elimination and iterative gradient descent.  
- **Persistence** - Model parameters saved and reloaded from JSON for reproducibility.  
- **Interactive inference** - Command-line prediction using user-provided feature inputs.  

---

## Contents

- **`linear_regression_from_scratch.py`** - Core implementation, training loop, and interactive prediction.  
- **`HousingData.csv`** - Example dataset (features + target values).  
- **`model_params_02.json`** - Saved model parameters (coefficients + headers).  
- **`README.md`** - Project documentation (this file).  

---

## Project Workflow

1. **Dataset Preparation**  
   - Uses tabular data in CSV format (example: `HousingData.csv`).  
   - Handles missing values (`NA` rows are skipped).  

2. **Model Implementation**  
   - Builds the Gram matrix (XᵀX) and vector (Xᵀy) directly from CSV data.  
   - Implements Normal Equation solving via Gauss-Jordan elimination with pivoting.  
   - Provides gradient descent training with Mean Squared Error (MSE) logging.  

3. **Training**  
   - Automatically loads previous coefficients from `model_params_02.json` if available.  
   - Trains coefficients via gradient descent (configurable epochs and learning rate).  
   - Saves updated parameters for reuse across runs.  

4. **Inference**  
   - Command-line interface prompts for feature inputs (based on dataset headers).  
   - Outputs predicted target value using the trained coefficients.  

---

## Running the Project

### 1. Install Requirements
This project only uses Python’s **standard library** (`csv`, `json`, `os`).  
No external packages are required.  

### 2. Run Training + Prediction
```bash
python linear_regression_from_scratch.py
