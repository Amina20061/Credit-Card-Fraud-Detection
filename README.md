# Credit Card Fraud Detection using Machine Learning

## Project Overview
This project detects fraudulent credit card transactions using Machine Learning models. The dataset is highly imbalanced, so SMOTE (Synthetic Minority Over-sampling Technique) is used to balance the classes before training.

## Dataset
The dataset used in this project is the Credit Card Fraud Detection dataset.

Download Dataset:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

> Note: The dataset is not included in this repository because it exceeds GitHub's upload size limit.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)

## Machine Learning Models
- Logistic Regression
- Random Forest Classifier

## Project Workflow
1. Load Dataset
2. Explore the Dataset
3. Check Missing Values
4. Remove Duplicate Records
5. Visualize Class Distribution
6. Split Features and Target
7. Train-Test Split
8. Apply SMOTE
9. Train Logistic Regression
10. Train Random Forest
11. Feature Scaling
12. Hyperparameter Tuning using GridSearchCV
13. Model Evaluation

## Evaluation Metrics
- Accuracy
- Confusion Matrix
- Classification Report

## How to Run

Install required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

Run the project:

```bash
python main.py
```

## Author

Amina Chaudhry
