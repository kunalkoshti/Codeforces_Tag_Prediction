# Codeforces_Tag_Prediction

This project focuses on predicting Codeforces problem tags using machine learning. Each Codeforces problem comes with one or more tags (e.g., greedy, math, graphs), making this a multi-label text classification task. The goal of the project is to build models that can automatically assign relevant tags based on the problem statement and a few numeric features.

🔍 Overview

The project is divided into three main stages:

1. Data Cleaning & EDA

Used the Kaggle Codeforces problemset dataset (~9k problems).

Cleaned raw fields, parsed tag lists, extracted difficulty rating, converted time/memory limits to numeric values.

Added new features such as statement length, input/output length.

Analyzed distributions, correlations, and tag imbalance.

Removed extremely rare tags to make the task more learnable.

2. Feature Engineering

Transformed problem statements using TF-IDF (1–5 grams, up to 100k features).

Encoded multi-label tags using MultiLabelBinarizer.

Scaled numeric features and combined them with TF-IDF vectors into a final sparse matrix (~65k features).

Performed an 80/20 train–test split.

3. Model Training & Evaluation

Trained and compared four classical ML models using One-Vs-Rest strategy:

Logistic Regression

Random Forest

XGBoost

Linear SVM (LinearSVC)

Evaluation used multi-label metrics:
Hamming Loss, Exact Match Accuracy, Micro & Macro F1, Precision, Recall.

⭐ Key Results

Linear SVM performed best across almost all metrics (highest Micro/Macro F1, good recall).

XGBoost performed well but was slower and less consistent.

Logistic Regression was a strong baseline.

Random Forest performed poorly due to sparse high-dimensional TF-IDF features.

Removing rare tags significantly improved performance for all models.

📌 Conclusion

The project shows that linear models, especially Linear SVM, are highly effective for sparse text classification tasks like Codeforces tag prediction. Feature representation (TF-IDF size, n-gram range, tag filtering) has a major impact on performance, and multi-label metrics are essential for meaningful evaluation.