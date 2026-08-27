# Data Science with Python — Virtual Trainee Internship

A six-week data science internship project covering the complete pipeline: data acquisition, cleaning, exploratory analysis, unsupervised learning, supervised learning, deep learning, and a final integrative capstone comparing multiple models.

## Project Overview

This repository contains the work completed during a six-week Data Science with Python internship. Each week builds on the cleaned dataset produced in Week 1, progressively adding analysis, visualization, and modeling techniques, culminating in a final capstone that compares multiple supervised learning models.

**Dataset used throughout:** Iris flower dataset (147 rows × 4 numerical features + species label)

## Weekly Breakdown

### Week 1 — Data Acquisition, Cleaning, and Preprocessing
Acquired a public dataset, handled missing values and outliers, and produced a cleaned dataset (`iris_cleaned.csv`) used in all subsequent weeks.

### Week 2 — Exploratory Data Analysis and Visualization
Performed EDA using Pandas, Matplotlib, and Seaborn. Produced correlation heatmaps, feature boxplots, distribution plots, and a petal scatter plot to uncover patterns and relationships in the data.

### Week 3 — Unsupervised Learning and Clustering Analysis
Applied K-Means clustering using Scikit-learn. Achieved a Silhouette Score of 0.4573 across 3 clusters (sizes: 52, 48, 47), and visualized the resulting clusters.

### Week 4 — Supervised Learning Model Implementation
Built a classification model achieving 96.67% test accuracy, with detailed evaluation via classification report, confusion matrix, cross-validation (mean CV accuracy 0.9453), and feature importance analysis (petal length and petal width identified as the strongest predictors).

### Week 5 — Deep Learning Application in Data Science
Built a feed-forward neural network using TensorFlow/Keras (two hidden layers, ReLU activations, softmax output) for multi-class classification, achieving 90% test accuracy with detailed per-class F1-scores and a confusion matrix.

### Week 6 — Integrative Capstone Project and Evaluation
Combined all prior skills into a single model-comparison pipeline, training and evaluating four algorithms (Logistic Regression, Decision Tree, Random Forest, SVM) under identical conditions. **Random Forest and SVM tied as the best-performing models at 96.67% accuracy.**

## Technologies Used

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- TensorFlow / Keras
- Git & GitHub

## Repository Structure

```
data-science-internship/
│
├── week-1/
│   ├── data/
│   └── week1_preprocessing.py
├── week-2/
│   ├── data/
│   └── week2_eda.py
├── week-3/
│   ├── data/
│   └── week3_clustering.py
├── week-4/
│   ├── data/
│   └── week4_supervised_learning.py
├── week-5/
│   ├── data/
│   └── week5_deep_learning.py
├── week-6/
│   ├── data/
│   └── week6_final_project.py
│
└── README.md
```

## How to Run

Clone the repository:

```bash
git clone https://github.com/parakhpratyush/data-science-internship.git
```

Install dependencies:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
```

Each week's script can be run independently from inside its folder:

```bash
cd week-6
python week6_final_project.py
```

## Author

Parakh Pratyush

## License

This repository is created for educational and internship purposes.