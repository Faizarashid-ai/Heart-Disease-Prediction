# Heart Disease Prediction with Hybrid Machine Learning

<a href="https://faizarashid-ai.github.io/Heart-Disease-Prediction/"><img src="assets/page_preview.png" alt="Preview of the interactive project page. Click to open it." width="100%"></a>

**[Open the interactive project page](https://faizarashid-ai.github.io/Heart-Disease-Prediction/)** with the 3D results chart and a step-by-step view of how it works.


Comparison of nine classifiers and hybrid voting ensembles for predicting heart disease on the Cleveland dataset, following:

> S. Mohan, C. Thirumalai and G. Srivastava, "Effective Heart Disease Prediction Using Hybrid Machine Learning Techniques", *IEEE Access*, vol. 7 (2019). [Paper](https://ieeexplore.ieee.org/document/8740989)

## Data and Preprocessing

- **Dataset:** Cleveland heart disease, 303 patients, 13 clinical features (`Heart_disease_cleveland.csv`)
- **Missing values** in `ca` and `thal` filled with the median
- **Numerical features** scaled with MinMaxScaler, **categorical features** one-hot encoded
- **Feature selection:** top features ranked by a decision tree with entropy criterion
- **Split:** 80% train, 20% test (61 patients)

## Models

Logistic Regression, Decision Tree, Random Forest, Naive Bayes, KNN, SVM (linear), Neural Network (MLP), Gradient Boosting, XGBoost, plus hard-voting hybrids (LR + RF, DT + RF, SVM + RF). Runs are tracked with MLflow.

## Results

Test accuracy on 61 patients:

| Model | All features | After feature selection |
|---|---|---|
| Random Forest | 86.9% | **91.8%** |
| SVM (linear) | 86.9% | 90.2% |
| Neural Network | 86.9% | 90.2% |
| Logistic Regression | 88.5% | 88.5% |
| Naive Bayes | 67.2% | 88.5% |
| KNN | 90.2% | 88.5% |
| Gradient Boosting | - | 85.2% |
| Decision Tree | 73.8% | 82.0% |
| XGBoost | - | 82.0% |

![Model comparison](assets/model_comparison.png)

Feature selection helps most models, especially Naive Bayes (+21 points) and Decision Tree (+8 points). Random Forest is the best single model at 91.8%. The LR + RF hybrid (the paper's HRFLM idea) reached 91.9%, but it was evaluated on the last fold of an 8-fold cross-validation (37 patients) instead of the same 61-patient test set, so it is not directly comparable. With only 61 test patients, one prediction changes accuracy by about 1.6 points, so differences of a few points between models are not significant.

## How to Run

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn mlflow
```

Open `heart_disease_prediction.ipynb` with `Heart_disease_cleveland.csv` in the same folder and run all cells. The MLflow cells need a local server (`mlflow ui`) and can be skipped.
