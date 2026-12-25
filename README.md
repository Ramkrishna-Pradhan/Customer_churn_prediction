# 📉 Customer Churn Prediction Using ANN

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)

An end-to-end deep learning project that predicts which telecom customers are
likely to leave, so the business can act before they do.

## 📌 Table of Contents
- [Business Problem](#-business-problem)
- [Dataset](#-dataset)
- [Key Insights](#-key-insights-from-eda)
- [Project Workflow](#-project-workflow)
- [Model Architecture](#-model-architecture)
- [Results](#-results)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [How to Run](#-how-to-run)
- [Limitations and Future Work](#-limitations-and-future-work)
- [Author](#-author)

## 💼 Business Problem
Losing customers reduces revenue. This project estimates the probability that a
customer will churn, so retention teams can focus on those most at risk.

**Type:** Binary classification (`1` = churn, `0` = stays)

## 📊 Dataset
[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

- **Size:** 7,043 customers, 21 columns
- **Class balance:** 73.5% stayed, 26.5% churned
- **Missing values:** 11, all in `TotalCharges`

| Group | Features |
|---|---|
| Customer profile | gender, SeniorCitizen, Partner, Dependents |
| Services | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| Account | tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges |
| Target | Churn |

## 🔍 Key Insights from EDA
- **Contract:** month-to-month customers churn at 42.7%, two-year customers at 2.8%.
- **Internet:** fiber optic users churn at 41.9%, DSL users at 19.0%.
- **Payment:** electronic check users churn at 45.3%.
- **Tech support:** churn is 41.6% without it and 15.2% with it.
- **Tenure:** the median is 10 months for churned customers and 38 for others.

These are associations, not proof of cause.

## ⚙️ Project Workflow
1. **EDA:** explored distributions and churn patterns.
2. **Cleaning:** converted `TotalCharges` to numeric and removed `customerID`.
3. **Splitting:** stratified 70% train, 15% validation, 15% test.
4. **Preprocessing:** median imputation and `StandardScaler` for numbers;
   most-frequent imputation and `OneHotEncoder` for categories.
   Fitted on training data only to prevent data leakage.
5. **Training:** ANN with class weights to handle imbalance.
6. **Evaluation:** test-set metrics and plots, compared with logistic regression.

## 🧠 Model Architecture

| Layer | Units | Activation | Parameters |
|---|---|---|---|
| Input | 45 features | - | - |
| Dense | 64 | ReLU | 2,944 |
| Dropout | 0.3 | - | - |
| Dense | 32 | ReLU | 2,080 |
| Dropout | 0.2 | - | - |
| Output | 1 | Sigmoid | 33 |

**Total parameters:** 5,057

| Setting | Value |
|---|---|
| Optimizer | Adam (learning rate 0.001) |
| Loss | Binary cross-entropy |
| Batch size | 32 |
| Maximum epochs | 100 |
| Early stopping | patience 10 on validation loss |
| Learning-rate reduction | factor 0.5, patience 5 |

## 📈 Results
Test set of 1,057 customers, threshold 0.5, balanced class weights for both models.

| Metric | ANN | Logistic Regression |
|---|---|---|
| Accuracy | 0.764 | 0.747 |
| Precision (churn) | 0.541 | 0.515 |
| Recall (churn) | 0.744 | 0.779 |
| F1-score (churn) | 0.627 | 0.620 |
| ROC-AUC | 0.835 | 0.845 |
| PR-AUC | 0.643 | 0.659 |

**Takeaway:** the ANN identifies about 74% of churners. It does not clearly
outperform logistic regression, which ranks customers slightly better.

### Confusion Matrix
![Confusion Matrix](reports/confusion_matrix.png)

### ROC Curve
![ROC Curve](reports/roc_curve.png)

### Precision-Recall Curve
![Precision-Recall Curve](reports/precision_recall_curve.png)

## 🛠️ Tech Stack
| Purpose | Tools |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Preprocessing and metrics | scikit-learn |
| Deep learning | TensorFlow, Keras |
| Model persistence | Joblib |

## 📁 Project Structure
```text
Customer_churn_prediction/
├── Dataset/                  # Place the CSV here
├── notebook/
│   ├── EDA.ipynb
│   ├── preprocessing.ipynb
│   ├── model_training.ipynb
│   └── model_Evaluation.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── baseline.py
├── saved_models/             # Model, preprocessor, processed data
├── reports/                  # Evaluation plots
├── requirements.txt
└── README.md
```

## 🚀 How to Run

**1. Clone the repository**
```bash
git clone https://github.com/Ramkrishna-Pradhan/Customer_churn_prediction.git
cd Customer_churn_prediction
```

**2. Create a virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add the dataset**

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle into `Dataset/`.

**5. Run the pipeline**
```bash
python -m src.data_preprocessing
python -m src.train
python -m src.evaluate
python -m src.baseline
```

Results may vary slightly between runs because no TensorFlow seed is set.

## 🔮 Limitations and Future Work
- Choose the decision threshold on validation data using business costs
- Calibrate predicted probabilities
- Tune hyperparameters and compare with tree-based models
- Deploy as a Streamlit web app

## 👨‍💻 Author
**Ramkrishna Pradhan**
[GitHub](https://github.com/Ramkrishna-Pradhan)

⭐ If you found this project useful, consider giving it a star.
