
# Customer Churn Prediction Using ANN

## Project Overview

This project predicts whether a telecom customer is likely
to leave the company's services using an Artificial Neural
Network (ANN).

The project uses TensorFlow and Keras for deep learning.

## Dataset

IBM Telco Customer Churn Dataset.

- Total records: 7,043
- Target variable: Churn
- Prediction type: Binary Classification

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras
- Streamlit

## Project Structure

```text
Customer-Churn-Prediction-ANN/
├── dataset/
├── notebooks/
├── src/
├── saved_models/
├── app/
├── reports/
├── requirements.txt
└── README.md
```

## ANN Architecture

- Input layer
- Hidden layer 1: 64 neurons (ReLU)
- Dropout: 0.3
- Hidden layer 2: 32 neurons (ReLU)
- Dropout: 0.2
- Output layer: 1 neuron (Sigmoid)

## Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

## How to Run

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Customer-Churn-Prediction-ANN
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Preprocess the data

```bash
python -m src.data_preprocessing
```

### 4. Train the ANN

```bash
python -m src.train
```

### 5. Evaluate the model

```bash
python -m src.evaluate
```

### 6. Run the application

```bash
streamlit run app/app.py
```

## Results

Add your actual evaluation metrics and screenshots here
after completing model training.

## Future Improvements

- Hyperparameter tuning
- ANN vs Logistic Regression comparison
- ANN vs Random Forest comparison
- Decision threshold optimization
- Model deployment

## Author

Ramkrishna Pradhan