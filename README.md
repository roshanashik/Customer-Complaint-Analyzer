# 🛡️ Customer Complaint Priority Analyzer

![Project Banner](https://img.shields.io/badge/Status-Completed-brightgreen) ![Python](https://img.shields.io/badge/Python-3.12-blue) 

---

## 📖 Project Overview

The **Customer Complaint Priority Analyzer** is an end-to-end NLP-based system that classifies customer complaints into **High**, **Medium**, and **Low** urgency. It uses a **two-stage machine learning pipeline**:

1. **Complaint Category Classification** — Predicts which product or service category the complaint belongs to (e.g., Credit Card, Mortgage, Debt Collection) using **Linear SVM** and **TF-IDF** features.  
2. **Priority Prediction** — Determines the urgency level of the complaint using a **Logistic Regression model**, enriched with the predicted complaint category as context.

This system enables **automatic escalation of high-risk complaints**, helping organizations improve customer support efficiency and reduce response time.

---

## 🔍 Dataset

- **Dataset Name:** Consumer Complaint Database  
- **Source:** [Kaggle](https://www.kaggle.com/datasets/selener/consumer-complaint-database)  
- **Description:** Contains real-world consumer complaints submitted to financial companies.  
- **Preprocessing:** The dataset is cleaned and preprocessed in the `Data_Cleaning.ipynb` notebook.

---

## 🔍 Architecture

```text
Complaint Text
↓
TF-IDF Vectorizer
↓
SVM Category Classifier
↓
Context-Enriched Text (Text + Category)
↓
Priority Classifier (Logistic Regression)
↓
High / Medium / Low Priority
```
---

## 💻 Tech Stack

- **Language:** Python  
- **Libraries:** pandas, scikit-learn, joblib, numpy  
- **Techniques:** TF-IDF Vectorization, Linear SVM, Logistic Regression, Label Encoding  

---

## ⚡ Features

- Predicts **complaint category** accurately (~79% accuracy)  
- Predicts **priority/urgency** of complaints (~87% accuracy)  
- **Context-aware** priority prediction by using the category as input  
- Rule-based priority label generation for training the model  
- Saved models for easy deployment  

---

## 📈 Results

| Task | Accuracy | Notes |
|------|----------|-------|
| Category Classification | ~69% | Linear SVM with TF-IDF |
| Priority Classification | ~84% | Logistic Regression with category context |

---

## 🧪 Sample Predictions

| Complaint Text | Predicted Category | Predicted Priority |
|----------------|-----------------|-----------------|
| "I noticed multiple unauthorized charges on my credit card that I never made.I have contacted the bank several times but no refund has been issued yet.This is urgent and requires immediate attention". | Credit Card | High |
| "I noticed a delay in the payment processing of my mortgage. I contacted the bank but haven’t received confirmation yet" | Mortgage | Medium |
| "I would like information on daily withdrawal limits for my checking account" | Checking or Savings Account | Low |

---

## 📂 Folder Structure

```bash
Customer-Complaint-Priority-Analyzer/
│
├── Data/
│ ├── rows.csv            #raw_consumer_complaint_dataset
│ └── complaints_clean.csv # Pre-processed Consumer 
├── Models/ # Saved trained models
│ ├── category_svc_model.pkl
│ ├── tfidf_category.pkl
│ ├── category_encoder.pkl
│ ├── priority_model.pkl
│ ├── tfidf_priority.pkl
│ └── priority_encoder.pkl
├── Notebooks/
│ ├── Data Loading and Cleaning.ipynb
│ └── Category_Classification and Priority_Core.ipynb
├── predict.py # Inference script
├── requirements.txt # Python dependencies
└── README.md
```
---
## 🛠️ How it Works


1. **Text Preprocessing**  
   The complaint text is cleaned and prepared using standard NLP preprocessing techniques.  
   *(Handled in Jupyter notebooks during the data preparation stage.)*

2. **Category Prediction**  
   TF-IDF features are extracted from the complaint text and passed to a **Linear SVM classifier** to predict the complaint category.

3. **Priority Labeling**  
   The predicted complaint category is appended to the original text and fed into a **Logistic Regression model** to determine the priority level.

4. **Output Generation**  
   The system returns a structured output containing:
   - Predicted complaint **category**
   - Assigned **priority level** (High / Medium / Low)
   ```bash
    {
    "category": "Credit Card",
    "priority": "High"
    }
    ```
---

## 🔮 Future Improvements

- Integrate BERT or RoBERTa for improved category classification

- Build a Streamlit or Gradio UI for interactive demos

- Deploy as a REST API using FastAPI

- Add confidence scores for predictions

- Automate priority labeling using historical resolution time

---

## 📚 References

* Consumer Complaint Database – Kaggle

* Scikit-learn Documentation: https://scikit-learn.org/stable/

* TF-IDF and Support Vector Machines for NLP

* Logistic Regression for Text Classification

---

## Author 👤


Ashik Roshan C P

🔗 [LinkedIn](https://www.linkedin.com/in/ashik-roshan-c-p-64985b227)

💻 [GitHub](https://github.com/roshanashik)
