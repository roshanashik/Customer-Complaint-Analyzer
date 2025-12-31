import joblib

# Load models
svc_model = joblib.load(r"C:\Users\USER\Desktop\Customer Complaint Analyzer\Models\category_svc_model.pkl")
tfidf_cat = joblib.load(r"C:\Users\USER\Desktop\Customer Complaint Analyzer\Models\tfidf_category.pkl")
cat_le = joblib.load(r"C:\Users\USER\Desktop\Customer Complaint Analyzer\Models\category_encoder.pkl")

priority_model = joblib.load(r"C:\Users\USER\Desktop\Customer Complaint Analyzer\Models\priority_model.pkl")
tfidf_priority = joblib.load(r"C:\Users\USER\Desktop\Customer Complaint Analyzer\Models\tfidf_priority.pkl")
priority_le = joblib.load(r"C:\Users\USER\Desktop\Customer Complaint Analyzer\Models\priority_encoder.pkl")

# Functions
def predict_category(text):
    vec = tfidf_cat.transform([text])
    pred = svc_model.predict(vec)[0]
    return cat_le.inverse_transform([pred])[0]

def analyze_complaint(text):

    category = predict_category(text)
    enriched_text = text + " category_" + category
    vec = tfidf_priority.transform([enriched_text])
    priority = priority_le.inverse_transform(priority_model.predict(vec))[0]
    return {"category": category, "priority": priority}

# Example
if __name__ == "__main__":
    sample_text = "I noticed a delay in the payment processing of my mortgage. I contacted the bank but haven’t received confirmation yet"
    print(analyze_complaint(sample_text))