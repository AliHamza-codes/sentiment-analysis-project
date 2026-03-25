import re
import nltk
from nltk.corpus import stopwords
import joblib

# Load saved model and vectorizer
model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

def clean_text(text):
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

print("=== Sentiment Analysis (Positive / Negative / Neutral) ===")
user_text = input("Type any sentence or review: ")

cleaned = clean_text(user_text)
vec = vectorizer.transform([cleaned])

# Get prediction and confidence
prediction = model.predict(vec)[0]           # 0 or 1
probabilities = model.predict_proba(vec)[0]  # [prob_negative, prob_positive]
confidence = max(probabilities)              # How sure the model is

# Decide the final label with Neutral
if confidence < 0.65:                        # Low confidence → Neutral (you can change 0.65)
    result = "Neutral 😐"
    confidence_text = f"Confidence too low → treated as Neutral ({confidence*100:.1f}%)"
else:
    result = "Positive 😊" if prediction == 1 else "Negative 😞"
    confidence_text = f"Positive: {probabilities[1]*100:.1f}% | Negative: {probabilities[0]*100:.1f}%"

print(f"\nResult: {result}")
print(confidence_text)