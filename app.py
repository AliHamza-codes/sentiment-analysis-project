import re
import nltk
from nltk.corpus import stopwords
import joblib
import gradio as gr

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

def predict_sentiment(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    probabilities = model.predict_proba(vec)[0]
    confidence = max(probabilities)

    if confidence < 0.65:
        result = "Neutral 😐"
        conf_text = f"Low confidence ({confidence*100:.1f}%) → Neutral"
    else:
        result = "Positive 😊" if prediction == 1 else "Negative 😞"
        conf_text = f"Positive: {probabilities[1]*100:.1f}% | Negative: {probabilities[0]*100:.1f}%"

    return result, conf_text

interface = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(lines=5, placeholder="Write your review or sentence here...", label="Your Text"),
    outputs=[
        gr.Label(label="Sentiment Result"),
        gr.Textbox(label="Confidence Details")
    ],
    title="🎬 Sentiment Analysis App (Positive, Negative, Neutral)",
    description="Now detects Positive 😊 | Negative 😞 | Neutral 😐",
    examples=[
        ["I absolutely loved this movie!"],
        ["This was the worst film ever made."],
        ["The movie was okay, I don't have strong feelings."],
        ["It was fine, nothing special."]
    ],
    theme=gr.themes.Soft()
)

interface.launch()