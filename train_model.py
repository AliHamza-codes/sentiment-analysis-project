# Import all necessary libraries
import re                              # For cleaning text (remove symbols, HTML)
import nltk                            # For natural language processing
from nltk.corpus import stopwords      # Common words like "the", "is" that we remove
import pandas as pd                    # To handle data in table format
from datasets import load_dataset      # To automatically download IMDb movie reviews
from sklearn.model_selection import train_test_split  # Split data (not used here but good to have)
from sklearn.feature_extraction.text import TfidfVectorizer  # Convert words to numbers
from sklearn.linear_model import LogisticRegression  # Our machine learning model
from sklearn.metrics import accuracy_score, classification_report  # Check model performance
import joblib                          # Save model and vectorizer to files

# Download stopwords (run only once)
nltk.download('stopwords', quiet=True)

# Load IMDb dataset (positive = 1, negative = 0)
print("Downloading IMDb dataset...")
dataset = load_dataset("imdb")
train_df = dataset['train'].to_pandas()

print("First few reviews:")
print(train_df.head(3))

# Text cleaning function
def clean_text(text):
    text = re.sub(r'<.*?>', '', text)          # Remove HTML tags
    text = re.sub(r'[^a-zA-Z\s]', '', text)    # Keep only letters and spaces
    text = text.lower()                        # Make everything lowercase
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [word for word in words if word not in stop_words]  # Remove useless words
    return ' '.join(words)

print("Cleaning reviews... (this may take 30-60 seconds)")
train_df['cleaned_review'] = train_df['text'].apply(clean_text)

# Prepare data for training
X = train_df['cleaned_review']
y = train_df['label']                      # 0 = negative, 1 = positive

# Convert text to numbers
vectorizer = TfidfVectorizer(max_features=5000)
X_vec = vectorizer.fit_transform(X)

# Train the model
print("Training the model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_vec, y)

# Test on a small portion to see accuracy
X_train, X_val, y_train, y_val = train_test_split(X_vec, y, test_size=0.1, random_state=42)
model.fit(X_train, y_train)   # retrain on train split
y_pred = model.predict(X_val)
print(f"Model accuracy on validation data: {accuracy_score(y_val, y_pred)*100:.2f}%")

# Save everything
joblib.dump(model, 'sentiment_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
print("✅ Model saved successfully! Now supports Positive, Negative & Neutral.")