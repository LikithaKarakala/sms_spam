import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
df = pd.read_csv(
    r"C:\Users\KARAKALA LIKITHA\OneDrive\เอกสาร\Downloads\sms+spam+collection (1)\SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

print("Data loaded:", df.shape)

# Convert labels
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Features and target
X = df["message"]
y = df["label"]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english")
X_vec = vectorizer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_vec,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Save files
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Model trained successfully!")