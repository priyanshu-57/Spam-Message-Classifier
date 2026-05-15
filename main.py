import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load data
data = pd.read_csv("spam_data.csv")

# Features and labels
X = data["message"]
y = data["label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Convert text to numbers
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model
model = MultinomialNB()

# Train
model.fit(X_train_vec, y_train)

# Accuracy
print("Accuracy:", model.score(X_test_vec, y_test))

# Test prediction
msg = ["Congratulations! You won a free lottery"]
msg_vec = vectorizer.transform(msg)

print("Prediction:", model.predict(msg_vec)[0])