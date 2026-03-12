import pandas as pd
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# Step 1: Load and Clean Dataset
df = pd.read_csv("spam.csv", encoding='latin-1')[['v1', 'v2']]
df.columns = ['label', 'message']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

def clean_text(text):
    text = text.lower()
    return ''.join([char for char in text if char not in string.punctuation])

df['cleaned'] = df['message'].apply(clean_text)

# Step 2: Vectorization with N-grams and TF-IDF
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2)) 
X = vectorizer.fit_transform(df['cleaned'])
y = df['label']

# Step 3: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Model Training
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 5: Evaluation
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 6: Save Model & Vectorizer
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("\nModel and vectorizer saved successfully.")

# Check with user input
def predict_spam(text):
    clean = clean_text(text)
    vec = vectorizer.transform([clean])
    result = model.predict(vec)[0]
    return "Spam" if result == 1 else "Not Spam"

# Example Test
print("\nExample Test:")
print(predict_spam("Congrats! you get a car please send SMS on *1248#"))