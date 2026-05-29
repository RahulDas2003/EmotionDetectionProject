import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, f1_score

# --- Load Dataset ---
df = pd.read_csv('emotions.csv')
df = df[['text', 'label']].dropna()

# --- Train-Test Split ---
X = df['text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42, stratify=y)

# --- Pipeline ---
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=10000)),
    ('clf', LinearSVC())
])

# --- GridSearch for Best Parameters ---
param_grid = {
    'clf__C': [0.1, 1, 10]
}

grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy', verbose=1, n_jobs=-1)
grid.fit(X_train, y_train)

# --- Evaluation ---
y_pred = grid.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Accuracy: {:.2f}%".format(accuracy_score(y_test, y_pred) * 100))
print("F1 Score: {:.2f}".format(f1_score(y_test, y_pred, average='weighted')))

# --- Save the best model ---
os.makedirs("model", exist_ok=True)
joblib.dump(grid.best_estimator_, "model/emotion_model.pkl")
print("✅ Model saved to model/emotion_model.pkl")
