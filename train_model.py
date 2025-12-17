# train_model.py
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

# Sample dataset
data = {
    'task': [
        'Finish project report', 'Buy groceries', 'Study AI chapter', 
        'Meeting with client', 'Clean room', 'Complete ML assignment'
    ],
    'category': ['Work', 'Personal', 'Study', 'Work', 'Personal', 'Study']
}

df = pd.DataFrame(data)

# Vectorize task text
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['task'])
y = df['category']

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X, y)

# Save model and vectorizer
with open('model.pkl', 'wb') as f:
    pickle.dump((model, vectorizer), f)

print("Model trained and saved as model.pkl")
