from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle
from preprocess import load_data

# load data
df = load_data()

X = df['text']
y = df['label']

# improved vectorizer
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,2))
X = vectorizer.fit_transform(X)

# improved model
model = LogisticRegression(max_iter=200, class_weight='balanced')
model.fit(X, y)

# save files safely
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model trained successfully!")