import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from preprocess import clean_text

# load dataset
df = pd.read_csv("data/hindi_movie_reviews.csv")

# clean text
df["clean_review"] = df["review"].apply(clean_text)

# split data
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_review"], df["sentiment"], test_size=0.2, random_state=42
)

# vectorization
vectorizer = TfidfVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# train model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# accuracy
accuracy = model.score(X_test_vec, y_test)
print("Model Accuracy:", accuracy)

# save model
pickle.dump(model, open("model/sentiment_model.pkl", "wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))