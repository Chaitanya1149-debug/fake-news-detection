from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# ---------- LOAD DATASET ----------
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake["label"] = 0
true["label"] = 1

data = pd.concat([fake, true])
data = data[["title", "label"]]

X = data["title"]
y = data["label"]

# ---------- VECTORIZE ----------
vectorizer = TfidfVectorizer(max_features=5000)
X_tfidf = vectorizer.fit_transform(X)

# ---------- TRAIN MODEL ----------
model = LogisticRegression(max_iter=1000)
model.fit(X_tfidf, y)

# ---------- ROUTES ----------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    news = request.form["news"]
    news_vector = vectorizer.transform([news])
    prediction = model.predict(news_vector)

    if prediction[0] == 1:
        result = "TRUE News ✅"
    else:
        result = "FAKE News ❌"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
    