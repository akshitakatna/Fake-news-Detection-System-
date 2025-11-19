
from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load the model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        news = request.form["news"]
        news_vec = vectorizer.transform([news])
        pred = model.predict(news_vec)[0]
        prediction = "REAL" if pred == 1 else "FAKE"
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
