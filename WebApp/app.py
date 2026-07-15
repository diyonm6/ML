from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("house_price_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.form
    area = float(data["area"])
    age = float(data["age"])
    bedrooms = float(data["bedrooms"])
    predicted = model.predict([[area, bedrooms, age]])[0]
    return render_template("index.html", predicted_price = predicted)

if __name__ == "__main__":
    app.run(debug = True)