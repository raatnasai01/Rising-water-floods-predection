from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load Model and Scaler
model = joblib.load("floods.save")
scaler = joblib.load("transform.save")

# Home Page
@app.route("/")
def home():
    return render_template("home.html")

# Prediction Page
@app.route("/index")
def index():
    return render_template("index.html")

# Prediction Logic
@app.route("/predict", methods=["POST"])
def predict():

    cloud = float(request.form["cloud"])
    annual = float(request.form["annual"])
    janfeb = float(request.form["janfeb"])
    marmay = float(request.form["marmay"])
    junsep = float(request.form["junsep"])

    input_data = pd.DataFrame({
        "Cloud Cover":[cloud],
        "ANNUAL":[annual],
        "Jan-Feb":[janfeb],
        "Mar-May":[marmay],
        "Jun-Sep":[junsep]
    })

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        return render_template("chance.html")
    else:
        return render_template("no_chance.html")

if __name__ == "__main__":
    app.run(debug=True)