from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    tenure = float(request.form['tenure'])
    monthlycharges = float(request.form['monthlycharges'])
    totalcharges = float(request.form['totalcharges'])

    features = np.array([
        [tenure, monthlycharges, totalcharges]
    ])

    features = scaler.transform(features)

    prediction = model.predict(features)

    result = "Customer Will Churn"

    if prediction[0] == 0:
        result = "Customer Will Not Churn"

    return render_template(
        'index.html',
        prediction_text=result
    )

if __name__ == "__main__":
    app.run(debug=True)