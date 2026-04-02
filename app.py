from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = [
            float(request.form['distance']),
            int(request.form['passengers']),
            float(request.form['base_fare']),
            float(request.form['per_km']),
            float(request.form['per_min']),
            float(request.form['duration']),
            int(request.form['traffic'])
        ]

        prediction = model.predict([data])[0]

        return render_template('index.html', prediction=round(prediction, 2))

    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)