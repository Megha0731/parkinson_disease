from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open("parkinson_model.pkl", "rb"))
scaler = pickle.load(open("parkinson_scaler.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    
    if request.method == "POST":
        features = [float(x) for x in request.form.values()]
        final_features = np.array(features).reshape(1, -1)
        scaled_features = scaler.transform(final_features)
        result = model.predict(scaled_features)

        prediction = "Parkinson's Detected 😟" if result[0] == 1 else "Healthy 🙂"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
