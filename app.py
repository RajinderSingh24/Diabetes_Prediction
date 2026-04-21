from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Getiing values
        age = float(request.form['age'])
        hypertension = int(request.form['hypertension'])
        heart_disease = int(request.form['heart_disease'])
        bmi = float(request.form['bmi'])
        hba1c = float(request.form['HbA1c_level'])
        glucose = float(request.form['blood_glucose_level'])
        gender = int(request.form['gender'])

        # Smoking history (manual encoding)
        smoking_current = int(request.form['smoking_current'])
        smoking_former = int(request.form['smoking_former'])
        smoking_never = int(request.form['smoking_never'])
        smoking_not_current = int(request.form['smoking_not_current'])

        # Organizing Input
        input_data = np.array([[
            gender, age, hypertension, heart_disease,
            bmi, hba1c, glucose,
            smoking_current,
            smoking_former,
            smoking_never,
            smoking_not_current
        ]])

        # Scale input
        input_scaled = scaler.transform(input_data)

        # Predict
        prediction = model.predict(input_scaled)[0]

        result = "Diabetic" if prediction == 1 else "Not Diabetic"

        return render_template('index.html', prediction_text=f"Result: {result}")

    except:
        return render_template('index.html', prediction_text="Error in input")

if __name__ == "__main__":
    app.run(debug=True)