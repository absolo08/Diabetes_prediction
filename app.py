from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load('solo.pkl')

@app.route('/')
def predict_model():
    return render_template('index.html')

@app.route('/predict', methods=['GET','POST'])
def predict():
    try:
        Pregnancies = float(request.form['Pregnancies'])
        Glucose = float(request.form['Glucose'])
        BloodPressure = float(request.form['BloodPressure'])
        SkinThickness = float(request.form['SkinThickness'])
        Insulin = float(request.form['Insulin'])
        BMI = float(request.form['BMI'])
        DiabetesPedigreeFunction = float(request.form['DiabetesPedigreeFunction'])
        Age = float(request.form['Age'])

        data = [[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]]
        result = model.predict(np.array(data).reshape(1, -1))

        print(result)

        if result[0] == 0:
            msg = 'Prediction: Not Diabetes'
        else:
            msg = 'Prediction: Diabetes'

        return render_template('index.html', prediction=msg)
    except Exception as e:
        print(f"Error: {e}")
        return render_template('index.html', prediction='Invalid input')

if __name__ == '__main__':
    app.run(debug=True)