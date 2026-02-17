import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load the trained pipeline model
with open("diabetes_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# Prediction Function
def predict_diabetes(
    pregnancies, glucose, blood_pressure,
    skin_thickness, insulin, bmi,
    diabetes_pedigree, age
):

    # Create dataframe (column names MUST match training data)
    input_df = pd.DataFrame([[
        pregnancies, glucose, blood_pressure,
        skin_thickness, insulin, bmi,
        diabetes_pedigree, age
    ]],
    columns=[
        'Pregnancies', 'Glucose', 'BloodPressure',
        'SkinThickness', 'Insulin', 'BMI',
        'DiabetesPedigreeFunction', 'Age'
    ])

    # Prediction
    prediction = model.predict(input_df)[0]

    # Output
    if prediction == 1:
        return "⚠️ High Risk of Diabetes"
    else:
        return "✅ Low Risk (No Diabetes)"

# Gradio Interface Inputs
inputs = [
    gr.Number(label="Pregnancies", value=0),
    gr.Number(label="Glucose", value=120),
    gr.Number(label="Blood Pressure", value=70),
    gr.Number(label="Skin Thickness", value=20),
    gr.Number(label="Insulin", value=79),
    gr.Number(label="BMI", value=25.0),
    gr.Number(label="Diabetes Pedigree Function", value=0.5),
    gr.Number(label="Age", value=30)
]

# Interface Setup
app = gr.Interface(
    fn=predict_diabetes,
    inputs=inputs,
    outputs="text",
    title="Diabetes Prediction System",
    description="Enter patient health information to predict diabetes risk."
)

# Launch
app.launch(share=True)
