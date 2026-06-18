# Diabetes Risk Prediction App

A simple health app that stores patient records and predicts diabetes risk.

## What it does

- Add, view, update, and delete patient records
- Checks that the email, date of birth, and blood test values are valid
- Saves everything in a database, so data is not lost when the app restarts
- Predicts diabetes risk in two ways:
  1. A simple rule-based check (glucose, BMI, blood pressure, etc.)
  2. A machine learning model trained on real diabetes data
- Shows both predictions, plus a written explanation, in the Remarks field
- Generates a PDF report for each patient
- Exports all records to Excel
- Shows charts for risk levels and patient history

## Why two predictions instead of one

Two methods are used instead of one. The rule-based check is easy to follow,
since the reason behind each result can be seen clearly. The ML model is
trained on real data, so patterns that the rules might miss can be caught.
Both results are shown together instead of just one.

## Tech used

- Python
- Streamlit for the interface
- SQLite for storage
- scikit-learn for the ML model
- Plotly for charts
- ReportLab for PDF reports

## How to run it

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Project files

```
app.py            -> main app (UI, database, rule-based prediction)
ml_predictor.py   -> loads the trained model and makes predictions
train_model.py    -> trains and saves the ML model
requirements.txt  -> list of packages needed
```

## Screenshots

### Home

![Home](screenshots/1.png)

### Add Patient

![Add Patient](screenshots/2.png)

### Prediction Result

![Prediction Result](screenshots/3.png)

### View & Update Patient

![View and Update Patient](screenshots/4.png)

### History Graph

![History Graph](screenshots/5.png)

## Portfolio project

Built to practice full-stack app development, database design, and
combining rule-based logic with machine learning in one project.
