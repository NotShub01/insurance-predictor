# Insurance Cost Predictor

This project uses your notebook's **Linear Regression** model with a Flask + HTML/CSS frontend.

## 1. Export the trained model and scaler from your notebook

Run this cell **after** the cells that create `scaler` and train `model`:

```python
import joblib

joblib.dump(
    {"model": model, "scaler": scaler},
    "insurance_bundle.pkl"
)
```

Copy the generated `insurance_bundle.pkl` into this project folder (the same folder as `app.py`).

Important: this website follows the notebook's current feature order:
`age, sex, bmi, children, smoker, region_southeast, bmi_category_Obese, region_northwest`.

It also follows your notebook encodings:
- sex: male = 0, female = 1
- smoker: yes = 0, no = 1
- BMI Obese flag: BMI > 29.9
- Only southeast and northwest region dummy columns are used in the model; southwest and northeast are the reference category.

## 2. Install dependencies

Activate the same Python/Conda environment used for your notebook, open a terminal in this folder, and run:

```bash
pip install flask pandas scikit-learn joblib
```

## 3. Run the website

```bash
python app.py
```

Open the local address shown in the terminal (normally http://127.0.0.1:5000).

## Important model note

The notebook fits `StandardScaler` before the train/test split, on the full dataset. This is acceptable for reproducing your current notebook, but for a stronger final ML workflow, fit preprocessing only on the training data and transform the test data with that same fitted scaler. The website must always use the exact scaler fitted during training.