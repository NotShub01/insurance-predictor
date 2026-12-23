from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

bundle = joblib.load("insurance_bundle.pkl")
model = bundle["model"]
scaler = bundle["scaler"]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None
    form_data = {}

    if request.method == "POST":
        # Keep everything the user entered so the form can be filled again
        # after the prediction is displayed.
        form_data = request.form.to_dict()

        try:
            age = float(form_data["age"])
            sex = form_data["sex"]
            bmi = float(form_data["bmi"])
            children = int(form_data["children"])
            smoker = form_data["smoker"]
            region = form_data["region"]

            if not (0 < age <= 120):
                raise ValueError("Please enter a valid age.")
            if not (10 <= bmi <= 80):
                raise ValueError("Please enter a valid BMI.")
            if children < 0 or children > 20:
                raise ValueError("Please enter a valid number of children.")

            numeric = pd.DataFrame(
                [[age, bmi, children]],
                columns=["age", "bmi", "children"]
            )
            numeric[["age", "bmi", "children"]] = scaler.transform(
                numeric[["age", "bmi", "children"]]
            )

            input_row = pd.DataFrame([{
                "age": numeric.loc[0, "age"],
                "sex": 1 if sex == "female" else 0,
                "bmi": numeric.loc[0, "bmi"],
                "children": numeric.loc[0, "children"],
                "smoker": 0 if smoker == "yes" else 1,
                "region_southeast": 1 if region == "southeast" else 0,
                "bmi_category_Obese": 1 if bmi > 29.9 else 0,
                "region_northwest": 1 if region == "northwest" else 0
            }])

            prediction = float(model.predict(input_row)[0])

        except Exception as exc:
            error = str(exc)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        form_data=form_data
    )

if __name__ == "__main__":
    app.run(debug=True)