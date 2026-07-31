from flask import Flask, render_template, request
from tensorflow import keras 
import joblib
import pandas as pd 

app = Flask(__name__)

# Load Model 
model = keras.models.load_model('models/credit_card_approval.keras')
scaler = joblib.load('models/scaler.pkl')
feature_names = joblib.load('models/feature_names.pkl')

@app.route('/')
def home() :
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST']) 
def predict() :
    if request.method == 'GET' :
      return render_template('predict.html')

    # get data from the form 
    data = request.form.to_dict()

    new_data = {
       "Gender": int(data["Gender"]),
       "Age": float(data['Age']),
       "Debt": float(data['Debt']),
       "Married": int(data["Married"]),
       "BankCustomer": int(data["BankCustomer"]),
       "YearsEmployed": float(data['YearsEmployed']),
       "PriorDefault": int(data["PriorDefault"]),
       "Employed": int(data["Employed"]),
       "DriversLicense": int(data["DriversLicense"]),
       "ZipCode": 190,
       "Income": float(data['Income']),
       "Industry": data["Industry"],
       "Ethnicity": data["Ethnicity"],
       "Citizen": data["Citizen"],
       "CreditScore": float(data['CreditScore']) 
    }

    input_df = pd.DataFrame([new_data])

    # one-hot encoding for 'Industry', 'Ethnicity', 'Citizen'
    input_df = pd.get_dummies(input_df,columns=['Industry', 'Ethnicity', 'Citizen'], dtype=int)

    # Add missing columns and arrange same order as training
    input_df = input_df.reindex(columns=feature_names, fill_value=0)

    # scaling of df 
    input_df_scaled = scaler.transform(input_df)

    print(input_df.T)

    # Prediction 
    prediction = model.predict(input_df_scaled)

    probability = prediction[0][0]

    # Comment on the Input Given :-
    reasons = []
    original_cibil = float(data['CreditScore'])
    original_income = float(data['Income'])
    original_debt = float(data['Debt'])

    reasons = []

    if int(data["PriorDefault"]) == 1:
     reasons.append("✅ Good previous credit history")

    if int(data["Employed"]) == 1:
     reasons.append("✅ Currently employed")

    if float(data["CreditScore"]) >= 10:
     reasons.append("✅ Strong credit score")
    elif float(data["CreditScore"]) == 0:
     reasons.append("⚠️ No positive credit score")

    if float(data["Debt"]) <= 3:
     reasons.append("✅ Low debt burden")
    elif float(data["Debt"]) >= 10:
     reasons.append("⚠️ High debt burden")

    if float(data["Income"]) >= 3000:
     reasons.append("✅ High income")
    elif float(data["Income"]) <= 500:
     reasons.append("⚠️ Low income")

    if float(data["YearsEmployed"]) >= 3:
     reasons.append("✅ Stable employment history")

    if int(data["BankCustomer"]) == 1:
     reasons.append("✅ Existing bank customer")

    if int(data["DriversLicense"]) == 1:
     reasons.append("✅ Identity verification available")

    if probability > 0.5 :
        result = 'Approved'
    else :
        result = 'Rejected'

    return render_template('result.html', result=result, probability=round(float(probability)*100,2), reasons=reasons)

if __name__ == "__main__" :
    app.run(debug=True)