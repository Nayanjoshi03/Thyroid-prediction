from flask import Flask, render_template, request
import joblib
import numpy as np

# Initialize app
app = Flask(__name__)
des={'Hypothyroid': 'A condition where the thyroid gland doesnot produce enough thyroid hormone. This leads to a slowing of many bodily functions. Common symptoms include fatigue, increased sensitivity to cold, constipation, dry skin, unexplained weight gain, puffy face, hoarseness, and muscle weakness.',
'Hyperthyroid':"A condition where the thyroid gland produces excessive thyroid hormone. This accelerates the body's metabolism, potentially causing sudden weight loss, rapid or irregular heartbeat, sweating, nervousness, irritability, tremors, and difficulty sleeping.",
"Normal" : "Thyroid function tests fall within normal ranges, indicating that the thyroid gland is producing appropriate levels of hormones and functioning properly.",
"Antithyroid_Treatment": "Indicates a patient currently receiving medication to reduce thyroid hormone production, typically to treat hyperthyroidism. These medications may include methimazole or propylthiouracil (PTU).",
"Binding_Protein": "Refers to abnormalities in thyroid binding proteins, which can affect the measurement of thyroid hormones without necessarily indicating thyroid dysfunction. This can lead to misleading lab results despite normal thyroid function.",
"Discordant": "Indicates thyroid test results that show unexpected or contradictory patterns that don't fit clearly into standard diagnostic categories. This may require further investigation to determine the underlying cause.",
"Misc (Miscellaneous)": "Thyroid condition that doesn't fit into other standard categories or may involve multiple or complex thyroid issues requiring individualized assessment and treatment approaches.",
"Non_Thyroidal_Illness": 'Abnormal thyroid test results caused by non-thyroid illnesses. Also known as "sick euthyroid syndrome," this occurs when another illness affects thyroid hormone levels without actual thyroid disease being present.',
"Replacement_Therapy": "Indicates a patient currently receiving thyroid hormone replacement medication (typically levothyroxine) to treat hypothyroidism or after thyroid gland removal"}
# Load model, scaler, and label encoder
model = joblib.load('thyroid_model')
scaler = joblib.load('scaler')
label_encoder = joblib.load('lable_encoder')

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Get numerical features
        age = float(request.form['age'])
        TSH = float(request.form['TSH'])
        T3 = float(request.form['T3'])
        TT4 = float(request.form['TT4'])
        T4U = float(request.form['T4U'])
        FTI = float(request.form['FTI'])

        # Get categorical (yes/no) features and map them
        on_thyroxine             = 1 if request.form['on_thyroxine'] == 't' else 0
        query_on_thyroxine       = 1 if request.form['query_on_thyroxine'] == 't' else 0
        on_antithyroid_medication= 1 if request.form['on_antithyroid_medication'] == 't' else 0
        sick                     = 1 if request.form['sick'] == 't' else 0
        pregnant                 = 1 if request.form['pregnant'] == 't' else 0
        thyroid_surgery          = 1 if request.form['thyroid_surgery'] == 't' else 0
        I131_treatment           = 1 if request.form['I131_treatment'] == 't' else 0
        query_hypothyroid        = 1 if request.form['query_hypothyroid'] == 't' else 0
        query_hyperthyroid       = 1 if request.form['query_hyperthyroid'] == 't' else 0
        lithium                  = 1 if request.form['lithium'] == 't' else 0
        goitre                   = 1 if request.form['goitre'] == 't' else 0
        tumor                    = 1 if request.form['tumor'] == 't' else 0
        hypopituitary            = 1 if request.form['hypopituitary'] == 't' else 0
        psych                    = 1 if request.form['psych'] == 't' else 0
        if (request.form['gender'] == 'M'):
            sex_F,sex_M=0,1
        else :
            sex_F,sex_M=1,0

        # Combine into input array
        input_data = np.array([[age, on_thyroxine, query_on_thyroxine, on_antithyroid_medication,
                                sick, pregnant, thyroid_surgery, I131_treatment, query_hypothyroid,
                                query_hyperthyroid, lithium, goitre, tumor, hypopituitary, psych,
                                TSH, T3, TT4, T4U, FTI,sex_M,sex_F]])

        # Normalize the input
        input_scaled = scaler.transform(input_data)
        print(input_scaled)
        # Predict
        prediction = model.predict(input_scaled)
        print(prediction)
        predicted_class = prediction[0]
        return render_template('result.html', prediction_text=f"{predicted_class}",description=des[predicted_class])

if __name__ == "__main__":
    app.run()
