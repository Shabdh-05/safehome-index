import os
import pandas as pd
import numpy as np
import re
from flask import Flask, render_template, request, flash
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

app = Flask(__name__)
app.secret_key = "super_secret"

def clean_columns(df):
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('-', '_')
    return df

##### FLOOD DATA - TAB-SEPARATED!
df_flood = pd.read_csv("flood.csv", sep="\t")
df_flood = clean_columns(df_flood)
# Find/rename flood risk column
for col in df_flood.columns:
    if re.fullmatch(r'flood[_\s]*risk|floodprobability', col):
        df_flood = df_flood.rename(columns={col: 'flood_risk'})
print("Flood CSV columns:", list(df_flood.columns))

FLOOD_TARGET = "flood_risk"
FLOOD_FEATURES = [c for c in df_flood.columns if c != FLOOD_TARGET]
Xf = df_flood[FLOOD_FEATURES]
yf_raw = df_flood[FLOOD_TARGET]
if not set(np.unique(yf_raw)).issubset({0,1}):
    yf = (yf_raw >= 0.5).astype(int)
else:
    yf = yf_raw.astype(int)

Xf_train, Xf_test, yf_train, yf_test = train_test_split(
    Xf, yf, test_size=0.2, random_state=42
)
flood_model = RandomForestClassifier(n_estimators=200, random_state=42)
flood_model.fit(Xf_train, yf_train)
flood_acc = accuracy_score(yf_test, flood_model.predict(Xf_test))

##### REAL ESTATE DATA - TAB-SEPARATED!
df_house = pd.read_csv("realestate.csv", sep="\t")
df_house = clean_columns(df_house)
print('House CSV columns:', list(df_house.columns))

rename_dict = {}
for c in df_house.columns:
    l = c.lower().replace('-', '_').replace(' ', '_')
    if re.search(r'trans.*date', l): rename_dict[c] = 'transaction_date'
    elif re.search(r'house.*age', l): rename_dict[c] = 'house_age'
    elif re.search(r'mrt.*station|mrt_distance', l): rename_dict[c] = 'mrt_distance'
    elif 'convenience' in l: rename_dict[c] = 'convenience_stores'
    elif 'lat' in l: rename_dict[c] = 'latitude'
    elif 'lon' in l: rename_dict[c] = 'longitude'
    elif 'price' in l: rename_dict[c] = 'house_price'
df_house = df_house.rename(columns=rename_dict)
print("Final House CSV columns:", list(df_house.columns))

HOUSE_FEATS = [
    "transaction_date", "house_age", "mrt_distance",
    "convenience_stores", "latitude", "longitude"
]
HOUSE_TARGET = "house_price"
Xh = df_house[HOUSE_FEATS]
yh = df_house[HOUSE_TARGET]
Xh_train, Xh_test, yh_train, yh_test = train_test_split(
    Xh, yh, test_size=0.2, random_state=42)
house_model = RandomForestRegressor(n_estimators=200, random_state=42)
house_model.fit(Xh_train, yh_train)
mse = mean_squared_error(yh_test, house_model.predict(Xh_test))
r2 = r2_score(yh_test, house_model.predict(Xh_test))

def compute_safe_index(price, flood_prob):
    idx = 0.5 * (1 - flood_prob) + 0.5 * (min(1, price / 200))
    return round(100 * idx)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/flood", methods=["GET", "POST"])
def predict_flood():
    prediction = None
    prob = None
    input_values = {c: "" for c in FLOOD_FEATURES}
    if request.method == "POST":
        try:
            for c in FLOOD_FEATURES:
                input_values[c] = request.form.get(c, "")
            feats = [float(input_values[c]) for c in FLOOD_FEATURES]
            pred = flood_model.predict([feats])[0]
            prob = float(flood_model.predict_proba([feats])[0][1])
            prediction = "High Flood Risk ⚠️" if pred == 1 else "Low Flood Risk ✅"
        except Exception as e:
            flash(f"Flood prediction error: {str(e)}", "danger")
    return render_template(
        "flood.html",
        FLOOD_FEATURES=FLOOD_FEATURES,
        input_values=input_values,
        prediction=prediction,
        prob=round(prob,3) if prob is not None else None,
        accuracy=round(flood_acc,3)
    )

@app.route("/predict", methods=["GET", "POST"])
def predict_price():
    result = {}
    input_r = {k: "" for k in HOUSE_FEATS}
    flood_val = {}
    form_valid = True
    real_feats = []

    if request.method == "POST":
        try:
            for k in HOUSE_FEATS:
                inp_val = request.form.get(k, "")
                if k == "transaction_date" and inp_val:
                    # Expect yyyy-mm-dd or yyyy-mm
                    try:
                        parts = inp_val.split('-')
                        year = float(parts[0])
                        month = float(parts[1]) if len(parts) > 1 else 1
                        day = float(parts[2]) if len(parts) > 2 else 1
                        # Fractional representation: year + (month-1)/12 + (day-1)/365
                        td_num = year + (month - 1) / 12 + (day - 1) / 365
                        real_feats.append(td_num)
                    except Exception:
                        form_valid = False
                        flash("Invalid date format, expected yyyy-mm-dd", "danger")
                    input_r[k] = inp_val
                else:
                    input_r[k] = inp_val
                    if inp_val != "":
                        real_feats.append(float(inp_val))
                    else:
                        form_valid = False
                        flash(f"Missing value for {k.replace('_',' ').capitalize()}", "danger")
            if not form_valid:
                raise ValueError("Form validation failed")
            base_price = float(house_model.predict([real_feats])[0])

            for f in FLOOD_FEATURES:
                flood_val[f] = float(request.form.get(f, df_flood[f].mean()))
            flood_feats = [flood_val[f] for f in FLOOD_FEATURES]
            flood_prob = float(flood_model.predict_proba([flood_feats])[0][1])

            penalty = 0.4
            adjusted_price = base_price * (1 - penalty * flood_prob)
            relation_text = f"Adjusted Price = Base Price × (1 - {int(penalty*100)}% × Flood Probability)"
            result = {
                "base_price": round(base_price,2),
                "flood_prob": round(flood_prob,3),
                "penalty_pct": int(penalty*100),
                "adjusted_price": round(adjusted_price,2),
                "relation_text": relation_text,
                "safe_index": compute_safe_index(adjusted_price, flood_prob)
            }
        except Exception as e:
            flash(f"Prediction error: {str(e)}", "danger")
    return render_template(
        "predict.html",
        HOUSE_FEATS=HOUSE_FEATS,
        FLOOD_FEATURES=FLOOD_FEATURES,
        input_r=input_r,
        flood_val=flood_val,
        result=result,
        mse=round(mse,2),
        r2=round(r2,2)
    )

@app.route("/anomalies")
def anomalies():
    preds = house_model.predict(Xh)
    errors = np.abs(yh - preds)
    anom_thresh = np.percentile(errors, 95)
    anomalies = df_house.loc[errors >= anom_thresh, HOUSE_FEATS + [HOUSE_TARGET]].copy()
    anomalies["predicted_price"] = preds[errors >= anom_thresh]
    anomalies["error"] = errors[errors >= anom_thresh]
    return render_template(
        "anomalies.html",
        records=anomalies.round(2).to_dict(orient='records')
    )

@app.route("/root_cause", methods=["GET", "POST"])
def root_cause():
    why_chain = [
        "Why 1: Price not properly discounted for high flood risk in certain areas.",
        "Why 2: Unique cases with unusual feature combinations.",
        "Why 3: Flood risk data distribution skew.",
        "Why 4: Possibly location or amenity information is imperfect.",
        "Why 5: Model unable to generalize to rare outlier conditions."
    ]
    return render_template("root_cause.html", why_chain=why_chain)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
