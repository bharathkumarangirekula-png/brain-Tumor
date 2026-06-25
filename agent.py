import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime


class StrokeRiskAgent:
    def __init__(self, model_path="stroke_model.pkl", scaler_path="scaler.pkl"):
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.model = None
        self.scaler = None
        self._load_artifacts()

        # encoding maps (match `app.py`)
        self.gender_map = {"Male": 1, "Female": 0}
        self.married_map = {"Yes": 1, "No": 0}
        self.work_map = {
            "Private": 2,
            "Self-employed": 3,
            "Govt_job": 0,
            "children": 4,
            "Never_worked": 1,
        }
        self.residence_map = {"Urban": 1, "Rural": 0}
        self.smoking_map = {
            "formerly smoked": 1,
            "never smoked": 2,
            "smokes": 3,
            "Unknown": 0,
        }

    def _load_artifacts(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        if not os.path.exists(self.scaler_path):
            raise FileNotFoundError(f"Scaler not found: {self.scaler_path}")

        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)

    def _encode_value(self, value, mapping, default=None):
        if pd.isna(value):
            return default
        return mapping.get(str(value).strip(), default)

    def _row_to_array(self, row):
        # Accept pandas Series or dict-like row. Support a few column name variants.
        get = lambda names, default=None: next((row[n] for n in names if n in row and pd.notna(row[n])), default)

        gender = get(["gender", "Gender"], "Male")
        age = get(["age", "Age"], 0)
        hypertension = get(["hypertension", "Hypertension"], 0)
        heart_disease = get(["heart_disease", "heartDisease", "Heart Disease"], 0)
        ever_married = get(["ever_married", "everMarried", "Ever Married"], "No")
        work_type = get(["work_type", "workType", "Work Type"], "Private")
        residence = get(["Residence_type", "residence_type", "Residence Type", "residence"], "Urban")
        avg_glucose = get(["avg_glucose_level", "avg_glucose", "Glucose", "avg_glucose_level"], 0.0)
        bmi = get(["bmi", "BMI"], 0.0)
        smoking = get(["smoking_status", "smoking", "Smoking Status"], "Unknown")

        encoded = np.array([
            self._encode_value(gender, self.gender_map, 1),
            float(age),
            int(hypertension),
            int(heart_disease),
            self._encode_value(ever_married, self.married_map, 0),
            self._encode_value(work_type, self.work_map, 2),
            self._encode_value(residence, self.residence_map, 1),
            float(avg_glucose) if (avg_glucose is not None and avg_glucose != "N/A") else 0.0,
            float(bmi) if (bmi is not None and bmi != "N/A") else 0.0,
            self._encode_value(smoking, self.smoking_map, 0),
        ]).reshape(1, -1)

        return encoded

    def predict_row(self, row):
        arr = self._row_to_array(row)
        scaled = self.scaler.transform(arr)
        pred = int(self.model.predict(scaled)[0])
        prob = float(self.model.predict_proba(scaled)[0][1])
        return {"prediction": pred, "probability": prob}

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        records = []
        for _, row in df.iterrows():
            out = self.predict_row(row)
            records.append(out)

        preds = pd.DataFrame(records)
        result = pd.concat([df.reset_index(drop=True), preds], axis=1)
        return result

    def generate_report_rows(self, df_with_preds: pd.DataFrame) -> pd.DataFrame:
        # Create monitoring-style report rows
        rows = []
        for _, r in df_with_preds.iterrows():
            rows.append(
                {
                    "Date": datetime.now(),
                    "Age": r.get("age", r.get("Age")),
                    "Glucose": r.get("avg_glucose_level", r.get("avg_glucose", 0.0)),
                    "BMI": r.get("bmi", r.get("BMI", 0.0)),
                    "Risk": int(r["prediction"]),
                    "Probability": round(float(r["probability"]), 4),
                }
            )

        return pd.DataFrame(rows)

    def append_monitoring(self, report_df: pd.DataFrame, path: str = "monitoring_records.csv"):
        if os.path.exists(path):
            old = pd.read_csv(path)
            out = pd.concat([old, report_df], ignore_index=True)
        else:
            out = report_df

        out.to_csv(path, index=False)
        return out


if __name__ == "__main__":
    print("StrokeRiskAgent module. Use from Python or run the CLI 'run_agent.py'.")
