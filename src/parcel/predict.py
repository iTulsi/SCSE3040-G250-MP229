"""Holdout predictions from the saved champion model.

Run from the repository root:  python -m src.parcel.predict
"""

import joblib
import pandas as pd


def predict_holdout(
    model_path="models/model.joblib",
    holdout_path="data/raw/holdout_features.csv",
    output_path="predictions/holdout_predictions.csv",
):
    model = joblib.load(model_path)
    holdout = pd.read_csv(holdout_path)
    features = list(model.feature_names_in_)

    result = pd.DataFrame(
        {
            "record_id": holdout["record_id"],
            "prediction": model.predict(holdout[features]),
        }
    )
    result.to_csv(output_path, index=False)
    return result


if __name__ == "__main__":
    rows = predict_holdout()
    print(f"saved {len(rows)} predictions")
