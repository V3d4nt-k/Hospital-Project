"""Select by validation MAE, then evaluate once on unseen ages."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from generate_data import CSV, RULES, generate


def train():
    data = pd.read_csv(CSV) if CSV.exists() else generate()
    x = data.drop(columns="total_cost")
    y = data.total_cost
    # Each treatment puts every fifth age in the same group.
    start = x.treatment.map({name: r[1] for name, r in RULES.items()})
    group = (x.age - start) % 5
    fit, valid = group < 3, group == 3
    train_rows, test = group < 4, group == 4
    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=60, random_state=42),
    }
    models, errors = {}, {}
    for name, estimator in candidates.items():
        # Fit category encoding inside each training pipeline.
        encoder = ColumnTransformer(
            [("labels", OneHotEncoder(handle_unknown="ignore"),
              ["treatment", "hospital", "room_type", "existing_illness"])],
            remainder="passthrough", sparse_threshold=0)
        model = make_pipeline(encoder, estimator)
        model.fit(x[fit], y[fit])
        errors[name] = mean_absolute_error(y[valid], model.predict(x[valid]))
        models[name] = model

    winner = min(errors, key=errors.get)
    scores = []
    for name, model in models.items():
        model.fit(x[train_rows], y[train_rows])
        pred = model.predict(x[test])
        scores.append([name, errors[name], mean_absolute_error(y[test], pred),
                       root_mean_squared_error(y[test], pred), r2_score(y[test], pred)])
    table = pd.DataFrame(scores, columns=["Model", "Validation MAE", "MAE",
                                          "RMSE", "R²"])
    return models[winner], winner, table


if __name__ == "__main__":
    _, winner, table = train()
    print(table.round(4).to_string(index=False))
    print("Selected by validation MAE:", winner)
