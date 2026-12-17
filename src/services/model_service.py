import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.preprocessing.missing_handler import prepare_numeric_data


def train_baseline(data: pd.DataFrame, target_index: int) -> dict:
    if not 0 <= target_index < len(data.columns):
        raise ValueError("The selected prediction target was not found.")

    # Use positions internally so Excel headers with the same display name stay distinct.
    target = str(target_index)
    data = data.set_axis([str(index) for index in range(len(data.columns))], axis="columns")
    labeled = data.replace([np.inf, -np.inf], np.nan).dropna(subset=[target])
    labels = labeled[target]
    distinct = labels.nunique()
    if distinct < 2:
        raise ValueError("The prediction target needs at least two distinct known values.")
    if len(labeled) < 5:
        raise ValueError("Model training requires at least five rows with a known target value.")

    classification = distinct == 2 or is_bool_dtype(labels) or not is_numeric_dtype(labels)
    test_size = max(1, (len(labeled) + 4) // 5)
    if classification:
        if labels.value_counts().min() < 2:
            raise ValueError("Classification requires at least two rows for each target class.")
        encoded_labels, class_labels = pd.factorize(labels)
        labeled = labeled.assign(**{target: encoded_labels})
        test_size = max(test_size, distinct)

    training, validation = train_test_split(
        labeled, test_size=test_size, random_state=42,
        stratify=labeled[target] if classification else None,
    )
    predictors = training.drop(columns=target).select_dtypes(include=["number"])
    predictors = predictors.dropna(axis="columns", how="all").columns.tolist()
    if not predictors:
        raise ValueError("Model training requires a numeric predictor with values in the training rows.")
    train_x, validation_x, train_y, _ = prepare_numeric_data(training, validation, target, predictors)

    if classification:
        model = DecisionTreeClassifier(max_depth=3, random_state=42)
        metric_name, score = "Accuracy", accuracy_score
        baseline_prediction = train_y.mode().iloc[0]
    else:
        model = DecisionTreeRegressor(max_depth=3, random_state=42)
        metric_name, score = "Mean absolute error", mean_absolute_error
        baseline_prediction = train_y.median()

    model.fit(train_x, train_y)
    actual = validation[target]
    predicted = model.predict(validation_x)
    if classification:
        example_actual = class_labels.take(actual.iloc[:10]).map(str).tolist()
        example_predicted = class_labels.take(predicted[:10]).map(str).tolist()
    else:
        example_actual = actual.iloc[:10].tolist()
        example_predicted = predicted[:10].tolist()

    return {
        "task": "Classification" if classification else "Regression",
        "metric": metric_name,
        "score": float(score(actual, predicted)),
        "baseline_score": float(score(actual, np.full(len(validation), baseline_prediction))),
        "prediction_examples": [
            {"Actual": observed, "Predicted": estimate}
            for observed, estimate in zip(example_actual, example_predicted, strict=True)
        ],
        "training_rows": len(training),
        "validation_rows": len(validation),
        "excluded_rows": len(data) - len(labeled),
        "predictor_count": len(predictors),
    }
