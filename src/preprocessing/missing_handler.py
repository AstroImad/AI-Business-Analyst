from collections.abc import Sequence

import pandas as pd
from sklearn.impute import SimpleImputer


def prepare_numeric_data(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    target: str,
    predictors: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, SimpleImputer]:
    """Return prepared training predictors, validation predictors, targets, and imputer."""
    predictor_columns = list(predictors)
    if not predictor_columns or target in predictor_columns:
        raise ValueError("Select at least one predictor and exclude the target column.")

    labeled_training = training.loc[training[target].notna()]
    if labeled_training.empty:
        raise ValueError("Training data must contain at least one known target value.")

    training_predictors = labeled_training[predictor_columns]
    validation_predictors = validation[predictor_columns]
    missing_columns = training_predictors.columns[training_predictors.isna().all()]
    if len(missing_columns):
        names = ", ".join(missing_columns)
        raise ValueError(f"Cannot calculate a training median for: {names}.")

    imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
    prepared_training = imputer.fit_transform(training_predictors)
    prepared_validation = imputer.transform(validation_predictors)
    return prepared_training, prepared_validation, labeled_training[target], imputer
