import io

import numpy as np
import pandas as pd
import pytest

from src import config, data_loader


def test_synthetic_dataset_schema_and_determinism():
    a = data_loader.generate_synthetic_dataset(500, seed=1)
    b = data_loader.generate_synthetic_dataset(500, seed=1)
    assert list(a.columns) == config.RAW_FEATURES + [config.TARGET_COL]
    pd.testing.assert_frame_equal(a, b)
    assert 0.1 < a[config.TARGET_COL].mean() < 0.5


def test_valid_dataset_passes(demo_df):
    r = data_loader.validate_dataset(demo_df)
    assert r.ok and r.cleaned is not None and set(r.cleaned[config.TARGET_COL]) == {0, 1}


def test_column_names_are_normalised(demo_df):
    renamed = demo_df.rename(columns={"annual_income": "Annual Income", "default": "Default"})
    assert data_loader.validate_dataset(renamed, "Default").ok


def test_missing_columns_reported(demo_df):
    r = data_loader.validate_dataset(demo_df.drop(columns=["age", "loan_amount"]))
    assert not r.ok and "age" in r.errors[0] and "loan_amount" in r.errors[0]


def test_missing_target_reported(demo_df):
    r = data_loader.validate_dataset(demo_df.drop(columns=["default"]))
    assert not r.ok and "Target column" in r.errors[0]


def test_non_binary_target_rejected(demo_df):
    df = demo_df.copy()
    df["default"] = np.arange(len(df)) % 3
    assert not data_loader.validate_dataset(df).ok


def test_text_target_needs_positive_label(demo_df):
    df = demo_df.copy()
    df["default"] = df["default"].map({0: "good", 1: "bad"})
    assert not data_loader.validate_dataset(df).ok
    r = data_loader.validate_dataset(df, positive_label="bad")
    assert r.ok and r.cleaned["default"].mean() == pytest.approx((demo_df["default"] == 1).mean())


def test_non_numeric_column_rejected(demo_df):
    df = demo_df.copy().astype({"annual_income": object})
    df.loc[: len(df) // 4, "annual_income"] = "lots"
    r = data_loader.validate_dataset(df)
    assert not r.ok and "annual_income" in r.errors[0]


def test_few_invalid_rows_removed_with_warning(demo_df):
    df = demo_df.copy()
    df.loc[:4, "age"] = 5
    r = data_loader.validate_dataset(df)
    assert r.ok and len(r.cleaned) == len(df) - 5 and any("invalid" in w for w in r.warnings)


def test_too_many_invalid_rows_rejected(demo_df):
    df = demo_df.copy()
    df.loc[: len(df) // 5, "age"] = -1
    assert not data_loader.validate_dataset(df).ok


def test_too_few_rows_and_empty():
    assert not data_loader.validate_dataset(data_loader.generate_synthetic_dataset(100)).ok
    assert not data_loader.validate_dataset(pd.DataFrame()).ok


def test_read_csv_errors():
    with pytest.raises(ValueError, match="empty"):
        data_loader.read_uploaded_csv(io.BytesIO(b""))
    with pytest.raises(ValueError):
        data_loader.read_uploaded_csv(io.BytesIO(b"a,b,c\n"))
    df = data_loader.read_uploaded_csv(io.BytesIO(b"a,b\n1,2\n"))
    assert df.shape == (1, 2)
