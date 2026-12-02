import pytest

from src import config, data_loader
from src.model_training import train_and_evaluate


@pytest.fixture(scope="session")
def demo_df():
    return data_loader.generate_synthetic_dataset(1500, seed=3)


@pytest.fixture(scope="session")
def bundle(demo_df):
    return train_and_evaluate(demo_df, data_loader.SYNTHETIC_INFO)


@pytest.fixture()
def applicant():
    return dict(
        age=34, employment_status="Salaried", employment_years=6.0, annual_income=800000.0,
        loan_amount=400000.0, loan_term_months=36, credit_history="Good", monthly_obligations=6000.0,
        num_existing_loans=1, savings_level="Moderate",
    )
