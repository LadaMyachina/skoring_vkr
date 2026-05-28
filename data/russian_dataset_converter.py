"""
Russian Credit Dataset Converter

Converts US credit dataset to Russian credit dataset with:
- RUB currency instead of USD
- Russian regions instead of US states
- Realistic Russian income/loan levels
- Exchange-rate resilient scaling (relative values, not fixed exchange rate)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

RUSSIAN_REGIONS = {
    "MOSCOW": {"weight": 0.15, "income_multiplier": 1.8, "name_ru": "Москва"},
    "ST_PETERSBURG": {
        "weight": 0.08,
        "income_multiplier": 1.5,
        "name_ru": "Санкт-Петербург",
    },
    "MOSCOW_OBLAST": {
        "weight": 0.07,
        "income_multiplier": 1.2,
        "name_ru": "Московская область",
    },
    "NOVOSIBIRSK": {"weight": 0.04, "income_multiplier": 1.0, "name_ru": "Новосибирск"},
    "EKATERINBURG": {
        "weight": 0.04,
        "income_multiplier": 1.0,
        "name_ru": "Екатеринбург",
    },
    "KAZAN": {"weight": 0.03, "income_multiplier": 1.0, "name_ru": "Казань"},
    "NIZHNY_NOVGOROD": {
        "weight": 0.03,
        "income_multiplier": 0.95,
        "name_ru": "Нижний Новгород",
    },
    "CHELYABINSK": {"weight": 0.03, "income_multiplier": 0.95, "name_ru": "Челябинск"},
    "OMSK": {"weight": 0.02, "income_multiplier": 0.9, "name_ru": "Омск"},
    "SAMARA": {"weight": 0.02, "income_multiplier": 0.9, "name_ru": "Самара"},
    "KRASNODAR": {"weight": 0.03, "income_multiplier": 0.85, "name_ru": "Краснодар"},
    "URAL_REGION": {
        "weight": 0.05,
        "income_multiplier": 1.0,
        "name_ru": "Уральский регион",
    },
    "SIBERIA": {"weight": 0.06, "income_multiplier": 0.85, "name_ru": "Сибирь"},
    "FAR_EAST": {"weight": 0.03, "income_multiplier": 1.1, "name_ru": "Дальний Восток"},
    "OTHER_REGIONS": {
        "weight": 0.32,
        "income_multiplier": 0.75,
        "name_ru": "Другие регионы",
    },
}

RUSSIAN_LOAN_INTENTS = {
    "PERSONAL": {"translation": "Личные нужды", "typical_rate": 1.0},
    "EDUCATION": {"translation": "Образование", "typical_rate": 0.95},
    "MEDICAL": {"translation": "Медицинские услуги", "typical_rate": 0.9},
    "VENTURE": {"translation": "Бизнес/Предпринимательство", "typical_rate": 1.1},
    "HOMEIMPROVEMENT": {"translation": "Ремонт жилья", "typical_rate": 0.85},
    "DEBTCONSOLIDATION": {"translation": "Рефинансирование", "typical_rate": 1.05},
}

GRADE_BASE_RATES = {
    "A": 0.09,
    "B": 0.12,
    "C": 0.16,
    "D": 0.20,
    "E": 0.24,
    "F": 0.28,
    "G": 0.32,
}


def assign_russian_region(series: pd.Series, random_state: int = 42) -> pd.Series:
    """Assign Russian regions based on probabilities."""
    np.random.seed(random_state)
    regions = list(RUSSIAN_REGIONS.keys())
    weights = [RUSSIAN_REGIONS[r]["weight"] for r in regions]
    weights = np.array(weights) / sum(weights)
    return np.random.choice(regions, size=len(series), p=weights)


def convert_income_to_rub(us_income: pd.Series, region: pd.Series) -> pd.Series:
    """
    Convert US income to RUB with regional adjustments.

    Uses exchange-rate resilient approach:
    - Base conversion: USD to RUB (approximate 1:80 historical rate)
    - Regional income multipliers to reflect Russian economic geography

    Note: This maintains RELATIVE relationships while adapting to Russian context.
    The model will learn patterns in RUB, not tied to specific exchange rates.
    """
    usd_to_rub_base = 80.0

    rub_income = us_income * usd_to_rub_base

    region_multipliers = region.map(
        lambda r: RUSSIAN_REGIONS.get(r, {}).get("income_multiplier", 1.0)
    )

    rub_income = rub_income * region_multipliers

    rub_income = rub_income.clip(lower=200000, upper=10000000)

    return rub_income.astype(int)


def convert_loan_amount_to_rub(us_amount: pd.Series, us_income: pd.Series) -> pd.Series:
    """
    Convert loan amounts to RUB maintaining similar loan-to-income ratios.

    Russian loan amounts typically range from 50,000 to 5,000,000 RUB.
    """
    usd_to_rub_base = 80.0

    rub_amount = us_amount * usd_to_rub_base

    rub_amount = rub_amount.clip(lower=50000, upper=10000000)

    return rub_amount.astype(int)


def adjust_interest_rate(
    us_rate: pd.Series, loan_grade: pd.Series, region: pd.Series
) -> pd.Series:
    """
    Adjust interest rates to Russian market levels.

    Russian market rates are typically 2-4% higher than US rates
    due to higher inflation and risk premiums.
    """
    base_russian_rates = loan_grade.map(GRADE_BASE_RATES)

    region_adjustment = region.map(
        lambda r: RUSSIAN_REGIONS.get(r, {}).get("income_multiplier", 1.0)
    )

    risk_adjustment = np.where(
        region_adjustment < 0.9, 0.015, np.where(region_adjustment > 1.2, -0.01, 0)
    )

    russian_rate = base_russian_rates + 0.02 + risk_adjustment

    russian_rate = russian_rate.fillna(base_russian_rates.mean() + 0.02)

    russian_rate = russian_rate.clip(0.05, 0.35)

    return (russian_rate * 100).round(2)


def create_russian_credit_dataset(
    input_path: str, output_path: str, conversion_ratio: float = 80.0, seed: int = 42
) -> pd.DataFrame:
    """
    Main function to create Russian credit dataset from US dataset.

    Args:
        input_path: Path to original US credit dataset (CSV)
        output_path: Path to save Russian credit dataset (CSV)
        conversion_ratio: USD to RUB conversion ratio (for reference)
        seed: Random seed for reproducibility

    Returns:
        DataFrame with Russian credit data
    """
    logger.info(f"Loading US credit dataset from {input_path}")

    df_us = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df_us)} rows with columns: {list(df_us.columns)}")

    df_ru = df_us.copy()

    df_ru["region"] = assign_russian_region(df_ru["person_age"], random_state=seed)
    logger.info("Assigned Russian regions")

    df_ru["person_income"] = convert_income_to_rub(
        df_us["person_income"], df_ru["region"]
    )
    logger.info("Converted income to RUB")

    df_ru["loan_amnt"] = convert_loan_amount_to_rub(
        df_us["loan_amnt"], df_us["person_income"]
    )
    logger.info("Converted loan amounts to RUB")

    df_ru["loan_int_rate"] = adjust_interest_rate(
        df_us["loan_int_rate"], df_ru["loan_grade"], df_ru["region"]
    )
    logger.info("Adjusted interest rates for Russian market")

    df_ru["region_name_ru"] = df_ru["region"].map(
        lambda r: RUSSIAN_REGIONS.get(r, {}).get("name_ru", r)
    )

    df_ru["loan_intent_ru"] = df_ru["loan_intent"].map(
        lambda i: RUSSIAN_LOAN_INTENTS.get(i, {}).get("translation", i)
    )

    logger.info(f"Saving Russian credit dataset to {output_path}")
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    df_ru.to_csv(output_path, index=False, encoding="utf-8")
    logger.info(f"Saved {len(df_ru)} rows to {output_path}")

    print("\n" + "=" * 60)
    print("=" * 60)
    print("RUSSIAN CREDIT DATASET SUMMARY")
    print("=" * 60)
    print(f"Total records: {len(df_ru)}")
    print(f"Default rate: {df_ru['loan_status'].mean()*100:.2f}%")
    print()
    print("Region distribution:")
    region_counts = df_ru["region"].value_counts()
    for region, count in region_counts.items():
        pct = count / len(df_ru) * 100
        print(f"  {region}: {count} ({pct:.1f}%)")
    print()
    print("Income statistics (RUB):")
    print(f"  Min: {df_ru['person_income'].min():,.0f}")
    print(f"  Max: {df_ru['person_income'].max():,.0f}")
    print(f"  Mean: {df_ru['person_income'].mean():,.0f}")
    print(f"  Median: {df_ru['person_income'].median():,.0f}")
    print()
    print("Loan amount statistics (RUB):")
    print(f"  Min: {df_ru['loan_amnt'].min():,.0f}")
    print(f"  Max: {df_ru['loan_amnt'].max():,.0f}")
    print(f"  Mean: {df_ru['loan_amnt'].mean():,.0f}")
    print(f"  Median: {df_ru['loan_amnt'].median():,.0f}")
    print()
    print("Interest rate statistics (%):")
    print(f"  Min: {df_ru['loan_int_rate'].min():.2f}")
    print(f"  Max: {df_ru['loan_int_rate'].max():.2f}")
    print(f"  Mean: {df_ru['loan_int_rate'].mean():.2f}")
    print(f"  Median: {df_ru['loan_int_rate'].median():.2f}")
    print("=" * 60)

    return df_ru


def generate_sample_api_request(df: pd.DataFrame, n_samples: int = 5) -> list:
    """Generate sample API request payloads for testing."""
    samples = df.sample(n=n_samples, random_state=42)

    api_requests = []
    for _, row in samples.iterrows():
        request = {
            "person_age": int(row["person_age"]),
            "person_income": int(row["person_income"]),
            "person_home_ownership": row["person_home_ownership"],
            "person_emp_length": (
                float(row["person_emp_length"])
                if pd.notna(row["person_emp_length"])
                else None
            ),
            "loan_intent": row["loan_intent"],
            "loan_grade": row["loan_grade"],
            "loan_amnt": int(row["loan_amnt"]),
            "loan_int_rate": (
                float(row["loan_int_rate"]) if pd.notna(row["loan_int_rate"]) else None
            ),
            "cb_person_default_on_file": row["cb_person_default_on_file"],
            "cb_person_cred_hist_length": int(row["cb_person_cred_hist_length"]),
            "region": row["region"],
        }
        api_requests.append(request)

    return api_requests


if __name__ == "__main__":
    import json

    input_path = Path(__file__).parent.parent / "data" / "raw" / "credit_data.csv"
    output_path = (
        Path(__file__).parent.parent / "data" / "raw" / "credit_data_russian.csv"
    )

    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        logger.info("Please ensure credit_data.csv exists in data/raw/")
    else:
        df_russian = create_russian_credit_dataset(
            input_path=str(input_path),
            output_path=str(output_path),
            conversion_ratio=80.0,
            seed=42,
        )

        sample_requests = generate_sample_api_request(df_russian, n_samples=3)

        sample_output_path = (
            Path(__file__).parent.parent / "test_data" / "russian_sample_requests.json"
        )
        sample_output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(sample_output_path, "w", encoding="utf-8") as f:
            json.dump(sample_requests, f, ensure_ascii=False, indent=2)

        logger.info(f"Sample API requests saved to {sample_output_path}")
