import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
import yaml
from typing import Optional, Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load configuration from YAML file.

    Args:
        config_path: Path to config file. If None, uses default path.

    Returns:
        Configuration dictionary
    """
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def get_paths(config: Optional[Dict[str, Any]] = None) -> tuple:
    """Get data and output paths from config.

    Args:
        config: Configuration dictionary. If None, loads default config.

    Returns:
        Tuple of (data_path, output_dir)
    """
    if config is None:
        config = load_config()

    project_root = Path(__file__).parent.parent.parent

    data_path = project_root / config["paths"]["data_raw"] / "credit_data.csv"
    output_dir = project_root / "models" / "experiments" / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    return data_path, output_dir


def load_data(data_path: Optional[Path] = None) -> pd.DataFrame:
    """Load data from CSV file.

    Args:
        data_path: Path to CSV file. If None, uses path from config.

    Returns:
        DataFrame with loaded data
    """
    if data_path is None:
        data_path, _ = get_paths()

    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


def analyze_basic_info(df):
    logger.info("\n=== Basic Info ===")
    logger.info(f"Shape: {df.shape}")
    logger.info(f"\nData types:\n{df.dtypes}")
    logger.info(f"\nMissing values:\n{df.isnull().sum()}")
    logger.info(f"\nBasic statistics:\n{df.describe()}")
    return df


def analyze_target_distribution(df, output_dir: Path = None):
    target = "loan_status"
    logger.info(f"\n=== Target Distribution ({target}) ===")
    target_counts = df[target].value_counts()
    target_pct = df[target].value_counts(normalize=True) * 100

    logger.info(f"\nCount:\n{target_counts}")
    logger.info(f"\nPercentage:\n{target_pct}")

    imbalance_ratio = target_counts[0] / target_counts[1]
    logger.info(f"\nImbalance ratio (majority/minority): {imbalance_ratio:.2f}")

    if imbalance_ratio > 2:
        logger.warning(
            f"Significant class imbalance detected! Ratio: {imbalance_ratio:.2f}"
        )

    if output_dir is None:
        _, output_dir = get_paths()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.countplot(data=df, x=target, ax=ax)
    ax.set_title("Target Distribution (loan_status)")
    ax.set_xlabel("Loan Status (0: Good, 1: Default)")
    ax.set_ylabel("Count")
    for i, v in enumerate(target_counts):
        ax.text(i, v + 0.5, str(v), ha="center")
    plt.tight_layout()
    plt.savefig(output_dir / "target_distribution.png")
    plt.close()
    logger.info(
        f"Saved target distribution plot to {output_dir / 'target_distribution.png'}"
    )


def analyze_numeric_features(df, output_dir: Path = None):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "loan_status"]

    logger.info(f"\n=== Numeric Features Analysis ===")
    logger.info(f"Numeric features: {numeric_cols}")

    for col in numeric_cols:
        logger.info(f"\n{col}:")
        logger.info(f"  Min: {df[col].min():.2f}")
        logger.info(f"  Max: {df[col].max():.2f}")
        logger.info(f"  Mean: {df[col].mean():.2f}")
        logger.info(f"  Median: {df[col].median():.2f}")
        logger.info(f"  Std: {df[col].std():.2f}")

    if output_dir is None:
        _, output_dir = get_paths()

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()

    for i, col in enumerate(numeric_cols):
        if i < len(axes):
            sns.histplot(data=df, x=col, hue="loan_status", kde=True, ax=axes[i])
            axes[i].set_title(f"Distribution of {col}")

    plt.tight_layout()
    plt.savefig(output_dir / "numeric_distributions.png")
    plt.close()
    logger.info(
        f"Saved numeric distributions to {output_dir / 'numeric_distributions.png'}"
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df[numeric_cols + ["loan_status"]].corr(), annot=True, fmt=".2f", ax=ax)
    ax.set_title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_matrix.png")
    plt.close()
    logger.info(f"Saved correlation matrix to {output_dir / 'correlation_matrix.png'}")


def analyze_categorical_features(df, output_dir: Path = None):
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    logger.info(f"\n=== Categorical Features Analysis ===")
    logger.info(f"Categorical features: {categorical_cols}")

    if output_dir is None:
        _, output_dir = get_paths()

    for col in categorical_cols:
        logger.info(f"\n{col}:")
        value_counts = df[col].value_counts()
        logger.info(f"  Unique values: {df[col].nunique()}")
        logger.info(f"  Value counts:\n{value_counts}")

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.countplot(data=df, x=col, hue="loan_status", ax=ax)
        ax.set_title(f"Distribution of {col} by Loan Status")
        ax.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / f"{col}_distribution.png")
        plt.close()
        logger.info(
            f"Saved {col} distribution to {output_dir / f'{col}_distribution.png'}"
        )


def analyze_outliers(df, output_dir: Path = None):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "loan_status"]

    logger.info(f"\n=== Outlier Detection ===")

    if output_dir is None:
        _, output_dir = get_paths()

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()

    for i, col in enumerate(numeric_cols):
        if i < len(axes):
            sns.boxplot(data=df, y=col, ax=axes[i])
            axes[i].set_title(f"Boxplot of {col}")

    plt.tight_layout()
    plt.savefig(output_dir / "outliers.png")
    plt.close()
    logger.info(f"Saved outlier analysis to {output_dir / 'outliers.png'}")


def generate_report(df, output_dir: Path = None):
    report = f"""
# Credit Dataset Analysis Report

## Dataset Overview
- Number of rows: {len(df)}
- Number of columns: {len(df.columns)}
- Missing values: {df.isnull().sum().sum()}

## Target Variable (loan_status)
- Class 0 (Good): {df['loan_status'].value_counts()[0]} ({df['loan_status'].value_counts(normalize=True)[0]*100:.1f}%)
- Class 1 (Default): {df['loan_status'].value_counts()[1]} ({df['loan_status'].value_counts(normalize=True)[1]*100:.1f}%)
- Imbalance Ratio: {df['loan_status'].value_counts()[0] / df['loan_status'].value_counts()[1]:.2f}

## Numeric Features
"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "loan_status"]

    for col in numeric_cols:
        report += f"\n### {col}\n"
        report += f"- Min: {df[col].min():.2f}\n"
        report += f"- Max: {df[col].max():.2f}\n"
        report += f"- Mean: {df[col].mean():.2f}\n"
        report += f"- Median: {df[col].median():.2f}\n"
        report += f"- Std: {df[col].std():.2f}\n"

    report += "\n## Categorical Features\n"
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    for col in categorical_cols:
        report += f"\n### {col}\n"
        report += f"- Unique values: {df[col].nunique()}\n"
        report += f"- Values: {', '.join(df[col].unique().astype(str))}\n"

    if output_dir is None:
        _, output_dir = get_paths()

    report_path = output_dir / "analysis_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"Saved analysis report to {report_path}")


def main(config_path: str = None):
    logger.info("Starting data analysis...")

    # Load config and get paths
    if config_path:
        config = load_config(config_path)
    else:
        config = None

    data_path, output_dir = get_paths(config)

    # Run analysis
    df = load_data(data_path)
    analyze_basic_info(df)
    analyze_target_distribution(df, output_dir)
    analyze_numeric_features(df, output_dir)
    analyze_categorical_features(df, output_dir)
    analyze_outliers(df, output_dir)
    generate_report(df, output_dir)

    logger.info("Data analysis complete!")


if __name__ == "__main__":
    main()
