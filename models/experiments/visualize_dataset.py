import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False

try:
    plt.rcParams['font.family'] = 'DejaVu Sans'
except:
    pass

DATA_PATH = Path(__file__).parent.parent.parent / 'data' / 'raw' / 'credit_data_russian.csv'
OUTPUT_DIR = Path(__file__).parent / 'visualizations'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
    'person_age',
    'person_income',
    'person_emp_length',
    'loan_amnt',
    'loan_int_rate',
    'cb_person_cred_hist_length',
]

CATEGORICAL_FEATURES = [
    'person_home_ownership',
    'loan_intent',
    'loan_grade',
    'cb_person_default_on_file',
    'region',
]

TARGET = 'loan_status'


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    print(f'Loaded {len(df)} rows, {len(df.columns)} columns')
    return df


def plot_numeric_distributions(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, col in enumerate(NUMERIC_FEATURES):
        ax = axes[i]
        ax.hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
        ax.set_title(f'Distribution of {col}')
        ax.set_xlabel(col)
        ax.set_ylabel('Frequency')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'numeric_distributions.png', dpi=150)
    plt.close()
    print('Saved: numeric_distributions.png')


def plot_numeric_boxplots(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, col in enumerate(NUMERIC_FEATURES):
        ax = axes[i]
        ax.boxplot(df[col].dropna(), vert=True)
        ax.set_title(f'Boxplot of {col}')
        ax.set_ylabel(col)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'numeric_boxplots.png', dpi=150)
    plt.close()
    print('Saved: numeric_boxplots.png')


def plot_violin_by_target(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    df_plot = df.copy()
    df_plot[TARGET] = df_plot[TARGET].map({0: 'No Default', 1: 'Default'})

    for i, col in enumerate(NUMERIC_FEATURES):
        ax = axes[i]
        sns.violinplot(data=df_plot, x=TARGET, y=col, ax=ax, palette='Set2')
        ax.set_title(f'{col} by {TARGET}')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'violinplots_by_target.png', dpi=150)
    plt.close()
    print('Saved: violinplots_by_target.png')


CATEGORY_LABELS = {
    'person_home_ownership': 'Тип владения жильём',
    'loan_intent': 'Цель кредита',
    'loan_grade': 'Кредитный grade',
    'cb_person_default_on_file': 'История дефолтов',
    'region': 'Регион',
}

FEATURE_VALUE_LABELS = {
    'person_home_ownership': {
        'OWN': 'Собственное',
        'RENT': 'Аренда',
        'MORTGAGE': 'Ипотека',
        'OTHER': 'Другое',
    },
    'loan_intent': {
        'EDUCATION': 'Образование',
        'MEDICAL': 'Медицина',
        'VENTURE': 'Бизнес',
        'DEBTCONSOLIDATION': 'Рефинансирование',
        'PERSONAL': 'Личные нужды',
        'HOMEIMPROVEMENT': 'Ремонт жилья',
    },
    'loan_grade': {
        'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D', 'E': 'E', 'F': 'F', 'G': 'G',
    },
    'cb_person_default_on_file': {
        'N': 'Нет',
        'Y': 'Да',
    },
    'region': {
        'MOSCOW': 'Москва',
        'ST_PETERSBURG': 'Санкт-Петербург',
        'MOSCOW_OBLAST': 'Московская обл.',
        'NOVOSIBIRSK': 'Новосибирск',
        'EKATERINBURG': 'Екатеринбург',
        'KAZAN': 'Казань',
        'NIZHNY_NOVGOROD': 'Нижний Новгород',
        'CHELYABINSK': 'Челябинск',
        'OMSK': 'Омск',
        'SAMARA': 'Самара',
        'KRASNODAR': 'Краснодар',
        'URAL_REGION': 'Урал',
        'SIBERIA': 'Сибирь',
        'FAR_EAST': 'Дальний Восток',
        'OTHER_REGIONS': 'Другие регионы',
    },
}


def plot_categorical_counts(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, col in enumerate(CATEGORICAL_FEATURES):
        ax = axes[i]
        counts = df[col].value_counts()
        counts.index = counts.index.map(
            lambda x: FEATURE_VALUE_LABELS.get(col, {}).get(x, x)
        )
        counts.plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
        ax.set_title(f'Распределение: {CATEGORY_LABELS.get(col, col)}')
        ax.set_xlabel(CATEGORY_LABELS.get(col, col))
        ax.set_ylabel('Количество')
        ax.tick_params(axis='x', rotation=45)

    axes[5].axis('off')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'categorical_counts.png', dpi=150)
    plt.close()
    print('Saved: categorical_counts.png')


def plot_target_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 6))

    counts = df[TARGET].value_counts()
    labels = ['No Default (0)', 'Default (1)']
    colors = ['#66b3ff', '#ff6666']

    ax.bar(labels, counts.values, color=colors, edgecolor='black')
    ax.set_title('Target Variable Distribution (loan_status)')
    ax.set_ylabel('Count')

    for i, v in enumerate(counts.values):
        ax.text(i, v + 500, f'{v}\n({v/len(df)*100:.1f}%)', ha='center')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'target_distribution.png', dpi=150)
    plt.close()
    print('Saved: target_distribution.png')


def plot_correlation_heatmap(df: pd.DataFrame):
    numeric_df = df[NUMERIC_FEATURES + [TARGET]]
    corr = numeric_df.corr()

    plt.figure(figsize=(14, 12))
    sns.heatmap(corr, annot=True, cmap='Purples', center=0, fmt='.2f', linewidths=0.5, vmin=-1, vmax=1,
                annot_kws={'size': 22}, xticklabels=True, yticklabels=True)
    plt.title('Тепловая карта корреляций числовых признаков', fontsize=16)
    plt.xticks(fontsize=22, rotation=45, ha='right')
    plt.yticks(fontsize=22, rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'correlation_heatmap.png', dpi=150)
    plt.close()
    print('Saved: correlation_heatmap.png')


def plot_categorical_vs_target(df: pd.DataFrame):
    for col in CATEGORICAL_FEATURES:
        if col == 'region':
            fig, ax = plt.subplots(figsize=(14, 8))
            ct = pd.crosstab(df[col], df[TARGET], normalize='index') * 100
            ct.index = ct.index.map(
                lambda x: FEATURE_VALUE_LABELS.get(col, {}).get(x, x)
            )
            ct.plot(kind='barh', ax=ax, color=['#66b3ff', '#ff6666'], edgecolor='black')
            ax.set_title(f'Процент дефолтов по: {CATEGORY_LABELS.get(col, col)}')
            ax.set_xlabel('Процент (%)')
            ax.set_ylabel(CATEGORY_LABELS.get(col, col))
            ax.legend(['Нет дефолта', 'Дефолт'])
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / f'categorical_vs_target_{col}.png', dpi=150)
            plt.close()
            print(f'Saved: categorical_vs_target_{col}.png')
            continue

        fig, ax = plt.subplots(figsize=(10, 6))
        ct = pd.crosstab(df[col], df[TARGET], normalize='index') * 100
        ct.index = ct.index.map(
            lambda x: FEATURE_VALUE_LABELS.get(col, {}).get(x, x)
        )
        ct.plot(kind='bar', ax=ax, color=['#66b3ff', '#ff6666'], edgecolor='black')
        ax.set_title(f'Процент дефолтов по: {CATEGORY_LABELS.get(col, col)}')
        ax.set_xlabel(CATEGORY_LABELS.get(col, col))
        ax.set_ylabel('Процент (%)')
        ax.tick_params(axis='x', rotation=45)
        ax.legend(['Нет дефолта', 'Дефолт'])
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f'categorical_vs_target_{col}.png', dpi=150)
        plt.close()
        print(f'Saved: categorical_vs_target_{col}.png')


def plot_pie_charts(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax1 = axes[0]
    df['cb_person_default_on_file'].value_counts().plot(
        kind='pie', ax=ax1, autopct='%1.1f%%', colors=['#66b3ff', '#ff6666']
    )
    ax1.set_title('Previous Default (cb_person_default_on_file)')

    ax2 = axes[1]
    df['loan_grade'].value_counts().plot(
        kind='pie', ax=ax2, autopct='%1.1f%%', colors=plt.cm.Set3.colors
    )
    ax2.set_title('Loan Grade Distribution')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'pie_charts.png', dpi=150)
    plt.close()
    print('Saved: pie_charts.png')


def plot_mean_income_by_region(df: pd.DataFrame):
    plt.figure(figsize=(12, 6))
    region_income = df.groupby('region')['person_income'].mean().sort_values(ascending=False)
    region_income.plot(kind='bar', color='steelblue', edgecolor='black')
    plt.title('Average Income by Region')
    plt.xlabel('Region')
    plt.ylabel('Average Income')
    plt.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'income_by_region.png', dpi=150)
    plt.close()
    print('Saved: income_by_region.png')


def plot_pairplot(df: pd.DataFrame):
    sample = df.sample(min(5000, len(df)), random_state=42)
    cols = ['person_age', 'person_income', 'loan_amnt', 'loan_int_rate', TARGET]
    pair_df = sample[cols]
    pair_df[TARGET] = pair_df[TARGET].map({0: 'No Default', 1: 'Default'})

    g = sns.pairplot(pair_df, hue=TARGET, palette='Set1', plot_kws={'alpha': 0.5})
    g.fig.suptitle('Pairplot of Key Features by Default Status', y=1.02)
    plt.savefig(OUTPUT_DIR / 'pairplot.png', dpi=150)
    plt.close()
    print('Saved: pairplot.png')


def main():
    print('Loading data...')
    df = load_data()

    print('\nGenerating visualizations...')
    plot_numeric_distributions(df)
    plot_numeric_boxplots(df)
    plot_violin_by_target(df)
    plot_categorical_counts(df)
    plot_target_distribution(df)
    plot_correlation_heatmap(df)
    plot_categorical_vs_target(df)
    plot_pie_charts(df)
    plot_mean_income_by_region(df)
    plot_pairplot(df)

    print(f'\nAll visualizations saved to: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
