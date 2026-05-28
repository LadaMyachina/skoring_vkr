import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_style('whitegrid')
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'DejaVu Sans'

DATA_PATH = Path('C:/vkr/data/raw/credit_data_russian.csv')
OUTPUT_DIR = Path('C:/vkr/models/experiments/models/experiments/visualizations')

NUMERIC_FEATURES = [
    'person_age',
    'person_income',
    'person_emp_length',
    'loan_amnt',
    'loan_int_rate',
    'cb_person_cred_hist_length',
]

TARGET = 'loan_status'

df = pd.read_csv(DATA_PATH)
numeric_df = df[NUMERIC_FEATURES + [TARGET]]
corr = numeric_df.corr()

plt.figure(figsize=(14, 12))
sns.heatmap(corr, annot=True, cmap='Purples', center=0, fmt='.2f', linewidths=0.5, vmin=-1, vmax=1,
            annot_kws={'size': 22}, xticklabels=True, yticklabels=True)
plt.title('Тепловая карта корреляций числовых признаков', fontsize=16)
plt.xticks(fontsize=22, rotation=45, ha='right')
plt.yticks(fontsize=22, rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: correlation_heatmap.png')
