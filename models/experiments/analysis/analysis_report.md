
# Credit Dataset Analysis Report

## Dataset Overview
- Number of rows: 10
- Number of columns: 12
- Missing values: 0

## Target Variable (loan_status)
- Class 0 (Good): 6 (60.0%)
- Class 1 (Default): 4 (40.0%)
- Imbalance Ratio: 1.50

## Numeric Features

### person_age
- Min: 21.00
- Max: 26.00
- Mean: 23.30
- Median: 23.00
- Std: 1.70

### person_income
- Min: 9600.00
- Max: 500000.00
- Mean: 127050.00
- Median: 100000.00
- Std: 140515.78

### person_emp_length
- Min: 0.00
- Max: 9.00
- Mean: 4.90
- Median: 5.50
- Std: 3.18

### loan_amnt
- Min: 1000.00
- Max: 35000.00
- Mean: 27830.00
- Median: 35000.00
- Std: 13837.15

### loan_int_rate
- Min: 7.14
- Max: 16.77
- Mean: 10.60
- Median: 10.51
- Std: 3.19

### loan_percent_income
- Min: 0.06
- Max: 0.55
- Mean: 0.29
- Median: 0.27
- Std: 0.15

### cb_person_cred_hist_length
- Min: 2.00
- Max: 4.00
- Mean: 3.20
- Median: 3.50
- Std: 0.92

## Categorical Features

### person_home_ownership
- Unique values: 3
- Values: OWN, RENT, MORTGAGE

### loan_intent
- Unique values: 5
- Values: EDUCATION, MEDICAL, VENTURE, DEBTCONSOLIDATION, PERSONAL

### loan_grade
- Unique values: 4
- Values: B, C, A, E

### cb_person_default_on_file
- Unique values: 2
- Values: N, Y
