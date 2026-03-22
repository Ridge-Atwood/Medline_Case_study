# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 22:51:00 2026

@author: alden
"""

import pandas as pd
import numpy as np
import os
from collections import defaultdict
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

script_dir = os.path.dirname(os.path.abspath(__file__))
input_folder = os.path.join(script_dir)
#%%
df = pd.read_csv(os.path.join(input_folder, 'WeeklyMaterialSalesServiceQuantities2025.csv'))
substitutes = pd.read_csv(os.path.join(input_folder,'KnownSubstituteRelationships.csv'))
#%% Create indicators for if a material has substitutes, what kind, and how many.

df_sub = df[df['MedlineBrandInd'] != 'Medline Brand']
df_sub = df_sub[df_sub['BackOrderQtyEaches'] != 0]

# Convert to datetime and extract YearMonth
df_sub['WeekEndDate'] = pd.to_datetime(df_sub['WeekEndDate'])
df_sub['YearMonth'] = df_sub['WeekEndDate'].dt.to_period('M')

# Tabulate UNSPSCCode by month
monthly_unspsc = (
    df_sub
    .groupby(['YearMonth', 'UNSPSCCode'])
    .size()
    .reset_index(name='Count')
)

# Pivot to have months as rows, codes as columns
pivot_table = monthly_unspsc.pivot(
    index='YearMonth',
    columns='UNSPSCCode',
    values='Count'
).fillna(0)

# Filter out codes whose max monthly count is less than 10
pivot_table_final = pivot_table.loc[:, pivot_table.max(axis=0) >= 10]

# Get the valid UNSPSC codes from the final pivot table
valid_unspsc = pivot_table_final.columns.tolist()

df['in_valid_unspsc'] = df['UNSPSCCode'].isin(valid_unspsc)

def get_materials_by_type(sub_type):
    subset = substitutes[substitutes['SubstitutionType'] == sub_type]
    return set(subset['MaterialNumber']).union(set(subset['SubstituteMaterialNumber']))

direct_set = get_materials_by_type('Direct Cross')
similar_set = get_materials_by_type('Similar Cross')
value_set = get_materials_by_type('Value Cross')
class_trade_set = get_materials_by_type('Class of Trade Cross')

df['has_direct_cross'] = df['ParentMaterialNumber'].isin(direct_set)
df['has_similar_cross'] = df['ParentMaterialNumber'].isin(similar_set)
df['has_value_cross'] = df['ParentMaterialNumber'].isin(value_set)
df['has_class_of_trade_cross'] = df['ParentMaterialNumber'].isin(class_trade_set)

df['has_any_substitute'] = (
    df['has_direct_cross'] |
    df['has_similar_cross'] |
    df['has_value_cross'] |
    df['has_class_of_trade_cross'])

subs_dict = defaultdict(set)

# Go through each row in substitutes
for _, row in substitutes.iterrows():
    mat = row['MaterialNumber']
    sub = row['SubstituteMaterialNumber']
    subs_dict[mat].add(sub)
    subs_dict[sub].add(mat)  # treat the relationship as bidirectional if needed
    
subs_counts = pd.DataFrame([
    {'ParentMaterialNumber': mat, 'NumSubstitutes': len(subs)}
    for mat, subs in subs_dict.items()])

df = df.merge(subs_counts, how='left', on='ParentMaterialNumber')

# Fill NaN with 0 for items with no substitutes
df['NumSubstitutes'] = df['NumSubstitutes'].fillna(0)

#%% Graph how often materials have substitutes

# Unique materials
df_unique = df.drop_duplicates(subset='ParentMaterialNumber', keep='first')

# Split into valid vs not valid groups
df_unique_valid = df_unique[df_unique['in_valid_unspsc']]
df_unique_not_valid = df_unique[~df_unique['in_valid_unspsc']]

# Define bins from 0 to 10
bins = np.arange(-0.5, 11.5, 1)  # captures 0–10 correctly
bin_labels = np.arange(0, 11, 1)  # x-axis labels

# Compute counts per bin for each group
counts_valid = np.histogram(df_unique_valid['NumSubstitutes'], bins=bins)[0]
counts_not_valid = np.histogram(df_unique_not_valid['NumSubstitutes'], bins=bins)[0]

# Convert counts to percentages of total unique materials (combined)
total_materials = len(df_unique)
percent_valid_total = counts_valid / total_materials * 100
percent_not_valid_total = counts_not_valid / total_materials * 100

# Plot stacked bars
plt.figure(figsize=(12, 6))
bars_valid = plt.bar(bin_labels, percent_valid_total, width=0.8, label='High MBO UNSPSC', color='#1f77b4')
bars_not_valid = plt.bar(bin_labels, percent_not_valid_total, width=0.8,
                         bottom=percent_valid_total, label='Low MBO UNSPSC', color='#ff7f0e')


plt.xticks(bin_labels)
plt.xlabel('Number of Substitutes per Material')
plt.ylabel('Percentage of Total Materials (%)')
plt.title('Distribution of Number of Substitutes (High vs Low MBO UNSPSC)')
plt.legend()
plt.ylim(0, 60)
plt.tight_layout()
plt.show()

def compute_summary(data):
    return {
        'Any Substitute': data['has_any_substitute'].mean() * 100,
        'Direct Cross': data['has_direct_cross'].mean() * 100,
        'Similar Cross': data['has_similar_cross'].mean() * 100,
        'Value Cross': data['has_value_cross'].mean() * 100,
        'Class of Trade Cross': data['has_class_of_trade_cross'].mean() * 100
    }

# Compute summaries using unique materials
summary_valid = compute_summary(df_unique_valid)
summary_not_valid = compute_summary(df_unique_not_valid)

# Combine into one DataFrame
summary_df = pd.DataFrame({
    'High MBO UNSPSC': summary_valid,
    'Low/None MBO UNSPSC': summary_not_valid
})

# Sort by valid UNSPSC coverage
summary_df = summary_df.sort_values(by='High MBO UNSPSC', ascending=False)

# Plot
ax = summary_df.plot(kind='bar', figsize=(10, 6))
plt.ylabel('Percentage (%)')
plt.title('Substitution Coverage: High vs Low MBO UNSPSC')
plt.ylim(0, 60)
plt.xticks(rotation=45, ha='right')
plt.legend(title='Group')
plt.tight_layout()
plt.show()

#%% Filter df down to products that are competitors, relatively often MBO's, and low # substitutes.
df = df[df['MedlineBrandInd'] != 'Medline Brand']
df = df[df['in_valid_unspsc'] == True]
df = df[df['NumSubstitutes'] < 5]

#%% Delete some df's for cleanup

del df_sub
del df_unique
del df_unique_not_valid
del df_unique_valid
del subs_counts
del substitutes
#%%
input_folder = os.path.join(script_dir)
stock_levels = pd.read_csv(os.path.join(input_folder,'WeeklyItemStockLevels.csv'))

stock_levels = stock_levels[stock_levels['MedlineBrandInd'] != 'Medline Brand']
#%%
# Only merge the stock columns to avoid duplicate suffixes
stock_cols = [
    'EndofWeekUnrestrictedStock',
    'EndofWeekIntransitStock',
    'EndofWeekOpenSalesOrderStock',
    'EndofWeekOpenVendorPOStock',
    'EndofWeekTransShipStock',
    'EndofWeekConfirmedSalesOrderStock',
    'EndofWeekTotalBackOrderQty',
    'EndofWeekMonthlyInventoryOnHandQty'
]

df_merged = df.merge(
    stock_levels[['ParentMaterialNumber', 'MaterialDescription', 'WeekStartDate', 'WeekEndDate'] + stock_cols],
    on=['ParentMaterialNumber', 'MaterialDescription', 'WeekStartDate', 'WeekEndDate'],
    how='left')
#%%
df_merged['SalesWeekNumber_sin'] = np.sin(2 * np.pi * df_merged['SalesWeekNumber'] / 52)

df_merged['WeekEndDate'] = pd.to_datetime(df_merged['WeekEndDate'])

df_merged['SalesYearStart'] = df_merged['WeekEndDate'].dt.isocalendar().year
df_merged['SalesWeekNumber'] = df_merged['WeekEndDate'].dt.isocalendar().week

#%%
df_merged['BMO_indicator'] = (df_merged['BackOrderQtyEaches'] > 0).astype(int)
df_merged['DirectOnlyIndicator'] = df_merged['DirectOnlyIndicator'].apply(lambda x: 1 if x == 'X' else 0)
df_merged['RefurbishedItemCode'] = df_merged['RefurbishedItemCode'].apply(lambda x: 1 if x == 'X' else 0)
#%%
# Columns to set to 0
zero_cols = [
    'TotalServiceLines', 'BackOrderedServiceLines',
    'EndofWeekUnrestrictedStock', 'EndofWeekIntransitStock',
    'EndofWeekOpenSalesOrderStock', 'EndofWeekOpenVendorPOStock',
    'EndofWeekTransShipStock', 'EndofWeekConfirmedSalesOrderStock',
    'EndofWeekTotalBackOrderQty', 'EndofWeekMonthlyInventoryOnHandQty'
]

df_merged[zero_cols] = df_merged[zero_cols].fillna(0)

# Columns to set to 1 if NaN (fill rates)
fill_rate_cols = ['StockQtyFillRatePerc', 'ServiceLineFillRate']
df_merged[fill_rate_cols] = df_merged[fill_rate_cols].fillna(1)

cols = ['in_valid_unspsc', 'has_direct_cross', 'has_similar_cross', 'has_value_cross', 'has_class_of_trade_cross', 'has_any_substitute']

df_merged[cols] = df_merged[cols].astype(int)
#%%
lag_features = [
    'BackOrderQtyEaches', 'SalesOrderQtyEaches', 'StockQtyFillRatePerc',
    'CustomerCt', 'BackorderCustomerCt', 'ServiceLineBOCustomerCt',
    'CustomerBackOrderPerc', 'SalesOrderLineCt', 'TotalServiceLines',
    'BackOrderedSalesOrderLineCt', 'BackOrderedServiceLines',
    'ServiceLineFillRate', 'EndofWeekUnrestrictedStock',
    'EndofWeekIntransitStock', 'EndofWeekOpenSalesOrderStock',
    'EndofWeekOpenVendorPOStock', 'EndofWeekTransShipStock',
    'EndofWeekConfirmedSalesOrderStock', 'EndofWeekTotalBackOrderQty',
    'EndofWeekMonthlyInventoryOnHandQty'
]

df_merged = df_merged.sort_values(
    by=['ParentMaterialNumber', 'MaterialDescription', 'SalesYearStart', 'SalesWeekNumber']
).reset_index(drop=True)

for lag in range(1, 9):  # 1 week to 8 weeks
    for feature in lag_features:
        lag_col_name = f'{feature}_lag{lag}'
        df_merged[lag_col_name] = (
            df_merged
            .groupby(['ParentMaterialNumber', 'MaterialDescription', 'SalesYearStart'])[feature]
            .shift(lag)
        )

lag_cols = [f'{f}_lag{l}' for l in range(1, 9) for f in lag_features]

df_merged[lag_cols] = df_merged[lag_cols].fillna(0)  # safe for regression

df_view = df_merged.head()

#%% 
base_cols = [
    'in_valid_unspsc',
    'has_direct_cross',
    'has_similar_cross',
    'has_value_cross',
    'has_class_of_trade_cross',
    'has_any_substitute',
    'NumSubstitutes',
    'DirectOnlyIndicator',
    'RefurbishedItemCode',
    'SalesWeekNumber_sin'
]

target_col = 'BMO_indicator'

df_model = df_merged.copy()
df_model['WeekEndDate'] = pd.to_datetime(df_model['WeekEndDate'])

# Last week = test
last_week = df_model['WeekEndDate'].max()

results = []
#%%
from sklearn.metrics import roc_curve, roc_auc_score
from xgboost import XGBClassifier

lag_windows = [(4, 5, 6, 7, 8, 9)]  # Example 6-week lags

plt.figure(figsize=(8, 6))

for window in lag_windows:
    # Select all columns matching any of the lag numbers
    lag_cols = [col for col in df_model.columns if any(col.endswith(f'_lag{lag}') for lag in window)]

    model_df = df_model[base_cols + lag_cols + [target_col, 'WeekEndDate']].copy()
    model_df = model_df.fillna(0)

    train_df = model_df[model_df['WeekEndDate'] < last_week]
    test_df  = model_df[model_df['WeekEndDate'] == last_week]

    X_train = train_df.drop(columns=[target_col, 'WeekEndDate'])
    y_train = train_df[target_col]

    X_test = test_df.drop(columns=[target_col, 'WeekEndDate'])
    y_test = test_df[target_col]

    # Compute class imbalance weight
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    # Train XGBoost
    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )
    model.fit(X_train, y_train)

    # Predict probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"Relationship between FPR and TPR (AUC={auc_score:.3f})")

# Diagonal line for random baseline
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')

plt.xlabel("False Positive Rate - Non-MBO's Incorrectly Identified")
plt.ylabel("True Positive Rate - MBO's Correctly Identified")
plt.title("ROC Curve for 4 Week Lag Window")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


