import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error


sns.set_theme(style="whitegrid")


train_path = "/Users/Olena/Downloads/MACHINE-LEARNING-NEO-main/datasets/mod_04_hw_train_data.csv"
valid_path = "/Users/Olena/Downloads/MACHINE-LEARNING-NEO-main/datasets/mod_04_hw_valid_data.csv"

train_df = pd.read_csv(train_path)
valid_df = pd.read_csv(valid_path)

print(f"Розмір тренувального набору: {train_df.shape}")
print(f"Розмір валідаційного набору: {valid_df.shape}")


target_col = 'Salary'
X_train_raw = train_df.drop(columns=[target_col])
y_train = train_df[target_col]

X_valid_raw = valid_df.drop(columns=[target_col])
y_valid = valid_df[target_col]


features_to_drop = ['Name', 'Phone_Number', 'Date_Of_Birth']
X_train = X_train_raw.drop(columns=features_to_drop, errors='ignore')
X_valid = X_valid_raw.drop(columns=features_to_drop, errors='ignore')

num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

print(f"\nЧислові ознаки для моделювання: {num_cols}")
print(f"Категоріальні ознаки для моделювання: {cat_cols}")


num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])


cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
])


preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ]
)


X_train_processed = preprocessor.fit_transform(X_train)

# Ініціалізація та навчання моделі KNN
knn_model = KNeighborsRegressor(n_neighbors=3, weights='distance', metric='minkowski', p=2)
knn_model.fit(X_train_processed, y_train)

print("\nМодель KNN успішно навчена на оброблених даних.")


X_valid_processed = preprocessor.transform(X_valid)


y_pred = knn_model.predict(X_valid_processed)

# Розрахунок метрик
r2 = r2_score(y_valid, y_pred)
mae = mean_absolute_error(y_valid, y_pred)
mape = mean_absolute_percentage_error(y_valid, y_pred)

print("\n=== Метрики точності моделі на валідаційній вибірці ===")
print(f"Коефіцієнт детермінації (R²): {r2:.4f}")
print(f"Середня абсолютна помилка (MAE): {mae:.2f}")
print(f"Validation MAPE: {mape:.2%}")

# Візуалізація Факт vs Прогноз
plt.figure(figsize=(7, 5))
plt.scatter(y_valid, y_pred, alpha=0.8, color='teal', edgecolors='w', s=100)
plt.plot([y_valid.min(), y_valid.max()], [y_valid.min(), y_valid.max()], 'r--', lw=2, label='Ідеальний прогноз')
plt.title(f'Порівняння Факту та Прогнозу (MAPE: {mape:.2%})')
plt.xlabel('Фактична заробітна плата (Actual)')
plt.ylabel('Прогнозована заробітна плата (Predicted)')
plt.legend()
plt.tight_layout()
plt.show()

