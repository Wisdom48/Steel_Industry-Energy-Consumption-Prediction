import pandas as pd
import numpy as np
import joblib
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

print('Loading data...')
df = pd.read_csv('Steel_industry_data.csv')
df['date'] = pd.to_datetime(df['date'], dayfirst=True)
feature_frame = df.reset_index()
X = pd.get_dummies(
    feature_frame.drop(columns=['Usage_kWh', 'date']),
    columns=['WeekStatus', 'Day_of_week', 'Load_Type'],
    drop_first=False,
)
y = feature_frame['Usage_kWh']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

selector = SelectKBest(score_func=f_regression, k=min(10, X_train.shape[1]))
X_train_sel = selector.fit_transform(X_train, y_train)
X_test_sel = selector.transform(X_test)
selected_features = X_train.columns[selector.get_support()].tolist()
print('Selected features:', selected_features)

models = {
    'SVR': Pipeline([
        ('scaler', StandardScaler()),
        ('model', SVR(kernel='rbf', C=100.0, epsilon=0.1, gamma='scale')),
    ]),
    'GradientBoosting': GradientBoostingRegressor(random_state=42, n_estimators=300, learning_rate=0.05, max_depth=3),
    'MLP': Pipeline([
        ('scaler', StandardScaler()),
        ('model', MLPRegressor(hidden_layer_sizes=(64,32), activation='relu', max_iter=500, random_state=42, early_stopping=True)),
    ])
}

results = []
for name, model in models.items():
    print('Training', name)
    model.fit(X_train_sel, y_train)
    preds = model.predict(X_test_sel)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    results.append((name, rmse, mae))
    print(f'{name}: RMSE={rmse:.4f}, MAE={mae:.4f}')

results = sorted(results, key=lambda x: x[1])
best_name = results[0][0]
best_model = models[best_name]
print('Best model:', best_name)

# Serialize the best model, selector, and selected features
payload = {
    'model_name': best_name,
    'model': best_model,
    'selector': selector,
    'selected_features': selected_features,
    'feature_columns': X.columns.tolist(),
}
joblib.dump(payload, 'model.pkl')
print('Saved model.pkl')
