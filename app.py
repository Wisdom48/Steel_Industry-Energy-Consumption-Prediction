import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


@st.cache_data(show_spinner=False)
def load_data(csv_path: str = "Steel_industry_data.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df['date'] = pd.to_datetime(df['date'], dayfirst=True)
    df = df.set_index('date')
    return df


@st.cache_resource(show_spinner=False)
def train_models(df: pd.DataFrame):
    feature_frame = df.reset_index()
    X = pd.get_dummies(
        feature_frame.drop(columns=['Usage_kWh', 'date']),
        columns=['WeekStatus', 'Day_of_week', 'Load_Type'],
        drop_first=False,
    )
    y = feature_frame['Usage_kWh']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    selector = SelectKBest(score_func=f_regression, k=min(10, X_train.shape[1]))
    X_train_sel = selector.fit_transform(X_train, y_train)
    X_test_sel = selector.transform(X_test)
    selected_features = X_train.columns[selector.get_support()].tolist()

    models = {
        'SVR': Pipeline([
            ('scaler', StandardScaler()),
            ('model', SVR(kernel='rbf', C=100.0, epsilon=0.1, gamma='scale')),
        ]),
        'Gradient Boosting': GradientBoostingRegressor(
            random_state=42,
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
        ),
        'MLP': Pipeline([
            ('scaler', StandardScaler()),
            ('model', MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation='relu',
                max_iter=500,
                random_state=42,
                early_stopping=True,
            )),
        ]),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train_sel, y_train)
        preds = model.predict(X_test_sel)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        results.append((name, rmse, mae))

    results_df = pd.DataFrame(results, columns=['Model', 'RMSE', 'MAE']).sort_values('RMSE')

    return {
        'models': models,
        'results_df': results_df,
        'selected_features': selected_features,
        'X_test_sel': X_test_sel,
        'y_test': y_test,
    }


st.set_page_config(page_title='Steel Industry Energy Predictor', page_icon='🏭', layout='wide')
st.title('Steel Industry Energy Consumption Predictor')
st.write('This app trains and compares regression models for forecasting Usage_kWh from the steel-industry sensor data.')

# Load and train
with st.spinner('Loading dataset and training models...'):
    df = load_data()
    model_bundle = train_models(df)

results_df = model_bundle['results_df']
selected_features = model_bundle['selected_features']

st.subheader('Model comparison')
st.dataframe(results_df, use_container_width=True)

st.subheader('Selected features')
st.write(selected_features)

# Show feature importance for the tree-based model
if 'Gradient Boosting' in results_df['Model'].values:
    gb_model = model_bundle['models']['Gradient Boosting']
    if hasattr(gb_model, 'feature_importances_'):
        importances = pd.Series(gb_model.feature_importances_, index=selected_features)
        st.subheader('Top feature importances')
        st.bar_chart(importances.sort_values(ascending=False).head(10))

st.subheader('How to deploy')
st.markdown(
    """
    1. Save this file as app.py.
    2. Install dependencies with: `pip install -r requirements.txt`.
    3. Run locally with: `streamlit run app.py`.
    4. For Streamlit Cloud, push this folder to GitHub and connect the repo in Streamlit Cloud.
    """
)
