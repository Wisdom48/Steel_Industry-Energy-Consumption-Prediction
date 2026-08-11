import numpy as np
import pandas as pd
import streamlit as st
import joblib
import os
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

# Load serialized model if available, otherwise train
model_path = 'model.pkl'
if os.path.exists(model_path):
    data = joblib.load(model_path)
    saved_model = data['model']
    selected_features = data.get('selected_features', [])
    loaded_model_name = data.get('model_name', 'Serialized Model')
    results_df = pd.DataFrame([[loaded_model_name, np.nan, np.nan]], columns=['Model', 'RMSE', 'MAE'])
    model_bundle = {
        'models': {loaded_model_name: saved_model},
        'results_df': results_df,
        'selected_features': selected_features,
        'selector': data.get('selector', None),
        'feature_columns': data.get('feature_columns', []),
    }
    st.success(f"Loaded serialized model: {loaded_model_name}")
else:
    with st.spinner('Loading dataset and training models...'):
        df = load_data()
        model_bundle = train_models(df)

results_df = model_bundle['results_df']
selected_features = model_bundle['selected_features']

st.subheader('Model comparison')
st.dataframe(results_df, use_container_width=True)

st.subheader('Selected features')
st.write(selected_features)


def prepare_input_row(raw_inputs: dict, feature_columns: list):
    # create a zero-filled row with the expected dummy columns
    row = pd.DataFrame(columns=feature_columns, index=[0]).fillna(0)

    # handle categorical encoded columns: WeekStatus_, Day_of_week_, Load_Type_
    for prefix in ['WeekStatus_', 'Day_of_week_', 'Load_Type_']:
        # look for a raw_inputs key without prefix (e.g., WeekStatus)
        key = prefix.rstrip('_')
        if key in raw_inputs and raw_inputs[key] is not None:
            colname = f"{prefix}{raw_inputs[key]}"
            if colname in row.columns:
                row.at[0, colname] = 1

    # handle numeric inputs (any other keys)
    for k, v in raw_inputs.items():
        if k in ['WeekStatus', 'Day_of_week', 'Load_Type']:
            continue
        if k in row.columns:
            row.at[0, k] = v

    return row


st.subheader('Make a prediction')
cols = st.columns(2)
feature_columns = model_bundle.get('feature_columns', [])
selected_features = model_bundle.get('selected_features', selected_features)
selector = model_bundle.get('selector', None)

with cols[0]:
    st.markdown('**Single record prediction**')
    # infer categorical options from feature_columns
    week_opts = sorted({c.split('WeekStatus_')[1] for c in feature_columns if c.startswith('WeekStatus_')}) if feature_columns else []
    day_opts = sorted({c.split('Day_of_week_')[1] for c in feature_columns if c.startswith('Day_of_week_')}) if feature_columns else []
    load_opts = sorted({c.split('Load_Type_')[1] for c in feature_columns if c.startswith('Load_Type_')}) if feature_columns else []

    with st.form('single_pred_form'):
        WeekStatus = st.selectbox('WeekStatus', [''] + week_opts)
        Day_of_week = st.selectbox('Day_of_week', [''] + day_opts)
        Load_Type = st.selectbox('Load_Type', [''] + load_opts)

        # numeric inputs: pick continuous-looking columns (not dummies)
        numeric_cols = [c for c in feature_columns if not any(c.startswith(p) for p in ['WeekStatus_', 'Day_of_week_', 'Load_Type_'])]
        # limit to a reasonable number in the form
        for_nc = numeric_cols[:8]
        numeric_inputs = {}
        for nc in for_nc:
            numeric_inputs[nc] = st.number_input(nc, value=0.0, format='%.4f')

        submit = st.form_submit_button('Predict')

    if submit:
        raw = {**numeric_inputs, 'WeekStatus': WeekStatus, 'Day_of_week': Day_of_week, 'Load_Type': Load_Type}
        if not feature_columns:
            st.error('Model does not expose feature column information; cannot prepare inputs.')
        else:
            X_row = prepare_input_row(raw, feature_columns)
            X_selected = X_row[selected_features] if set(selected_features).issubset(X_row.columns) else X_row.iloc[:, :len(selected_features)]
            model_name = list(model_bundle['models'].keys())[0]
            model = model_bundle['models'][model_name]
            pred = model.predict(X_selected)
            st.write(f'Prediction ({model_name}):', float(pred[0]))

with cols[1]:
    st.markdown('**Batch predictions (CSV)**')
    uploaded = st.file_uploader('Upload CSV with raw features (date optional)', type=['csv'])
    if uploaded is not None:
        df_up = pd.read_csv(uploaded)
        # convert to dummies similar to training
        df_up['date'] = pd.to_datetime(df_up['date'], errors='coerce') if 'date' in df_up.columns else None
        df_dum = pd.get_dummies(df_up.drop(columns=[c for c in ['Usage_kWh', 'date'] if c in df_up.columns]),
                                columns=['WeekStatus', 'Day_of_week', 'Load_Type'], drop_first=False)

        # align to feature columns
        if feature_columns:
            for c in feature_columns:
                if c not in df_dum.columns:
                    df_dum[c] = 0
            df_dum = df_dum[feature_columns]

        X_sel = df_dum[selected_features] if set(selected_features).issubset(df_dum.columns) else df_dum.iloc[:, :len(selected_features)]
        model_name = list(model_bundle['models'].keys())[0]
        model = model_bundle['models'][model_name]
        preds = model.predict(X_sel)
        out = df_up.copy()
        out['pred_Usage_kWh'] = preds
        st.dataframe(out.head(), use_container_width=True)
        csv = out.to_csv(index=False).encode('utf-8')
        st.download_button('Download predictions CSV', data=csv, file_name='predictions.csv', mime='text/csv')

# Show feature importance for the tree-based model
if 'Gradient Boosting' in results_df['Model'].values or any('Gradient' in k for k in model_bundle['models'].keys()):
    # try to find a gradient boosting model in the bundle
    gb_key = None
    for k in model_bundle['models'].keys():
        if 'Gradient' in k:
            gb_key = k
            break
    if gb_key:
        gb_model = model_bundle['models'][gb_key]
        if hasattr(gb_model, 'feature_importances_'):
            importances = pd.Series(gb_model.feature_importances_, index=selected_features)
            st.subheader('Top feature importances')
            st.bar_chart(importances.sort_values(ascending=False).head(10))

# Conditional SHAP explainability for tree models (if shap installed)
try:
    import shap
    shap_available = True
except Exception:
    shap_available = False

if shap_available:
    try:
        model_name = list(model_bundle['models'].keys())[0]
        model = model_bundle['models'][model_name]
        if hasattr(model, 'feature_importances_') or hasattr(getattr(model, 'estimators_', None), '__len__'):
            st.subheader('SHAP explanation (sample)')
            # create background from zero row
            if feature_columns:
                background = pd.DataFrame([ {c:0 for c in feature_columns} ])
                expl = shap.Explainer(model.predict, background)
                # try compute shap values for a few rows from training if available
                sample = background
                shap_vals = expl(sample)
                fig = shap.plots.bar(shap_vals, show=False)
                st.pyplot(bbox_inches='tight')
    except Exception:
        pass

st.subheader('How to deploy')
st.markdown(
    """
    1. Save this file as app.py.
    2. Install dependencies with: `pip install -r requirements.txt`.
    3. Run locally with: `streamlit run app.py`.
    4. For Streamlit Cloud, push this folder to GitHub and connect the repo in Streamlit Cloud.
    """
)
