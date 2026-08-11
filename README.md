# Steel Industry Energy Consumption Predictor

This repository contains a regression workflow and a Streamlit app for predicting `Usage_kWh` from steel-industry sensor data.

## Files
- `steel_industry.ipynb` - exploratory analysis, feature selection, and regression modeling.
- `app.py` - Streamlit app that loads the dataset, trains models, and displays model comparison results.
- `requirements.txt` - Python dependencies for the app.
- `Steel_industry_data.csv` - dataset used for training and prediction.

## Run locally
1. Create or activate your virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch Streamlit:
   ```bash
   streamlit run app.py
   ```

## GitHub setup
1. Initialize Git and add files:
   ```bash
   git init
   git add .
   git commit -m "Add steel industry energy regression and Streamlit app"
   ```
2. Create a new repository on GitHub.
3. Add the remote and push:
   ```bash
   git remote add origin https://github.com/<USERNAME>/<REPO>.git
   git branch -M main
   git push -u origin main
   ```

## Deploy to Streamlit Cloud
1. Push the repository to GitHub.
2. Open [Streamlit Cloud](https://share.streamlit.io).
3. Create a new app and connect your GitHub repository.
4. Select `app.py` as the main file.

## Notes
- The app currently trains models on startup. For production, consider serializing a trained model and loading it instead of retraining each run.
- If your dataset is large, move it to a persistent storage location or cloud dataset service.
