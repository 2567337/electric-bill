# Electricity Bill Prediction — Streamlit + VS Code

This project converts the workflow in `machine_learning_building_ipynb.ipynb`
into a local Streamlit web app.

## What is included

- `app.py` — Streamlit interface for entering electricity units and viewing a bill estimate.
- `data/electricity_data.csv` — the exact 20-row `Units` / `Bill` sample dataset from the notebook.
- `src/model.py` — data loading, train/test split, Linear Regression training, evaluation and prediction.
- `machine_learning_building_ipynb.ipynb` — the original uploaded Colab notebook, included for reference.
- `requirements.txt` — Python dependencies.

## Run in VS Code (Windows)

1. Extract this ZIP file.
2. Open the extracted `electricity_bill_prediction` folder in VS Code.
3. Open **Terminal → New Terminal**.
4. Create a virtual environment:

   ```powershell
   py -m venv .venv
   ```

5. Activate it:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run this once in that terminal:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

6. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

7. Start the app:

   ```powershell
   python -m streamlit run app.py
   ```

8. Streamlit will open the app in your browser. If it does not, open the
   local address printed in the terminal (usually `http://localhost:8501`).

## Model logic

- Input feature: `Units`
- Prediction target: `Bill`
- Algorithm: `sklearn.linear_model.LinearRegression`
- Split: 80% train / 20% test
- Random state: `42`
- Evaluation: Mean Squared Error (MSE) and R²

The app trains the model when it starts, using the same split and algorithm as
the notebook.

## Important limitation

The notebook contains only 20 illustrative rows and one input feature. This is
a learning/demo model, not a production billing calculator. Actual electricity
bills can depend on tariff slabs, fixed charges, taxes, subsidies, meter type
and local utility rules. Predictions outside the sample's unit range are
extrapolations and may be unreliable.
