import uvicorn
from fastapi import FastAPI, File, UploadFile, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import joblib
import io
import os
import shutil
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from xgboost import XGBClassifier

app = FastAPI(title="Money Laundering Detection System")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Static
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Templates
os.makedirs("templates", exist_ok=True)
templates = Jinja2Templates(directory="templates")

# Global Models
model = None
type_encoder = None

@app.on_event("startup")
async def load_models():
    global model, type_encoder
    try:
        model_path = "models/xgboost_model.pkl"
        encoder_path = "models/type_encoder.pkl"
        
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            print("Model loaded successfully.")
        else:
            print("Warning: Model file not found. Ensure training is complete.")
            
        if os.path.exists(encoder_path):
            type_encoder = joblib.load(encoder_path)
            print("Encoder loaded successfully.")
    except Exception as e:
        print(f"Error loading models: {e}")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/analyze_file")
async def analyze_file(file: UploadFile = File(...)):
    """
    Advanced Dynamic Analysis Endpoint.
    1. Parses CSV and identifying columns.
    2. FEATURE ENGINEERING: Creates new features like balance errors if possible.
    3. HYPERPARAMETER TUNING: Optimizes XGBoost on-the-fly.
    4. TRAINS & PREDICTS to find money laundering cases.
    """
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a CSV.")

    df = None
    try:
        contents = await file.read()
        try:
            df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        except UnicodeDecodeError:
             df = pd.read_csv(io.StringIO(contents.decode('latin-1')))
        
        # Robustness: Strip whitespace from column names
        df.columns = df.columns.str.strip()
        
        results = []
        mode_name = "Dynamic Supervised AI (XGBoost + Tuning)"
        
        # --- 1. COLUMN IDENTIFICATION ---
        # Find Target Column (Case insensitive)
        target_col = None
        possible_targets = ['isFraud', 'isfraud', 'is_fraud', 'fraud', 'class', 'target', 'label']
        for col in df.columns:
            if col.lower() in possible_targets:
                target_col = col
                break
        
        # Use Dynamic Supervised if Target Found, else fallback to Unsupervised
        if target_col:
            print(f"Target Column Detected: {target_col}. Initiating Dynamic Training.")
            
            # --- 2. PREPROCESSING & FEATURE ENGINEERING ---
            X = df.drop(columns=[target_col])
            y = df[target_col]
            
            # Identify Key Columns for Engineering (Loose matching)
            col_map = {c.lower(): c for c in X.columns}
            
            # Feature Internal Engineering: Error Balance
            # newbalanceOrig + amount - oldbalanceOrg = 0 (ideally) -> diff is error
            # We need standard names mapped from current
            
            def get_col(candidates):
                for c in candidates:
                    if c in col_map: return col_map[c]
                return None

            amt_col = get_col(['amount', 'amnt', 'trans_amount'])
            old_bal_orig = get_col(['oldbalanceorg', 'oldbalanceorig', 'old_balance_orig'])
            new_bal_orig = get_col(['newbalanceorig', 'new_balance_orig'])
            
            old_bal_dest = get_col(['oldbalancedest', 'old_balance_dest'])
            new_bal_dest = get_col(['newbalancedest', 'new_balance_dest'])
            
            # Engineer features if components exist
            if amt_col and old_bal_orig and new_bal_orig:
                print("Engineering Feature: errorBalanceOrig")
                X['errorBalanceOrig'] = X[new_bal_orig] + X[amt_col] - X[old_bal_orig]
                
            if amt_col and old_bal_dest and new_bal_dest:
                print("Engineering Feature: errorBalanceDest")
                X['errorBalanceDest'] = X[old_bal_dest] + X[amt_col] - X[new_bal_dest]
            
            # Encode Categoricals
            for col in X.select_dtypes(include='object').columns:
                try:
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].astype(str))
                except Exception as e:
                    print(f"Encoding failed for {col}, dropping. {e}")
                    X.drop(columns=[col], inplace=True)
            
            # Ensure all numeric
            X = X.select_dtypes(include=[np.number])
            X.fillna(0, inplace=True)
            
            # --- 3. HYPERPARAMETER TUNING ---
            print("Starting Hyperparameter Tuning (RandomizedSearchCV)...")
            
            # Check for imbalance
            n_pos = y.sum()
            n_neg = len(y) - n_pos
            scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
            print(f"Class Imbalance Ratio (scale_pos_weight): {scale_pos_weight:.2f}")

            params = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0],
                'scale_pos_weight': [scale_pos_weight] # Use calibrated weight
            }
            
            xgb_clf = XGBClassifier(eval_metric='logloss')
            
            # Use small CV and n_iter for speed in a web request context
            search = RandomizedSearchCV(
                xgb_clf, 
                param_distributions=params, 
                n_iter=5, # Keep low for response time
                scoring='f1', 
                cv=2, 
                verbose=1, 
                n_jobs=-1,
                random_state=42
            )
            
            # OPTIMIZATION: Sample for Tuning if data is large
            if len(X) > 10000:
                print(f"Sampling 10,000 rows for Hyperparameter Tuning (Full size: {len(X)})...")
                X_tune, _, y_tune, _ = train_test_split(X, y, train_size=10000, random_state=42, stratify=y)
                search.fit(X_tune, y_tune)
            else:
                search.fit(X, y)
                
            best_model = search.best_estimator_
            print(f"Best Params: {search.best_params_}")
            
            # --- 4. PREDICTION & REPORTING ---
            # We predict on the SAME dataset to show what was found
            probs = best_model.predict_proba(X)[:, 1]
            preds = best_model.predict(X)
            
            for idx, is_fraud in enumerate(preds):
                # Filter low confidence false alarms
                confidence = float(probs[idx])
                if is_fraud == 1 and confidence > 0.5: # Flagged by our new model with sufficient confidence
                    row = df.iloc[idx]
                    record = row.to_dict()
                    record.update({
                        "transactionId": record.get('transactionId', f"TXN-{idx}"),
                        "confidence": confidence,
                        "status": "Suspicious (Dynamic Analysis)",
                        "method": mode_name
                    })
                    results.append(record)

        else:
            # --- FALLBACK: UNSUPERVISED (Isolation Forest) ---
            print("No Target Label found. Switching to Universal Anomaly Detection.")
            mode_name = "Universal Anomaly Detection (No Label Found)"
            
            numeric_df = df.select_dtypes(include=[np.number])
            if numeric_df.empty:
                for col in df.columns:
                     df[col] = pd.to_numeric(df[col], errors='coerce')
                numeric_df = df.select_dtypes(include=[np.number])
            
            if numeric_df.empty:
                 return JSONResponse(content={
                    "total_transactions": len(df),
                    "flagged_count": 0,
                    "flagged_transactions": [],
                    "mode": "Failed - No Numeric Data"
                 })
            
            numeric_df.fillna(0, inplace=True)
            
            # Sample for fit
            MAX_SAMPLES = 25000
            if len(numeric_df) > MAX_SAMPLES:
                 train_subset = numeric_df.sample(n=MAX_SAMPLES, random_state=42)
            else:
                 train_subset = numeric_df

            iso_forest = IsolationForest(contamination=0.01, random_state=42, n_jobs=-1) 
            iso_forest.fit(train_subset)
            
            scores = iso_forest.decision_function(numeric_df)
            preds = iso_forest.predict(numeric_df)
            
            outlier_indices = np.where(preds == -1)[0]
            
            for idx in outlier_indices:
                row = df.iloc[idx]
                record = row.to_dict()
                anomaly_score = abs(scores[idx]) 
                conf = min(0.5 + (anomaly_score * 2), 0.99)
                
                record.update({
                    "transactionId": record.get('transactionId', f"TXN-{idx}"),
                    "confidence": float(conf),
                    "status": "Statistical Anomaly",
                    "method": mode_name
                })
                results.append(record)

        # --- POST PROCESSING & SANITIZATION ---
        final_results = []
        for record in results:
            # Ensure safe JSON
            clean = {}
            for k,v in record.items():
                if isinstance(v, (float, np.float32, np.float64)):
                    if np.isnan(v) or np.isinf(v):
                        clean[k] = 0.0
                    else:
                        clean[k] = float(v)
                elif isinstance(v, (np.int32, np.int64)):
                     clean[k] = int(v)
                else:
                    clean[k] = v
                    
            # Ensure display fields
            if 'nameOrig' not in clean: clean['nameOrig'] = 'N/A'
            if 'nameDest' not in clean: clean['nameDest'] = 'N/A'
            if 'Location' not in clean: clean['Location'] = 'N/A'
            
            # Find an Amount field
            if 'amount' not in clean:
                # Case insensitive search
                keys = [k for k in clean.keys() if 'amount' in k.lower()]
                if keys:
                    clean['amount'] = clean[keys[0]]
                else:
                    clean['amount'] = 0.0
            
            final_results.append(clean)
            
        # Sort by confidence desc
        final_results.sort(key=lambda x: x.get('confidence', 0), reverse=True)

        return JSONResponse(content={
            "total_transactions": len(df),
            "flagged_count": len(final_results),
            "flagged_transactions": final_results,
            "mode": mode_name
        })

    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        # Return a valid JSON error that frontend can read
        return JSONResponse(status_code=500, content={"detail": str(e), "total_transactions": 0})

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
