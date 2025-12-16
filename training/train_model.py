import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os
import requests
import io

# Ensure directories exist
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

GITHUB_DATA_URL = "https://raw.githubusercontent.com/Azure-Samples/cosmosdb-graph-demo/main/load_data/data/PS_20174392719_1491204439457_log.csv"

def download_and_prep_dataset():
    """
    Downloads PaySim dataset from GitHub and adds synthetic Location column.
    """
    csv_path = 'data/transactions.csv'
    
    if os.path.exists(csv_path):
        print(f"Dataset found at {csv_path}, skipping download.")
        df = pd.read_csv(csv_path)
    else:
        print(f"Downloading dataset from {GITHUB_DATA_URL}...")
        try:
            response = requests.get(GITHUB_DATA_URL)
            response.raise_for_status()
            content = response.content.decode('utf-8')
            df = pd.read_csv(io.StringIO(content))
            print("Download complete.")
            
            # Data Sampling for Speed & Demo
            # We use 50k rows to ensure GridSearchCV finishes reasonably fast
            target_size = 50000 
            if len(df) > target_size:
                print(f"Dataset is large ({len(df)} rows). Sampling {target_size} rows for efficient tuning...")
                # Stratified sample to keep fraud ratio
                fraud = df[df['isFraud'] == 1]
                legit = df[df['isFraud'] == 0]
                
                # Take all frauds if possible or sample
                n_fraud = len(fraud)
                n_legit = target_size - n_fraud
                
                if n_legit < 0: 
                   data_sample = df.sample(target_size)
                else:
                    legit_sample = legit.sample(n_legit)
                    data_sample = pd.concat([fraud, legit_sample])
                
                df = data_sample.sample(frac=1).reset_index(drop=True)
            
            # Inject synthetic 'Location' field
            print("Injecting synthetic 'Location' field for reporting...")
            locations = ['New York, USA', 'London, UK', 'Tokyo, JP', 'Mumbai, IN', 'Sydney, AU', 'Paris, FR', 'Lagos, NG', 'Dubai, UAE', 'Singapore, SG']
            df['Location'] = np.random.choice(locations, len(df))
            
            df.to_csv(csv_path, index=False)
            print("Dataset saved to data/transactions.csv")
            
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise

    return df

def train_model():
    df = download_and_prep_dataset()
    
    print("Pre-processing data...")
    
    # Encode 'type' explicitly in the dataframe BEFORE creating features matrix
    print("Encoding 'type' column...")
    le_type = LabelEncoder()
    df['type'] = le_type.fit_transform(df['type'])
    # Force int type to be absolutely sure
    df['type'] = df['type'].astype(int)
    
    # Verify dtypes
    print(f"Type column dtype: {df['type'].dtype}")
    
    # Select Features
    features_cols = ['type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
    X = df[features_cols].copy()
    y = df['isFraud']
    
    print(f"Features: {X.columns.tolist()}")
    print(f"Feature Dtypes:\n{X.dtypes}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Hyperparameter Tuning with GridSearchCV
    print("Starting Hyperparameter Tuning with GridSearchCV...")
    print("This may take a few minutes. Please wait.")
    
    # Param Grid
    param_grid = {
        'max_depth': [3, 6],           # Reduced for speed
        'learning_rate': [0.1, 0.3],     # Standard values
        'n_estimators': [100, 200]       # Standard values
    }
    
    xgb_model = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        tree_method='hist' # Explicitly use fast histogram method
    )
    
    grid_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=param_grid,
        scoring='f1', 
        cv=3,
        verbose=2,
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"Best Hyperparameters: {grid_search.best_params_}")
    
    # Evaluate
    y_pred = best_model.predict(X_test)
    print("Model Evaluation (Best Model):")
    print(classification_report(y_test, y_pred))
    
    # Save Artifacts
    joblib.dump(best_model, 'models/xgboost_model.pkl')
    joblib.dump(le_type, 'models/type_encoder.pkl')
    
    print("Model and encoder saved to 'models/'")

if __name__ == "__main__":
    train_model()
