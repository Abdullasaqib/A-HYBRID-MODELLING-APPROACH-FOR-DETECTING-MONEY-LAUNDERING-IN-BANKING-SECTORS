# A HYBRID MODELLING APPROACH FOR DETECTING MONEY LAUNDERING IN BANKING SECTORS

## Overview
This project is an advanced **AI-powered Money Laundering Detection System** designed for the banking sector. It employs a **Hybrid Modelling Approach** that dynamically adapts to different datasets, combining:
1.  **Dynamic Supervised Learning (XGBoost)**: Automatically trains a custom model on uploaded datasets when labeled data (e.g., `isFraud`) is present.
2.  **Unsupervised Anomaly Detection (Isolation Forest)**: Acts as a fallback for unlabeled or unknown datasets to identify statistical outliers.
3.  **Feature Engineering & Tuning**: Automatically engineers financial features (like Balance Errors) and tunes hyperparameters (`RandomizedSearchCV`) on the fly for maximum accuracy.

## Key Features
-   **Dynamic Model Training**: The system analyzes the columns of *any* uploaded CSV. If it detects a target column (e.g., `isFraud`, `Class`), it learns from that specific file in real-time.
-   **Auto-Balancing**: Handles class imbalance (fraud is rare) by dynamically calculating `scale_pos_weight`, ensuring the model doesn't just predict "Legal" for everything.
-   **Smart Filtering**: Filters out low-confidence predictions to prevent false alarms on small transactions.
-   **Interactive Dashboard**: A modern, glassmorphism-inspired UI with drag-and-drop upload, real-time stats, and paginated results.
-   **Fast & Scalable**: Uses data sampling for hyperparameter tuning to ensure large datasets (millions of rows) are processed in seconds.

## Architecture

### Backend (`app.py`)
-   **Framework**: FastAPI (High performance, async).
-   **Logic**:
    -   **Step 1**: Parse CSV and identify columns.
    -   **Step 2**: If labeled, trigger **Dynamic XGBoost**.
    -   **Step 3**: Engineer features (`errorBalanceOrig`, `errorBalanceDest`).
    -   **Step 4**: Tune hyperparameters using a sample of the data.
    -   **Step 5**: Train full model and predict suspicious transactions.
    -   **Fallback**: If unlabeled, use **Isolation Forest** to find anomalies.

### Frontend
-   **Tech Stack**: HTML5, Vanilla CSS3, Vanilla JavaScript.
-   **Features**:
    -   Client-side Pagination (50 rows/page).
    -   Real-time status updates ("Tuning Model...", "Analyzing...").
    -   Responsive Design.

## Installation & Setup

### Prerequisites
-   Python 3.8+
-   Git

### Steps
1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/Abdullasaqib/A-HYBRID-MODELLING-APPROACH-FOR-DETECTING-MONEY-LAUNDERING-IN-BANKING-SECTORS.git
    cd A-HYBRID-MODELLING-APPROACH-FOR-DETECTING-MONEY-LAUNDERING-IN-BANKING-SECTORS
    ```

2.  **Create a Virtual Environment** (Optional but recommended):
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Application**:
    ```bash
    uvicorn app:app --reload
    ```
    The server will start at `http://127.0.0.1:8000`.

## Usage
1.  Open your browser to `http://127.0.0.1:8000`.
2.  **Upload a Transaction CSV**:
    -   The system accepts standard banking logs (e.g., PaySim format).
    -   Columns like `amount`, `oldBalanceOrig`, `newBalanceOrig`, `isFraud` are automatically detected.
3.  **Wait for Analysis**:
    -   The system will automatically tune its internal AI model to your specific file.
4.  **View Results**:
    -   Suspicious transactions are listed in the table.
    -   Use the **Next/Previous** buttons to navigate through flagged cases.

## Project Structure
```
MoneyLaunderingDetection/
├── app.py                 # Main FastAPI Backend & Dynamic AI Logic
├── requirements.txt       # Python Dependencies
├── static/
│   ├── style.css          # UI Styling
│   └── script.js          # Frontend Logic (Pagination, API calls)
├── templates/
│   └── index.html         # Main Dashboard HTML
├── training/
│   └── train_model.py     # Offline training script (optional)
└── models/                # Storage for serialized models
```

## Contributors
-   **Abdulla Saqib** - *Lead Developer*
