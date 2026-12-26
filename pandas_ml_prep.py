import sys

# Minimal pure Python pandas-like implementation or check for pandas
try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("Pandas and NumPy are required. Install them via: pip install pandas numpy")
    sys.exit(1)

def main():
    print("=== Pandas for AI/ML: Data Manipulation Example ===\n")
    
    # 1. Creating a synthetic raw dataset ( simulating real-world messy data )
    np.random.seed(42)
    data = {
        'customer_id': range(101, 111),
        'age': [25, 32, np.nan, 47, 22, 35, 52, np.nan, 29, 41],
        'income': [50000, 65000, 120000, np.nan, 45000, 80000, 110000, 95000, np.nan, 72000],
        'purchased': [1, 0, 1, 0, 0, 1, 1, 0, 1, 0]
    }
    
    df = pd.DataFrame(data)
    print("Original Raw DataFrame:")
    print(df, "\n")
    
    # 2. Handling Missing Values (Data Cleaning for ML)
    print("Cleaning missing values...")
    # Fill missing ages with median age
    df['age'] = df['age'].fillna(df['age'].median())
    # Fill missing income with mean income
    df['income'] = df['income'].fillna(df['income'].mean())
    print(df, "\n")
    
    # 3. Feature Engineering (Creating new predictive attributes)
    print("Engineering new features (Income per Age)...")
    df['income_per_age'] = df['income'] / df['age']
    print(df[['customer_id', 'income_per_age']], "\n")
    
    # 4. Encoding categorical or transforming features for ML models
    # Standardizing numeric features (Z-score normalization)
    print("Normalizing features for model ingestion...")
    df['income_scaled'] = (df['income'] - df['income'].mean()) / df['income'].std()
    
    print("Final Prepared Dataset for Model Training:")
    print(df[['customer_id', 'age', 'income_scaled', 'purchased']])
    
    print("\nData preparation complete! Ready to split into X (features) and y (target).")

if __name__ == '__main__':
    main()
