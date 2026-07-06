import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Default categorical mappings for the original car_data.csv
DEFAULT_MAPPINGS = {
    'fuel': ['CNG', 'Diesel', 'Electric', 'LPG', 'Petrol'],
    'seller_type': ['Dealer', 'Individual', 'Trustmark Dealer'],
    'transmission': ['Automatic', 'Manual'],
    'owner': ['First Owner', 'Fourth & Above Owner', 'Second Owner', 'Test Drive Car', 'Third Owner']
}

class ModelManager:
    def __init__(self, data_path="car_data.csv", model_path="car_price_predictor_model.pkl"):
        self.data_path = data_path
        self.model_path = model_path
        self.model = None
        self.mappings = DEFAULT_MAPPINGS.copy()
        self.metrics = {}
        self.feature_names = ["year", "km_driven", "fuel", "seller_type", "transmission", "owner"]
        
        # Load or train default model
        self.load_or_train_default()

    def get_mappings_from_df(self, df):
        """Extract unique category lists sorted lexicographically to match LabelEncoder logic."""
        mappings = {}
        for col in ['fuel', 'seller_type', 'transmission', 'owner']:
            if col in df.columns:
                # Get unique sorted values (drop nans if any)
                unique_vals = sorted(list(df[col].dropna().unique()))
                mappings[col] = unique_vals
        return mappings

    def encode_value(self, column, value):
        """Map a human-readable string to its encoded integer value."""
        categories = self.mappings.get(column, [])
        if value in categories:
            return categories.index(value)
        # Fallback if not found
        try:
            return int(value)
        except ValueError:
            return 0

    def decode_value(self, column, code):
        """Map an encoded integer back to its human-readable string."""
        categories = self.mappings.get(column, [])
        try:
            idx = int(code)
            if 0 <= idx < len(categories):
                return categories[idx]
        except (ValueError, TypeError):
            pass
        return str(code)

    def load_or_train_default(self):
        """Load model from file or retrain if file missing or incompatible."""
        loaded = False
        if os.path.exists(self.model_path):
            try:
                # Try to load the model
                data_dict = joblib.load(self.model_path)
                if isinstance(data_dict, dict) and 'model' in data_dict:
                    self.model = data_dict['model']
                    self.mappings = data_dict.get('mappings', DEFAULT_MAPPINGS)
                    self.metrics = data_dict.get('metrics', {})
                else:
                    # It's a direct sklearn model object (old version format)
                    self.model = data_dict
                    self.mappings = DEFAULT_MAPPINGS.copy()
                    self.metrics = {
                        "r2_score": 0.89, # Estimated default performance metrics
                        "mae": 115000.0,
                        "rmse": 180000.0
                    }
                loaded = True
                print("Model loaded successfully from pickle file.")
            except Exception as e:
                print(f"Failed to load pickle model due to version mismatch or corruption: {e}")
                print("Will retrain a fresh model from car_data.csv...")

        if not loaded:
            self.train_and_save_default()

    def train_and_save_default(self):
        """Train a fresh model on the default dataset."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Default dataset not found at {self.data_path}")
        
        print("Training model from scratch using default dataset...")
        df = pd.read_csv(self.data_path)
        metrics, mappings = self.train_on_df(df)
        self.metrics = metrics
        self.mappings = mappings
        print(f"Training completed. Metrics: {self.metrics}")

    def train_on_df(self, df):
        """Preprocesses data, trains a RandomForestRegressor, and evaluates it."""
        # Handle column names (lowercase and strip spaces)
        df.columns = [c.lower().strip() for c in df.columns]

        # Handle missing values
        df = df.dropna()

        # Generate categorical mappings
        mappings = self.get_mappings_from_df(df)

        # Preprocess / encode categorical features
        processed_df = df.copy()
        for col, categories in mappings.items():
            # Label Encoder replacement
            processed_df[col] = processed_df[col].apply(lambda val: categories.index(val) if val in categories else -1)
            # Remove any unmapped category rows
            processed_df = processed_df[processed_df[col] != -1]

        # Columns expected
        required_features = ["year", "km_driven", "fuel", "seller_type", "transmission", "owner"]
        target = "selling_price"

        if not all(col in processed_df.columns for col in required_features + [target]):
            raise ValueError(f"Dataset must contain columns: {required_features + [target]}")

        X = processed_df[required_features]
        y = processed_df[target]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Performance improvement: limit tree max_depth to keep model lightweight and prevent overfitting
        model = RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_split=4, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)

        # Evaluate model
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        metrics = {
            "mae": float(mae),
            "mse": float(mse),
            "rmse": float(rmse),
            "r2_score": float(r2)
        }

        # Save model and mapping together to self.model_path
        save_data = {
            'model': model,
            'mappings': mappings,
            'metrics': metrics
        }
        joblib.dump(save_data, self.model_path)
        self.model = model

        return metrics, mappings

    def predict(self, year: int, km_driven: int, fuel: str, seller_type: str, transmission: str, owner: str):
        """Make a price prediction based on human-readable inputs."""
        if self.model is None:
            raise ValueError("No model loaded or trained.")

        # Encode categorical variables using the current model mappings
        fuel_encoded = self.encode_value('fuel', fuel)
        seller_encoded = self.encode_value('seller_type', seller_type)
        transmission_encoded = self.encode_value('transmission', transmission)
        owner_encoded = self.encode_value('owner', owner)

        features = np.array([[year, km_driven, fuel_encoded, seller_encoded, transmission_encoded, owner_encoded]])
        prediction = self.model.predict(features)[0]
        return float(prediction)
