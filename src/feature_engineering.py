#!/usr/bin/env python3
"""
Feature Engineering for Patient Readmission Prediction
Handles data preprocessing, feature creation, and selection for ML pipeline
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import train_test_split
import logging
from typing import Tuple, List, Dict, Any
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    def __init__(self):
        """Initialize feature engineering pipeline"""
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.onehot_encoders = {}
        self.feature_selector = None
        self.selected_features = None
        self.feature_importance = None
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load the synthetic healthcare dataset"""
        logger.info(f"Loading data from {filepath}")
        df = pd.read_csv(filepath)
        logger.info(f"Loaded {len(df)} patients with {len(df.columns)} features")
        return df
    
    def basic_preprocessing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Perform basic data preprocessing"""
        logger.info("Performing basic preprocessing...")
        
        df_processed = df.copy()
        
        # Handle missing values (shouldn't be any in synthetic data, but good practice)
        # Fill numeric columns with median, categorical with mode
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        categorical_cols = df_processed.select_dtypes(include=['object', 'category']).columns
        
        if len(numeric_cols) > 0:
            df_processed[numeric_cols] = df_processed[numeric_cols].fillna(df_processed[numeric_cols].median())
        
        if len(categorical_cols) > 0:
            for col in categorical_cols:
                df_processed[col] = df_processed[col].fillna(df_processed[col].mode()[0] if len(df_processed[col].mode()) > 0 else 'Unknown')
        
        # Remove patient_id (not useful for ML)
        if 'patient_id' in df_processed.columns:
            df_processed = df_processed.drop('patient_id', axis=1)
        
        # Remove target-related columns that shouldn't be used as features
        target_cols = ['readmitted_30_days', 'readmission_probability', 'risk_score', 'high_risk']
        for col in target_cols:
            if col in df_processed.columns:
                df_processed = df_processed.drop(col, axis=1)
        
        logger.info(f"After preprocessing: {len(df_processed.columns)} features")
        return df_processed
    
    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create new features from existing ones"""
        logger.info("Creating derived features...")
        
        df_derived = df.copy()
        
        # Age groups
        df_derived['age_group'] = pd.cut(df_derived['age'], 
                                       bins=[0, 30, 50, 65, 80, 100], 
                                       labels=['Young', 'Middle', 'Senior', 'Elderly', 'Very_Elderly'])
        
        # Length of stay categories
        df_derived['los_category'] = pd.cut(df_derived['length_of_stay'],
                                          bins=[0, 2, 5, 10, 30],
                                          labels=['Short', 'Medium', 'Long', 'Very_Long'])
        
        # Complexity scores
        df_derived['medical_complexity'] = (
            df_derived['num_chronic_conditions'] * 0.3 +
            df_derived['num_diagnoses'] * 0.2 +
            df_derived['num_procedures'] * 0.3 +
            df_derived['num_medications'] * 0.2
        )
        
        # Risk indicators
        df_derived['multiple_chronic_conditions'] = (df_derived['num_chronic_conditions'] > 2).astype(int)
        df_derived['frequent_admissions'] = (df_derived['previous_admissions'] > 3).astype(int)
        df_derived['long_stay'] = (df_derived['length_of_stay'] > 7).astype(int)
        df_derived['high_medication_count'] = (df_derived['num_medications'] > 10).astype(int)
        
        # Interaction features
        df_derived['age_chronic_interaction'] = df_derived['age'] * df_derived['num_chronic_conditions']
        df_derived['los_procedure_interaction'] = df_derived['length_of_stay'] * df_derived['num_procedures']
        
        # Emergency admission flag
        df_derived['emergency_admission'] = (df_derived['admission_type'] == 'Emergency').astype(int)
        
        # High-risk discharge
        high_risk_discharge = ['SNF', 'Hospice', 'AMA']
        df_derived['high_risk_discharge'] = df_derived['discharge_disposition'].isin(high_risk_discharge).astype(int)
        
        logger.info(f"Created {len(df_derived.columns) - len(df.columns)} new features")
        return df_derived
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical features"""
        logger.info("Encoding categorical features...")
        
        df_encoded = df.copy()
        
        # Identify categorical columns
        categorical_cols = df_encoded.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Label encode binary categorical variables
        binary_categorical = []
        multi_categorical = []
        
        for col in categorical_cols:
            unique_values = df_encoded[col].nunique()
            if unique_values == 2:
                binary_categorical.append(col)
            else:
                multi_categorical.append(col)
        
        # Label encode binary categorical
        for col in binary_categorical:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col])
            self.label_encoders[col] = le
        
        # One-hot encode multi-categorical
        if multi_categorical:
            df_encoded = pd.get_dummies(df_encoded, columns=multi_categorical, prefix=multi_categorical)
        
        logger.info(f"Encoded {len(binary_categorical)} binary and {len(multi_categorical)} multi-categorical features")
        return df_encoded
    
    def select_features(self, X: pd.DataFrame, y: pd.Series, method: str = 'mutual_info', k: int = 20) -> pd.DataFrame:
        """Select most important features"""
        logger.info(f"Selecting top {k} features using {method}...")
        
        if method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
        elif method == 'f_classif':
            selector = SelectKBest(score_func=f_classif, k=k)
        else:
            raise ValueError("Method must be 'mutual_info' or 'f_classif'")
        
        X_selected = selector.fit_transform(X, y)
        self.feature_selector = selector
        self.selected_features = X.columns[selector.get_support()].tolist()
        
        # Store feature importance scores
        feature_scores = pd.DataFrame({
            'feature': X.columns,
            'score': selector.scores_,
            'selected': selector.get_support()
        }).sort_values('score', ascending=False)
        
        self.feature_importance = feature_scores
        
        logger.info(f"Selected {len(self.selected_features)} features")
        logger.info(f"Top 5 features: {self.selected_features[:5]}")
        
        return pd.DataFrame(X_selected, columns=self.selected_features, index=X.index)
    
    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale numerical features"""
        logger.info("Scaling numerical features...")
        
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    def get_feature_importance_plot_data(self) -> pd.DataFrame:
        """Get feature importance data for plotting"""
        if self.feature_importance is None:
            raise ValueError("Feature selection must be performed first")
        
        return self.feature_importance.head(15)
    
    def prepare_data(self, df: pd.DataFrame, target_col: str = 'readmitted_30_days', 
                    test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Complete data preparation pipeline"""
        logger.info("Starting complete data preparation pipeline...")
        
        # Basic preprocessing
        df_processed = self.basic_preprocessing(df)
        
        # Create derived features
        df_derived = self.create_derived_features(df_processed)
        
        # Encode categorical features
        df_encoded = self.encode_categorical_features(df_derived)
        
        # Separate features and target
        X = df_encoded
        y = df[target_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Select features
        X_train_selected = self.select_features(X_train, y_train)
        X_test_selected = X_test[self.selected_features]
        
        # Scale features
        X_train_scaled = self.scale_features(X_train_selected, fit=True)
        X_test_scaled = self.scale_features(X_test_selected, fit=False)
        
        logger.info(f"Final dataset shape: {X_train_scaled.shape}")
        logger.info(f"Target distribution: {y_train.value_counts().to_dict()}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def save_preprocessing_artifacts(self, filepath: str = None):
        """Save preprocessing artifacts for later use"""
        if filepath is None:
            filepath = Path(__file__).parent.parent / "models"
        
        filepath = Path(filepath)
        filepath.mkdir(parents=True, exist_ok=True)
        
        import joblib
        
        # Save scaler
        joblib.dump(self.scaler, filepath / "scaler.pkl")
        
        # Save label encoders
        joblib.dump(self.label_encoders, filepath / "label_encoders.pkl")
        
        # Save feature selector
        if self.feature_selector is not None:
            joblib.dump(self.feature_selector, filepath / "feature_selector.pkl")
        
        # Save feature importance
        if self.feature_importance is not None:
            self.feature_importance.to_csv(filepath / "feature_importance.csv", index=False)
        
        logger.info(f"Preprocessing artifacts saved to {filepath}")

def main():
    """Test the feature engineering pipeline"""
    from data_generator import HealthcareDataGenerator
    
    # Generate sample data
    generator = HealthcareDataGenerator(seed=42)
    df = generator.generate_dataset(n_patients=1000)
    
    # Initialize feature engineer
    fe = FeatureEngineer()
    
    # Prepare data
    X_train, X_test, y_train, y_test = fe.prepare_data(df)
    
    # Display results
    print("\n" + "="*60)
    print("🔧 FEATURE ENGINEERING RESULTS")
    print("="*60)
    print(f"📊 Training set shape: {X_train.shape}")
    print(f"📊 Test set shape: {X_test.shape}")
    print(f"🎯 Target distribution: {y_train.value_counts().to_dict()}")
    
    print(f"\n🏆 Top 10 Most Important Features:")
    top_features = fe.get_feature_importance_plot_data().head(10)
    for idx, row in top_features.iterrows():
        print(f"   {idx+1:2d}. {row['feature']:<30} (Score: {row['score']:.4f})")
    
    return X_train, X_test, y_train, y_test, fe

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, fe = main()
