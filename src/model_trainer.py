#!/usr/bin/env python3
"""
Model Training and Hyperparameter Optimization for Patient Readmission Prediction
Demonstrates classic ML algorithms, hyperparameter tuning with Optuna, and MLflow tracking
"""

import pandas as pd
import numpy as np
import optuna
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix, classification_report)
import xgboost as xgb
import logging
from typing import Dict, Any, Tuple, List
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, experiment_name: str = "readmission_prediction"):
        """Initialize model trainer with MLflow tracking"""
        self.experiment_name = experiment_name
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.best_params = None
        
        # Setup MLflow
        mlflow.set_experiment(experiment_name)
        
    def get_model_configs(self) -> Dict[str, Dict[str, Any]]:
        """Define model configurations for different algorithms"""
        return {
            'random_forest': {
                'model_class': RandomForestClassifier,
                'params': {
                    'n_estimators': (50, 200),
                    'max_depth': (5, 20),
                    'min_samples_split': (2, 10),
                    'min_samples_leaf': (1, 5),
                    'max_features': ['sqrt', 'log2', None],
                    'random_state': 42
                }
            },
            'xgboost': {
                'model_class': xgb.XGBClassifier,
                'params': {
                    'n_estimators': (50, 200),
                    'max_depth': (3, 10),
                    'learning_rate': (0.01, 0.3),
                    'subsample': (0.6, 1.0),
                    'colsample_bytree': (0.6, 1.0),
                    'random_state': 42
                }
            },
            'svm': {
                'model_class': SVC,
                'params': {
                    'C': (0.1, 10.0),
                    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1.0],
                    'kernel': ['rbf', 'poly', 'sigmoid'],
                    'probability': True,
                    'random_state': 42
                }
            },
            'logistic_regression': {
                'model_class': LogisticRegression,
                'params': {
                    'C': (0.01, 10.0),
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'saga'],
                    'max_iter': (100, 1000),
                    'random_state': 42
                }
            }
        }
    
    def create_objective_function(self, model_name: str, X: pd.DataFrame, y: pd.Series, 
                                cv_folds: int = 5) -> callable:
        """Create Optuna objective function for hyperparameter optimization"""
        
        def objective(trial):
            model_config = self.get_model_configs()[model_name]
            model_class = model_config['model_class']
            param_ranges = model_config['params']
            
            # Sample hyperparameters
            params = {}
            for param_name, param_range in param_ranges.items():
                if isinstance(param_range, tuple):
                    if isinstance(param_range[0], int):
                        params[param_name] = trial.suggest_int(param_name, param_range[0], param_range[1])
                    else:
                        params[param_name] = trial.suggest_float(param_name, param_range[0], param_range[1])
                elif isinstance(param_range, list):
                    params[param_name] = trial.suggest_categorical(param_name, param_range)
                else:
                    params[param_name] = param_range
            
            # Create and train model
            model = model_class(**params)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X, y, cv=cv_folds, scoring='roc_auc')
            mean_score = cv_scores.mean()
            
            return mean_score
        
        return objective
    
    def optimize_hyperparameters(self, model_name: str, X: pd.DataFrame, y: pd.Series,
                               n_trials: int = 50, cv_folds: int = 5) -> Dict[str, Any]:
        """Optimize hyperparameters using Optuna"""
        logger.info(f"Optimizing hyperparameters for {model_name}...")
        
        # Create study
        study = optuna.create_study(direction='maximize')
        
        # Create objective function
        objective = self.create_objective_function(model_name, X, y, cv_folds)
        
        # Optimize
        study.optimize(objective, n_trials=n_trials)
        
        logger.info(f"Best score for {model_name}: {study.best_value:.4f}")
        logger.info(f"Best parameters: {study.best_params}")
        
        return {
            'best_score': study.best_value,
            'best_params': study.best_params,
            'study': study
        }
    
    def train_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series,
                   X_test: pd.DataFrame, y_test: pd.Series, optimize: bool = True,
                   n_trials: int = 50) -> Dict[str, Any]:
        """Train a model with optional hyperparameter optimization"""
        
        with mlflow.start_run(run_name=f"{model_name}_{'optimized' if optimize else 'default'}"):
            
            # Get model configuration
            model_config = self.get_model_configs()[model_name]
            model_class = model_config['model_class']
            
            if optimize:
                # Optimize hyperparameters
                optimization_result = self.optimize_hyperparameters(
                    model_name, X_train, y_train, n_trials
                )
                best_params = optimization_result['best_params']
                best_score = optimization_result['best_score']
            else:
                # Use default parameters
                best_params = {k: v for k, v in model_config['params'].items() 
                             if not isinstance(v, (tuple, list))}
                best_score = 0
            
            # Train final model with best parameters
            model = model_class(**best_params)
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            metrics = self.calculate_metrics(y_test, y_pred, y_pred_proba)
            
            # Log to MLflow
            mlflow.log_params(best_params)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, f"{model_name}_model")
            
            # Store model
            self.models[model_name] = {
                'model': model,
                'params': best_params,
                'metrics': metrics,
                'optimization_score': best_score
            }
            
            # Update best model
            if metrics['roc_auc'] > self.best_score:
                self.best_model = model
                self.best_score = metrics['roc_auc']
                self.best_params = best_params
            
            logger.info(f"Trained {model_name} - ROC AUC: {metrics['roc_auc']:.4f}")
            
            return {
                'model': model,
                'metrics': metrics,
                'params': best_params
            }
    
    def calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                         y_pred_proba: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics"""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred),
            'roc_auc': roc_auc_score(y_true, y_pred_proba)
        }
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_test: pd.DataFrame, y_test: pd.Series,
                        optimize: bool = True, n_trials: int = 30) -> Dict[str, Any]:
        """Train all models and compare performance"""
        logger.info("Training all models...")
        
        model_names = list(self.get_model_configs().keys())
        results = {}
        
        for model_name in model_names:
            try:
                result = self.train_model(
                    model_name, X_train, y_train, X_test, y_test,
                    optimize=optimize, n_trials=n_trials
                )
                results[model_name] = result
            except Exception as e:
                logger.error(f"Error training {model_name}: {str(e)}")
                continue
        
        return results
    
    def compare_models(self) -> pd.DataFrame:
        """Compare performance of all trained models"""
        if not self.models:
            raise ValueError("No models have been trained yet")
        
        comparison_data = []
        for model_name, model_info in self.models.items():
            metrics = model_info['metrics']
            comparison_data.append({
                'Model': model_name,
                'ROC AUC': metrics['roc_auc'],
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1 Score': metrics['f1_score']
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('ROC AUC', ascending=False)
        
        return df_comparison
    
    def get_feature_importance(self, model_name: str = None) -> pd.DataFrame:
        """Get feature importance from the best model or specified model"""
        if model_name is None:
            model_name = max(self.models.keys(), key=lambda k: self.models[k]['metrics']['roc_auc'])
        
        model = self.models[model_name]['model']
        
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': [f'feature_{i}' for i in range(len(model.feature_importances_))],
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
        else:
            logger.warning(f"Model {model_name} does not have feature_importances_")
            return None
        
        return importance_df
    
    def save_best_model(self, filepath: str = None):
        """Save the best performing model"""
        if self.best_model is None:
            raise ValueError("No model has been trained yet")
        
        if filepath is None:
            filepath = Path(__file__).parent.parent / "models" / "best_model.pkl"
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.best_model, filepath)
        logger.info(f"Best model saved to {filepath}")
        
        # Save model metadata
        metadata = {
            'model_type': type(self.best_model).__name__,
            'best_score': self.best_score,
            'best_params': self.best_params,
            'metrics': self.models[max(self.models.keys(), 
                                     key=lambda k: self.models[k]['metrics']['roc_auc'])]['metrics']
        }
        
        import json
        with open(filepath.parent / "model_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return filepath

def main():
    """Test the model training pipeline"""
    from feature_engineering import FeatureEngineer
    from data_generator import HealthcareDataGenerator
    
    # Generate sample data
    generator = HealthcareDataGenerator(seed=42)
    df = generator.generate_dataset(n_patients=2000)
    
    # Prepare data
    fe = FeatureEngineer()
    X_train, X_test, y_train, y_test = fe.prepare_data(df)
    
    # Train models
    trainer = ModelTrainer()
    results = trainer.train_all_models(X_train, y_train, X_test, y_test, 
                                     optimize=True, n_trials=20)
    
    # Compare models
    comparison = trainer.compare_models()
    
    print("\n" + "="*80)
    print("🏆 MODEL COMPARISON RESULTS")
    print("="*80)
    print(comparison.round(4))
    
    print(f"\n🥇 Best Model: {comparison.iloc[0]['Model']}")
    print(f"🎯 Best ROC AUC: {comparison.iloc[0]['ROC AUC']:.4f}")
    
    # Save best model
    trainer.save_best_model()
    
    return trainer, comparison

if __name__ == "__main__":
    trainer, comparison = main()
