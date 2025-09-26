#!/usr/bin/env python3
"""
Complete ML Pipeline for Patient Readmission Prediction
End-to-end pipeline: Data Generation → Feature Engineering → Model Training → Evaluation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from src.data_generator import HealthcareDataGenerator
from src.feature_engineering import FeatureEngineer
from src.model_trainer import ModelTrainer

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ReadmissionPredictionPipeline:
    def __init__(self, data_dir: str = "data", models_dir: str = "models"):
        """Initialize the complete ML pipeline"""
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        
        # Create directories
        self.data_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.data_generator = HealthcareDataGenerator(seed=42)
        self.feature_engineer = FeatureEngineer()
        self.model_trainer = ModelTrainer()
        
        # Data storage
        self.raw_data = None
        self.processed_data = None
        self.training_results = None
        
    def generate_data(self, n_patients: int = 10000, save_data: bool = True) -> pd.DataFrame:
        """Generate synthetic healthcare dataset"""
        logger.info("🏥 Generating synthetic healthcare dataset...")
        
        self.raw_data = self.data_generator.generate_dataset(n_patients)
        
        if save_data:
            filepath = self.data_dir / "synthetic_patients.csv"
            self.raw_data.to_csv(filepath, index=False)
            logger.info(f"💾 Data saved to {filepath}")
        
        # Display data summary
        self._display_data_summary(self.raw_data)
        
        return self.raw_data
    
    def prepare_features(self, data: pd.DataFrame = None) -> tuple:
        """Prepare features for machine learning"""
        logger.info("🔧 Preparing features for ML...")
        
        if data is None:
            data = self.raw_data
        
        if data is None:
            raise ValueError("No data available. Please generate data first.")
        
        # Prepare data using feature engineering pipeline
        X_train, X_test, y_train, y_test = self.feature_engineer.prepare_data(data)
        
        self.processed_data = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test
        }
        
        # Display feature engineering results
        self._display_feature_engineering_summary()
        
        return X_train, X_test, y_train, y_test
    
    def train_models(self, optimize_hyperparameters: bool = True, n_trials: int = 30) -> dict:
        """Train multiple ML models with hyperparameter optimization"""
        logger.info("🤖 Training ML models...")
        
        if self.processed_data is None:
            raise ValueError("No processed data available. Please prepare features first.")
        
        # Train all models
        self.training_results = self.model_trainer.train_all_models(
            self.processed_data['X_train'],
            self.processed_data['y_train'],
            self.processed_data['X_test'],
            self.processed_data['y_test'],
            optimize=optimize_hyperparameters,
            n_trials=n_trials
        )
        
        # Display training results
        self._display_training_results()
        
        return self.training_results
    
    def evaluate_models(self) -> pd.DataFrame:
        """Evaluate and compare all trained models"""
        logger.info("📊 Evaluating model performance...")
        
        if self.training_results is None:
            raise ValueError("No training results available. Please train models first.")
        
        # Get model comparison
        comparison = self.model_trainer.compare_models()
        
        # Display evaluation results
        self._display_evaluation_results(comparison)
        
        # Create visualizations
        self._create_evaluation_plots(comparison)
        
        return comparison
    
    def save_pipeline_artifacts(self):
        """Save all pipeline artifacts"""
        logger.info("💾 Saving pipeline artifacts...")
        
        # Save best model
        self.model_trainer.save_best_model(self.models_dir / "best_model.pkl")
        
        # Save feature engineering artifacts
        self.feature_engineer.save_preprocessing_artifacts(self.models_dir)
        
        # Save model comparison
        if self.training_results is not None:
            comparison = self.model_trainer.compare_models()
            comparison.to_csv(self.models_dir / "model_comparison.csv", index=False)
        
        logger.info("✅ All artifacts saved successfully!")
    
    def _display_data_summary(self, data: pd.DataFrame):
        """Display summary of the generated dataset"""
        print("\n" + "="*80)
        print("📊 DATASET SUMMARY")
        print("="*80)
        print(f"Total Patients: {len(data):,}")
        print(f"Features: {len(data.columns)}")
        print(f"Readmission Rate: {data['readmitted_30_days'].mean():.1%}")
        print(f"High-Risk Patients: {data['high_risk'].mean():.1%}")
        
        print(f"\n📈 Key Statistics:")
        print(f"   • Average Age: {data['age'].mean():.1f} years")
        print(f"   • Average Length of Stay: {data['length_of_stay'].mean():.1f} days")
        print(f"   • Average Chronic Conditions: {data['num_chronic_conditions'].mean():.1f}")
        print(f"   • Average Previous Admissions: {data['previous_admissions'].mean():.1f}")
    
    def _display_feature_engineering_summary(self):
        """Display feature engineering summary"""
        print("\n" + "="*80)
        print("🔧 FEATURE ENGINEERING SUMMARY")
        print("="*80)
        print(f"Training Set Shape: {self.processed_data['X_train'].shape}")
        print(f"Test Set Shape: {self.processed_data['X_test'].shape}")
        print(f"Target Distribution: {self.processed_data['y_train'].value_counts().to_dict()}")
        
        # Display top features
        if hasattr(self.feature_engineer, 'feature_importance'):
            top_features = self.feature_engineer.get_feature_importance_plot_data().head(10)
            print(f"\n🏆 Top 10 Most Important Features:")
            for idx, row in top_features.iterrows():
                print(f"   {idx+1:2d}. {row['feature']:<30} (Score: {row['score']:.4f})")
    
    def _display_training_results(self):
        """Display training results"""
        print("\n" + "="*80)
        print("🤖 MODEL TRAINING RESULTS")
        print("="*80)
        
        for model_name, result in self.training_results.items():
            metrics = result['metrics']
            print(f"{model_name.upper():<20} ROC AUC: {metrics['roc_auc']:.4f} | "
                  f"Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f}")
    
    def _display_evaluation_results(self, comparison: pd.DataFrame):
        """Display detailed evaluation results"""
        print("\n" + "="*80)
        print("📊 MODEL EVALUATION RESULTS")
        print("="*80)
        print(comparison.round(4))
        
        best_model = comparison.iloc[0]
        print(f"\n🥇 BEST MODEL: {best_model['Model']}")
        print(f"🎯 ROC AUC: {best_model['ROC AUC']:.4f}")
        print(f"🎯 Accuracy: {best_model['Accuracy']:.4f}")
        print(f"🎯 F1 Score: {best_model['F1 Score']:.4f}")
    
    def _create_evaluation_plots(self, comparison: pd.DataFrame):
        """Create evaluation visualizations"""
        logger.info("📈 Creating evaluation plots...")
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        # ROC AUC comparison
        axes[0, 0].bar(comparison['Model'], comparison['ROC AUC'], color='skyblue')
        axes[0, 0].set_title('ROC AUC Comparison')
        axes[0, 0].set_ylabel('ROC AUC')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Accuracy comparison
        axes[0, 1].bar(comparison['Model'], comparison['Accuracy'], color='lightgreen')
        axes[0, 1].set_title('Accuracy Comparison')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # F1 Score comparison
        axes[1, 0].bar(comparison['Model'], comparison['F1 Score'], color='lightcoral')
        axes[1, 0].set_title('F1 Score Comparison')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Precision vs Recall
        axes[1, 1].scatter(comparison['Precision'], comparison['Recall'], 
                          s=100, alpha=0.7, c=range(len(comparison)), cmap='viridis')
        for i, model in enumerate(comparison['Model']):
            axes[1, 1].annotate(model, (comparison['Precision'].iloc[i], comparison['Recall'].iloc[i]),
                               xytext=(5, 5), textcoords='offset points', fontsize=8)
        axes[1, 1].set_title('Precision vs Recall')
        axes[1, 1].set_xlabel('Precision')
        axes[1, 1].set_ylabel('Recall')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.models_dir / "model_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"📊 Evaluation plots saved to {plot_path}")
        
        plt.show()
    
    def run_complete_pipeline(self, n_patients: int = 10000, optimize: bool = True, 
                            n_trials: int = 30) -> dict:
        """Run the complete ML pipeline"""
        logger.info("🚀 Starting complete ML pipeline...")
        
        try:
            # Step 1: Generate data
            self.generate_data(n_patients)
            
            # Step 2: Prepare features
            self.prepare_features()
            
            # Step 3: Train models
            self.train_models(optimize_hyperparameters=optimize, n_trials=n_trials)
            
            # Step 4: Evaluate models
            comparison = self.evaluate_models()
            
            # Step 5: Save artifacts
            self.save_pipeline_artifacts()
            
            logger.info("✅ Complete pipeline finished successfully!")
            
            return {
                'raw_data': self.raw_data,
                'processed_data': self.processed_data,
                'training_results': self.training_results,
                'model_comparison': comparison
            }
            
        except Exception as e:
            logger.error(f"❌ Pipeline failed: {str(e)}")
            raise

def main():
    """Run the complete patient readmission prediction pipeline"""
    print("🏥 PATIENT READMISSION PREDICTION ML PIPELINE")
    print("="*80)
    print("This pipeline demonstrates:")
    print("• Classic ML algorithms (Random Forest, XGBoost, SVM, Logistic Regression)")
    print("• Hyperparameter optimization with Optuna")
    print("• Model evaluation and comparison")
    print("• MLflow experiment tracking")
    print("• Healthcare-specific metrics and insights")
    print("="*80)
    
    # Initialize pipeline
    pipeline = ReadmissionPredictionPipeline()
    
    # Run complete pipeline
    results = pipeline.run_complete_pipeline(
        n_patients=5000,  # Smaller dataset for faster execution
        optimize=True,
        n_trials=3  # Fewer trials for faster execution
    )
    
    print("\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    print("📁 Check the 'data' and 'models' directories for outputs")
    print("📊 Check MLflow UI at http://localhost:5000 for experiment tracking")
    
    return results

if __name__ == "__main__":
    results = main()
