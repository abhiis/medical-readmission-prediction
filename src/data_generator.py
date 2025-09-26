#!/usr/bin/env python3
"""
Synthetic Healthcare Data Generator for Patient Readmission Prediction
Creates realistic patient data with medical features and readmission outcomes
"""

import pandas as pd
import numpy as np
import random
from typing import List, Dict, Any
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HealthcareDataGenerator:
    def __init__(self, seed: int = 42):
        """Initialize the data generator with random seed for reproducibility"""
        np.random.seed(seed)
        random.seed(seed)
        self.seed = seed
        
        # Medical conditions and their readmission risk factors
        self.conditions = {
            'diabetes': {'base_risk': 0.15, 'age_factor': 0.02, 'comorbidity_factor': 0.1},
            'hypertension': {'base_risk': 0.12, 'age_factor': 0.015, 'comorbidity_factor': 0.08},
            'heart_failure': {'base_risk': 0.25, 'age_factor': 0.03, 'comorbidity_factor': 0.15},
            'copd': {'base_risk': 0.20, 'age_factor': 0.025, 'comorbidity_factor': 0.12},
            'kidney_disease': {'base_risk': 0.22, 'age_factor': 0.02, 'comorbidity_factor': 0.14},
            'stroke': {'base_risk': 0.18, 'age_factor': 0.025, 'comorbidity_factor': 0.11},
            'cancer': {'base_risk': 0.16, 'age_factor': 0.01, 'comorbidity_factor': 0.09},
            'mental_health': {'base_risk': 0.14, 'age_factor': 0.01, 'comorbidity_factor': 0.07}
        }
        
        # Insurance types and their impact on readmission
        self.insurance_types = ['Medicare', 'Medicaid', 'Private', 'Self-Pay']
        self.insurance_risk_factors = {'Medicare': 0.05, 'Medicaid': 0.08, 'Private': -0.02, 'Self-Pay': 0.12}
        
        # Discharge dispositions and their risk
        self.discharge_dispositions = ['Home', 'SNF', 'Rehab', 'Hospice', 'AMA']
        self.discharge_risk_factors = {'Home': -0.05, 'SNF': 0.15, 'Rehab': 0.08, 'Hospice': 0.20, 'AMA': 0.25}

    def generate_patient_demographics(self, n_patients: int) -> pd.DataFrame:
        """Generate patient demographic data"""
        logger.info(f"Generating demographics for {n_patients} patients...")
        
        data = {
            'patient_id': [f'P{i:06d}' for i in range(1, n_patients + 1)],
            'age': np.random.normal(65, 15, n_patients).astype(int),
            'gender': np.random.choice(['M', 'F'], n_patients, p=[0.48, 0.52]),
            'race': np.random.choice(['White', 'Black', 'Hispanic', 'Asian', 'Other'], 
                                   n_patients, p=[0.6, 0.2, 0.12, 0.05, 0.03]),
            'insurance_type': np.random.choice(self.insurance_types, n_patients, 
                                             p=[0.4, 0.25, 0.3, 0.05])
        }
        
        # Ensure age is within reasonable bounds
        data['age'] = np.clip(data['age'], 18, 100)
        
        return pd.DataFrame(data)

    def generate_medical_history(self, n_patients: int) -> pd.DataFrame:
        """Generate medical history and chronic conditions"""
        logger.info("Generating medical history...")
        
        data = {}
        
        # Generate chronic conditions (patients can have multiple)
        for condition in self.conditions.keys():
            # Age-dependent probability of having condition
            age_factor = np.random.uniform(0.1, 0.4, n_patients)
            data[f'has_{condition}'] = np.random.binomial(1, age_factor, n_patients)
        
        # Number of chronic conditions
        condition_cols = [f'has_{cond}' for cond in self.conditions.keys()]
        data['num_chronic_conditions'] = sum(data[col] for col in condition_cols)
        
        # Previous admissions (correlated with chronic conditions)
        base_admissions = np.random.poisson(0.5, n_patients)
        chronic_bonus = data['num_chronic_conditions'] * np.random.poisson(0.3, n_patients)
        data['previous_admissions'] = np.clip(base_admissions + chronic_bonus, 0, 10)
        
        # Emergency department visits
        data['ed_visits_last_year'] = np.random.poisson(1.2, n_patients)
        
        return pd.DataFrame(data)

    def generate_admission_data(self, n_patients: int) -> pd.DataFrame:
        """Generate current admission data"""
        logger.info("Generating admission data...")
        
        data = {
            'admission_type': np.random.choice(['Emergency', 'Urgent', 'Elective'], 
                                             n_patients, p=[0.6, 0.25, 0.15]),
            'admission_source': np.random.choice(['ER', 'Physician', 'Transfer', 'Other'], 
                                               n_patients, p=[0.5, 0.3, 0.15, 0.05]),
            'length_of_stay': np.random.lognormal(1.5, 0.8, n_patients).astype(int),
            'num_procedures': np.random.poisson(2.5, n_patients),
            'num_diagnoses': np.random.poisson(4.2, n_patients),
            'num_medications': np.random.poisson(8.5, n_patients)
        }
        
        # Ensure reasonable bounds
        data['length_of_stay'] = np.clip(data['length_of_stay'], 1, 30)
        data['num_procedures'] = np.clip(data['num_procedures'], 0, 15)
        data['num_diagnoses'] = np.clip(data['num_diagnoses'], 1, 20)
        data['num_medications'] = np.clip(data['num_medications'], 0, 25)
        
        return pd.DataFrame(data)

    def generate_discharge_data(self, n_patients: int) -> pd.DataFrame:
        """Generate discharge and follow-up data"""
        logger.info("Generating discharge data...")
        
        data = {
            'discharge_disposition': np.random.choice(self.discharge_dispositions, n_patients,
                                                    p=[0.7, 0.15, 0.08, 0.05, 0.02]),
            'has_follow_up_appointment': np.random.binomial(1, 0.75, n_patients),
            'days_to_follow_up': np.random.exponential(14, n_patients).astype(int),
            'discharge_medications': np.random.poisson(6, n_patients)
        }
        
        # Ensure reasonable bounds
        data['days_to_follow_up'] = np.clip(data['days_to_follow_up'], 1, 90)
        data['discharge_medications'] = np.clip(data['discharge_medications'], 0, 20)
        
        return pd.DataFrame(data)

    def calculate_readmission_risk(self, df: pd.DataFrame) -> pd.Series:
        """Calculate realistic readmission risk based on medical factors"""
        logger.info("Calculating readmission risk...")
        
        risk_scores = np.zeros(len(df))
        
        # Base risk
        risk_scores += 0.08
        
        # Age factor
        risk_scores += (df['age'] - 50) * 0.001
        
        # Chronic conditions
        for condition, factors in self.conditions.items():
            condition_col = f'has_{condition}'
            if condition_col in df.columns:
                has_condition = df[condition_col]
                risk_scores += has_condition * factors['base_risk']
                risk_scores += has_condition * (df['age'] - 50) * factors['age_factor']
        
        # Number of chronic conditions
        risk_scores += df['num_chronic_conditions'] * 0.02
        
        # Previous admissions
        risk_scores += df['previous_admissions'] * 0.03
        
        # Length of stay (longer stays = higher risk)
        risk_scores += (df['length_of_stay'] - 5) * 0.005
        
        # Number of procedures
        risk_scores += df['num_procedures'] * 0.01
        
        # Insurance type
        for insurance, risk_factor in self.insurance_risk_factors.items():
            risk_scores += (df['insurance_type'] == insurance) * risk_factor
        
        # Discharge disposition
        for disposition, risk_factor in self.discharge_risk_factors.items():
            risk_scores += (df['discharge_disposition'] == disposition) * risk_factor
        
        # Follow-up appointment
        risk_scores += (1 - df['has_follow_up_appointment']) * 0.05
        
        # Add some randomness
        risk_scores += np.random.normal(0, 0.02, len(df))
        
        # Convert to probabilities and ensure bounds
        probabilities = 1 / (1 + np.exp(-risk_scores))
        probabilities = np.clip(probabilities, 0.01, 0.8)
        
        return probabilities

    def generate_dataset(self, n_patients: int = 10000) -> pd.DataFrame:
        """Generate complete synthetic healthcare dataset"""
        logger.info(f"Generating synthetic healthcare dataset with {n_patients} patients...")
        
        # Generate all components
        demographics = self.generate_patient_demographics(n_patients)
        medical_history = self.generate_medical_history(n_patients)
        admission_data = self.generate_admission_data(n_patients)
        discharge_data = self.generate_discharge_data(n_patients)
        
        # Combine all data
        df = pd.concat([demographics, medical_history, admission_data, discharge_data], axis=1)
        
        # Calculate readmission risk
        readmission_prob = self.calculate_readmission_risk(df)
        df['readmission_probability'] = readmission_prob
        
        # Generate binary readmission outcome
        df['readmitted_30_days'] = np.random.binomial(1, readmission_prob)
        
        # Add some additional features
        df['risk_score'] = (readmission_prob * 100).round(1)
        df['high_risk'] = (readmission_prob > 0.2).astype(int)
        
        logger.info(f"Dataset generated successfully!")
        logger.info(f"Readmission rate: {df['readmitted_30_days'].mean():.3f}")
        logger.info(f"High-risk patients: {df['high_risk'].mean():.3f}")
        
        return df

    def save_dataset(self, df: pd.DataFrame, filepath: str = None):
        """Save the generated dataset to CSV"""
        if filepath is None:
            filepath = Path(__file__).parent.parent / "data" / "synthetic_patients.csv"
        
        # Ensure directory exists
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(filepath, index=False)
        logger.info(f"Dataset saved to {filepath}")
        
        return filepath

def main():
    """Generate and save the synthetic healthcare dataset"""
    generator = HealthcareDataGenerator(seed=42)
    
    # Generate dataset
    df = generator.generate_dataset(n_patients=10000)
    
    # Save dataset
    filepath = generator.save_dataset(df)
    
    # Display summary statistics
    print("\n" + "="*60)
    print("🏥 SYNTHETIC HEALTHCARE DATASET SUMMARY")
    print("="*60)
    print(f"📊 Total Patients: {len(df):,}")
    print(f"🎯 Readmission Rate: {df['readmitted_30_days'].mean():.1%}")
    print(f"⚠️  High-Risk Patients: {df['high_risk'].mean():.1%}")
    print(f"📁 Dataset saved to: {filepath}")
    
    print("\n📈 Key Statistics:")
    print(f"   • Average Age: {df['age'].mean():.1f} years")
    print(f"   • Average Length of Stay: {df['length_of_stay'].mean():.1f} days")
    print(f"   • Average Chronic Conditions: {df['num_chronic_conditions'].mean():.1f}")
    print(f"   • Average Previous Admissions: {df['previous_admissions'].mean():.1f}")
    
    print("\n🏥 Top Chronic Conditions:")
    condition_cols = [col for col in df.columns if col.startswith('has_')]
    for col in condition_cols:
        condition = col.replace('has_', '').replace('_', ' ').title()
        prevalence = df[col].mean()
        print(f"   • {condition}: {prevalence:.1%}")
    
    return df

if __name__ == "__main__":
    df = main()
