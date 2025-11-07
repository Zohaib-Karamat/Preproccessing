"""
Comprehensive Preprocessing Pipeline for Postnatal Depression Dataset
Maternal Mind - FYP Project

Author: Senior Data Scientist
Date: November 2025
"""

import pandas as pd
import numpy as np
import re
from datetime import datetime
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
import warnings
warnings.filterwarnings('ignore')

class PostnatalDataPreprocessor:
    """
    Comprehensive preprocessing class for postnatal depression dataset
    """
    
    def __init__(self, data_path):
        """Initialize with dataset path"""
        self.data_path = data_path
        self.data = None
        self.processed_data = None
        self.label_encoders = {}
        self.scaler = None
        self.feature_columns = []
        self.target_column = 'depression_risk_score'
        
    def load_data(self):
        """Load and perform initial data exploration"""
        print("=" * 60)
        print("LOADING POSTNATAL DEPRESSION DATASET")
        print("=" * 60)
        
        self.data = pd.read_csv(self.data_path)
        print(f"Dataset loaded successfully!")
        print(f"Shape: {self.data.shape}")
        print(f"Columns: {list(self.data.columns)}")
        
        return self.data
    
    def explore_data(self):
        """Comprehensive data exploration"""
        print("\n" + "=" * 60)
        print("DATA EXPLORATION")
        print("=" * 60)
        
        # Basic info
        print("\n1. Dataset Info:")
        print(self.data.info())
        
        # Missing values
        print("\n2. Missing Values:")
        missing_vals = self.data.isnull().sum()
        missing_percent = (missing_vals / len(self.data)) * 100
        missing_df = pd.DataFrame({
            'Missing Count': missing_vals,
            'Missing Percentage': missing_percent
        })
        print(missing_df[missing_df['Missing Count'] > 0])
        
        # Unique values in each column
        print("\n3. Unique Values per Column:")
        for col in self.data.columns:
            unique_vals = self.data[col].unique()
            print(f"{col}: {len(unique_vals)} unique values")
            if len(unique_vals) <= 10:
                print(f"   Values: {unique_vals}")
            print()
        
        # Age distribution
        print("\n4. Age Distribution:")
        print(self.data['Age'].value_counts().sort_index())
        
        return self.data.describe(include='all')
    
    def clean_data(self):
        """Clean and standardize the dataset"""
        print("\n" + "=" * 60)
        print("DATA CLEANING")
        print("=" * 60)
        
        # Create a copy for processing
        self.processed_data = self.data.copy()
        
        # 1. Clean timestamp
        print("1. Processing timestamps...")
        self.processed_data['Timestamp'] = pd.to_datetime(self.processed_data['Timestamp'])
        self.processed_data['Hour'] = self.processed_data['Timestamp'].dt.hour
        self.processed_data['DayOfWeek'] = self.processed_data['Timestamp'].dt.dayofweek
        
        # 2. Standardize age groups
        print("2. Processing age groups...")
        age_mapping = {
            '25-30': 1, '30-35': 2, '35-40': 3, 
            '40-45': 4, '45-50': 5
        }
        self.processed_data['Age_Numeric'] = self.processed_data['Age'].map(age_mapping)
        
        # 3. Standardize categorical responses
        print("3. Standardizing categorical responses...")
        
        # Define response mappings for different question types
        binary_responses = ['Yes', 'No']
        frequency_responses = ['No', 'Yes', 'Sometimes', 'Two or more days a week', 'Often']
        intensity_responses = ['No', 'Maybe', 'Yes']
        special_responses = ['Not at all', 'No', 'Yes']
        suicide_responses = ['No', 'Yes', 'Not interested to say']
        
        # Create standardized response mappings
        self.response_mappings = {
            # Binary responses (0-1 scale)
            'binary': {'No': 0, 'Yes': 1},
            
            # Frequency responses (0-4 scale)
            'frequency': {
                'No': 0, 
                'Yes': 1, 
                'Sometimes': 2, 
                'Two or more days a week': 3, 
                'Often': 4
            },
            
            # Intensity responses (0-2 scale)
            'intensity': {'No': 0, 'Maybe': 1, 'Yes': 2},
            
            # Special appetite responses
            'appetite': {'Not at all': 0, 'No': 1, 'Yes': 2},
            
            # Suicide attempt responses
            'suicide': {'No': 0, 'Yes': 1, 'Not interested to say': -1}
        }
        
        # Apply mappings to specific columns
        column_mappings = {
            'Feeling sad or Tearful': 'frequency',
            'Irritable towards baby & partner': 'frequency',
            'Trouble sleeping at night': 'frequency',
            'Problems concentrating or making decision': 'frequency',
            'Overeating or loss of appetite': 'appetite',
            'Feeling anxious': 'binary',
            'Feeling of guilt': 'intensity',
            'Problems of bonding with baby': 'frequency',
            'Suicide attempt': 'suicide'
        }
        
        for col, mapping_type in column_mappings.items():
            mapping = self.response_mappings[mapping_type]
            self.processed_data[f'{col}_Encoded'] = self.processed_data[col].map(mapping)
            print(f"   Encoded {col}")
        
        # 4. Handle special cases and missing values
        print("4. Handling missing values and special cases...")
        
        # Handle 'Not interested to say' in suicide attempt
        suicide_mask = self.processed_data['Suicide attempt_Encoded'] == -1
        print(f"   Found {suicide_mask.sum()} 'Not interested to say' responses in suicide attempt")
        
        # For analysis, we might want to treat these as missing or as a separate category
        # For now, let's treat as missing (0) but flag them
        self.processed_data['Suicide_NoResponse'] = suicide_mask.astype(int)
        self.processed_data.loc[suicide_mask, 'Suicide attempt_Encoded'] = 0
        
        print(f"Data cleaning completed!")
        print(f"Processed data shape: {self.processed_data.shape}")
        
        return self.processed_data
    
    def create_depression_risk_score(self):
        """Create a comprehensive depression risk score"""
        print("\n" + "=" * 60)
        print("CREATING DEPRESSION RISK SCORE")
        print("=" * 60)
        
        # Define weights based on clinical importance for postnatal depression
        weights = {
            'Feeling sad or Tearful_Encoded': 0.20,
            'Irritable towards baby & partner_Encoded': 0.15,
            'Trouble sleeping at night_Encoded': 0.10,
            'Problems concentrating or making decision_Encoded': 0.10,
            'Overeating or loss of appetite_Encoded': 0.10,
            'Feeling anxious_Encoded': 0.15,
            'Feeling of guilt_Encoded': 0.10,
            'Problems of bonding with baby_Encoded': 0.15,
            'Suicide attempt_Encoded': 0.25  # Highest weight for suicide risk
        }
        
        # Calculate weighted risk score
        risk_score = 0
        for col, weight in weights.items():
            # Normalize each component to 0-1 scale for fair weighting
            max_val = self.processed_data[col].max()
            if max_val > 0:
                normalized_col = self.processed_data[col] / max_val
                risk_score += normalized_col * weight
        
        self.processed_data['depression_risk_score'] = risk_score
        
        # Create categorical risk levels
        self.processed_data['risk_level'] = pd.cut(
            self.processed_data['depression_risk_score'],
            bins=[0, 0.3, 0.6, 1.0],
            labels=['Low', 'Moderate', 'High'],
            include_lowest=True
        )
        
        print("Risk score distribution:")
        print(self.processed_data['risk_level'].value_counts())
        print(f"Mean risk score: {self.processed_data['depression_risk_score'].mean():.3f}")
        print(f"Std risk score: {self.processed_data['depression_risk_score'].std():.3f}")
        
        return self.processed_data
    
    def feature_engineering(self):
        """Create additional engineered features"""
        print("\n" + "=" * 60)
        print("FEATURE ENGINEERING")
        print("=" * 60)
        
        # 1. Symptom cluster scores
        print("1. Creating symptom cluster scores...")
        
        # Emotional symptoms cluster
        emotional_cols = [
            'Feeling sad or Tearful_Encoded',
            'Feeling anxious_Encoded',
            'Feeling of guilt_Encoded'
        ]
        self.processed_data['emotional_symptoms'] = self.processed_data[emotional_cols].mean(axis=1)
        
        # Behavioral symptoms cluster
        behavioral_cols = [
            'Irritable towards baby & partner_Encoded',
            'Trouble sleeping at night_Encoded',
            'Overeating or loss of appetite_Encoded'
        ]
        self.processed_data['behavioral_symptoms'] = self.processed_data[behavioral_cols].mean(axis=1)
        
        # Cognitive symptoms cluster
        cognitive_cols = [
            'Problems concentrating or making decision_Encoded'
        ]
        self.processed_data['cognitive_symptoms'] = self.processed_data[cognitive_cols].mean(axis=1)
        
        # Bonding/relationship symptoms
        bonding_cols = [
            'Problems of bonding with baby_Encoded'
        ]
        self.processed_data['bonding_symptoms'] = self.processed_data[bonding_cols].mean(axis=1)
        
        # 2. Total symptom count
        symptom_cols = [col for col in self.processed_data.columns if col.endswith('_Encoded')]
        self.processed_data['total_symptoms'] = (self.processed_data[symptom_cols] > 0).sum(axis=1)
        
        # 3. Age-related features
        print("2. Creating age-related features...")
        self.processed_data['age_risk'] = (self.processed_data['Age_Numeric'] <= 2).astype(int)  # Younger mothers
        
        # 4. Temporal features
        print("3. Creating temporal features...")
        self.processed_data['late_night_response'] = (self.processed_data['Hour'] >= 22).astype(int)
        self.processed_data['weekend_response'] = (self.processed_data['DayOfWeek'] >= 5).astype(int)
        
        # 5. Interaction features
        print("4. Creating interaction features...")
        self.processed_data['sadness_bonding_interaction'] = (
            self.processed_data['Feeling sad or Tearful_Encoded'] * 
            self.processed_data['Problems of bonding with baby_Encoded']
        )
        
        self.processed_data['anxiety_irritability_interaction'] = (
            self.processed_data['Feeling anxious_Encoded'] * 
            self.processed_data['Irritable towards baby & partner_Encoded']
        )
        
        print("Feature engineering completed!")
        
        # Define final feature columns
        self.feature_columns = [
            # Original encoded features
            'Age_Numeric', 'Hour', 'DayOfWeek',
            'Feeling sad or Tearful_Encoded',
            'Irritable towards baby & partner_Encoded',
            'Trouble sleeping at night_Encoded',
            'Problems concentrating or making decision_Encoded',
            'Overeating or loss of appetite_Encoded',
            'Feeling anxious_Encoded',
            'Feeling of guilt_Encoded',
            'Problems of bonding with baby_Encoded',
            'Suicide attempt_Encoded',
            
            # Engineered features
            'emotional_symptoms', 'behavioral_symptoms',
            'cognitive_symptoms', 'bonding_symptoms',
            'total_symptoms', 'age_risk',
            'late_night_response', 'weekend_response',
            'sadness_bonding_interaction', 'anxiety_irritability_interaction'
        ]
        
        return self.processed_data
    
    def prepare_for_modeling(self, test_size=0.2, random_state=42):
        """Prepare data for machine learning"""
        print("\n" + "=" * 60)
        print("PREPARING DATA FOR MODELING")
        print("=" * 60)
        
        # Select features and target
        X = self.processed_data[self.feature_columns]
        y = self.processed_data[self.target_column]
        
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        # Handle any remaining missing values
        if X.isnull().sum().sum() > 0:
            print("Handling missing values in features...")
            X = X.fillna(X.median())
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=None
        )
        
        # Scale features
        print("Scaling features...")
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrames
        X_train_scaled = pd.DataFrame(
            X_train_scaled, 
            columns=self.feature_columns,
            index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            X_test_scaled, 
            columns=self.feature_columns,
            index=X_test.index
        )
        
        print("Data preparation completed!")
        print(f"Training set: {X_train_scaled.shape}")
        print(f"Test set: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def generate_data_summary(self):
        """Generate comprehensive data summary"""
        print("\n" + "=" * 60)
        print("DATA SUMMARY REPORT")
        print("=" * 60)
        
        summary = {
            'total_records': len(self.processed_data),
            'features_count': len(self.feature_columns),
            'risk_distribution': self.processed_data['risk_level'].value_counts().to_dict(),
            'mean_risk_score': self.processed_data['depression_risk_score'].mean(),
            'high_risk_percentage': (self.processed_data['risk_level'] == 'High').mean() * 100,
            'age_distribution': self.processed_data['Age'].value_counts().to_dict(),
            'suicide_risk_cases': (self.processed_data['Suicide attempt_Encoded'] == 1).sum(),
        }
        
        print("Summary Statistics:")
        for key, value in summary.items():
            print(f"  {key}: {value}")
        
        return summary
    
    def save_processed_data(self, output_path):
        """Save processed data to CSV"""
        print(f"\nSaving processed data to: {output_path}")
        self.processed_data.to_csv(output_path, index=False)
        print("Data saved successfully!")
        
        # Also save feature list
        feature_info = pd.DataFrame({
            'feature': self.feature_columns,
            'type': ['numeric'] * len(self.feature_columns)
        })
        feature_path = output_path.replace('.csv', '_features.csv')
        feature_info.to_csv(feature_path, index=False)
        print(f"Feature information saved to: {feature_path}")


# Main execution function
def main():
    """Main preprocessing pipeline execution"""
    print("MATERNAL MIND - POSTNATAL DEPRESSION DATA PREPROCESSING")
    print("=" * 80)
    
    # Initialize preprocessor
    data_path = r"e:\FYP\Preprocessing\Datasets\post natal data.csv"
    preprocessor = PostnatalDataPreprocessor(data_path)
    
    # Execute preprocessing pipeline
    try:
        # 1. Load data
        data = preprocessor.load_data()
        
        # 2. Explore data
        description = preprocessor.explore_data()
        
        # 3. Clean data
        cleaned_data = preprocessor.clean_data()
        
        # 4. Create risk score
        risk_data = preprocessor.create_depression_risk_score()
        
        # 5. Feature engineering
        engineered_data = preprocessor.feature_engineering()
        
        # 6. Prepare for modeling
        X_train, X_test, y_train, y_test = preprocessor.prepare_for_modeling()
        
        # 7. Generate summary
        summary = preprocessor.generate_data_summary()
        
        # 8. Save processed data
        output_path = r"e:\FYP\Preprocessing\Datasets\processed_postnatal_data.csv"
        preprocessor.save_processed_data(output_path)
        
        print("\n" + "=" * 80)
        print("PREPROCESSING COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"Processed dataset ready for machine learning!")
        print(f"Features: {len(preprocessor.feature_columns)}")
        print(f"Records: {len(preprocessor.processed_data)}")
        print(f"High-risk cases: {(preprocessor.processed_data['risk_level'] == 'High').sum()}")
        
        return preprocessor, X_train, X_test, y_train, y_test
        
    except Exception as e:
        print(f"Error during preprocessing: {str(e)}")
        return None


if __name__ == "__main__":
    # Execute the preprocessing pipeline
    result = main()
