"""
Maternal Health Risk Data Set Preprocessing Pipeline
Maternal Mind - FYP Project

Author: Senior Data Scientist
Date: November 2025

Dataset: Maternal Health Risk - Physiological measurements for pregnancy risk assessment
Features: Age, SystolicBP, DiastolicBP, BS (Blood Sugar), BodyTemp, HeartRate, RiskLevel
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

class MaternalHealthRiskPreprocessor:
    """
    Comprehensive preprocessing class for Maternal Health Risk dataset
    """
    
    def __init__(self, data_path):
        """Initialize with dataset path"""
        self.data_path = data_path
        self.data = None
        self.processed_data = None
        self.scaler = None
        self.label_encoder = None
        self.feature_columns = []
        self.target_column = 'RiskLevel'
        
    def load_data(self):
        """Load and perform initial data exploration"""
        print("=" * 70)
        print("LOADING MATERNAL HEALTH RISK DATASET")
        print("=" * 70)
        
        self.data = pd.read_csv(self.data_path)
        print(f"✅ Dataset loaded successfully!")
        print(f"📊 Shape: {self.data.shape}")
        print(f"📋 Columns: {list(self.data.columns)}")
        
        return self.data
    
    def explore_data(self):
        """Comprehensive data exploration"""
        print("\n" + "=" * 70)
        print("DATA EXPLORATION & ANALYSIS")
        print("=" * 70)
        
        # Basic statistics
        print("\n1. 📈 DATASET OVERVIEW:")
        print(f"   Records: {len(self.data):,}")
        print(f"   Features: {len(self.data.columns)-1}")
        print(f"   Target: {self.target_column}")
        
        # Data types and info
        print("\n2. 📊 DATA TYPES & INFO:")
        print(self.data.info())
        
        # Missing values analysis
        print("\n3. 🔍 MISSING VALUES ANALYSIS:")
        missing_vals = self.data.isnull().sum()
        missing_percent = (missing_vals / len(self.data)) * 100
        missing_df = pd.DataFrame({
            'Missing Count': missing_vals,
            'Missing Percentage': missing_percent.round(2)
        })
        if missing_vals.sum() > 0:
            print(missing_df[missing_df['Missing Count'] > 0])
        else:
            print("   ✅ No missing values found!")
        
        # Target variable analysis
        print("\n4. 🎯 RISK LEVEL DISTRIBUTION:")
        risk_counts = self.data[self.target_column].value_counts()
        risk_percent = (risk_counts / len(self.data) * 100).round(1)
        
        for risk, count in risk_counts.items():
            percentage = risk_percent[risk]
            print(f"   {risk.upper()}: {count:,} ({percentage}%)")
        
        # Feature statistics
        print("\n5. 📋 FEATURE STATISTICS:")
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        stats_df = self.data[numeric_cols].describe().round(2)
        print(stats_df)
        
        # Age analysis
        print("\n6. 👶 AGE ANALYSIS:")
        print(f"   Age Range: {self.data['Age'].min()} - {self.data['Age'].max()} years")
        print(f"   Mean Age: {self.data['Age'].mean():.1f} years")
        print(f"   Age Groups:")
        age_bins = [0, 18, 25, 35, 45, 100]
        age_labels = ['<18', '18-24', '25-34', '35-44', '45+']
        age_groups = pd.cut(self.data['Age'], bins=age_bins, labels=age_labels, right=False)
        age_dist = age_groups.value_counts()
        for age_group, count in age_dist.items():
            print(f"     {age_group}: {count:,}")
        
        # Physiological ranges analysis
        print("\n7. 🩺 PHYSIOLOGICAL RANGES ANALYSIS:")
        
        # Blood Pressure Analysis
        print("   📊 BLOOD PRESSURE:")
        print(f"     Systolic BP: {self.data['SystolicBP'].min()}-{self.data['SystolicBP'].max()} mmHg")
        print(f"     Diastolic BP: {self.data['DiastolicBP'].min()}-{self.data['DiastolicBP'].max()} mmHg")
        
        # Categorize BP according to medical standards
        def categorize_bp(systolic, diastolic):
            if systolic < 120 and diastolic < 80:
                return 'Normal'
            elif systolic < 130 and diastolic < 80:
                return 'Elevated'
            elif systolic < 140 or diastolic < 90:
                return 'Stage 1 Hypertension'
            else:
                return 'Stage 2 Hypertension'
        
        bp_categories = self.data.apply(lambda row: categorize_bp(row['SystolicBP'], row['DiastolicBP']), axis=1)
        bp_dist = bp_categories.value_counts()
        for bp_cat, count in bp_dist.items():
            print(f"     {bp_cat}: {count:,}")
        
        # Blood Sugar Analysis
        print(f"\n   🍬 BLOOD SUGAR: {self.data['BS'].min():.1f}-{self.data['BS'].max():.1f}")
        bs_normal = (self.data['BS'] < 7.8).sum()
        bs_high = (self.data['BS'] >= 7.8).sum()
        print(f"     Normal (<7.8): {bs_normal:,}")
        print(f"     High (≥7.8): {bs_high:,}")
        
        # Body Temperature Analysis
        print(f"\n   🌡️ BODY TEMPERATURE: {self.data['BodyTemp'].min():.1f}-{self.data['BodyTemp'].max():.1f}°F")
        temp_normal = ((self.data['BodyTemp'] >= 97) & (self.data['BodyTemp'] <= 99)).sum()
        temp_fever = (self.data['BodyTemp'] > 99).sum()
        temp_low = (self.data['BodyTemp'] < 97).sum()
        print(f"     Normal (97-99°F): {temp_normal:,}")
        print(f"     Fever (>99°F): {temp_fever:,}")
        print(f"     Low (<97°F): {temp_low:,}")
        
        # Heart Rate Analysis
        print(f"\n   💓 HEART RATE: {self.data['HeartRate'].min()}-{self.data['HeartRate'].max()} bpm")
        hr_normal = ((self.data['HeartRate'] >= 60) & (self.data['HeartRate'] <= 100)).sum()
        hr_tachy = (self.data['HeartRate'] > 100).sum()
        hr_brady = (self.data['HeartRate'] < 60).sum()
        print(f"     Normal (60-100 bpm): {hr_normal:,}")
        print(f"     Tachycardia (>100 bpm): {hr_tachy:,}")
        print(f"     Bradycardia (<60 bpm): {hr_brady:,}")
        
        return self.data.describe(include='all')
    
    def clean_and_validate_data(self):
        """Clean and validate the dataset"""
        print("\n" + "=" * 70)
        print("DATA CLEANING & VALIDATION")
        print("=" * 70)
        
        # Create a copy for processing
        self.processed_data = self.data.copy()
        
        print("1. 🧹 DATA CLEANING:")
        
        # Check for duplicates
        duplicates = self.processed_data.duplicated().sum()
        if duplicates > 0:
            print(f"   ⚠️ Found {duplicates} duplicate rows - removing...")
            self.processed_data = self.processed_data.drop_duplicates()
        else:
            print("   ✅ No duplicate rows found")
        
        # Check for outliers using IQR method
        print("\n2. 🎯 OUTLIER DETECTION:")
        numeric_cols = ['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate']
        
        outlier_counts = {}
        for col in numeric_cols:
            Q1 = self.processed_data[col].quantile(0.25)
            Q3 = self.processed_data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = ((self.processed_data[col] < lower_bound) | 
                       (self.processed_data[col] > upper_bound)).sum()
            outlier_counts[col] = outliers
            
            if outliers > 0:
                print(f"   {col}: {outliers} outliers detected")
            else:
                print(f"   {col}: ✅ No outliers")
        
        # Medical validation checks
        print("\n3. 🩺 MEDICAL VALIDATION:")
        
        # Age validation
        invalid_age = ((self.processed_data['Age'] < 10) | (self.processed_data['Age'] > 70)).sum()
        print(f"   Age outside normal pregnancy range (10-70): {invalid_age}")
        
        # Blood pressure validation
        invalid_bp = ((self.processed_data['SystolicBP'] < 70) | 
                     (self.processed_data['SystolicBP'] > 200) |
                     (self.processed_data['DiastolicBP'] < 40) | 
                     (self.processed_data['DiastolicBP'] > 120)).sum()
        print(f"   Blood pressure outside normal ranges: {invalid_bp}")
        
        # Body temperature validation (converting from Fahrenheit)
        invalid_temp = ((self.processed_data['BodyTemp'] < 95) | 
                       (self.processed_data['BodyTemp'] > 106)).sum()
        print(f"   Body temperature outside survivable range: {invalid_temp}")
        
        # Heart rate validation
        invalid_hr = ((self.processed_data['HeartRate'] < 40) | 
                     (self.processed_data['HeartRate'] > 150)).sum()
        print(f"   Heart rate outside normal ranges: {invalid_hr}")
        
        print(f"\n✅ Data cleaning completed!")
        print(f"📊 Final dataset shape: {self.processed_data.shape}")
        
        return self.processed_data
    
    def feature_engineering(self):
        """Create advanced features for maternal health risk assessment"""
        print("\n" + "=" * 70)
        print("ADVANCED FEATURE ENGINEERING")
        print("=" * 70)
        
        print("1. 🔧 CREATING CLINICAL FEATURES:")
        
        # Blood Pressure Features
        self.processed_data['PulsePressure'] = (self.processed_data['SystolicBP'] - 
                                              self.processed_data['DiastolicBP'])
        self.processed_data['MeanArterialPressure'] = (self.processed_data['DiastolicBP'] + 
                                                     (self.processed_data['PulsePressure'] / 3))
        
        # Hypertension categories
        def bp_category(systolic, diastolic):
            if systolic >= 140 or diastolic >= 90:
                return 2  # Hypertension
            elif systolic >= 120 or diastolic >= 80:
                return 1  # Elevated
            else:
                return 0  # Normal
        
        self.processed_data['BP_Category'] = self.processed_data.apply(
            lambda row: bp_category(row['SystolicBP'], row['DiastolicBP']), axis=1
        )
        
        # Blood Sugar Categories
        self.processed_data['BS_Category'] = pd.cut(
            self.processed_data['BS'],
            bins=[0, 5.6, 7.0, float('inf')],
            labels=[0, 1, 2]  # Normal, Prediabetic, Diabetic
        ).astype(int)
        
        # Age Categories
        self.processed_data['Age_Category'] = pd.cut(
            self.processed_data['Age'],
            bins=[0, 18, 25, 35, 45, 100],
            labels=[0, 1, 2, 3, 4],  # Very young, Young, Normal, Advanced, Very advanced
            right=False
        ).astype(int)
        
        # Body Temperature Categories
        self.processed_data['Temp_Category'] = pd.cut(
            self.processed_data['BodyTemp'],
            bins=[0, 97, 99, 101, float('inf')],
            labels=[0, 1, 2, 3]  # Low, Normal, Mild fever, High fever
        ).astype(int)
        
        # Heart Rate Categories
        self.processed_data['HR_Category'] = pd.cut(
            self.processed_data['HeartRate'],
            bins=[0, 60, 100, 120, float('inf')],
            labels=[0, 1, 2, 3]  # Bradycardia, Normal, Mild tachy, Severe tachy
        ).astype(int)
        
        print("2. 🧠 CREATING COMPOSITE RISK FEATURES:")
        
        # Cardiovascular Risk Score
        self.processed_data['CardiovascularRisk'] = (
            self.processed_data['BP_Category'] * 0.4 +
            self.processed_data['HR_Category'] * 0.3 +
            (self.processed_data['Age'] / 100) * 0.3
        )
        
        # Metabolic Risk Score
        self.processed_data['MetabolicRisk'] = (
            self.processed_data['BS_Category'] * 0.6 +
            self.processed_data['Temp_Category'] * 0.4
        )
        
        # Overall Physiological Stress Score
        # Normalize each component to 0-1 scale first
        features_to_normalize = ['SystolicBP', 'DiastolicBP', 'BS', 'HeartRate']
        for feature in features_to_normalize:
            min_val = self.processed_data[feature].min()
            max_val = self.processed_data[feature].max()
            self.processed_data[f'{feature}_normalized'] = (
                (self.processed_data[feature] - min_val) / (max_val - min_val)
            )
        
        self.processed_data['PhysiologicalStress'] = (
            self.processed_data['SystolicBP_normalized'] * 0.25 +
            self.processed_data['DiastolicBP_normalized'] * 0.25 +
            self.processed_data['BS_normalized'] * 0.25 +
            self.processed_data['HeartRate_normalized'] * 0.25
        )
        
        print("3. 🎯 CREATING INTERACTION FEATURES:")
        
        # Age-BP interaction (older age + high BP = higher risk)
        self.processed_data['Age_BP_Interaction'] = (
            self.processed_data['Age_Category'] * self.processed_data['BP_Category']
        )
        
        # BS-Age interaction (diabetes risk increases with age)
        self.processed_data['BS_Age_Interaction'] = (
            self.processed_data['BS_Category'] * self.processed_data['Age_Category']
        )
        
        # Multi-system dysfunction score
        self.processed_data['MultiSystemRisk'] = (
            (self.processed_data['BP_Category'] > 0).astype(int) +
            (self.processed_data['BS_Category'] > 0).astype(int) +
            (self.processed_data['HR_Category'] > 1).astype(int) +
            (self.processed_data['Temp_Category'] > 1).astype(int)
        )
        
        print("4. 📊 RISK SCORING:")
        
        # Create comprehensive maternal risk score
        risk_weights = {
            'CardiovascularRisk': 0.3,
            'MetabolicRisk': 0.2,
            'PhysiologicalStress': 0.2,
            'Age_Category': 0.1,
            'MultiSystemRisk': 0.2
        }
        
        # Calculate weighted risk score
        self.processed_data['MaternalRiskScore'] = 0
        for feature, weight in risk_weights.items():
            # Normalize feature to 0-1 scale
            feature_min = self.processed_data[feature].min()
            feature_max = self.processed_data[feature].max()
            if feature_max > feature_min:
                normalized_feature = (self.processed_data[feature] - feature_min) / (feature_max - feature_min)
                self.processed_data['MaternalRiskScore'] += normalized_feature * weight
        
        # Define final feature columns for modeling
        self.feature_columns = [
            # Original features
            'Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate',
            # Engineered features
            'PulsePressure', 'MeanArterialPressure',
            'BP_Category', 'BS_Category', 'Age_Category', 'Temp_Category', 'HR_Category',
            'CardiovascularRisk', 'MetabolicRisk', 'PhysiologicalStress',
            'Age_BP_Interaction', 'BS_Age_Interaction', 'MultiSystemRisk',
            'MaternalRiskScore'
        ]
        
        print(f"✅ Feature engineering completed!")
        print(f"🔧 Created {len(self.feature_columns)} features for modeling")
        
        return self.processed_data
    
    def encode_target_variable(self):
        """Encode target variable for machine learning"""
        print("\n" + "=" * 70)
        print("TARGET VARIABLE ENCODING")
        print("=" * 70)
        
        # Create label encoder
        self.label_encoder = LabelEncoder()
        
        # Encode risk levels
        print("Original risk levels:", self.processed_data[self.target_column].unique())
        
        # Map to ordinal encoding for proper ordering
        risk_mapping = {'low risk': 0, 'mid risk': 1, 'high risk': 2}
        self.processed_data['RiskLevel_Encoded'] = self.processed_data[self.target_column].map(risk_mapping)
        
        print("Encoded risk levels:")
        encoding_df = pd.DataFrame({
            'Original': list(risk_mapping.keys()),
            'Encoded': list(risk_mapping.values())
        })
        print(encoding_df)
        
        print("\nEncoded distribution:")
        encoded_dist = self.processed_data['RiskLevel_Encoded'].value_counts().sort_index()
        for code, count in encoded_dist.items():
            original = [k for k, v in risk_mapping.items() if v == code][0]
            print(f"   {code} ({original}): {count:,}")
        
        return self.processed_data
    
    def prepare_for_modeling(self, test_size=0.2, random_state=42):
        """Prepare data for machine learning"""
        print("\n" + "=" * 70)
        print("PREPARING DATA FOR MACHINE LEARNING")
        print("=" * 70)
        
        # Select features and target
        X = self.processed_data[self.feature_columns]
        y = self.processed_data['RiskLevel_Encoded']
        
        print(f"📊 Features shape: {X.shape}")
        print(f"🎯 Target shape: {y.shape}")
        
        # Handle any remaining missing values
        if X.isnull().sum().sum() > 0:
            print("⚠️ Handling missing values in features...")
            X = X.fillna(X.median())
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, 
            stratify=y  # Maintain class distribution
        )
        
        # Scale features
        print("🔧 Scaling features using StandardScaler...")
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
        
        print("✅ Data preparation completed!")
        print(f"📈 Training set: {X_train_scaled.shape}")
        print(f"📊 Test set: {X_test_scaled.shape}")
        print(f"🎯 Class distribution in training set:")
        train_dist = y_train.value_counts().sort_index()
        risk_names = ['Low Risk', 'Mid Risk', 'High Risk']
        for i, (code, count) in enumerate(train_dist.items()):
            print(f"   {risk_names[code]}: {count:,} ({count/len(y_train)*100:.1f}%)")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def quick_model_validation(self, X_train, X_test, y_train, y_test):
        """Quick model validation to demonstrate ML readiness"""
        print("\n" + "=" * 70)
        print("QUICK MODEL VALIDATION")
        print("=" * 70)
        
        # Train a Random Forest model
        print("🌲 Training Random Forest model...")
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = rf_model.predict(X_test)
        accuracy = (y_pred == y_test).mean()
        
        print(f"✅ Model trained successfully!")
        print(f"🎯 Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
        
        # Classification report
        print("\n📊 Detailed Classification Report:")
        risk_names = ['Low Risk', 'Mid Risk', 'High Risk']
        print(classification_report(y_test, y_pred, target_names=risk_names))
        
        # Feature importance
        print("\n🔍 Top 10 Most Important Features:")
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        for i, (_, row) in enumerate(feature_importance.head(10).iterrows()):
            print(f"{i+1:2d}. {row['feature']:<25} {row['importance']:.4f}")
        
        return rf_model, accuracy, feature_importance
    
    def generate_summary_report(self):
        """Generate comprehensive summary report"""
        print("\n" + "=" * 70)
        print("PREPROCESSING SUMMARY REPORT")
        print("=" * 70)
        
        summary = {
            'total_records': len(self.processed_data),
            'total_features': len(self.feature_columns),
            'risk_distribution': self.processed_data['RiskLevel_Encoded'].value_counts().sort_index().to_dict(),
            'mean_age': self.processed_data['Age'].mean(),
            'age_range': f"{self.processed_data['Age'].min()}-{self.processed_data['Age'].max()}",
            'hypertension_cases': (self.processed_data['BP_Category'] >= 1).sum(),
            'diabetes_risk_cases': (self.processed_data['BS_Category'] >= 1).sum(),
            'high_cardiovascular_risk': (self.processed_data['CardiovascularRisk'] > 1.5).sum(),
            'data_quality_score': 100 - (self.processed_data.isnull().sum().sum() / 
                                        (len(self.processed_data) * len(self.processed_data.columns)) * 100)
        }
        
        print("📈 DATASET STATISTICS:")
        print(f"   Total Records: {summary['total_records']:,}")
        print(f"   Total Features: {summary['total_features']}")
        print(f"   Age Range: {summary['age_range']} years (Mean: {summary['mean_age']:.1f})")
        print(f"   Data Quality Score: {summary['data_quality_score']:.1f}%")
        
        print("\n🎯 RISK DISTRIBUTION:")
        risk_names = ['Low Risk', 'Mid Risk', 'High Risk']
        for code, count in summary['risk_distribution'].items():
            percentage = (count / summary['total_records']) * 100
            print(f"   {risk_names[code]}: {count:,} ({percentage:.1f}%)")
        
        print("\n🩺 CLINICAL INSIGHTS:")
        print(f"   Hypertension Cases: {summary['hypertension_cases']:,}")
        print(f"   Diabetes Risk Cases: {summary['diabetes_risk_cases']:,}")
        print(f"   High Cardiovascular Risk: {summary['high_cardiovascular_risk']:,}")
        
        return summary
    
    def save_processed_data(self, output_path):
        """Save processed data to CSV"""
        print(f"\n💾 Saving processed data to: {output_path}")
        self.processed_data.to_csv(output_path, index=False)
        
        # Save feature documentation
        feature_info = pd.DataFrame({
            'feature': self.feature_columns,
            'type': ['numeric'] * len(self.feature_columns),
            'description': [
                'Age in years', 'Systolic Blood Pressure', 'Diastolic Blood Pressure',
                'Blood Sugar level', 'Body Temperature', 'Heart Rate',
                'Pulse Pressure', 'Mean Arterial Pressure',
                'BP Category (0:Normal, 1:Elevated, 2:Hypertension)',
                'BS Category (0:Normal, 1:Prediabetic, 2:Diabetic)',
                'Age Category (0:<18, 1:18-24, 2:25-34, 3:35-44, 4:45+)',
                'Temperature Category', 'Heart Rate Category',
                'Cardiovascular Risk Score', 'Metabolic Risk Score', 'Physiological Stress Score',
                'Age-BP Interaction', 'BS-Age Interaction', 'Multi-System Risk Count',
                'Overall Maternal Risk Score'
            ][:len(self.feature_columns)]
        })
        
        feature_path = output_path.replace('.csv', '_features.csv')
        feature_info.to_csv(feature_path, index=False)
        
        print("✅ Data saved successfully!")
        print(f"📋 Feature documentation saved to: {feature_path}")
        
        return output_path


# Main execution function
def main():
    """Main preprocessing pipeline execution"""
    print("🤱 MATERNAL HEALTH RISK - PREPROCESSING PIPELINE")
    print("=" * 80)
    
    # Initialize preprocessor
    data_path = r"e:\FYP\Preprocessing\data\Maternal Health Risk Data Set.csv"
    preprocessor = MaternalHealthRiskPreprocessor(data_path)
    
    try:
        # 1. Load data
        print("🔄 Step 1: Loading dataset...")
        data = preprocessor.load_data()
        
        # 2. Explore data
        print("🔄 Step 2: Exploring dataset...")
        description = preprocessor.explore_data()
        
        # 3. Clean and validate
        print("🔄 Step 3: Cleaning and validating...")
        cleaned_data = preprocessor.clean_and_validate_data()
        
        # 4. Feature engineering
        print("🔄 Step 4: Engineering features...")
        engineered_data = preprocessor.feature_engineering()
        
        # 5. Encode target
        print("🔄 Step 5: Encoding target variable...")
        encoded_data = preprocessor.encode_target_variable()
        
        # 6. Prepare for modeling
        print("🔄 Step 6: Preparing for ML...")
        X_train, X_test, y_train, y_test = preprocessor.prepare_for_modeling()
        
        # 7. Quick model validation
        print("🔄 Step 7: Validating ML readiness...")
        model, accuracy, feature_importance = preprocessor.quick_model_validation(
            X_train, X_test, y_train, y_test
        )
        
        # 8. Generate summary
        print("🔄 Step 8: Generating summary...")
        summary = preprocessor.generate_summary_report()
        
        # 9. Save processed data
        print("🔄 Step 9: Saving processed data...")
        output_path = r"e:\FYP\Preprocessing\data\processed_maternal_health_risk.csv"
        preprocessor.save_processed_data(output_path)
        
        print("\n" + "=" * 80)
        print("🎉 PREPROCESSING COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"📊 Dataset: {len(preprocessor.processed_data):,} records, {len(preprocessor.feature_columns)} features")
        print(f"🎯 Model Accuracy: {accuracy:.1%}")
        print(f"💾 Saved to: {output_path}")
        print(f"🏆 Your Maternal Health Risk dataset is ML-ready!")
        
        return preprocessor, X_train, X_test, y_train, y_test
        
    except Exception as e:
        print(f"❌ Error during preprocessing: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # Execute the preprocessing pipeline
    result = main()