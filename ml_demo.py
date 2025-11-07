"""
Machine Learning Model Training Demo
Maternal Mind FYP - Postnatal Depression Prediction

This script demonstrates that your preprocessed data is ready for ML modeling
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

def load_processed_data():
    """Load the preprocessed dataset"""
    data_path = r"e:\FYP\Preprocessing\Datasets\processed_postnatal_data.csv"
    return pd.read_csv(data_path)

def prepare_ml_data(data):
    """Prepare data for machine learning"""
    
    # Feature columns (engineered features)
    feature_columns = [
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
        'emotional_symptoms', 'behavioral_symptoms',
        'cognitive_symptoms', 'bonding_symptoms',
        'total_symptoms', 'age_risk',
        'late_night_response', 'weekend_response',
        'sadness_bonding_interaction', 'anxiety_irritability_interaction'
    ]
    
    # Select features and handle missing values
    X = data[feature_columns].copy()
    
    # Convert all columns to numeric, replacing any non-numeric values with median
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
        X[col] = X[col].fillna(X[col].median())
    
    # Target variable - ensure no missing values
    y = data['risk_level'].copy()
    y = y.fillna('Moderate')  # Fill any missing risk levels with moderate
    
    print(f"Features prepared: {X.shape}")
    print(f"Target classes: {y.value_counts().to_dict()}")
    
    return X, y, feature_columns

def train_and_evaluate_models(X, y):
    """Train multiple ML models and evaluate performance"""
    
    print("=" * 60)
    print("MACHINE LEARNING MODEL TRAINING & EVALUATION")
    print("=" * 60)
    
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n{name}:")
        print("-" * 40)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        
        # Train model on full dataset for feature importance
        model.fit(X, y)
        
        # Predictions
        y_pred = model.predict(X)
        accuracy = accuracy_score(y, y_pred)
        
        # Store results
        results[name] = {
            'model': model,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'accuracy': accuracy
        }
        
        print(f"Cross-validation accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        print(f"Training accuracy: {accuracy:.3f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y, y_pred))
    
    return results

def analyze_feature_importance(results, feature_columns):
    """Analyze feature importance from Random Forest"""
    
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 60)
    
    rf_model = results['Random Forest']['model']
    
    # Get feature importance
    importance_df = pd.DataFrame({
        'feature': feature_columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print("-" * 40)
    for i, (idx, row) in enumerate(importance_df.head(10).iterrows()):
        print(f"{i+1:2d}. {row['feature']:<35} {row['importance']:.4f}")
    
    return importance_df

def generate_ml_summary(data, results):
    """Generate ML readiness summary"""
    
    print("\n" + "=" * 60)
    print("ML READINESS SUMMARY")
    print("=" * 60)
    
    # Dataset statistics
    print(f"Dataset size: {len(data):,} samples")
    print(f"Number of features: {len([col for col in data.columns if '_Encoded' in col or col in ['Age_Numeric', 'Hour', 'total_symptoms']])}")
    print(f"Target classes: {data['risk_level'].nunique()}")
    print(f"Class distribution:")
    for level, count in data['risk_level'].value_counts().items():
        print(f"  {level}: {count:,} ({count/len(data)*100:.1f}%)")
    
    # Model performance summary
    print(f"\nBest performing model:")
    best_model = max(results.items(), key=lambda x: x[1]['cv_mean'])
    print(f"  {best_model[0]}: {best_model[1]['cv_mean']:.3f} accuracy")
    
    # Data quality indicators
    missing_pct = (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
    print(f"\nData quality score: {100-missing_pct:.1f}%")
    print(f"Missing data: {missing_pct:.2f}%")
    
    # Clinical insights
    high_risk_pct = (data['risk_level'] == 'High').mean() * 100
    suicide_risk_pct = (data['Suicide attempt_Encoded'] == 1).mean() * 100
    
    print(f"\nClinical insights:")
    print(f"  High-risk mothers: {high_risk_pct:.1f}%")
    print(f"  Suicide risk cases: {suicide_risk_pct:.1f}%")
    print(f"  Average risk score: {data['depression_risk_score'].mean():.3f}")

def main():
    """Main execution function"""
    
    print("MATERNAL MIND FYP - ML MODEL TRAINING DEMO")
    print("=" * 80)
    
    try:
        # Load data
        print("Loading preprocessed data...")
        data = load_processed_data()
        
        # Prepare ML data
        print("Preparing data for machine learning...")
        X, y, feature_columns = prepare_ml_data(data)
        
        # Train models
        results = train_and_evaluate_models(X, y)
        
        # Analyze feature importance
        importance_df = analyze_feature_importance(results, feature_columns)
        
        # Generate summary
        generate_ml_summary(data, results)
        
        print("\n" + "=" * 80)
        print("ML DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print("Your preprocessed data is fully ready for machine learning!")
        print("Consider implementing:")
        print("1. Deep Learning models (Neural Networks)")
        print("2. Ensemble methods (XGBoost, LightGBM)")
        print("3. Model interpretability (SHAP, LIME)")
        print("4. Hyperparameter tuning")
        print("5. Cross-validation strategies")
        
        return results, importance_df
        
    except Exception as e:
        print(f"Error during ML training: {str(e)}")
        return None, None

if __name__ == "__main__":
    results, importance_df = main()