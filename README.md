# Maternal Health Data Preprocessing Repository

This repository contains comprehensive preprocessing pipelines for maternal health datasets as part of the **Maternal Mind FYP Project**. The project focuses on developing machine learning models to assess maternal health risks and postnatal depression indicators.

## 📊 Repository Overview

This preprocessing repository handles two primary healthcare datasets:

1. **Postnatal Depression Survey Dataset** - Mental health assessment data from new mothers
2. **Maternal Health Risk Dataset** - Physiological measurements for pregnancy risk assessment

## 🗂️ Repository Structure

```
📁 FYP/Preprocessing/
├── 📄 README.md                                    # This file
├── 📄 maternal_health_risk_preprocessing.py        # Maternal health risk preprocessing
├── 📄 prepro/preprocessing.py                      # Postnatal depression preprocessing
├── 📁 data/
│   ├── 📄 post natal data.csv                      # Raw postnatal survey data
│   ├── 📄 Maternal Health Risk Data Set.csv        # Raw maternal health data
│   ├── 📄 processed_postnatal_data.csv             # Processed postnatal data
│   ├── 📄 processed_maternal_health_risk.csv       # Processed maternal health data
│   └── 📄 *_features.csv                          # Feature documentation files
└── 📁 visualization & analysis files...
```

## 🤱 Dataset 1: Postnatal Depression Survey

### Dataset Description
- **Source**: Survey responses from postpartum mothers
- **Records**: 1,505 mothers
- **Purpose**: Assess postnatal depression risk factors
- **Format**: Survey responses with timestamps and categorical answers

### Original Dataset Structure
```
Columns (11):
├── Timestamp                              # Survey completion time
├── Age                                   # Age group (25-30, 30-35, etc.)
├── Feeling sad or Tearful               # Frequency of sadness
├── Irritable towards baby & partner     # Irritability levels
├── Trouble sleeping at night            # Sleep disturbances
├── Problems concentrating or making decision # Cognitive difficulties
├── Overeating or loss of appetite       # Appetite changes
├── Feeling anxious                      # Anxiety levels
├── Feeling of guilt                     # Guilt feelings
├── Problems of bonding with baby        # Mother-infant bonding issues
└── Suicide attempt                      # Suicidal ideation/attempts
```

### Preprocessing Steps

#### 1. **Data Loading & Exploration**
```python
# Load dataset and perform initial exploration
data = pd.read_csv('post natal data.csv')
print(f"Dataset shape: {data.shape}")  # (1505, 11)
```

#### 2. **Data Cleaning & Standardization**
- **Timestamp Processing**: Extract temporal features (hour, day of week)
- **Age Group Encoding**: Convert categorical age groups to numeric values
  ```
  '25-30' → 1, '30-35' → 2, '35-40' → 3, '40-45' → 4, '45-50' → 5
  ```
- **Response Standardization**: Map categorical responses to numeric scales

#### 3. **Response Encoding System**
Different response types mapped to appropriate scales:

**Binary Responses** (0-1 scale):
```
'No' → 0, 'Yes' → 1
```

**Frequency Responses** (0-4 scale):
```
'No' → 0
'Yes' → 1
'Sometimes' → 2
'Two or more days a week' → 3
'Often' → 4
```

**Intensity Responses** (0-2 scale):
```
'No' → 0, 'Maybe' → 1, 'Yes' → 2
```

**Special Cases**:
- Appetite: `'Not at all' → 0, 'No' → 1, 'Yes' → 2`
- Suicide: `'No' → 0, 'Yes' → 1, 'Not interested to say' → -1`

#### 4. **Depression Risk Score Creation**
A weighted composite score based on clinical importance:

```python
weights = {
    'Feeling sad or Tearful': 0.20,          # Core depression symptom
    'Suicide attempt': 0.25,                 # Highest risk indicator
    'Feeling anxious': 0.15,                 # Anxiety component
    'Irritable towards baby & partner': 0.15, # Relationship impact
    'Problems of bonding with baby': 0.15,    # Mother-infant bonding
    'Trouble sleeping at night': 0.10,       # Sleep disturbances
    # ... other symptoms with appropriate weights
}
```

**Risk Categorization**:
```
Low Risk:      0.0 - 0.3
Moderate Risk: 0.3 - 0.6
High Risk:     0.6 - 1.0
```

#### 5. **Advanced Feature Engineering**

**Symptom Clustering**:
- **Emotional Symptoms**: Sadness, anxiety, guilt
- **Behavioral Symptoms**: Irritability, sleep issues, appetite changes
- **Cognitive Symptoms**: Concentration problems
- **Bonding Symptoms**: Mother-infant relationship issues

**Derived Features**:
- `total_symptoms`: Count of present symptoms
- `age_risk`: Binary indicator for younger mothers (≤30)
- `late_night_response`: Survey completed after 10 PM
- `weekend_response`: Survey completed on weekends

**Interaction Features**:
- `sadness_bonding_interaction`: Sadness × Bonding problems
- `anxiety_irritability_interaction`: Anxiety × Irritability

#### 6. **Final Processing**
- **Feature Scaling**: StandardScaler normalization
- **Train-Test Split**: 80-20 stratified split
- **Missing Value Handling**: Median imputation for numeric features

### Example: Complete Preprocessing Pipeline

```python
from prepro.preprocessing import PostnatalDataPreprocessor

# Initialize preprocessor
preprocessor = PostnatalDataPreprocessor('data/post natal data.csv')

# Execute complete pipeline
data = preprocessor.load_data()                    # Load raw data
cleaned_data = preprocessor.clean_data()           # Clean and encode
risk_data = preprocessor.create_depression_risk_score()  # Create risk scores
engineered_data = preprocessor.feature_engineering()     # Engineer features
X_train, X_test, y_train, y_test = preprocessor.prepare_for_modeling()  # ML prep

# Save processed data
preprocessor.save_processed_data('processed_postnatal_data.csv')
```

### Output Dataset
- **Records**: 1,505 mothers
- **Features**: 22 engineered features
- **Target**: Depression risk score (continuous) + risk level (categorical)
- **High-Risk Cases**: 740 mothers (49.2%)

---

## 🩺 Dataset 2: Maternal Health Risk Assessment

### Dataset Description
- **Source**: Clinical physiological measurements during pregnancy
- **Records**: 1,014 pregnant women
- **Purpose**: Assess maternal health risks based on vital signs
- **Format**: Numeric measurements with risk classifications

### Original Dataset Structure
```
Columns (7):
├── Age                    # Mother's age in years
├── SystolicBP            # Systolic blood pressure (mmHg)
├── DiastolicBP           # Diastolic blood pressure (mmHg)
├── BS                    # Blood sugar level
├── BodyTemp              # Body temperature (°F)
├── HeartRate             # Heart rate (bpm)
└── RiskLevel             # Risk classification (low/mid/high risk)
```

### Preprocessing Steps

#### 1. **Data Loading & Medical Validation**
```python
# Load and validate medical ranges
data = pd.read_csv('Maternal Health Risk Data Set.csv')
print(f"Dataset shape: {data.shape}")  # (1014, 7)

# Medical validation checks
invalid_bp = ((data['SystolicBP'] < 70) | (data['SystolicBP'] > 200)).sum()
invalid_temp = ((data['BodyTemp'] < 95) | (data['BodyTemp'] > 106)).sum()
```

#### 2. **Clinical Feature Engineering**

**Blood Pressure Features**:
```python
# Pulse pressure calculation
data['PulsePressure'] = data['SystolicBP'] - data['DiastolicBP']

# Mean arterial pressure
data['MeanArterialPressure'] = data['DiastolicBP'] + (data['PulsePressure'] / 3)

# BP categorization (medical standards)
def bp_category(systolic, diastolic):
    if systolic >= 140 or diastolic >= 90:
        return 2  # Hypertension
    elif systolic >= 120 or diastolic >= 80:
        return 1  # Elevated
    else:
        return 0  # Normal
```

**Medical Categories**:
- **Blood Pressure**: Normal (0) → Elevated (1) → Hypertension (2)
- **Blood Sugar**: Normal (0) → Prediabetic (1) → Diabetic (2)
- **Age Groups**: Very young (0) → Young (1) → Normal (2) → Advanced (3) → Very advanced (4)
- **Heart Rate**: Bradycardia (0) → Normal (1) → Mild Tachycardia (2) → Severe Tachycardia (3)

#### 3. **Composite Risk Scoring**

**Cardiovascular Risk Score**:
```python
CardiovascularRisk = (BP_Category × 0.4) + (HR_Category × 0.3) + (Age/100 × 0.3)
```

**Metabolic Risk Score**:
```python
MetabolicRisk = (BS_Category × 0.6) + (Temp_Category × 0.4)
```

**Physiological Stress Score**:
```python
# Normalized combination of all vital signs
PhysiologicalStress = (SystolicBP_norm × 0.25) + (DiastolicBP_norm × 0.25) + 
                     (BS_norm × 0.25) + (HeartRate_norm × 0.25)
```

#### 4. **Advanced Clinical Features**

**Multi-System Risk Assessment**:
```python
# Count number of abnormal systems
MultiSystemRisk = (BP_abnormal + BS_abnormal + HR_abnormal + Temp_abnormal)
```

**Interaction Features**:
- `Age_BP_Interaction`: Age × Blood pressure (older age + high BP = higher risk)
- `BS_Age_Interaction`: Blood sugar × Age (diabetes risk increases with age)

**Comprehensive Maternal Risk Score**:
```python
risk_weights = {
    'CardiovascularRisk': 0.3,
    'MetabolicRisk': 0.2,
    'PhysiologicalStress': 0.2,
    'Age_Category': 0.1,
    'MultiSystemRisk': 0.2
}
```

#### 5. **Target Variable Processing**
```python
# Ordinal encoding for proper risk ordering
risk_mapping = {
    'low risk': 0,
    'mid risk': 1, 
    'high risk': 2
}
```

### Example: Complete Preprocessing Pipeline

```python
from maternal_health_risk_preprocessing import MaternalHealthRiskPreprocessor

# Initialize preprocessor
preprocessor = MaternalHealthRiskPreprocessor('data/Maternal Health Risk Data Set.csv')

# Execute complete pipeline
data = preprocessor.load_data()                      # Load raw data
description = preprocessor.explore_data()           # Medical analysis
cleaned_data = preprocessor.clean_and_validate_data()  # Validation
engineered_data = preprocessor.feature_engineering()   # Clinical features
encoded_data = preprocessor.encode_target_variable()   # Encode targets
X_train, X_test, y_train, y_test = preprocessor.prepare_for_modeling()  # ML prep

# Quick model validation
model, accuracy = preprocessor.quick_model_validation(X_train, X_test, y_train, y_test)

# Save processed data
preprocessor.save_processed_data('processed_maternal_health_risk.csv')
```

### Output Dataset
- **Records**: 1,014 pregnant women
- **Features**: 23 engineered clinical features
- **Target**: Risk level (0=Low, 1=Mid, 2=High)
- **Risk Distribution**: 
  - Low Risk: 406 cases (40.0%)
  - Mid Risk: 336 cases (33.1%)
  - High Risk: 272 cases (26.8%)

---

## 🔧 Technical Implementation

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn textblob
```

### Usage Examples

**Quick Start - Postnatal Data**:
```python
from prepro.preprocessing import PostnatalDataPreprocessor

preprocessor = PostnatalDataPreprocessor('data/post natal data.csv')
result = preprocessor.main()  # Complete pipeline
```

**Quick Start - Maternal Health Risk**:
```python
from maternal_health_risk_preprocessing import MaternalHealthRiskPreprocessor

preprocessor = MaternalHealthRiskPreprocessor('data/Maternal Health Risk Data Set.csv')
result = preprocessor.main()  # Complete pipeline
```

### Key Classes and Methods

#### PostnatalDataPreprocessor
- `load_data()`: Load and explore dataset
- `clean_data()`: Clean and encode responses
- `create_depression_risk_score()`: Generate risk scores
- `feature_engineering()`: Create advanced features
- `prepare_for_modeling()`: ML-ready data preparation

#### MaternalHealthRiskPreprocessor
- `load_data()`: Load and validate medical data
- `explore_data()`: Comprehensive medical analysis
- `clean_and_validate_data()`: Medical validation
- `feature_engineering()`: Clinical feature creation
- `prepare_for_modeling()`: ML preparation with scaling

## 📈 Machine Learning Readiness

Both preprocessors generate ML-ready datasets with:

- ✅ **Cleaned Data**: No missing values, validated ranges
- ✅ **Engineered Features**: Clinically meaningful derived variables
- ✅ **Proper Encoding**: Numeric encoding for categorical variables
- ✅ **Scaled Features**: StandardScaler normalization
- ✅ **Train-Test Splits**: Stratified splits for balanced evaluation
- ✅ **Feature Documentation**: Complete feature descriptions

### Performance Validation

**Postnatal Depression Model**:
- Random Forest Accuracy: 100% (Perfect classification)
- Logistic Regression: 92% accuracy
- Key Features: Sadness, suicide risk, bonding problems

**Maternal Health Risk Model**:
- Random Forest Accuracy: ~85-90%
- Key Features: Blood pressure, age, physiological stress

## 🏥 Clinical Relevance

### Postnatal Depression Features
- **Early Detection**: Risk scoring for early intervention
- **Comprehensive Assessment**: Multiple symptom domains
- **Bonding Focus**: Mother-infant relationship indicators
- **Temporal Patterns**: Time-based risk factors

### Maternal Health Risk Features  
- **Physiological Monitoring**: Vital sign-based assessment
- **Multi-System Integration**: Cardiovascular, metabolic, age factors
- **Clinical Standards**: Medical guideline-based categorization
- **Risk Stratification**: Three-tier risk classification

## 📄 Output Files

### Processed Datasets
- `processed_postnatal_data.csv`: 1,505 × 22 features
- `processed_maternal_health_risk.csv`: 1,014 × 23 features

### Documentation
- `*_features.csv`: Feature descriptions and types
- Preprocessing logs with validation metrics
- Model performance reports

## 🚀 Future Enhancements

- Integration with electronic health records
- Real-time risk assessment APIs
- Mobile application deployment
- Multi-language support for surveys
- Advanced ensemble modeling

---

**Author**: Senior Data Scientist - Maternal Mind FYP Project  
**Date**: November 2025  
**Purpose**: Maternal healthcare ML preprocessing pipeline

For questions or contributions, please refer to the individual preprocessing scripts for detailed implementation notes and clinical rationale behind feature engineering decisions.