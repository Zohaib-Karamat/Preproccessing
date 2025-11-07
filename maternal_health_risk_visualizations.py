"""
Visualization Script for Maternal Health Risk Dataset
Creates comprehensive visualizations for the preprocessed maternal health data
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (15, 10)

def load_processed_data():
    """Load the processed maternal health risk dataset"""
    data_path = r"e:\FYP\Preprocessing\data\processed_maternal_health_risk.csv"
    return pd.read_csv(data_path)

def create_comprehensive_dashboard():
    """Create comprehensive visualization dashboard"""
    
    # Load data
    data = load_processed_data()
    
    # Create main dashboard
    fig = plt.figure(figsize=(24, 18))
    fig.suptitle('Maternal Health Risk - Comprehensive Analysis Dashboard', 
                 fontsize=20, fontweight='bold', y=0.98)
    
    # Color scheme
    risk_colors = {'low risk': '#2E8B57', 'mid risk': '#FFD700', 'high risk': '#DC143C'}
    
    # 1. Risk Level Distribution (Pie Chart)
    plt.subplot(4, 5, 1)
    risk_counts = data['RiskLevel'].value_counts()
    colors = [risk_colors.get(risk.lower(), '#808080') for risk in risk_counts.index]
    wedges, texts, autotexts = plt.pie(risk_counts.values, labels=risk_counts.index, 
                                      autopct='%1.1f%%', colors=colors, startangle=90)
    plt.title('Risk Level Distribution\n(n=452)', fontweight='bold')
    
    # 2. Age Distribution by Risk Level
    plt.subplot(4, 5, 2)
    for risk in data['RiskLevel'].unique():
        subset = data[data['RiskLevel'] == risk]
        plt.hist(subset['Age'], alpha=0.6, label=risk, bins=15, 
                color=risk_colors.get(risk.lower(), '#808080'))
    plt.xlabel('Age (years)')
    plt.ylabel('Frequency')
    plt.title('Age Distribution by Risk Level', fontweight='bold')
    plt.legend()
    
    # 3. Blood Pressure Analysis
    plt.subplot(4, 5, 3)
    plt.scatter(data['SystolicBP'], data['DiastolicBP'], 
               c=[risk_colors.get(risk.lower(), '#808080') for risk in data['RiskLevel']], 
               alpha=0.6)
    plt.xlabel('Systolic BP (mmHg)')
    plt.ylabel('Diastolic BP (mmHg)')
    plt.title('Blood Pressure Pattern by Risk', fontweight='bold')
    
    # Add BP category lines
    plt.axhline(y=80, color='orange', linestyle='--', alpha=0.5, label='Elevated Threshold')
    plt.axhline(y=90, color='red', linestyle='--', alpha=0.5, label='Hypertension Threshold')
    plt.axvline(x=120, color='orange', linestyle='--', alpha=0.5)
    plt.axvline(x=140, color='red', linestyle='--', alpha=0.5)
    
    # 4. Blood Sugar Distribution
    plt.subplot(4, 5, 4)
    sns.boxplot(data=data, x='RiskLevel', y='BS')
    plt.axhline(y=7.8, color='red', linestyle='--', alpha=0.7, label='Diabetes Threshold')
    plt.xlabel('Risk Level')
    plt.ylabel('Blood Sugar (mmol/L)')
    plt.title('Blood Sugar by Risk Level', fontweight='bold')
    plt.xticks(rotation=45)
    
    # 5. Heart Rate vs Body Temperature
    plt.subplot(4, 5, 5)
    scatter = plt.scatter(data['HeartRate'], data['BodyTemp'], 
                         c=[risk_colors.get(risk.lower(), '#808080') for risk in data['RiskLevel']], 
                         alpha=0.6, s=50)
    plt.xlabel('Heart Rate (bpm)')
    plt.ylabel('Body Temperature (°F)')
    plt.title('Heart Rate vs Temperature', fontweight='bold')
    plt.axhline(y=100.4, color='red', linestyle='--', alpha=0.5, label='Fever Line')
    
    # 6. Cardiovascular Risk Distribution
    plt.subplot(4, 5, 6)
    data_melted = data.melt(value_vars=['CardiovascularRisk', 'MetabolicRisk', 'PhysiologicalStress'],
                           var_name='Risk_Type', value_name='Risk_Score')
    sns.boxplot(data=data_melted, x='Risk_Type', y='Risk_Score')
    plt.xlabel('Risk Type')
    plt.ylabel('Risk Score')
    plt.title('Risk Score Distributions', fontweight='bold')
    plt.xticks(rotation=45)
    
    # 7. Age Categories vs Risk Level
    plt.subplot(4, 5, 7)
    age_risk_crosstab = pd.crosstab(data['Age_Category'], data['RiskLevel'])
    age_risk_crosstab.plot(kind='bar', stacked=True, 
                          color=[risk_colors.get(risk.lower(), '#808080') for risk in age_risk_crosstab.columns])
    plt.xlabel('Age Category')
    plt.ylabel('Count')
    plt.title('Risk Distribution by Age Group', fontweight='bold')
    plt.xticks(rotation=0)
    plt.legend(title='Risk Level')
    
    # 8. Blood Pressure Categories
    plt.subplot(4, 5, 8)
    bp_counts = data['BP_Category'].value_counts()
    bp_labels = ['Normal', 'Elevated', 'Hypertension']
    bp_colors = ['#2E8B57', '#FFD700', '#DC143C']
    bars = plt.bar(bp_labels, [bp_counts.get(i, 0) for i in range(3)], color=bp_colors)
    plt.xlabel('Blood Pressure Category')
    plt.ylabel('Count')
    plt.title('Blood Pressure Categories', fontweight='bold')
    
    # Add count labels on bars
    for bar, count in zip(bars, [bp_counts.get(i, 0) for i in range(3)]):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                str(count), ha='center', va='bottom', fontweight='bold')
    
    # 9. Correlation Heatmap
    plt.subplot(4, 5, 9)
    corr_features = ['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate', 
                    'CardiovascularRisk', 'MetabolicRisk']
    corr_matrix = data[corr_features].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='RdYlBu_r', center=0, square=True, fmt='.2f')
    plt.title('Feature Correlations', fontweight='bold')
    
    # 10. Maternal Risk Score Distribution
    plt.subplot(4, 5, 10)
    for risk in data['RiskLevel'].unique():
        subset = data[data['RiskLevel'] == risk]
        plt.hist(subset['MaternalRiskScore'], alpha=0.6, label=risk, bins=15,
                color=risk_colors.get(risk.lower(), '#808080'))
    plt.xlabel('Maternal Risk Score')
    plt.ylabel('Frequency')
    plt.title('Maternal Risk Score Distribution', fontweight='bold')
    plt.legend()
    
    # 11. Multi-System Risk Analysis
    plt.subplot(4, 5, 11)
    multi_risk_counts = data['MultiSystemRisk'].value_counts().sort_index()
    bars = plt.bar(multi_risk_counts.index, multi_risk_counts.values, 
                   color=['#2E8B57', '#90EE90', '#FFD700', '#FFA500', '#DC143C'])
    plt.xlabel('Number of Affected Systems')
    plt.ylabel('Count')
    plt.title('Multi-System Risk Distribution', fontweight='bold')
    
    # Add count labels
    for bar, count in zip(bars, multi_risk_counts.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
                str(count), ha='center', va='bottom', fontweight='bold')
    
    # 12. Temperature Categories
    plt.subplot(4, 5, 12)
    temp_counts = data['Temp_Category'].value_counts()
    temp_labels = ['Low', 'Normal', 'Mild Fever', 'High Fever']
    temp_colors = ['#4169E1', '#2E8B57', '#FFD700', '#DC143C']
    bars = plt.bar(temp_labels, [temp_counts.get(i, 0) for i in range(4)], color=temp_colors)
    plt.xlabel('Temperature Category')
    plt.ylabel('Count')
    plt.title('Body Temperature Categories', fontweight='bold')
    plt.xticks(rotation=45)
    
    # 13. Age vs Maternal Risk Score
    plt.subplot(4, 5, 13)
    plt.scatter(data['Age'], data['MaternalRiskScore'], 
               c=[risk_colors.get(risk.lower(), '#808080') for risk in data['RiskLevel']], 
               alpha=0.6)
    plt.xlabel('Age (years)')
    plt.ylabel('Maternal Risk Score')
    plt.title('Age vs Maternal Risk Score', fontweight='bold')
    
    # Add trend line
    z = np.polyfit(data['Age'], data['MaternalRiskScore'], 1)
    p = np.poly1d(z)
    plt.plot(data['Age'].sort_values(), p(data['Age'].sort_values()), "r--", alpha=0.8)
    
    # 14. Feature Importance (Mock - from previous model)
    plt.subplot(4, 5, 14)
    features = ['BS', 'PhysiologicalStress', 'MaternalRiskScore', 'CardiovascularRisk', 
               'SystolicBP', 'MeanArterialPressure', 'Age', 'PulsePressure']
    importance = [0.1658, 0.1462, 0.1141, 0.0677, 0.0666, 0.0586, 0.0544, 0.0476]
    
    bars = plt.barh(features, importance, color='skyblue')
    plt.xlabel('Feature Importance')
    plt.title('Top Feature Importance', fontweight='bold')
    
    # Add importance values
    for bar, imp in zip(bars, importance):
        plt.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2, 
                f'{imp:.3f}', ha='left', va='center')
    
    # 15. Risk Level by Combined Factors
    plt.subplot(4, 5, 15)
    # Create risk matrix
    bp_risk = data.groupby(['BP_Category', 'BS_Category'])['RiskLevel'].apply(
        lambda x: (x == 'high risk').mean()
    ).unstack(fill_value=0)
    
    sns.heatmap(bp_risk, annot=True, cmap='Reds', fmt='.2f', 
               xticklabels=['Normal BS', 'Prediabetic', 'Diabetic'],
               yticklabels=['Normal BP', 'Elevated BP', 'Hypertension'])
    plt.title('High Risk Probability Matrix\n(BP vs Blood Sugar)', fontweight='bold')
    plt.xlabel('Blood Sugar Category')
    plt.ylabel('Blood Pressure Category')
    
    # 16. Physiological Stress Components
    plt.subplot(4, 5, 16)
    stress_components = ['SystolicBP_normalized', 'DiastolicBP_normalized', 
                        'BS_normalized', 'HeartRate_normalized']
    if all(col in data.columns for col in stress_components):
        stress_data = data[stress_components].mean()
        plt.pie(stress_data.values, labels=['Systolic BP', 'Diastolic BP', 'Blood Sugar', 'Heart Rate'],
               autopct='%1.1f%%', startangle=90)
        plt.title('Physiological Stress\nComponents', fontweight='bold')
    
    # 17. Age Groups Detail
    plt.subplot(4, 5, 17)
    age_bins = [0, 18, 25, 35, 45, 100]
    age_labels = ['<18', '18-24', '25-34', '35-44', '45+']
    data['AgeGroup'] = pd.cut(data['Age'], bins=age_bins, labels=age_labels, right=False)
    
    age_risk = data.groupby('AgeGroup')['RiskLevel'].value_counts(normalize=True).unstack()
    age_risk.plot(kind='bar', stacked=True, 
                 color=[risk_colors.get(risk.lower(), '#808080') for risk in age_risk.columns])
    plt.xlabel('Age Group')
    plt.ylabel('Proportion')
    plt.title('Risk Distribution by Age Group\n(Normalized)', fontweight='bold')
    plt.xticks(rotation=45)
    plt.legend(title='Risk Level')
    
    # 18. Blood Sugar vs Age
    plt.subplot(4, 5, 18)
    plt.scatter(data['Age'], data['BS'], 
               c=[risk_colors.get(risk.lower(), '#808080') for risk in data['RiskLevel']], 
               alpha=0.6)
    plt.xlabel('Age (years)')
    plt.ylabel('Blood Sugar (mmol/L)')
    plt.title('Blood Sugar vs Age', fontweight='bold')
    plt.axhline(y=7.8, color='red', linestyle='--', alpha=0.7)
    
    # 19. Interaction Effects
    plt.subplot(4, 5, 19)
    interaction_data = data[['Age_BP_Interaction', 'BS_Age_Interaction']].mean()
    plt.bar(['Age-BP\nInteraction', 'BS-Age\nInteraction'], interaction_data.values, 
           color=['#FF6B6B', '#4ECDC4'])
    plt.ylabel('Average Interaction Score')
    plt.title('Interaction Effects', fontweight='bold')
    
    # 20. Overall Risk Summary
    plt.subplot(4, 5, 20)
    # Create summary statistics
    summary_stats = {
        'High Risk\nCases': (data['RiskLevel'] == 'high risk').sum(),
        'Hypertension\nCases': (data['BP_Category'] >= 1).sum(),
        'Diabetes\nRisk': (data['BS_Category'] >= 1).sum(),
        'Fever\nCases': (data['Temp_Category'] >= 2).sum()
    }
    
    bars = plt.bar(summary_stats.keys(), summary_stats.values(), 
                   color=['#DC143C', '#FF6B6B', '#FFD700', '#FFA500'])
    plt.ylabel('Number of Cases')
    plt.title('Key Health Indicators\nSummary', fontweight='bold')
    plt.xticks(rotation=45)
    
    # Add count labels
    for bar, count in zip(bars, summary_stats.values()):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
                str(count), ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    
    # Save the dashboard
    plt.savefig(r'e:\FYP\Preprocessing\maternal_health_risk_dashboard.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return data

def create_clinical_insights_report(data):
    """Generate clinical insights from the visualizations"""
    
    print("\n" + "=" * 80)
    print("🩺 CLINICAL INSIGHTS FROM VISUALIZATIONS")
    print("=" * 80)
    
    # Risk distribution insights
    risk_dist = data['RiskLevel'].value_counts()
    print(f"\n📊 RISK DISTRIBUTION INSIGHTS:")
    print(f"   • {risk_dist['low risk']} mothers ({risk_dist['low risk']/len(data)*100:.1f}%) are low risk")
    print(f"   • {risk_dist['high risk']} mothers ({risk_dist['high risk']/len(data)*100:.1f}%) need immediate attention")
    
    # Age-related insights
    young_mothers = (data['Age'] < 20).sum()
    older_mothers = (data['Age'] > 35).sum()
    print(f"\n👶 AGE-RELATED INSIGHTS:")
    print(f"   • {young_mothers} very young mothers (<20 years) - high risk group")
    print(f"   • {older_mothers} mothers >35 years - advanced maternal age concerns")
    
    # Blood pressure insights
    hypertension = (data['BP_Category'] >= 2).sum()
    elevated_bp = (data['BP_Category'] == 1).sum()
    print(f"\n🩺 BLOOD PRESSURE INSIGHTS:")
    print(f"   • {hypertension} mothers with hypertension ({hypertension/len(data)*100:.1f}%)")
    print(f"   • {elevated_bp} mothers with elevated BP - borderline cases")
    
    # Metabolic insights
    diabetes_risk = (data['BS_Category'] >= 1).sum()
    high_bs = (data['BS'] >= 11.1).sum()
    print(f"\n🍬 METABOLIC INSIGHTS:")
    print(f"   • {diabetes_risk} mothers with elevated blood sugar")
    print(f"   • {high_bs} mothers with critically high blood sugar (≥11.1 mmol/L)")
    
    # Temperature insights
    fever_cases = (data['Temp_Category'] >= 2).sum()
    high_fever = (data['Temp_Category'] >= 3).sum()
    print(f"\n🌡️ TEMPERATURE INSIGHTS:")
    print(f"   • {fever_cases} mothers with fever - potential infections")
    print(f"   • {high_fever} mothers with high fever - urgent care needed")
    
    # Multi-system risk
    multi_system = (data['MultiSystemRisk'] >= 2).sum()
    severe_multi = (data['MultiSystemRisk'] >= 3).sum()
    print(f"\n⚠️ MULTI-SYSTEM RISK INSIGHTS:")
    print(f"   • {multi_system} mothers with multiple system involvement")
    print(f"   • {severe_multi} mothers with severe multi-system dysfunction")
    
    # Correlation insights
    bp_bs_corr = data['SystolicBP'].corr(data['BS'])
    age_risk_corr = data['Age'].corr(data['MaternalRiskScore'])
    print(f"\n🔗 CORRELATION INSIGHTS:")
    print(f"   • BP-Blood Sugar correlation: {bp_bs_corr:.3f}")
    print(f"   • Age-Risk Score correlation: {age_risk_corr:.3f}")
    
    return data

def main():
    """Main execution function"""
    print("🤱 MATERNAL HEALTH RISK - COMPREHENSIVE VISUALIZATION")
    print("=" * 80)
    
    try:
        # Create visualizations
        print("📊 Creating comprehensive dashboard...")
        data = create_comprehensive_dashboard()
        
        # Generate clinical insights
        print("🩺 Generating clinical insights...")
        create_clinical_insights_report(data)
        
        print("\n" + "=" * 80)
        print("✅ VISUALIZATION COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"📊 Dashboard saved as: maternal_health_risk_dashboard.png")
        print(f"🔍 Dataset analyzed: {len(data):,} maternal health records")
        print(f"📈 Visualizations created: 20 comprehensive charts")
        print(f"🩺 Clinical insights: Generated comprehensive health analysis")
        
        return data
        
    except Exception as e:
        print(f"❌ Error creating visualizations: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    result = main()