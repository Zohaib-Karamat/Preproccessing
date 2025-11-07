"""
Data Visualization Script for Maternal Mind FYP
Generates key visualizations of the preprocessed postnatal depression data
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime

# Set style
plt.style.use('default')
sns.set_palette("husl")

def load_processed_data():
    """Load the processed dataset"""
    data_path = r"e:\FYP\Preprocessing\Datasets\processed_postnatal_data.csv"
    data = pd.read_csv(data_path)
    return data

def create_visualizations():
    """Create comprehensive visualizations"""
    
    # Load data
    data = load_processed_data()
    
    # Create figure with subplots - increased size and better spacing
    fig = plt.figure(figsize=(24, 18))
    fig.suptitle('Maternal Mind - Postnatal Depression Data Analysis Dashboard', 
                 fontsize=20, fontweight='bold', y=0.98)
    
    # 1. Risk Level Distribution
    plt.subplot(4, 3, 1)
    risk_counts = data['risk_level'].value_counts()
    colors = ['#ff4444', '#ffaa44', '#44ff44']  # Red, Orange, Green
    plt.pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%', colors=colors)
    plt.title('Depression Risk Distribution\n(n=1,503)', fontsize=12, fontweight='bold')
    
    # 2. Age vs Risk Score
    plt.subplot(4, 3, 2)
    age_order = ['25-30', '30-35', '35-40', '40-45', '45-50']
    sns.boxplot(data=data, x='Age', y='depression_risk_score', order=age_order)
    plt.title('Risk Score by Age Group', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # 3. Symptom Cluster Comparison
    plt.subplot(4, 3, 3)
    symptom_cols = ['emotional_symptoms', 'behavioral_symptoms', 'cognitive_symptoms', 'bonding_symptoms']
    symptom_means = [data[col].mean() for col in symptom_cols]
    symptom_labels = ['Emotional', 'Behavioral', 'Cognitive', 'Bonding']
    
    bars = plt.bar(symptom_labels, symptom_means, color=['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4'])
    plt.title('Average Symptom Cluster Scores', fontsize=12, fontweight='bold')
    plt.ylabel('Average Score')
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar, val in zip(bars, symptom_means):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{val:.2f}', ha='center', va='bottom')
    
    # 4. Suicide Risk by Age
    plt.subplot(4, 3, 4)
    suicide_by_age = data.groupby('Age')['Suicide attempt_Encoded'].mean()
    bars = plt.bar(age_order, [suicide_by_age.get(age, 0) for age in age_order], 
                   color='#ff4444', alpha=0.7)
    plt.title('Suicide Risk by Age Group', fontsize=12, fontweight='bold')
    plt.ylabel('Proportion with Suicide Risk')
    plt.xticks(rotation=45)
    
    # Add percentage labels
    for i, bar in enumerate(bars):
        val = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{val*100:.1f}%', ha='center', va='bottom')
    
    # 5. Response Time Pattern
    plt.subplot(4, 3, 5)
    hour_risk = data.groupby('Hour')['depression_risk_score'].mean()
    plt.plot(hour_risk.index, hour_risk.values, marker='o', linewidth=2, markersize=4)
    plt.title('Risk Score by Response Time', fontsize=12, fontweight='bold')
    plt.xlabel('Hour of Day')
    plt.ylabel('Average Risk Score')
    plt.grid(True, alpha=0.3)
    
    # 6. Correlation Heatmap of Key Features
    plt.subplot(4, 3, 6)
    key_features = [
        'Feeling sad or Tearful_Encoded',
        'Feeling anxious_Encoded',
        'Problems of bonding with baby_Encoded',
        'Suicide attempt_Encoded',
        'depression_risk_score'
    ]
    corr_matrix = data[key_features].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='RdYlBu_r', center=0, 
                square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
    plt.title('Feature Correlations', fontsize=12, fontweight='bold')
    
    # 7. Total Symptoms Distribution
    plt.subplot(4, 3, 7)
    plt.hist(data['total_symptoms'], bins=10, color='#45b7d1', alpha=0.7, edgecolor='black')
    plt.title('Distribution of Total Symptoms', fontsize=12, fontweight='bold')
    plt.xlabel('Number of Symptoms')
    plt.ylabel('Frequency')
    plt.axvline(data['total_symptoms'].mean(), color='red', linestyle='--', 
                label=f'Mean: {data["total_symptoms"].mean():.1f}')
    plt.legend()
    
    # 8. Risk Score Distribution
    plt.subplot(4, 3, 8)
    plt.hist(data['depression_risk_score'], bins=20, color='#ff6b6b', alpha=0.7, edgecolor='black')
    plt.title('Depression Risk Score Distribution', fontsize=12, fontweight='bold')
    plt.xlabel('Risk Score')
    plt.ylabel('Frequency')
    plt.axvline(data['depression_risk_score'].mean(), color='darkred', linestyle='--',
                label=f'Mean: {data["depression_risk_score"].mean():.3f}')
    plt.legend()
    
    # 9. Symptom Frequency Analysis
    plt.subplot(4, 3, 9)
    symptom_cols = [col for col in data.columns if col.endswith('_Encoded') and 'Suicide' not in col]
    symptom_prevalence = []
    symptom_names = []
    
    for col in symptom_cols:
        if col != 'Suicide attempt_Encoded':
            prevalence = (data[col] > 0).mean()
            symptom_prevalence.append(prevalence)
            name = col.replace('_Encoded', '').replace(' or ', '/').replace(' & ', '&')
            symptom_names.append(name[:20] + '...' if len(name) > 20 else name)
    
    # Sort by prevalence
    sorted_data = sorted(zip(symptom_prevalence, symptom_names), reverse=True)
    symptom_prevalence, symptom_names = zip(*sorted_data)
    
    bars = plt.barh(range(len(symptom_names)), symptom_prevalence, color='#96ceb4')
    plt.yticks(range(len(symptom_names)), symptom_names)
    plt.xlabel('Prevalence Rate')
    plt.title('Symptom Prevalence Rates', fontsize=12, fontweight='bold')
    
    # Add percentage labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{width*100:.1f}%', ha='left', va='center')
    
    # 10. Age Distribution
    plt.subplot(4, 3, 10)
    age_counts = data['Age'].value_counts().reindex(age_order)
    bars = plt.bar(age_order, age_counts.values, color='#ffd93d', alpha=0.8, edgecolor='black')
    plt.title('Age Group Distribution', fontsize=12, fontweight='bold')
    plt.xlabel('Age Group')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    
    # Add count labels
    for bar, count in zip(bars, age_counts.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
                str(count), ha='center', va='bottom')
    
    # 11. High-Risk Mothers by Age
    plt.subplot(4, 3, 11)
    high_risk_by_age = data[data['risk_level'] == 'High'].groupby('Age').size()
    total_by_age = data.groupby('Age').size()
    high_risk_percentage = (high_risk_by_age / total_by_age * 100).reindex(age_order)
    
    bars = plt.bar(age_order, high_risk_percentage.values, color='#ff4444', alpha=0.7)
    plt.title('High-Risk Mothers by Age (%)', fontsize=12, fontweight='bold')
    plt.xlabel('Age Group')
    plt.ylabel('Percentage High-Risk')
    plt.xticks(rotation=45)
    
    # Add percentage labels
    for bar, pct in zip(bars, high_risk_percentage.values):
        if not np.isnan(pct):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                    f'{pct:.1f}%', ha='center', va='bottom')
    
    # 12. Risk Patterns Over Time
    plt.subplot(4, 3, 12)
    # Convert timestamp and create hourly risk patterns
    risk_by_hour = data.groupby('Hour')['depression_risk_score'].mean()
    bars = plt.bar(risk_by_hour.index, risk_by_hour.values, 
                   color='#96ceb4', alpha=0.7, edgecolor='black')
    plt.title('Risk Score by Hour of Response', fontsize=12, fontweight='bold')
    plt.xlabel('Hour of Day')
    plt.ylabel('Average Risk Score')
    plt.xticks(range(0, 24, 4))
    
    # Adjust layout with more padding
    plt.tight_layout(pad=3.0, h_pad=3.0, w_pad=2.0)
    
    # Save the plot
    plt.savefig(r'e:\FYP\Preprocessing\data_visualization_dashboard.png', 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    
    print("Visualizations created and saved as 'data_visualization_dashboard.png'")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("VISUALIZATION SUMMARY")
    print("="*60)
    print(f"Total mothers analyzed: {len(data):,}")
    print(f"High-risk mothers: {(data['risk_level'] == 'High').sum():,} ({(data['risk_level'] == 'High').mean()*100:.1f}%)")
    print(f"Mothers with suicide risk: {(data['Suicide attempt_Encoded'] == 1).sum():,} ({(data['Suicide attempt_Encoded'] == 1).mean()*100:.1f}%)")
    print(f"Average risk score: {data['depression_risk_score'].mean():.3f}")
    print(f"Most common age group: {data['Age'].mode().iloc[0]}")
    print(f"Peak response hour: {data['Hour'].mode().iloc[0]}:00")
    
    return data

if __name__ == "__main__":
    print("Creating comprehensive data visualizations...")
    data = create_visualizations()
    print("Visualization complete!")