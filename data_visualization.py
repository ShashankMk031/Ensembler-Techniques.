"""
Titanic Dataset - Comprehensive Data Visualization Script
This script provides comprehensive visualizations of the Titanic dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

def setup_plotting():
    """Setup plotting parameters for better visualizations"""
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 12

def load_and_explore_data():
    """Load and provide basic exploration of the dataset"""
    df = pd.read_csv('Titanic-Dataset.csv')
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    return df

def create_overview_dashboard(df):
    """Create dataset overview visualizations"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Survival distribution
    survival_counts = df['Survived'].value_counts()
    colors = ['#ff6b6b', '#4ecdc4']
    axes[0,0].pie(survival_counts.values, labels=['Died', 'Survived'], 
                  autopct='%1.1f%%', colors=colors, startangle=90)
    axes[0,0].set_title('Overall Survival Rate', fontsize=14, fontweight='bold')
    
    # 2. Passenger class distribution
    class_counts = df['Pclass'].value_counts().sort_index()
    bars1 = axes[0,1].bar(class_counts.index, class_counts.values, 
                          color=['#ff9999', '#66b3ff', '#99ff99'])
    axes[0,1].set_title('Passenger Class Distribution', fontsize=14, fontweight='bold')
    axes[0,1].set_xlabel('Passenger Class')
    axes[0,1].set_ylabel('Count')
    
    # 3. Gender distribution
    gender_counts = df['Sex'].value_counts()
    bars2 = axes[1,0].bar(gender_counts.index, gender_counts.values, 
                          color=['#ff6b6b', '#4ecdc4'])
    axes[1,0].set_title('Gender Distribution', fontsize=14, fontweight='bold')
    
    # 4. Age distribution
    age_data = df['Age'].dropna()
    axes[1,1].hist(age_data, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[1,1].axvline(age_data.mean(), color='red', linestyle='--', 
                      label=f'Mean: {age_data.mean():.1f}')
    axes[1,1].axvline(age_data.median(), color='green', linestyle='--', 
                      label=f'Median: {age_data.median():.1f}')
    axes[1,1].set_title('Age Distribution', fontsize=14, fontweight='bold')
    axes[1,1].legend()
    
    plt.tight_layout()
    plt.savefig('overview_dashboard.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary
    print(f"\nDATASET SUMMARY:")
    print(f"Total Passengers: {len(df):,}")
    print(f"Survivors: {df['Survived'].sum():,} ({df['Survived'].mean():.1%})")
    print(f"Deaths: {len(df) - df['Survived'].sum():,}")
    print(f"Average Age: {df['Age'].mean():.1f} years")
    print(f"Average Fare: ${df['Fare'].mean():.2f}")

def create_survival_analysis(df):
    """Create survival analysis visualizations"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Survival by Gender
    survival_gender = pd.crosstab(df['Sex'], df['Survived'], normalize='index')
    survival_gender.plot(kind='bar', ax=axes[0,0], color=['#ff6b6b', '#4ecdc4'])
    axes[0,0].set_title('Survival Rate by Gender', fontsize=14, fontweight='bold')
    axes[0,0].tick_params(axis='x', rotation=0)
    axes[0,0].legend(['Died', 'Survived'])
    
    # 2. Survival by Class
    survival_class = pd.crosstab(df['Pclass'], df['Survived'], normalize='index')
    survival_class.plot(kind='bar', ax=axes[0,1], color=['#ff6b6b', '#4ecdc4'])
    axes[0,1].set_title('Survival Rate by Class', fontsize=14, fontweight='bold')
    axes[0,1].tick_params(axis='x', rotation=0)
    axes[0,1].legend(['Died', 'Survived'])
    
    # 3. Survival by Embarked
    survival_embarked = pd.crosstab(df['Embarked'], df['Survived'], normalize='index')
    survival_embarked.plot(kind='bar', ax=axes[0,2], color=['#ff6b6b', '#4ecdc4'])
    axes[0,2].set_title('Survival by Port', fontsize=14, fontweight='bold')
    axes[0,2].tick_params(axis='x', rotation=0)
    axes[0,2].legend(['Died', 'Survived'])
    
    # 4. Age distribution by survival
    survived_ages = df[df['Survived'] == 1]['Age'].dropna()
    died_ages = df[df['Survived'] == 0]['Age'].dropna()
    axes[1,0].hist([died_ages, survived_ages], bins=20, alpha=0.7, 
                   label=['Died', 'Survived'], color=['#ff6b6b', '#4ecdc4'])
    axes[1,0].set_title('Age by Survival', fontsize=14, fontweight='bold')
    axes[1,0].legend()
    
    # 5. Fare distribution by survival
    survived_fare = df[df['Survived'] == 1]['Fare'].dropna()
    died_fare = df[df['Survived'] == 0]['Fare'].dropna()
    axes[1,1].hist([died_fare, survived_fare], bins=30, alpha=0.7, 
                   label=['Died', 'Survived'], color=['#ff6b6b', '#4ecdc4'])
    axes[1,1].set_title('Fare by Survival', fontsize=14, fontweight='bold')
    axes[1,1].set_xlim(0, 200)
    axes[1,1].legend()
    
    # 6. Class vs Gender heatmap
    class_gender_survival = df.pivot_table(values='Survived', index='Pclass', 
                                           columns='Sex', aggfunc='mean')
    sns.heatmap(class_gender_survival, annot=True, fmt='.3f', cmap='RdYlBu', 
                ax=axes[1,2], cbar_kws={'label': 'Survival Rate'})
    axes[1,2].set_title('Class vs Gender Survival', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('survival_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_feature_engineering_viz(df):
    """Create feature engineering visualizations"""
    # Feature engineering
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    
    # Group rare titles
    df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col',
                                       'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    df['Title'] = df['Title'].replace('Mlle', 'Miss')
    df['Title'] = df['Title'].replace('Ms', 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Family size vs survival
    family_survival = df.groupby('FamilySize')['Survived'].agg(['count', 'mean']).reset_index()
    bars = axes[0,0].bar(family_survival['FamilySize'], family_survival['mean'], 
                         color='lightcoral', alpha=0.8)
    axes[0,0].set_title('Survival by Family Size', fontsize=14, fontweight='bold')
    axes[0,0].set_ylim(0, 1)
    
    # 2. Alone vs not alone
    alone_survival = df.groupby('IsAlone')['Survived'].mean()
    axes[0,1].bar(['With Family', 'Alone'], alone_survival.values, 
                  color=['lightblue', 'lightcoral'])
    axes[0,1].set_title('Alone vs With Family', fontsize=14, fontweight='bold')
    axes[0,1].set_ylim(0, 1)
    
    # 3. Title analysis
    title_survival = df.groupby('Title')['Survived'].mean().sort_values(ascending=False)
    axes[1,0].bar(title_survival.index, title_survival.values, color='lightgreen')
    axes[1,0].set_title('Survival by Title', fontsize=14, fontweight='bold')
    axes[1,0].tick_params(axis='x', rotation=45)
    axes[1,0].set_ylim(0, 1)
    
    # 4. Age vs Fare scatter
    scatter = axes[1,1].scatter(df['Age'], df['Fare'], c=df['Survived'], 
                               cmap='RdYlBu', alpha=0.6)
    axes[1,1].set_title('Age vs Fare (by Survival)', fontsize=14, fontweight='bold')
    axes[1,1].set_ylim(0, 300)
    plt.colorbar(scatter, ax=axes[1,1])
    
    plt.tight_layout()
    plt.savefig('feature_engineering.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return df

def create_correlation_analysis(df):
    """Create correlation analysis"""
    # Prepare numerical data
    df_corr = df.copy()
    df_corr['Sex_num'] = df_corr['Sex'].map({'male': 0, 'female': 1})
    df_corr['Embarked_num'] = df_corr['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
    
    numerical_cols = ['Survived', 'Pclass', 'Sex_num', 'Age', 'SibSp', 'Parch', 
                      'Fare', 'Embarked_num', 'FamilySize', 'IsAlone']
    
    corr_data = df_corr[numerical_cols].dropna()
    correlation_matrix = corr_data.corr()
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # 1. Correlation heatmap
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='RdBu_r', 
                center=0, square=True, ax=axes[0])
    axes[0].set_title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
    
    # 2. Survival correlation
    survival_corr = correlation_matrix['Survived'].drop('Survived').sort_values(key=abs, ascending=False)
    colors = ['red' if x < 0 else 'green' for x in survival_corr.values]
    axes[1].bar(range(len(survival_corr)), survival_corr.values, color=colors, alpha=0.7)
    axes[1].set_title('Correlation with Survival', fontsize=16, fontweight='bold')
    axes[1].set_xticks(range(len(survival_corr)))
    axes[1].set_xticklabels(survival_corr.index, rotation=45)
    axes[1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('correlation_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function to run all visualizations"""
    print("TITANIC DATASET - COMPREHENSIVE VISUALIZATION")
    print("=" * 60)
    
    # Setup
    setup_plotting()
    
    # Load data
    df = load_and_explore_data()
    
    # Create visualizations
    print("\nCreating overview dashboard...")
    create_overview_dashboard(df)
    
    print("\nCreating survival analysis...")
    create_survival_analysis(df)
    
    print("\nCreating feature engineering visualizations...")
    df = create_feature_engineering_viz(df)
    
    print("\nCreating correlation analysis...")
    create_correlation_analysis(df)
    
    print("\nAll visualizations completed!")
    print("Images saved: overview_dashboard.png, survival_analysis.png, feature_engineering.png, correlation_analysis.png")
    
    # Key insights
    print("\nKEY INSIGHTS:")
    print(f"- Female survival rate: {df[df['Sex']=='female']['Survived'].mean():.1%}")
    print(f"- Male survival rate: {df[df['Sex']=='male']['Survived'].mean():.1%}")
    print(f"- 1st class survival: {df[df['Pclass']==1]['Survived'].mean():.1%}")
    print(f"- 3rd class survival: {df[df['Pclass']==3]['Survived'].mean():.1%}")
    print(f"- Children survival: {df[df['Age']<=12]['Survived'].mean():.1%}")

if __name__ == "__main__":
    main()