import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Base models for ensemble
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.ensemble import BaggingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

import warnings
warnings.filterwarnings('ignore')

class TitanicEnsemble:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        
    def load_and_explore_data(self):
        """Load and explore the Titanic dataset"""
        print("Loading Titanic Dataset...")
        self.df = pd.read_csv(self.data_path)
        
        print(f"Dataset shape: {self.df.shape}")
        print("\nFirst few rows:")
        print(self.df.head())
        
        print("\nDataset info:")
        print(self.df.info())
        
        print("\nMissing values:")
        print(self.df.isnull().sum())
        
        print("\nSurvival rate:")
        print(self.df['Survived'].value_counts(normalize=True))
        
        return self.df   
    def preprocess_data(self):
        """Preprocess the data for machine learning"""
        print("\nPreprocessing data...")
        
        # Create a copy for preprocessing
        df_processed = self.df.copy()
        
        # Feature engineering
        # Extract title from name
        df_processed['Title'] = df_processed['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
        df_processed['Title'] = df_processed['Title'].replace(['Lady', 'Countess','Capt', 'Col',
                                                               'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
        df_processed['Title'] = df_processed['Title'].replace('Mlle', 'Miss')
        df_processed['Title'] = df_processed['Title'].replace('Ms', 'Miss')
        df_processed['Title'] = df_processed['Title'].replace('Mme', 'Mrs')
        
        # Family size
        df_processed['FamilySize'] = df_processed['SibSp'] + df_processed['Parch'] + 1
        df_processed['IsAlone'] = (df_processed['FamilySize'] == 1).astype(int)
        
        # Age groups
        df_processed['Age'].fillna(df_processed['Age'].median(), inplace=True)
        df_processed['AgeGroup'] = pd.cut(df_processed['Age'], bins=[0, 12, 18, 35, 60, 100], 
                                         labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])
        
        # Fare groups
        df_processed['Fare'].fillna(df_processed['Fare'].median(), inplace=True)
        df_processed['FareGroup'] = pd.qcut(df_processed['Fare'], q=4, labels=['Low', 'Medium', 'High', 'Very_High'])
        
        # Fill missing Embarked
        df_processed['Embarked'].fillna(df_processed['Embarked'].mode()[0], inplace=True)
        
        # Select features for modeling
        features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 
                   'Title', 'FamilySize', 'IsAlone', 'AgeGroup', 'FareGroup']
        
        X = df_processed[features].copy()
        y = df_processed['Survived']
        
        # Encode categorical variables
        le = LabelEncoder()
        categorical_features = ['Sex', 'Embarked', 'Title', 'AgeGroup', 'FareGroup']
        
        for feature in categorical_features:
            X[feature] = le.fit_transform(X[feature])
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale the features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Test set shape: {self.X_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test    
    def bagging_ensemble(self):
        """Implement Bagging ensemble techniques"""
        print("\n" + "="*50)
        print("BAGGING ENSEMBLE TECHNIQUES")
        print("="*50)
        
        # Random Forest (Built-in bagging)
        print("\n1. Random Forest Classifier:")
        rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        rf.fit(self.X_train, self.y_train)
        rf_pred = rf.predict(self.X_test)
        rf_accuracy = accuracy_score(self.y_test, rf_pred)
        print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
        
        # Bagging with Decision Trees
        print("\n2. Bagging with Decision Trees:")
        bagging_dt = BaggingClassifier(
            base_estimator=DecisionTreeClassifier(random_state=42),
            n_estimators=100,
            random_state=42
        )
        bagging_dt.fit(self.X_train, self.y_train)
        bagging_dt_pred = bagging_dt.predict(self.X_test)
        bagging_dt_accuracy = accuracy_score(self.y_test, bagging_dt_pred)
        print(f"Bagging (Decision Trees) Accuracy: {bagging_dt_accuracy:.4f}")
        
        # Bagging with SVM
        print("\n3. Bagging with SVM:")
        bagging_svm = BaggingClassifier(
            base_estimator=SVC(random_state=42, probability=True),
            n_estimators=50,
            random_state=42
        )
        bagging_svm.fit(self.X_train_scaled, self.y_train)
        bagging_svm_pred = bagging_svm.predict(self.X_test_scaled)
        bagging_svm_accuracy = accuracy_score(self.y_test, bagging_svm_pred)
        print(f"Bagging (SVM) Accuracy: {bagging_svm_accuracy:.4f}")
        
        # Cross-validation scores
        print("\nCross-validation scores (5-fold):")
        cv_scores_rf = cross_val_score(rf, self.X_train, self.y_train, cv=5)
        cv_scores_bagging_dt = cross_val_score(bagging_dt, self.X_train, self.y_train, cv=5)
        
        print(f"Random Forest CV Score: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std() * 2:.4f})")
        print(f"Bagging DT CV Score: {cv_scores_bagging_dt.mean():.4f} (+/- {cv_scores_bagging_dt.std() * 2:.4f})")
        
        return {
            'Random Forest': (rf, rf_accuracy),
            'Bagging DT': (bagging_dt, bagging_dt_accuracy),
            'Bagging SVM': (bagging_svm, bagging_svm_accuracy)
        } 
    def boosting_ensemble(self):
        """Implement Boosting ensemble techniques"""
        print("\n" + "="*50)
        print("BOOSTING ENSEMBLE TECHNIQUES")
        print("="*50)
        
        # AdaBoost
        print("\n1. AdaBoost Classifier:")
        ada_boost = AdaBoostClassifier(
            base_estimator=DecisionTreeClassifier(max_depth=1),
            n_estimators=100,
            learning_rate=1.0,
            random_state=42
        )
        ada_boost.fit(self.X_train, self.y_train)
        ada_pred = ada_boost.predict(self.X_test)
        ada_accuracy = accuracy_score(self.y_test, ada_pred)
        print(f"AdaBoost Accuracy: {ada_accuracy:.4f}")
        
        # Gradient Boosting
        print("\n2. Gradient Boosting Classifier:")
        gb_classifier = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
        gb_classifier.fit(self.X_train, self.y_train)
        gb_pred = gb_classifier.predict(self.X_test)
        gb_accuracy = accuracy_score(self.y_test, gb_pred)
        print(f"Gradient Boosting Accuracy: {gb_accuracy:.4f}")
        
        # XGBoost (if available)
        try:
            from xgboost import XGBClassifier
            print("\n3. XGBoost Classifier:")
            xgb_classifier = XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                random_state=42
            )
            xgb_classifier.fit(self.X_train, self.y_train)
            xgb_pred = xgb_classifier.predict(self.X_test)
            xgb_accuracy = accuracy_score(self.y_test, xgb_pred)
            print(f"XGBoost Accuracy: {xgb_accuracy:.4f}")
            xgb_model = (xgb_classifier, xgb_accuracy)
        except ImportError:
            print("\n3. XGBoost not available. Install with: pip install xgboost")
            xgb_model = None
        
        # Cross-validation scores
        print("\nCross-validation scores (5-fold):")
        cv_scores_ada = cross_val_score(ada_boost, self.X_train, self.y_train, cv=5)
        cv_scores_gb = cross_val_score(gb_classifier, self.X_train, self.y_train, cv=5)
        
        print(f"AdaBoost CV Score: {cv_scores_ada.mean():.4f} (+/- {cv_scores_ada.std() * 2:.4f})")
        print(f"Gradient Boosting CV Score: {cv_scores_gb.mean():.4f} (+/- {cv_scores_gb.std() * 2:.4f})")
        
        results = {
            'AdaBoost': (ada_boost, ada_accuracy),
            'Gradient Boosting': (gb_classifier, gb_accuracy)
        }
        
        if xgb_model:
            results['XGBoost'] = xgb_model
            
        return resultsApply the ensemble techniques on the Titanic Dataset
https://www.analyticsvidhya.com/blog/2021/03/basic-ensemble-technique-in-machine-learning/
https://www.kaggle.com/pragyanbo/ensemble-learning-methods-using-titanic-dataset
https://sidhantha.medium.com/titanic-survival-prediction-using-ensemble-stacking-663e28926af6    
    def stacking_ensemble(self):
        """Implement Stacking ensemble technique"""
        print("\n" + "="*50)
        print("STACKING ENSEMBLE TECHNIQUE")
        print("="*50)
        
        # Define base models
        base_models = [
            ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
            ('svm', SVC(probability=True, random_state=42)),
            ('knn', KNeighborsClassifier(n_neighbors=5)),
            ('dt', DecisionTreeClassifier(random_state=42, max_depth=5))
        ]
        
        # Define meta-learner
        meta_learner = LogisticRegression(random_state=42)
        
        # Create stacking classifier
        print("\n1. Stacking with Logistic Regression as Meta-learner:")
        stacking_classifier = StackingClassifier(
            estimators=base_models,
            final_estimator=meta_learner,
            cv=5,
            stack_method='predict_proba'
        )
        
        # Fit and predict
        stacking_classifier.fit(self.X_train_scaled, self.y_train)
        stacking_pred = stacking_classifier.predict(self.X_test_scaled)
        stacking_accuracy = accuracy_score(self.y_test, stacking_pred)
        print(f"Stacking Accuracy: {stacking_accuracy:.4f}")
        
        # Alternative stacking with Random Forest as meta-learner
        print("\n2. Stacking with Random Forest as Meta-learner:")
        meta_learner_rf = RandomForestClassifier(n_estimators=50, random_state=42)
        stacking_classifier_rf = StackingClassifier(
            estimators=base_models,
            final_estimator=meta_learner_rf,
            cv=5
        )
        
        stacking_classifier_rf.fit(self.X_train_scaled, self.y_train)
        stacking_rf_pred = stacking_classifier_rf.predict(self.X_test_scaled)
        stacking_rf_accuracy = accuracy_score(self.y_test, stacking_rf_pred)
        print(f"Stacking (RF Meta) Accuracy: {stacking_rf_accuracy:.4f}")
        
        # Cross-validation scores
        print("\nCross-validation scores (5-fold):")
        cv_scores_stacking = cross_val_score(stacking_classifier, self.X_train_scaled, self.y_train, cv=5)
        print(f"Stacking CV Score: {cv_scores_stacking.mean():.4f} (+/- {cv_scores_stacking.std() * 2:.4f})")
        
        # Individual base model performance
        print("\nBase model performances:")
        for name, model in base_models:
            if name == 'svm':
                model.fit(self.X_train_scaled, self.y_train)
                pred = model.predict(self.X_test_scaled)
            else:
                model.fit(self.X_train, self.y_train)
                pred = model.predict(self.X_test)
            accuracy = accuracy_score(self.y_test, pred)
            print(f"{name.upper()}: {accuracy:.4f}")
        
        return {
            'Stacking (LR Meta)': (stacking_classifier, stacking_accuracy),
            'Stacking (RF Meta)': (stacking_classifier_rf, stacking_rf_accuracy)
        }   
    def voting_ensemble(self):
        """Implement Voting ensemble technique"""
        print("\n" + "="*50)
        print("VOTING ENSEMBLE TECHNIQUE")
        print("="*50)
        
        # Define models for voting
        models = [
            ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
            ('gb', GradientBoostingClassifier(n_estimators=100, random_state=42)),
            ('svm', SVC(probability=True, random_state=42))
        ]
        
        # Hard Voting
        print("\n1. Hard Voting Classifier:")
        hard_voting = VotingClassifier(estimators=models, voting='hard')
        hard_voting.fit(self.X_train_scaled, self.y_train)
        hard_pred = hard_voting.predict(self.X_test_scaled)
        hard_accuracy = accuracy_score(self.y_test, hard_pred)
        print(f"Hard Voting Accuracy: {hard_accuracy:.4f}")
        
        # Soft Voting
        print("\n2. Soft Voting Classifier:")
        soft_voting = VotingClassifier(estimators=models, voting='soft')
        soft_voting.fit(self.X_train_scaled, self.y_train)
        soft_pred = soft_voting.predict(self.X_test_scaled)
        soft_accuracy = accuracy_score(self.y_test, soft_pred)
        print(f"Soft Voting Accuracy: {soft_accuracy:.4f}")
        
        return {
            'Hard Voting': (hard_voting, hard_accuracy),
            'Soft Voting': (soft_voting, soft_accuracy)
        }
    
    def compare_all_models(self, bagging_results, boosting_results, stacking_results, voting_results):
        """Compare all ensemble models"""
        print("\n" + "="*60)
        print("COMPREHENSIVE MODEL COMPARISON")
        print("="*60)
        
        all_results = {}
        all_results.update(bagging_results)
        all_results.update(boosting_results)
        all_results.update(stacking_results)
        all_results.update(voting_results)
        
        # Sort by accuracy
        sorted_results = sorted(all_results.items(), key=lambda x: x[1][1], reverse=True)
        
        print("\nModel Performance Ranking:")
        print("-" * 40)
        for i, (model_name, (model, accuracy)) in enumerate(sorted_results, 1):
            print(f"{i:2d}. {model_name:<25}: {accuracy:.4f}")
        
        # Best model detailed analysis
        best_model_name, (best_model, best_accuracy) = sorted_results[0]
        print(f"\nBest Model: {best_model_name} (Accuracy: {best_accuracy:.4f})")
        
        # Predict with best model
        if 'SVM' in best_model_name or 'Stacking' in best_model_name or 'Voting' in best_model_name:
            best_pred = best_model.predict(self.X_test_scaled)
        else:
            best_pred = best_model.predict(self.X_test)
        
        print("\nDetailed Classification Report for Best Model:")
        print(classification_report(self.y_test, best_pred))
        
        return sorted_results