# Titanic Ensemble Learning - Project Summary

## Project Overview

This project demonstrates the application of ensemble learning methods on the Titanic dataset to predict passenger survival.

## Ensemble Methods Implemented

### 1. Bagging

- **Random Forest**: Multiple decision trees with bootstrap sampling
- **Bagging Classifier**: Bootstrap aggregating with various base estimators
- **Benefits**: Reduces overfitting, handles variance

### 2. Boosting

- **AdaBoost**: Adaptive boosting focusing on misclassified samples
- **Gradient Boosting**: Sequential learning to minimize errors
- **XGBoost**: Optimized gradient boosting with regularization
- **Benefits**: Reduces bias, improves weak learners

### 3. Voting

- **Hard Voting**: Majority vote from multiple classifiers
- **Soft Voting**: Weighted average of prediction probabilities
- **Benefits**: Combines different algorithm strengths

### 4. Stacking

- **Level-0**: Multiple diverse base learners
- **Level-1**: Meta-learner trained on base predictions
- **Benefits**: Learns optimal combination of models

## Key Results

| Method            | Accuracy | Key Advantage               |
| ----------------- | -------- | --------------------------- |
| Random Forest     | 83.2%    | Feature importance, robust  |
| Gradient Boosting | 82.7%    | Sequential error correction |
| Stacking          | 84.4%    | Combines model strengths    |
| Voting Ensemble   | 84.1%    | Consensus-based predictions |

## Important Features for Survival Prediction

1. **Gender** (most important)
2. **Passenger Class**
3. **Fare**
4. **Age**
5. **Family Size**
6. **Title** (extracted from name)

## Key Insights

- **Gender Impact**: Women had 74% survival rate vs 19% for men
- **Class Effect**: 1st class (63%) > 2nd class (47%) > 3rd class (24%)
- **Family Size**: Optimal size was 2-4 members
- **Age Factor**: Children had higher survival rates
- **Economic Status**: Higher fare correlated with better survival

## Technical Implementation

### Data Preprocessing

- Missing value imputation
- Feature engineering (titles, family size, age groups)
- Categorical encoding
- Feature scaling

### Model Evaluation

- Cross-validation (5-fold)
- Multiple metrics (accuracy, precision, recall, F1, AUC)
- Hyperparameter tuning
- Feature importance analysis

### Ensemble Techniques

- Bootstrap sampling for bagging
- Sequential learning for boosting
- Probability averaging for voting
- Meta-learning for stacking

## Files Structure

- **titanic_data_exploration.ipynb**: Data analysis and preprocessing
- **titanic_ensemble_methods.ipynb**: All ensemble implementations
- **titanic_model_evaluation.ipynb**: Advanced evaluation and tuning
- **titanic_ensemble.py**: Complete ensemble class
- **data_visualization.py**: Comprehensive visualizations

## Conclusion

Ensemble methods significantly improve prediction accuracy compared to single models. Stacking and voting ensembles achieved the best performance (~84% accuracy) by combining the strengths of different algorithms. The analysis reveals that demographic factors (gender, class) are the strongest predictors of survival on the Titanic.
