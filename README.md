# Titanic Survival Prediction - Ensemble Learning Methods

A machine learning project implementing various ensemble techniques to predict passenger survival on the Titanic dataset.

## Project Overview

This project demonstrates the application of ensemble learning methods including Bagging, Boosting, Stacking, and Voting classifiers on the Titanic dataset. The goal is to predict passenger survival and compare the performance of different ensemble techniques.

## Project Structure

```
titanic-ensemble-analysis/
├── Data Files
│   └── Titanic-Dataset.csv
├── Jupyter Notebooks
│   ├── titanic_data_exploration.ipynb      # Data exploration & preprocessing
│   ├── titanic_ensemble_methods.ipynb      # Ensemble implementations
│   └── titanic_model_evaluation.ipynb      # Model evaluation & optimization
├── Python Scripts
│   ├── titanic_ensemble.py                 # Complete ensemble class
│   └── data_visualization.py               # Data visualizations
└── Documentation
    ├── README.md
    ├── requirements.txt
    └── .gitignore
```

## Installation & Setup

### Prerequisites
- Python 3.7+
- Jupyter Notebook

### Required Libraries
```bash
pip install -r requirements.txt
```

### Quick Start
1. Install dependencies: `pip install -r requirements.txt`
2. Launch Jupyter: `jupyter notebook`
3. Start with `titanic_data_exploration.ipynb`
4. Run visualizations: `python data_visualization.py`

## Ensemble Methods Implemented

### Bagging Methods
- **Random Forest**: Built-in bagging with decision trees
- **Bagging Classifier**: Custom bagging with various base estimators

### Boosting Methods
- **AdaBoost**: Adaptive boosting focusing on misclassified samples
- **Gradient Boosting**: Sequential improvement of weak learners
- **XGBoost**: Optimized gradient boosting implementation

### Voting Methods
- **Hard Voting**: Majority vote from multiple classifiers
- **Soft Voting**: Weighted average of prediction probabilities

### Stacking Methods
- **Multi-level Stacking**: Base learners with meta-learner
- **Different Meta-learners**: Logistic Regression, Random Forest

## Key Features

| Feature | Description |
|---------|-------------|
| **Title** | Extracted from passenger names |
| **FamilySize** | SibSp + Parch + 1 |
| **IsAlone** | Binary indicator for solo travelers |
| **AgeGroup** | Categorical age ranges |
| **FareGroup** | Quartile-based fare categories |

## Expected Results

| Model | Accuracy | Key Strengths |
|-------|----------|---------------|
| Random Forest | ~83% | Feature importance, handles missing data |
| Gradient Boosting | ~82% | Sequential learning, bias reduction |
| Stacking | ~84% | Combines multiple model strengths |
| Voting Ensemble | ~84% | Robust predictions through consensus |

## Key Insights

### Survival Factors (in order of importance)
1. **Gender**: Women had ~74% survival rate vs ~19% for men
2. **Passenger Class**: 1st class (63%) > 2nd class (47%) > 3rd class (24%)
3. **Age**: Children had higher survival rates
4. **Fare**: Higher fare correlated with survival
5. **Family Size**: Optimal family size was 2-4 members

## Usage Example

```python
from titanic_ensemble import TitanicEnsemble

# Initialize and run ensemble analysis
ensemble = TitanicEnsemble('Titanic-Dataset.csv')
ensemble.load_and_explore_data()
ensemble.preprocess_data()

# Train different ensemble methods
bagging_results = ensemble.bagging_ensemble()
boosting_results = ensemble.boosting_ensemble()
stacking_results = ensemble.stacking_ensemble()
voting_results = ensemble.voting_ensemble()

# Compare all models
ensemble.compare_all_models(bagging_results, boosting_results, 
                           stacking_results, voting_results)
```

## Files Description

- **titanic_data_exploration.ipynb**: Data analysis and preprocessing
- **titanic_ensemble_methods.ipynb**: Implementation of all ensemble techniques
- **titanic_model_evaluation.ipynb**: Advanced evaluation and optimization
- **titanic_ensemble.py**: Complete ensemble class implementation
- **data_visualization.py**: Comprehensive data visualizations

## Requirements

See `requirements.txt` for complete list of dependencies.

## License

This project is for educational and presentation purposes.