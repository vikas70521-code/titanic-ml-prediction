# Titanic Survival Prediction

A Machine Learning classification project that predicts whether a passenger survived the Titanic disaster using passenger information.

## Project Objective

Build and evaluate classification models to predict passenger survival based on features such as age, sex, passenger class and family information.

## Dataset

- **Source:** [Kaggle Titanic Dataset](https://www.kaggle.com/competitions/titanic)
- **Problem Type:** Binary Classification
- **Target Variable:** Survived (0 = No, 1 = Yes)

## Workflow

1. Data cleaning and preprocessing
2. Feature engineering
3. Categorical variable encoding
4. Train-test split
5. Model training and evaluation
6. Model comparison and basic hyperparameter tuning

## Feature Engineering

Created the following features:

- `FamilySize`: Number of family members aboard.
- `IsAlone`: Indicates whether a passenger was travelling alone.
- `Age_group`: Groups passengers based on age.

Categorical features such as `Sex` and `Embarked` were converted into numerical representations.

## Machine Learning Models

Three classification algorithms were implemented:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Model Performance

The following results were obtained:

| Model | Train Accuracy | Test Accuracy |
|---|---:|---:|
| Logistic Regression | 81% | 78% |
| Decision Tree (Before Tuning) | 98% | 76% |
| Decision Tree (After Tuning) | 83% | 78% |
| Random Forest (Before Tuning) | 98% | 79% |
| Random Forest (After Tuning) | 84% | 77% |

**Hyperparameter tuning:** `max_depth = 3` was used for the tuned Decision Tree and Random Forest models.

## Key Findings

- Logistic Regression showed a relatively small difference between training and test accuracy.
- The initial Decision Tree model showed signs of overfitting.
- Random Forest achieved the highest test accuracy of 79% before tuning.
- Limiting tree depth reduced the training accuracy and helped reduce the train-test performance gap.
- Passenger features such as Sex and Pclass were important factors in survival prediction.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Jupyter Notebook / Google Colab

## How to Run

1. Clone this repository.
2. Open the Jupyter Notebook or upload it to Google Colab.
3. Install the required libraries if they are not already installed.
4. Load the Titanic dataset.
5. Run the notebook cells sequentially.

## Conclusion

The project provided practical experience in data preprocessing, feature engineering, classification algorithms and model evaluation.

Although Random Forest achieved the highest test accuracy (79%) before tuning, Logistic Regression showed a smaller training-test accuracy gap, making it a reasonable choice when considering generalisation.

---

*An independent learning project focused on understanding fundamental Machine Learning workflows.*
