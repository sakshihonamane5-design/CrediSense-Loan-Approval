# CrediSense

Loan approval prediction project built in Python using pandas and scikit-learn (`CrediSense.ipynb`).

Repository: https://github.com/sakshihonamane5-design/CrediSense-Loan-Approval

Currently, the project contains exploratory data analysis, preprocessing, feature engineering, and model evaluation in `CrediSense.ipynb`. A Streamlit interface (`app.py`) and saved model pipeline for deployment on Streamlit Community Cloud are planned next.

## Dataset

- File: `loan_approval_data.csv`
- Shape: 1,000 rows, 20 columns (12 `float64`, 8 `object`)
- Missing values: 50 missing entries in each column, including `Loan_Approved`
- Target: `Loan_Approved` (`No` / `Yes`)
- Class distribution after imputation: 702 `No` (70.2%), 298 `Yes` (29.8%)
- Dropped column: `Applicant_ID`

### Features (18 raw -> 27 encoded)

Numerical (11): `Applicant_Income`, `Coapplicant_Income`, `Age`, `Dependents`, `Credit_Score`, `Existing_Loans`, `DTI_Ratio`, `Savings`, `Collateral_Value`, `Loan_Amount`, `Loan_Term`

Categorical (7):
- `Education_Level` (`Graduate`, `Not Graduate`) - label-encoded
- `Employment_Status` (`Contract`, `Salaried`, `Self-employed`, `Unemployed`) - one-hot encoded
- `Marital_Status` (`Married`, `Single`) - one-hot encoded
- `Loan_Purpose` (`Business`, `Car`, `Education`, `Home`, `Personal`) - one-hot encoded
- `Property_Area` (`Rural`, `Semiurban`, `Urban`) - one-hot encoded
- `Gender` (`Female`, `Male`) - one-hot encoded
- `Employer_Category` (`Business`, `Government`, `MNC`, `Private`, `Unemployed`) - one-hot encoded

## Approach

1. Load `loan_approval_data.csv` and inspect shape, dtypes, and null counts.
2. Impute missing values using `SimpleImputer(strategy="mean")` for numerical columns and `SimpleImputer(strategy="most_frequent")` for categorical columns.
3. Run EDA: class balance pie chart, gender and education counts, income and credit score distributions, boxplots by `Loan_Approved`, and a correlation heatmap.
4. Drop `Applicant_ID`, apply `LabelEncoder` to `Education_Level` and `Loan_Approved`, and apply `OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")` to the other 6 categorical columns.
5. Split data 80/20 with `train_test_split(..., test_size=0.2, random_state=42)` and scale features with `StandardScaler`.
6. Train and evaluate `LogisticRegression`, `KNeighborsClassifier(n_neighbors=5)`, and `GaussianNB`.
7. Engineer `DTI_Ratio_sq = DTI_Ratio ** 2` and `Credit_Score_sq = Credit_Score ** 2`, drop the original `DTI_Ratio` and `Credit_Score` columns, re-split, re-scale, and re-evaluate the same three models.

## Results

All metrics are copied from the executed outputs in `CrediSense.ipynb` (80/20 split, `random_state=42`, 200 test rows).

### Baseline features (27 features)

| Model | Precision | Accuracy | Recall | F1-Score | Confusion Matrix |
| --- | ---: | ---: | ---: | ---: | --- |
| Logistic Regression (`log_model`) | 78.33% | 86.50% | 77.05% | 77.69% | `[[126, 13], [14, 47]]` |
| KNN (`knn_model`, `n_neighbors=5`) | 62.75% | 76.00% | 52.46% | 57.14% | `[[120, 19], [29, 32]]` |
| Gaussian Naive Bayes (`gnb`) | 80.36% | 86.50% | 73.77% | 76.92% | `[[128, 11], [16, 45]]` |

### Engineered features (`DTI_Ratio_sq`, `Credit_Score_sq`, 27 features)

| Model | Precision | Accuracy | Recall | F1-Score | Confusion Matrix |
| --- | ---: | ---: | ---: | ---: | --- |
| Logistic Regression (`log_model`) | 79.03% | 87.50% | 80.33% | 79.67% | `[[126, 13], [12, 49]]` |
| KNN (`knn_model`, `n_neighbors=5`) | 62.00% | 75.50% | 50.82% | 55.86% | `[[120, 19], [30, 31]]` |
| Gaussian Naive Bayes (`gnb`) | 78.33% | 86.50% | 77.05% | 77.69% | `[[126, 13], [14, 47]]` |

On baseline features, Gaussian Naive Bayes reached the highest precision (80.36%). After replacing `DTI_Ratio` and `Credit_Score` with squared terms, Logistic Regression gave the strongest accuracy (87.50%), recall (80.33%), F1-score (79.67%), and precision (79.03%) among the engineered-feature models.

## Dependencies

Used in `CrediSense.ipynb`:
- `pandas`
- `numpy`
- `seaborn`
- `matplotlib`
- `scikit-learn`

Additional tools for running locally and deploying later:
- `jupyter` / `ipykernel`
- `streamlit`
- `joblib`

## How to Run Locally

```bash
git clone https://github.com/sakshihonamane5-design/CrediSense-Loan-Approval.git
cd CrediSense-Loan-Approval
pip install pandas numpy seaborn matplotlib scikit-learn jupyter
jupyter notebook CrediSense.ipynb
```

Keep `loan_approval_data.csv` in the same directory as `CrediSense.ipynb`.

## Known Limitations

- `num_imp`, `cat_imp`, and `ohe` are fit on the full dataset before `train_test_split`, and the 50 missing values in `Loan_Approved` are imputed with the mode (`"No"`). Before deploying, preprocessing should be wrapped in a scikit-learn `Pipeline` fit only on training data, with missing target rows dropped.
- `LabelEncoder` (`le`) is reused for both `Education_Level` and `Loan_Approved`, so only the `Loan_Approved` mapping remains in `le`.
- Cell 2 references `df.describe` without parentheses.
- Trained models are not saved to disk yet, and `app.py` has not been created yet.

## Next Steps

1. Move preprocessing and model training into a clean script and save the fitted pipeline with `joblib`.
2. Build `app.py` using Streamlit for interactive loan approval predictions.
3. Add `requirements.txt` for Streamlit Community Cloud.
4. Deploy from this repository on Streamlit Community Cloud.
