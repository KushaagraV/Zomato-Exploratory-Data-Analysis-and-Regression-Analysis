# Zomato EDA & Regression Analysis

Exploratory Data Analysis (EDA) + regression modeling on the **Zomato restaurant dataset** (Bangalore) to understand patterns in restaurant ratings and to build baseline models to **predict restaurant ratings**.

> Main work is in the notebook: **`Zomato EDA and Regression Analysis.ipynb`**

---

## Project Overview

This project covers:

- Loading and inspecting the Zomato dataset
- Cleaning messy fields (ratings, costs, missing values)
- Feature engineering (e.g., extracting review counts)
- EDA through visualizations (online ordering, table booking, location vs rating, etc.)
- Training and comparing multiple regression models to predict **`rate`**

---

## Dataset

The notebook loads the dataset from:

- `zomato.csv`

Initial dataset shape shown in the notebook:

- **Rows:** 51,717  
- **Columns:** 17  

Key columns include:

- `online_order`, `book_table`
- `rate` (target variable)
- `votes`
- `location`, `rest_type`, `cuisines`
- `approx_cost(for two people)` (renamed to `costFor2`)
- `reviews_list` (used for feature engineering)

---

## Tech Stack / Libraries

- **Python**
- **pandas**, **numpy**
- **matplotlib**, **seaborn**
- **scikit-learn**
  - `train_test_split`, `cross_val_score`
  - `StandardScaler`, `LabelEncoder`, `PolynomialFeatures`
  - Models: `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`
  - Metrics: `mean_squared_error`, `r2_score`

---

## Data Cleaning & Preprocessing (Notebook Highlights)

### 1) Column Renaming
For easier handling:
- `approx_cost(for two people)` → `costFor2`
- `listed_in(city)` → `city`
- `listed_in(type)` → `type`

### 2) Handling Missing Values
The notebook computes missing-value percentages and **drops columns with > 50% missing values**, which removes high-null fields like:
- `dish_liked`
- `menu_item`

### 3) Rating Cleanup
- Replaces irregular values like `"NEW"` and `"-"` with `NaN`
- Fills missing ratings using the **mode**
- Converts rating strings like `4.1/5` into numeric floats like `4.1`

### 4) Cost Cleanup
- Fills missing costs using the **mode**
- Removes commas and converts to numeric

### 5) Feature Engineering
- Creates `reviews_count` from `reviews_list` by counting entries

### 6) Dropping Unnecessary Columns
Drops fields not used for modeling such as:
- `url`, `address`, `phone`, `reviews_list`, `city`

### 7) Categorical Bucketing
To reduce noise, rare categories are grouped into `"Other"` for:
- `rest_type` (top 12 kept)
- `cuisines` (top 20 kept)
- `location` (top 12 kept)

Final cleaned dataset shown in the notebook has **11 columns** (including engineered features).

---

## Exploratory Data Analysis (EDA)

The notebook includes visualizations such as:

- **Online ordering distribution** (`online_order` countplot)
- **Table booking distribution** (`book_table` countplot)
- **Location vs Rating** analysis (boxplot with `book_table` hue)
- **Best rated locations** (bar plot of mean rating by location)
- Additional rating/location relationship exploration

---

## Modeling (Regression)

Goal: predict **`rate`** using engineered and cleaned features.

Models used:
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor  
(+ preprocessing utilities like scaling/encoding and polynomial features as imported in the notebook)

Evaluation:
- `R² score`
- `Mean Squared Error (MSE)`
- Cross-validation utilities are imported (`cross_val_score`) for validation.

---

## How to Run

1. Clone the repo:
   ```bash
   git clone https://github.com/KushaagraV/Zomato-Exploratory-Data-Analysis-and-Regression-Analysis.git 
   cd Zomato-EDA-and-Regression-Analysis
   ```

2. Install dependencies (example):
   ```bash
   pip install pandas numpy seaborn matplotlib scikit-learn
   ```

3. Ensure `zomato.csv` is in the same folder as the notebook (or update the path in the notebook).

4. Open and run:
   - `Zomato EDA and Regression Analysis.ipynb`

---

## Results

The notebook compares multiple regression approaches to model restaurant ratings.  
(For exact metric values, please see the final model evaluation cells in the notebook output.)

---

## Notes / Future Improvements

- Add a `requirements.txt` for reproducibility
- Persist trained models (joblib/pickle)
- More robust encoding for multi-valued fields like cuisines (e.g., multi-hot encoding)
- Hyperparameter tuning (GridSearchCV/RandomizedSearchCV)
- Better treatment of potential leakage and feature selection

---

## Author

GitHub: **KushaagraV**
