# Time Series Forecasting: Store Sales

## Project Overview
This project aims to forecast store sales using a LightGBM model, leveraging historical sales data along with information on oil prices, holidays, store characteristics,
and transaction volumes. The primary goal is to predict future sales accurately, which can aid in inventory management, staffing optimization, and strategic planning for the stores.

## Data Sources
The analysis utilizes several datasets, each contributing unique insights:
*   `oil.csv`: Contains daily crude oil prices (`dcoilwtico`), which can influence consumer spending and supply chain costs.
*   `holidays_events.csv`: Provides details on various holidays and events, including their type, locale, and description, which are crucial for capturing variations in sales due to non-working days or special occasions.
*   `stores.csv`: Includes static information about each store, such as `store_nbr`, `city`, `state`, `type`, and `cluster`, which are important categorical features.
*   `train.csv`: The main training dataset containing historical sales data, including `id`, `date`, `store_nbr`, `family`, `sales`, and `onpromotion` (number of items on promotion).
*   `transactions.csv`: Records the number of `transactions` per `date` and `store_nbr`, serving as an indicator of store traffic.
*   `test.csv`: The test dataset with the same structure as `train.csv` (excluding `sales`), used for generating predictions.

## Data Preprocessing and Feature Engineering
Extensive data preprocessing and feature engineering steps were performed to prepare the data for modeling:

1.  **Missing Value Handling (Oil Prices)**: Missing values in the `dcoilwtico` column of the `oil` DataFrame were imputed using linear interpolation, followed by forward-fill (`ffill`) and backward-fill (`bfill`) to ensure no NaNs remained.
2.  **Time-Based Features**: From the `date` column, several time-related features were extracted:
    *   `year`: The year of the transaction.
    *   `month`: The month, transformed using a cosine function (`np.cos(month / 12)`) to capture seasonality more effectively.
    *   `day`: The day of the month.
    *   `dayofweek`: The day of the week (0 for Monday, 6 for Sunday).
    *   `weekofyear`: The week of the year.
    *   `quarter`: The quarter of the year.
    *   `is_weekend`: A binary flag indicating if the day is a weekend (Saturday or Sunday).
    *   `is_month_start`: A binary flag indicating if the day is the start of a month.
    *   `is_month_end`: A binary flag indicating if the day is the end of a month.
3.  **Merging Datasets**:
    *   `train_data` and `test` were merged with `stores` on `store_nbr` to incorporate store-specific characteristics.
    *   `train_data` and `test` were merged with `oil` on `date` to add oil price information.
    *   `train_data` and `test` were merged with `transactions` on `date` and `store_nbr`. Missing `transactions` values were filled with 0, assuming no transactions occurred if not recorded.
4.  **Holiday Information Integration**: Holiday data from `holidays_events.csv` was meticulously integrated:
    *   Holidays were categorized into national, regional, and local based on their `locale`.
    *   Flags (`is_national_holiday`, `is_regional_holiday`, `is_local_holiday`, `is_other_holiday`) were created to indicate the presence of different holiday types.
    *   A combined `any_holiday` flag was created, set to 1 if any type of holiday occurred on a given date.
5.  **Lag and Rolling Mean Features**: For the `train_data`, lag features and rolling means of `sales` were generated, grouped by `store_nbr` and `family`:
    *   `sales_roll_mean_7`: 7-day rolling mean of sales.
    *   `sales_roll_mean_14`: 14-day rolling mean of sales.
    *   `sales_roll_mean_28`: 28-day rolling mean of sales.
6.  **Categorical Feature Encoding**: Categorical features including `family`, store `type`, `city`, and `state` were encoded using `LabelEncoder` to convert them into numerical representations suitable for the model.

## Modeling Approach
A **LightGBM (Light Gradient Boosting Machine)** model was employed for sales forecasting, chosen for its efficiency and strong performance in handling tabular data. The model was configured with the following key hyperparameters:

*   `objective`: 'regression' (for predicting continuous sales values)
*   `metric`: 'rmse' (Root Mean Squared Error)
*   `learning_rate`: 0.01
*   `num_leaves`: 170
*   `max_depth`: -1 (no limit)
*   `min_data_in_leaf`: 125
*   `feature_fraction`: 0.8
*   `bagging_fraction`: 0.8
*   `bagging_freq`: 1
*   `lambda_l1`: 0.05 (L1 regularization)
*   `lambda_l2`: 0.05 (L2 regularization)
*   `num_boost_round`: 1500 (maximum number of boosting rounds)

**Temporal Splitting**: The data was split into training and validation sets temporally. The last 30 days of the `train_final` dataset were reserved for validation, ensuring that the model is evaluated on unseen future data.

**Early Stopping**: To prevent overfitting and optimize training time, early stopping was implemented with a patience of 50 rounds. If the validation metric did not improve for 50 consecutive rounds, training was halted.

## Key Results & Performance Analysis
The model's performance was evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Symmetric Mean Absolute Percentage Error (SMAPE).

**Performance Metrics:**
*   **TRAIN Set**:
    *   MAE: 92.51
    *   RMSE: 176.84
    *   SMAPE: 97.45%
    *   Mean Relative Error: 74.00%
    *   Max Relative Error: 1530939517454.00%
*   **VALIDATION Set**:
    *   MAE: 87.75
    *   RMSE: 168.18
    *   SMAPE: 97.23%
    *   Mean Relative Error: 76.62%
    *   Max Relative Error: 1515858978135.00%

**Overfitting Analysis**:
*   Train RMSE: 176.84
*   Val RMSE: 168.18
*   Ratio Val/Train: 0.951
*   Result: ` Peu d overfitting` (Little overfitting)

**Discussion**: The model demonstrates a strong capability to capture sales patterns, as indicated by the acceptable RMSE values on both train and validation sets. 
The validation RMSE is even slightly lower than the training RMSE, suggesting minimal to no overfitting. However, the SMAPE and mean relative error values are high. This is primarily attributed to the nature of the sales data, which contains a significant number of zero sales entries. When actual sales (`y_true`) are zero or very close to zero, the denominator in percentage error calculations becomes very small, leading to extremely large percentage errors, even for small absolute prediction errors. Despite this, the MAE and RMSE indicate that the model's absolute errors are reasonable given the scale of sales (mean sales of ~353, std of ~1093).


# --- Created by Ahmed Bennasser
