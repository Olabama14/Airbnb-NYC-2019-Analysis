"""
Airbnb Listings in New York City: Trends & Insights
====================================================
A data-driven analysis of Airbnb listings in New York City (2019).

Analysis question
-----------------
How do pricing trends, guest engagement, and availability shape patterns
in Airbnb listings in New York City?

Dataset
-------
AB_NYC_2019.csv - 49,080 New York City Airbnb listings with 16 features
(price, room type, neighbourhood, number of reviews, availability, ...).
Source: Kaggle "New York City Airbnb Open Data" (AB_NYC_2019).

What this script does
---------------------
1. Loads and inspects the dataset.
2. Cleans it: missing values, date parsing, IQR outlier treatment
   (outliers replaced with the median, so no rows are lost).
3. Explores relationships between price, number of reviews and
   availability (univariate, bivariate and multivariate analysis).
4. Trains and compares two regression models that predict listing price:
   Linear Regression and a Decision Tree Regressor, evaluated with
   MAE and RMSE, with residual and actual-vs-predicted diagnostics.

All figures are saved to the images/ folder.

Author: Olawonuola Badmus - Data Analytics final project, Willis College.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "AB_NYC_2019.csv"
IMAGES_DIR = BASE_DIR / "images"

# Numeric columns analysed for outliers, correlation and distributions.
KEY_COLUMNS = ["price", "number_of_reviews", "availability_365"]

# Features used to predict price in the machine-learning section.
FEATURE_COLUMNS = ["number_of_reviews", "availability_365", "room_type"]
TARGET_COLUMN = "price"


# --------------------------------------------------------------------------
# 1. Loading and inspection
# --------------------------------------------------------------------------
def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the Airbnb dataset and print a first inspection summary."""
    data = pd.read_csv(path)
    print(f"Shape: {data.shape}")
    print(f"Columns: {list(data.columns)}")
    print(data.dtypes)
    print(data.head().to_string())
    return data


# --------------------------------------------------------------------------
# 2. Data cleaning
# --------------------------------------------------------------------------
def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and parse dates.

    - ``reviews_per_month``: missing values filled with the column mean
      (a listing with no reviews has no recorded review rate).
    - ``name`` / ``host_name``: missing values filled with placeholders.
    - ``last_review``: parsed to datetime; listings that were never
      reviewed keep NaT, which correctly records "no review yet".
    """
    data = data.copy()

    data["last_review"] = pd.to_datetime(data["last_review"], errors="coerce")

    mean_reviews_per_month = data["reviews_per_month"].mean()
    data["reviews_per_month"] = data["reviews_per_month"].fillna(
        mean_reviews_per_month
    )

    data["name"] = data["name"].fillna("Unknown Name")
    data["host_name"] = data["host_name"].fillna("Unknown Host")

    print("Missing values after cleaning:\n", data.isnull().sum())
    return data


# --------------------------------------------------------------------------
# 3. Outlier detection and treatment (IQR method)
# --------------------------------------------------------------------------
def iqr_bounds(data: pd.DataFrame, column: str) -> tuple[float, float]:
    """Return the lower and upper IQR fences for a column."""
    q1 = data[column].quantile(0.25)
    q3 = data[column].quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def count_outliers(data: pd.DataFrame, column: str) -> int:
    """Count values outside the IQR fences for a column."""
    lower, upper = iqr_bounds(data, column)
    return int(((data[column] < lower) | (data[column] > upper)).sum())


def replace_outliers_with_median(data: pd.DataFrame, column: str) -> pd.DataFrame:
    """Replace values outside the IQR fences with the column median.

    Median replacement preserves every row of the dataset while
    minimising the influence of extreme values.
    """
    lower, upper = iqr_bounds(data, column)
    median_value = data[column].median()
    data[column] = np.where(
        (data[column] < lower) | (data[column] > upper), median_value, data[column]
    )
    return data


def treat_outliers(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Report, then treat, outliers in each of the given columns."""
    data = data.copy()
    for column in columns:
        print(f"Number of outliers in '{column}': {count_outliers(data, column)}")
        data = replace_outliers_with_median(data, column)
    return data


# --------------------------------------------------------------------------
# 4. Exploratory visualisations
# --------------------------------------------------------------------------
def save_figure(filename: str) -> None:
    """Save the current figure to the images folder and close it."""
    IMAGES_DIR.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / filename, dpi=150)
    plt.close()


def plot_boxplots_before_after(before: pd.DataFrame, after: pd.DataFrame) -> None:
    """Boxplots of the key columns before and after outlier treatment."""
    plt.figure(figsize=(12, 10))
    plt.subplot(2, 1, 1)
    sns.boxplot(data=after[KEY_COLUMNS])
    plt.title("Boxplot After Outlier Treatment")
    plt.subplot(2, 1, 2)
    sns.boxplot(data=before[KEY_COLUMNS])
    plt.title("Boxplot Before Outlier Treatment")
    save_figure("boxplots_before_after.png")


def plot_distributions_before_after(before: pd.DataFrame, after: pd.DataFrame) -> None:
    """Histograms of the key columns before and after outlier treatment."""
    colours = {"price": "orange", "number_of_reviews": "green",
               "availability_365": "black"}
    plt.figure(figsize=(12, 6))
    for i, column in enumerate(KEY_COLUMNS, start=1):
        plt.subplot(3, 3, i)
        sns.histplot(after[column], kde=True, bins=30, color=colours[column])
        plt.title(f"{column} Distribution")
        plt.xlabel(column)
    for i, column in enumerate(KEY_COLUMNS, start=7):
        plt.subplot(3, 3, i)
        sns.histplot(before[column], kde=True, bins=30, color=colours[column])
        plt.title(f"Original {column} Distribution")
        plt.xlabel(column)
    save_figure("distributions_before_after.png")


def plot_reviews_by_category(data: pd.DataFrame) -> None:
    """Barplots of number of reviews by room type and neighbourhood group."""
    plt.figure(figsize=(12, 6))
    sns.barplot(data=data, x="room_type", y="number_of_reviews")
    plt.xticks(rotation=15)
    plt.title("Room Type vs Number of Reviews")
    plt.ylabel("number_of_reviews")
    plt.xlabel("room_type")
    save_figure("reviews_by_room_type.png")

    plt.figure(figsize=(12, 6))
    sns.barplot(data=data, x="neighbourhood_group", y="number_of_reviews")
    plt.xticks(rotation=15)
    plt.title("Neighbourhood Group vs Number of Reviews")
    plt.ylabel("number_of_reviews")
    plt.xlabel("neighbourhood_group")
    save_figure("reviews_by_neighbourhood_group.png")


def plot_correlation_heatmap(correlation_matrix: pd.DataFrame) -> None:
    """Heatmap of the correlation matrix for the key columns."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    save_figure("correlation_heatmap.png")


def plot_multivariate(data: pd.DataFrame) -> None:
    """Scatter of price vs reviews (hue = availability) and price by borough."""
    plt.figure(figsize=(12, 6))
    sns.scatterplot(
        data=data, x="price", y="number_of_reviews", hue="availability_365"
    )
    plt.title("Price vs Number of Reviews")
    plt.ylabel("number_of_reviews")
    plt.xlabel("Price")
    save_figure("price_vs_reviews_scatter.png")

    plt.figure(figsize=(12, 6))
    sns.barplot(data=data, x="neighbourhood_group", y="price")
    plt.xticks(rotation=15)
    plt.title("Price vs Neighbourhood Group")
    plt.xlabel("neighbourhood_group")
    plt.ylabel("price")
    save_figure("price_by_neighbourhood_group.png")


# --------------------------------------------------------------------------
# 5. Machine learning: predicting price
# --------------------------------------------------------------------------
def prepare_features(data: pd.DataFrame):
    """Encode features, split into train/test, and scale. Shared by both models."""
    features = pd.get_dummies(data[FEATURE_COLUMNS], drop_first=True)
    target = data[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    return x_train_scaled, x_test_scaled, y_train, y_test


def evaluate(model, x_train, y_train, x_test, y_test, label: str):
    """Fit a model, predict, and report MAE and RMSE."""
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    print(f"{label} MAE: {mae:.2f}")
    print(f"{label} RMSE: {rmse:.2f}")
    return predictions, mae, rmse


def plot_model_diagnostics(y_test, pred_linear, pred_tree) -> None:
    """Residual distributions and actual-vs-predicted scatter for both models."""
    residuals_linear = y_test - pred_linear
    residuals_tree = y_test - pred_tree

    plt.figure(figsize=(8, 6))
    sns.histplot(residuals_tree, bins=30, color="blue", alpha=0.5,
                 label="Decision Tree Residuals")
    sns.histplot(residuals_linear, bins=30, color="red", alpha=0.5,
                 label="Linear Regression Residuals")
    plt.xlabel("Residual Value (Error)")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution: Decision Tree vs Linear Regression")
    plt.legend()
    save_figure("residuals_comparison.png")

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, pred_tree, alpha=0.5, color="blue",
                label="Decision Tree Predictions")
    plt.scatter(y_test, pred_linear, alpha=0.5, color="red",
                label="Linear Regression Predictions")
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)],
             linestyle="--", color="black", label="Ideal Predictions")
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Actual vs Predicted Prices")
    plt.legend()
    save_figure("actual_vs_predicted.png")


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def main() -> None:
    data = load_data()

    print("Missing values before cleaning:\n", data.isnull().sum())
    original = data.copy()  # kept for before/after comparisons

    data = clean_data(data)
    data = treat_outliers(data, KEY_COLUMNS)

    print("Before outlier treatment:\n", original.describe())
    print("After outlier treatment:\n", data.describe())

    # Relationships between the key variables
    correlation_matrix = data[KEY_COLUMNS].corr()
    print("\nCorrelation Matrix:\n", correlation_matrix)

    # Visual analysis
    plot_boxplots_before_after(original, data)
    plot_distributions_before_after(original, data)
    plot_reviews_by_category(data)
    plot_correlation_heatmap(correlation_matrix)
    plot_multivariate(data)

    # Machine learning: two models, one shared preparation
    x_train, x_test, y_train, y_test = prepare_features(data)
    pred_linear, _, _ = evaluate(
        LinearRegression(), x_train, y_train, x_test, y_test, "Linear Regression"
    )
    pred_tree, _, _ = evaluate(
        DecisionTreeRegressor(random_state=42, max_depth=5),
        x_train, y_train, x_test, y_test, "Decision Tree",
    )
    plot_model_diagnostics(y_test, pred_linear, pred_tree)

    print(f"\nFigures saved to {IMAGES_DIR}")


if __name__ == "__main__":
    main()
