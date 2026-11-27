# Airbnb Listings in New York City: Trends & Insights

## Executive Summary

This project analyzes 48,895 Airbnb listings in New York City to understand how pricing trends, guest engagement, and availability shape listing patterns. Using Python (pandas, seaborn, matplotlib, scikit-learn), I cleaned and explored the data, treated outliers with an IQR median-replacement method that preserves every row, and compared two regression models that predict nightly price. The central finding: **price alone does not drive guest engagement**. Borough and room type shape both price and demand far more than price predicts reviews, and budget-friendly, private listings attract the most guest activity.

## Analysis Question

How do pricing trends, guest engagement, and availability shape patterns in Airbnb listings in New York City?

## Data Overview

- **Source:** Kaggle, New York City Airbnb Open Data (`AB_NYC_2019.csv`)
- **Rows:** 48,895 listings
- **Columns:** 16 features

Key variables:

| Variable | Meaning |
| --- | --- |
| `price` | Cost per night |
| `number_of_reviews` | Guest engagement metric |
| `availability_365` | Days per year the listing is available |
| `neighbourhood_group` | Borough (Manhattan, Brooklyn, Queens, Bronx, Staten Island) |
| `room_type` | Entire home/apt, Private room, Shared room |
| `reviews_per_month` | Average monthly review rate |
| `last_review` | Date of the most recent review |

## Data Cleaning

- **Missing values:** `reviews_per_month` filled with the column mean; `name` and `host_name` filled with meaningful placeholders ("Unknown Name" / "Unknown Host").
- **Dates:** `last_review` parsed to datetime; listings never reviewed keep NaT, which correctly records "no review yet".
- **Outliers:** Detected with the IQR method in `price` (2,972 outliers), `number_of_reviews` (6,021), and `availability_365` (0). Instead of deleting rows, outliers were **replaced with the column median**, preserving dataset integrity while reducing the pull of extreme values.

![Boxplots before and after outlier treatment](images/boxplots_before_after.png)

![Distributions before and after outlier treatment](images/distributions_before_after.png)

## Key Findings

### Price trends by borough

- **Manhattan** has the highest average prices, driven by premium properties and high demand.
- **Brooklyn** ranks second, slightly more affordable with strong engagement.
- **Queens** and **Staten Island** sit in a similar, moderate range.
- **Bronx** has the lowest average prices, the most budget-friendly borough.

![Average price by neighbourhood group](images/price_by_neighbourhood_group.png)

### Guest engagement

- Lower-priced listings tend to receive **more reviews**; high-priced properties receive fewer, suggesting niche-market targeting.
- **Private rooms and entire homes** receive far more engagement than shared rooms, which show the lowest demand.
- Staten Island, Bronx, and Queens listings attract high guest interaction relative to their prices; Manhattan and Brooklyn show lower engagement despite higher prices.

![Reviews by room type](images/reviews_by_room_type.png)

![Reviews by neighbourhood group](images/reviews_by_neighbourhood_group.png)

### Correlation analysis

| Pair | Correlation | Interpretation |
| --- | --- | --- |
| Price vs Number of Reviews | −0.03 | Price has little impact on guest engagement |
| Availability vs Number of Reviews | +0.09 | More availability is weakly linked to more reviews |
| Price vs Availability | +0.06 | Higher-priced listings are slightly more available; effect is minimal |

All three relationships are weak: engagement is driven by affordability, availability, borough, and room type together, not by price alone.

![Correlation heatmap](images/correlation_heatmap.png)

![Price vs number of reviews, coloured by availability](images/price_vs_reviews_scatter.png)

## Machine Learning: Predicting Price

Two regressors were trained to predict `price` from `number_of_reviews`, `availability_365`, and `room_type` (one-hot encoded, features standardized, 80/20 train-test split):

| Model | MAE | RMSE |
| --- | --- | --- |
| Linear Regression | 40.48 | 53.19 |
| Decision Tree (max depth 5) | 40.09 | 52.88 |

The Decision Tree scores marginally better on both metrics, but its residuals show more variance, suggesting some overfitting to particular price ranges. Linear Regression is more stable but cannot capture non-linear relationships. Both models confirm that these three features alone explain price only partially; location detail, amenities, and seasonality would be needed for stronger predictions.

![Residual distribution comparison](images/residuals_comparison.png)

![Actual vs predicted prices](images/actual_vs_predicted.png)

## Conclusions & Recommendations

- Budget-friendly listings attract more engagement; hosts compete on value, not only on price level.
- Staten Island and the Bronx are high-demand, lower-price areas worth a host's attention.
- Private spaces are strongly preferred over shared accommodations, which should shape host strategy.
- Price prediction models can be improved with richer features and tuning before being used for pricing decisions.

## Possible Next Steps

- Add amenities, host experience, and seasonal demand features to strengthen predictions.
- Apply K-Means or hierarchical clustering to identify listing segments.
- Incorporate guest ratings and host response times.
- Build an interactive dashboard for trend exploration.

## How to Run

```bash
pip install -r requirements.txt
python analysis.py
```

The script prints its inspection, cleaning, correlation, and model results, and saves all figures to `images/`.

## Repository Contents

- `analysis.py` — the full analysis pipeline (cleaning, EDA, modelling)
- `data/AB_NYC_2019.csv` — the dataset
- `images/` — generated figures
- `docs/` — the original project presentation and reflection summary

*Data Analytics final project, Willis College — Olawonuola Badmus.*
