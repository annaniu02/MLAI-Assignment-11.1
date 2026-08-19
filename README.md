# "Required Assignment 11.1: What Drives the Price of a Car?"

Anna Niu

The Jupyter Notebook for this assignment can be found [here](https://github.com/annaniu02/MLAI-Assignment-11.1/blob/main/prompt_II.ipynb).

The dataset used for this assignment can be found [here](https://github.com/annaniu02/MLAI-Assignment-11.1/blob/main/data/vehicles.csv).

---

This project analyzes a large dataset of used car listings to determine which vehicle characteristics are most strongly associated with price. The business audience is a used car dealership that wants clearer guidance about what consumers appear to value when shopping for used vehicles.

The analysis is framed as a supervised regression problem. Several regression models are trained to predict vehicle price, and the model results are combined with exploratory data analysis to produce practical inventory and pricing recommendations.

---

## Business Question

What factors make a used car more or less expensive, and how can a dealership use those factors when selecting and pricing inventory?

The analysis focuses on commonly observable vehicle characteristics such as:
- vehicle age
- odometer reading
- condition
- cylinders
- fuel type
- title status
- transmission
- drive type
- body type
- manufacturer

---

## CRISP-DM Methodology

In our project notebook, we followed the below approach:
1. Business Understanding: Reframed the dealership question as a regression problem with price as the target
2. Data Understanding: Reviewed dataset listings, data types, missing values, numeric distributions, and categorical values
3. Data Preparation: Removed unnecessary columns, filtered extreme price/year/odometer values, created vehicle age feature, and log-transformed price target feature
4. Modeling: Trained Linear Regression, Ridge Regression, and Lasso Regression models, where Ridge and Lasso were tuned with GridSearchCV
5. Evaluation: Compared 5-fold cross-validation MAE, test MAE, test R², and permutation/feature coefficient importance
6. Deployment: Converted the technical results into recommendations for dealership

---

## Data Understanding

The original dataset contains 426,880 rows and 18 columns.

Several data-quality issues were identified:

- `size` is missing for roughly 72% of listings
- `cylinders` and `condition` are missing for roughly 40% of listings
- the price column includes zero-dollar listings and very large outliers
- the odometer column contains extreme values
- `id` and `VIN` function as identifiers rather than useful explanatory variables for this analysis

These findings made data cleaning necessary before modeling.

---

## Data Preparation

### Cleaning Steps

- Removed `id`, `VIN`, `region`, `size`, `model`, `paint_color`, and `state` from the dataset
- Kept listings with prices between $500 and $150,000
- Kept model years from 1980 through 2022
- Removed odometer readings above 400,000 miles
- Created `age = 2022 - year`.
- Created `log_price = log(price + 1)` to reduce right-skew in the target
- Used median replacement for missing numeric features and most-frequent replacement for missing categorical features inside the modeling pipeline

### Cleaned Dataset

After filtering, 372,234 listings remain, meaning approximately 87% of the original dataset is retained.

The median listed price in the cleaned data is approximately $15,935.

---

## Exploratory Findings

The exploratory analysis shows several useful patterns before any regression model is applied:

- Vehicle age: older vehicles generally have lower prices
- Mileage: higher-mileage vehicles generally have lower prices
- Cylinders: larger-cylinder vehicles tend to appear in higher-priced groups, especially trucks and SUVs
- Fuel type: diesel vehicles have a substantially higher median listing price than gasoline vehicles in this dataset
- Drive type: 4WD vehicles generally have higher median prices than FWD vehicles
- Title status: rebuilt and salvage vehicles generally have lower median prices than clean-title vehicles

These category comparisons are descriptive. They can also reflect differences in the kinds of vehicles represented in each category. For example, many diesel listings are trucks, so the diesel price premium should not be interpreted as a pure fuel-type effect by itself.

---

## Modeling Approach

Three regression models were compared:

1. Linear Regression (OLS): baseline regression model
2. Ridge Regression: adds L2 regularization and tunes `alpha` with GridSearchCV
3. Lasso Regression: adds L1 regularization and tunes `alpha` with GridSearchCV

All models use the same preprocessing pipeline. Model performance is evaluated using 5-fold cross-validation and Mean Absolute Error (MAE).

### Why MAE?

MAE was selected because it is easy to explain to a dealership. On the original dollar scale, it answers the question:

> How far away is the model's predicted price from the listed price, on average?

The models predict log-transformed price during training, and predictions are converted back to dollars for the final dollar MAE.

---

## Model Results

| Model | Best Alpha | CV MAE (log) | Test MAE (log) | Test MAE ($) | Test R² |
|---|---:|---:|---:|---:|---:|
| Linear Regression | N/A | 0.4313 | 0.4344 | $6,847 | 0.493 |
| Ridge Regression | 0.01 | 0.4313 | 0.4344 | $6,847 | 0.493 |
| Lasso Regression | 0.0001 | 0.4313 | 0.4344 | $6,847 | 0.493 |

All three models perform almost identically. The best Ridge and Lasso penalties are very small, which suggests that strong regularization does not provide much improvement over ordinary linear regression for this large dataset and relatively small feature set.

A test MAE of about $6,847 makes the model useful as a starting pricing benchmark, but not as a complete vehicle appraisal tool.

---

## Feature Importance

Permutation importance was calculated using the fitted Ridge model. This method measures how much prediction quality becomes worse when the values of one feature are randomly shuffled. A larger increase in error means the model relied more heavily on that feature.

| Feature | Permutation Importance |
|---|---:|
| Vehicle age | 0.1972 |
| Odometer | 0.1195 |
| Cylinders | 0.0730 |
| Fuel type | 0.0221 |
| Title status | 0.0066 |
| Transmission | 0.0050 |
| Drive | 0.0026 |
| Type | 0.0004 |
| Manufacturer | ~0.0000 |
| Condition | ~0.0000 |

The two numeric Ridge coefficients are also directionally clear:

| Feature | Ridge Coefficient | Interpretation |
|---|---:|---|
| Vehicle age | -0.3880 | Older vehicles are associated with lower prices. |
| Odometer | -0.2757 | Higher mileage is associated with lower prices. |

The Lasso feature coefficient values were also compared. Positive values indicate that this feature increases log-price, while negative values decrease log-price.

| Feature | Lasso Coefficient |
|---|---:|
| Vehicle age | -0.3879 |
| Odometer | -0.2756 |
| Cylinders | 0.2055 |
| Fuel type | -0.1801 |
| Title status | -0.0888 |
| Transmission | 0.0846 |
| Drive | -0.0341 |
| Type | -0.0046 |
| Manufacturer | ~0.0000 |
| Condition | -0.0087 |

Because the categorical variables are ordinal-encoded, coefficient direction for those categories should be interpreted cautiously. The plot is most useful as a comparison of coefficient magnitude, although we should take into account the direction for the two numerical features age and odometer.

---

## Main Findings

The analysis indicates that the dealership should place the greatest attention on the following factors:

1. Vehicle age: the strongest predictor of price
2. Odometer reading: the second strongest predictor, higher mileage lowers value
3. Cylinders / engine: larger-cylinder vehicles often occupy higher-priced segments
4. Fuel type: an important secondary predictor, with diesel vehicles showing high median prices in this dataset
5. Title status: rebuilt and salvage titles generally reduce price compared with clean-title vehicles
6. Transmission and drive type: useful supporting attributes, although less important than age, mileage, cylinders, and fuel

---

## Recommendations

1. Prioritize newer, lower-mileage vehicles. Age and odometer were the two strongest predictors in the model, and both had negative relationships with price.
2. Pay close attention to the engine/cylinder category. Larger-cylinder vehicles, especially many trucks and SUVs, tended to appear in higher-priced segments of this dataset.
3. Treat fuel type as an important pricing factor. Diesel vehicles had a much higher median listed price than gasoline vehicles in the cleaned data. This should be interpreted together with vehicle type because many diesel listings are trucks.
4. Prefer clean-title inventory when comparable options exist. Rebuilt and salvage vehicles had lower median prices than clean-title vehicles.
5. Use drive and transmission as supporting factors. These features had a smaller model contribution than age, mileage, cylinders, and fuel.
6. Use the models as a pricing benchmark to improve upon. An average error around $6,847 is a useful benchmark estimate, but additional vehicle details like exact model, local demand, and condition details should still be considered.

---

## Limitations

This analysis has several important limitations:
- The dataset contains listing prices, not confirmed final sale prices, so the results represent market asking prices rather than proven willingness to pay.
- Important fields such as `condition` and `cylinders` contain substantial missing data, and the original `size` feature was dropped entirely due being missing from a majority of the listings.
- The simplified model intentionally excludes high-cardinality fields such as exact vehicle model and geographic location to keep the model manageable.

---

## Possible Next Steps

If this analysis were extended, reasonable next steps would include:
- adding a squared age term to capture nonlinear depreciation
- testing a tree-based regression model
- incorporating geographic market differences
- including high-cardinality features such as exact vehicle model and geographic location
- using actual transaction prices if available

---

## Files

```
.
├── data/
│   └── vehicles.csv   # Full dataset
├── images/
│   └── crisp.png      # CRISP-DM cycle image
│   └── kurt.jpeg      # Notebook image
├── README.md          # Project summary and findings
└── prompt_II.ipynb    # Completed and executed notebook
```