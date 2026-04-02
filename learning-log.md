# Learning Log

## 2026-03-31

### Project scaffold initialised

- Created project structure mirroring a standard ML project: `src/` (data, features, model, inference), `tests/`, `notebooks/`, `models/`, `data/`
- Set up `pyproject.toml` with scikit-learn, pandas, matplotlib, seaborn, joblib, pytest, mypy
- Established conventions: strict typing, TDD, Clean Code principles

### Step 1: Data exploration notebook

- Created `notebooks/01_explore_data.ipynb` — the first thing a data scientist does before writing any model code
- Loaded California Housing dataset (built into scikit-learn, 20,640 rows x 9 columns)
- Inspected schema, checked for nulls (none found), reviewed statistical summaries
- Visualised target distribution — discovered the $500k cap artefact (values clipped at 5.0)
- Built correlation heatmap — MedInc (median income) is the strongest predictor at 0.69
- Plotted feature distributions to spot skew and outliers (AveRooms, AveBedrms have long tails)
- Geographic scatter plot reveals coastal areas (SF, LA) are most expensive
- **Key takeaway:** exploration drives decisions for the next step — we now know we need feature scaling, may want to clip outliers, and that all 8 features carry some signal

#### What are features?

In a raw DataFrame, features are just columns. Feature engineering is about creating new columns that make the data more useful to a model — combining columns, binning, transforming distributions, or deriving new signals from existing ones. It's widely considered the most impactful part of the ML workflow — a simple model with great features often beats a complex model with raw features.

### Step 2: Data preparation pipeline

- Built three typed, tested modules in `src/data/`: **Loader**, **Splitter**, **Preprocessor**
- `HousingDataLoader` — loads raw data into a typed `HousingDataset` dataclass (features DataFrame + target Series + feature names)
- `DataSplitter` — splits into train/test sets with a configurable ratio and fixed random seed for reproducibility
- `Preprocessor` — wraps sklearn's `StandardScaler` to normalise features to zero mean and unit variance, while preserving DataFrame column names
- **Key concept — data leakage:** always fit the scaler on training data only, then apply those same statistics to test data. The test set must simulate unseen data
- **Key takeaway:** the `SplitData` dataclass holds the four pieces (x_train, x_test, y_train, y_test) that every subsequent step needs

#### sklearn's fit/transform pattern

sklearn uses fit/transform as a universal interface across all its components — scalers, encoders, dimensionality reducers, even models. That consistency lets you chain arbitrary components into pipelines without caring what each one does internally.

#### Drift and model decay

- **Data drift** — the input distribution changes (incomes rise, populations shift). Preprocessing statistics become stale.
- **Concept drift** — the relationship between inputs and target changes (e.g. remote work changes how location affects house prices).
- **Model decay** — a catch-all term for the model's accuracy degrading over time for any of the above reasons.

In production, teams monitor accuracy and retrain on a schedule (weekly, monthly) or when it drops below a threshold. This is the domain of **MLOps**.

## 2026-04-02

### Step 3: Feature engineering

- Built `FeatureEngineer` in `src/features/engineer.py` — transforms raw columns into richer model inputs
- Three engineered features: `RoomsPerBedroom` (spaciousness proxy), `PopulationPerHousehold` (density proxy), `LogPopulation` (compresses skewed distribution)
- Immutable design — returns a new DataFrame, never mutates the input
- **Key takeaway:** feature engineering is the craft of manufacturing better inputs from raw data. Each engineered feature encodes domain knowledge that the model can't infer on its own

#### Why LogPopulation?

`log1p(Population)` compresses skewed distributions. Population ranges from 3 to 35,000 — a few extreme outliers dominate and the model loses granularity in the meaningful range. After log transform:

| Raw | Transformed |
|-----|------------|
| 100 | 4.6 |
| 1,000 | 6.9 |
| 10,000 | 9.2 |
| 35,000 | 10.5 |

The gap between 100 and 1,000 (meaningful for house prices) becomes 2.3 units, while 10,000 to 35,000 (less meaningful) becomes only 1.3 units.

### Step 4: Model training

- Built `ModelTrainer` and `TrainedModel` in `src/model/trainer.py`
- `ModelTrainer` accepts hyperparameters (n_estimators, random_state) and returns a `TrainedModel`
- `TrainedModel` wraps the fitted sklearn model, exposes `predict()` and `feature_importances()`
- **Key concept — parameters vs hyperparameters:** hyperparameters are config you set before training (number of trees, seed); parameters are what the model learns from data (split rules in each tree)
- **Key concept — Random Forest:** builds many decision trees on random subsets of data, then averages their predictions — the consensus is more reliable than any individual tree
- **Key concept — pipeline order:** raw data → split → engineer features → scale → train
- **Key takeaway:** training is where the model writes its own implementation by studying examples. The `TrainedModel` object contains all the learned rules and can make predictions on new data

#### Where do learned rules live?

Inside the `TrainedModel` — specifically the `RandomForestRegressor` instance, which contains 100 decision trees with thousands of split rules like "if MedInc > 4.5 and Latitude < 35, predict 2.3". These exist only in memory until Step 6 serialises them to disk.

#### Deterministic training via random_state

Despite the name "Random Forest", passing a fixed `random_state=42` seeds the random number generator so you get identical results every run. Omitting it gives a different model each time — fine for production but terrible for debugging. The value 42 is convention (Hitchhiker's Guide reference).

### Step 5: Model evaluation

- Built `ModelEvaluator` and `EvaluationReport` in `src/model/evaluator.py`
- Three metrics: R² (variance explained), MAE (average error), RMSE (penalises large errors)
- `EvaluationReport` also carries residuals (actual - predicted) for diagnostic plots
- **Key concept — overfitting:** training accuracy alone is meaningless. A model can memorise training data and still fail on new data. The train/test gap in metrics reveals how much overfitting is happening
- **Key concept — residual analysis:** residuals should be randomly scattered around zero. Patterns (fan shapes, clusters) reveal systematic weaknesses
- **Key takeaway:** evaluation is the quality gate. The test set R² decides whether this model is worth deploying

### Step 6: Model serialisation

- Built `ModelSerialiser` in `src/model/serialiser.py` — saves/loads `TrainedModel` objects using joblib
- The deployment bundle is three files: the trained model, the preprocessor, and the feature engineer
- Serialisation is lossless — loaded model produces identical predictions
- `.joblib` files are in `.gitignore` — they're binary artefacts, not source code
- **Key takeaway:** serialisation turns an in-memory experiment into a deployable artefact

#### The deployment bundle

| File | Essential? | Contents |
|------|-----------|----------|
| `california_housing_rf.joblib` | Yes | 100 trained decision trees |
| `preprocessor.joblib` | Yes | Learned mean/std values for scaling new inputs |
| `feature_engineer.joblib` | Nice-to-have | Stateless — could equally import from source |

In production, model artefacts are stored in dedicated registries (MLflow, S3, DVC, W&B) rather than source control. The registry records metadata — which commit, dataset, and hyperparameters produced the model — for traceability.

#### What different model types store when serialised

- **Linear Regression** — a vector of coefficients (weights) plus a bias term
- **Neural Networks** — layers of weight matrices and bias vectors (millions of parameters in large models)
- **Support Vector Machines** — support vectors and their weights
- **K-Nearest Neighbours** — the entire training dataset (no "learning" step)
- **Random Forest** — many decision trees, each with split rules

The sklearn interface (`fit()`/`predict()`) is consistent across all, but the internal structures vary completely.

#### Model types overview

- **Tree-based:** Decision Tree, Random Forest, Gradient Boosted Trees (XGBoost, LightGBM, CatBoost) — often best on tabular data
- **Linear:** Linear Regression, Ridge, Lasso, ElasticNet — simplest, assume linear relationships
- **SVM:** Find optimal boundaries in high-dimensional space
- **Neural Networks:** From simple perceptrons to CNNs (images) and transformers (text/LLMs) — shine on unstructured data
- **Nearest Neighbours:** k-NN — predicts based on most similar training examples

For tabular data like ours, gradient boosted trees and Random Forests dominate. XGBoost/LightGBM would be the typical next step for better accuracy.

### Step 7: Inference

- Built `HousingPredictor` in `src/inference/predictor.py` — the production-facing interface
- Loads all three artefacts at construction time, then applies the full pipeline per call: engineer → scale → predict
- The caller passes raw features (8 columns) and gets back price predictions — no knowledge of internals needed
- Supports single-row and batch prediction
- **Key takeaway:** inference is where the ML workflow delivers value. Everything else was in service of this: raw data in, predictions out
