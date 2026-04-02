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

#### Features

In a raw DataFrame, features are just columns. But feature engineering is where it gets more interesting — it's
about creating new columns that make the data more useful to a model. Think of it like designing better DTOs that
expose the information in a more consumable form.

    Examples from our dataset:

    - Combining columns: AveRooms / AveBedrms could give a "non-bedroom room ratio" — a proxy for house spaciousness  that neither column captures alone
    - Binning: turning continuous HouseAge into categories like "new", "mid", "old"
    - Transformations: taking log(Population) to compress that skewed distribution into something more model-friendly
    - Interaction features: MedInc * proximity_to_coast might capture that income matters more near the coast
    - Derived features: from Latitude/Longitude you could compute "distance to nearest city centre"

    So the raw columns are your starting features, but feature engineering is the craft of manufacturing better inputs
    from them. In Java terms: the raw data is like getting an unstructured JSON blob, and feature engineering is writing
     the adapter layer that transforms it into the domain objects your business logic actually needs.

    It's widely considered the most impactful part of the ML workflow — a simple model with great features often beats a
     complex model with raw features. We'll do this in Step 3.

### Step 2: Data preparation pipeline

- Built three typed, tested modules in `src/data/`: **Loader**, **Splitter**, **Preprocessor**
- `HousingDataLoader` — loads raw data into a typed `HousingDataset` dataclass (features DataFrame + target Series + feature names)
- `DataSplitter` — splits into train/test sets with a configurable ratio and fixed random seed for reproducibility
- `Preprocessor` — wraps sklearn's `StandardScaler` to normalise features to zero mean and unit variance, while preserving DataFrame column names
- **Key concepts:** you always fit the scaler on training data only, then apply those same statistics to test data. This prevents "data leakage" — the test set must simulate unseen data
- **Key takeaway:** the preparation layer is analogous to a data access layer in Java — typed containers in, typed containers out. The `SplitData` dataclass holds the four pieces (x_train, x_test, y_train, y_test) that every subsequent step needs

- sklearn uses fit/transform as a universal interface across all its components — scalers, encoders, dimensionality reducers, even models. That consistency lets you chain arbitrary components into pipelines without caring what each one does internally.
- There are a few flavours of this:
  - Data drift — the input distribution changes (incomes rise, populations shift). Your preprocessing statistics become
    stale. This is the one you've identified.
  - Concept drift — the relationship between inputs and target changes. Maybe income used to strongly predict house  
    value, but now remote work has changed the equation and location matters differently.
  - Model decay — a catch-all term for "the model's accuracy gets worse over time" for any of the above reasons.

  In production ML systems, teams typically monitor prediction accuracy on an ongoing basis and retrain on a schedule  
   (weekly, monthly) or when accuracy drops below a threshold. This is the domain of MLOps — the operational side of ML  
   engineering, analogous to DevOps for traditional software.

## 2026-04-02

### Step 3: Feature engineering

- Built `FeatureEngineer` in `src/features/engineer.py` — transforms raw columns into richer model inputs
- Three engineered features: `RoomsPerBedroom` (spaciousness proxy), `PopulationPerHousehold` (density proxy), `LogPopulation` (compresses skewed distribution)
- Immutable design — returns a new DataFrame, never mutates the input
- **Key takeaway:** feature engineering is the "adapter layer" between raw data and what the model consumes. A simple model with great features often beats a complex model with raw features. Each engineered feature encodes domain knowledge that the model can't infer on its own

#### LogPopulation

LogPopulation is log(1 + Population) — we use log1p (log-plus-one) rather than plain log to safely handle any zero alues.

##### Why it was chosen

When we explored the data in Step 1, we saw that Population has a heavily skewed distribution — most block groups have
populations in the hundreds/low thousands, but there's a long tail stretching out to 35,000+. Think of it like a
salary distribution: most people earn a "normal" amount, but a few outliers earn enormously more.

This is a problem for many ML algorithms because:

1. Outliers dominate — those few blocks with populations of 20k-35k have outsized influence on the model, pulling it
   toward fitting them at the expense of the majority
2. Granularity is lost — the difference between 500 and 1,500 people might matter a lot for house prices, but when the
   scale runs to 35k, the model treats that difference as noise

##### What the log transform gives us

The log function compresses the upper end and stretches the lower end. After transformation:

- 100 → 4.6
- 1,000 → 6.9
- 10,000 → 9.2
- 35,000 → 10.5

So the gap between 100 and 1,000 (which matters) becomes 2.3 units, while the gap between 10,000 and 35,000 (less
meaningful for house prices) becomes only 1.3 units. The resulting distribution is much closer to bell-shaped, which
most algorithms work better with.

### Step 4: Model training

- Built `ModelTrainer` and `TrainedModel` in `src/model/trainer.py`
- `ModelTrainer` accepts hyperparameters (n_estimators, random_state) and returns a `TrainedModel`
- `TrainedModel` wraps the fitted sklearn model, exposes `predict()` and `feature_importances()`
- **Key concept — parameters vs hyperparameters:** hyperparameters are config you set before training (number of trees, seed); parameters are what the model learns from data (split rules in each tree). You control the former, the algorithm discovers the latter
- **Key concept — Random Forest:** builds many decision trees on random subsets of data, then averages their predictions. Like a panel of experts who each see slightly different evidence — the consensus is more reliable than any individual
- **Key concept — pipeline order:** raw data → split → engineer features → scale → train. Each step feeds the next. Engineering and scaling are applied to both train and test sets, but the scaler is fit only on training data
- **Key takeaway:** training is where the model writes its own implementation by studying examples. The `TrainedModel` object is the artefact — it contains all the learned rules and can make predictions on new data

Right now, the learned rules live in memory inside the TrainedModel object — specifically within the
sklearn.RandomForestRegressor instance stored as self.\_model. That object contains 100 decision trees, each with
thousands of split rules like "if MedInc > 4.5 and Latitude < 35, predict 2.3".

We are not persisting them to disk yet — that's Step 6 (Serialise). That's where we'll use joblib to save the trained
model to a .joblib file in the models/ directory. Think of it like this:

- Right now: the model exists only in the running Python process. Kill the process, lose the model.
- After Step 6: the model is serialised to a binary file on disk — like building a deployable JAR from your compiled
  classes. You can load it later in a completely separate process and call predict() without retraining.

The models/ directory and the .joblib extension in .gitignore are already set up waiting for that step.

Yes, it's deterministic — that's exactly what random_state=42 does.

Despite the name "Random Forest" (it uses randomness to select subsets of data and features for each tree), passing a
fixed random_state seeds the random number generator so you get identical results every run with the same input data.

In Java terms, it's like new Random(42) — same seed, same sequence of "random" choices, same output every time.

If you omitted random_state (or passed None), you'd get a different model each run. That's fine for production but
terrible for debugging and reproducibility, which is why data scientists almost always pin it during development.

The 42 is just convention (a Hitchhiker's Guide reference) — any integer works.

### Step 5: Model evaluation

- Built `ModelEvaluator` and `EvaluationReport` in `src/model/evaluator.py`
- Three metrics: R² (variance explained), MAE (average error), RMSE (penalises large errors)
- `EvaluationReport` also carries residuals (actual - predicted) for diagnostic plots
- **Key concept — overfitting:** training accuracy alone is meaningless. A model can memorise training data and still fail on new data. The train/test gap in metrics reveals how much overfitting is happening
- **Key concept — residual analysis:** residuals should be randomly scattered around zero. Patterns in residuals (fan shapes, clusters) reveal systematic weaknesses — e.g. the $500k cap creates a cluster of under-predictions at the top end
- **Key takeaway:** evaluation is the quality gate. The test set R² is the number that decides whether this model is worth deploying or needs more work
