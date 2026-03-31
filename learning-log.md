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
