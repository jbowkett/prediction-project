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

- Combining columns: AveRooms / AveBedrms could give a "non-bedroom room ratio" — a proxy for house spaciousness that neither column captures alone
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

#### sklearn's fit/transform pattern

sklearn uses fit/transform as a universal interface across all its components — scalers, encoders, dimensionality reducers, even models. That consistency lets you chain arbitrary components into pipelines without caring what each one does internally.

#### Drift and model decay

There are a few flavours of this:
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

#### Where do the learned rules live?

Right now, the learned rules live in memory inside the TrainedModel object — specifically within the
sklearn.RandomForestRegressor instance stored as self.\_model. That object contains 100 decision trees, each with
thousands of split rules like "if MedInc > 4.5 and Latitude < 35, predict 2.3".

We are not persisting them to disk yet — that's Step 6 (Serialise). That's where we'll use joblib to save the trained
model to a .joblib file in the models/ directory. Think of it like this:

- Right now: the model exists only in the running Python process. Kill the process, lose the model.
- After Step 6: the model is serialised to a binary file on disk — like building a deployable JAR from your compiled
  classes. You can load it later in a completely separate process and call predict() without retraining.

The models/ directory and the .joblib extension in .gitignore are already set up waiting for that step.

#### Deterministic training via random_state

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

### Step 6: Model serialisation

- Built `ModelSerialiser` in `src/model/serialiser.py` — saves/loads `TrainedModel` objects using joblib
- The deployment bundle is three files: the trained model, the preprocessor (with its learned scaling statistics), and the feature engineer
- Loaded model produces identical predictions to the original — serialisation is lossless
- `.joblib` files are in `.gitignore` — they're binary artefacts, not source code. In a real project they'd be stored in an artefact registry (S3, MLflow, etc.)
- **Key takeaway:** serialisation is what turns an in-memory experiment into a deployable artefact. Without it, you'd have to retrain from scratch every time you want to make a prediction

#### The deployment bundle — what's essential?

The FeatureEngineer class we built in Step 3 is actually stateless — it just does deterministic column math (divide  
AveRooms by AveBedrms, take log of Population, etc.). It doesn't learn anything from data, so strictly speaking it doesn't
need to be serialised. I saved it as part of the "deployment bundle" for completeness — so that whoever loads the model later has everything they need in one place. But honestly, it's the least important of the three files:

- california_housing_rf.joblib — essential. Contains the 100 trained decision trees.
- preprocessor.joblib — essential. Contains the learned mean/std values from training data, needed to scale new inputs
  identically.
- feature_engineer.joblib — nice-to-have. Just a copy of the stateless class. You could equally just import
  FeatureEngineer from source and instantiate it fresh.

In a real production system, you'd more likely just deploy the source code for the feature engineer alongside the model,
rather than serialising it. I included it here to illustrate that the full inference pipeline has three stages (engineer →
scale → predict), and all three need to be available at prediction time.

#### What different model types store when serialised

Decision trees are specific to Random Forest (and tree-based algorithms like Gradient Boosting, XGBoost, etc.).
Different model types store very different learned structures:

- Linear Regression — stores a vector of coefficients (weights), one per feature, plus a bias term. That's it.
- Neural Networks — stores layers of weight matrices and bias vectors (millions of parameters in large models).
- Support Vector Machines — stores support vectors (a subset of training points that define the decision boundary) and
  their weights.
- K-Nearest Neighbours — stores the entire training dataset (it has no "learning" step — it just looks up the closest
  examples at prediction time).
- Random Forest — stores many decision trees, each with split rules.

So the serialised form varies significantly. What's common across all sklearn models is the interface: they all have fit()
and predict(). But what gets written to disk when you serialise them is entirely different internal structures.

The real distinction between model types isn't how they generate decision trees — it's what mathematical approach they use
to learn the mapping from features to target. Trees partition the feature space into regions. Linear models find a
hyperplane. Neural networks compose layers of nonlinear transformations. Each has different strengths, weaknesses, and
assumptions about the data.

#### Model types overview

That's just a sample — the list is huge. Random Forest is one of many. Broadly, some common categories:

Tree-based models:

- Decision Tree (single tree — Random Forest is many of these)
- Gradient Boosted Trees (XGBoost, LightGBM, CatBoost) — often the best performers on tabular data like ours

Linear models:

- Linear Regression (the simplest — assumes a straight-line relationship)
- Ridge, Lasso, ElasticNet (linear regression with constraints to prevent overfitting)

Support Vector Machines (SVM):

- Find optimal boundaries/surfaces in high-dimensional space

Neural Networks / Deep Learning:

- From simple multi-layer perceptrons to massive architectures (CNNs for images, transformers for text/LLMs)

Nearest Neighbours:

- k-NN — predicts based on the most similar training examples

Bayesian models, Gaussian Processes, ensemble methods... and many more.

For tabular data like ours (rows and columns of structured numbers), gradient boosted trees (XGBoost/LightGBM) and Random
Forests dominate in practice. Deep learning tends to shine more on unstructured data — images, text, audio.

We picked Random Forest because it works well out of the box and doesn't need much tuning. If we wanted to squeeze out
better accuracy, the typical next step would be trying XGBoost or LightGBM — they're the workhorses of competitive ML on
tabular data.

#### Where do teams store model artefacts?

Not in source control — .joblib files are large binaries that don't diff well, which is why we put them in .gitignore.

In practice, teams store model artefacts in dedicated registries or object storage:

- MLflow — the most popular open-source option. It versions models, tracks which code/data/hyperparameters produced them,
  and serves them via an API.
- S3 / GCS / Azure Blob Storage — simple object storage with versioning. Many teams start here.
- Weights & Biases (W&B) — popular in the deep learning world, combines experiment tracking with artefact storage.
- DVC (Data Version Control) — sits on top of git and tracks large files (models, datasets) by storing pointers in git  
  while the actual files live in S3/GCS.
- SageMaker Model Registry, Vertex AI Model Registry — cloud-provider-managed options if you're already on AWS/GCP.  


The general pattern is: git stores the code that produces the model, an artefact registry stores the model itself. The  
registry usually also records metadata — which commit produced it, what the evaluation metrics were, which dataset version
was used — so you can trace any deployed model back to its origins. This traceability is a big part of MLOps.

### Step 7: Inference

- Built `HousingPredictor` in `src/inference/predictor.py` — the production-facing interface
- Loads all three artefacts at construction time, then applies the full pipeline per call: engineer → scale → predict
- The caller passes raw features (8 columns) and gets back price predictions — no knowledge of internals needed
- Supports single-row and batch prediction
- **Key takeaway:** inference is where the ML workflow delivers value. Everything else (exploration, preparation, engineering, training, evaluation, serialisation) was in service of this: raw data in, predictions out
