"""
Algorithm 4 - Linear Regression
Predicts the continuous dayOfYear of a phenophase observation from
site cluster, phenophase type, month and observation intensity.

Depends on: 01_kmeans_clustering.py having been run first (reads its
            site -> cluster lookup table).

Run:  python 04_linear_regression.py
"""

import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import StringIndexer, VectorAssembler, Imputer
from pyspark.ml import Pipeline
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator

# ----------------------------------------------------------------------------
# EDIT THESE PATHS FOR YOUR MACHINE
# ----------------------------------------------------------------------------
ANALYTICAL_PARQUET = r"C:\Users\madhu\Downloads\NEON_phenology_analytical"
SITE_CLUSTER_PATH  = r"C:\Users\madhu\Downloads\NEON_ml_outputs\site_cluster_mapping"
MODEL_PATH         = r"C:\Users\madhu\Downloads\NEON_ml_outputs\linreg_model"
SEED = 42
# ----------------------------------------------------------------------------

os.environ["HADOOP_HOME"] = r"C:\hadoop"

spark = (
    SparkSession.builder
    .appName("NEON Phenology - Linear Regression")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .config("spark.sql.shuffle.partitions", "200")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# 1. Load data ------------------------------------------------------------------
phenology = spark.read.parquet(ANALYTICAL_PARQUET).dropDuplicates(["uid"])
site_cluster = spark.read.parquet(SITE_CLUSTER_PATH)

df = (
    phenology
    .join(site_cluster, on="siteID", how="left")
    .filter(F.col("phenophaseName").isNotNull())
    .filter(F.col("month").isNotNull())
    .filter(F.col("dayOfYear").isNotNull())
    .withColumn("cluster", F.col("cluster").cast("double"))
)
print("Rows available for modelling:", df.count())

# 2. Feature engineering ---------------------------------------------------------
phase_indexer = StringIndexer(inputCol="phenophaseName", outputCol="phase_enc",
                               handleInvalid="keep")
imputer = Imputer(inputCols=["intensity_numeric"],
                   outputCols=["intensity_imputed"], strategy="mean")

feature_cols = ["cluster", "phase_enc", "month", "intensity_imputed"]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

prep_pipeline = Pipeline(stages=[phase_indexer, imputer, assembler])
prep_model = prep_pipeline.fit(df)
df_features = prep_model.transform(df).select(
    "features", F.col("dayOfYear").cast("double").alias("label")
)

# 3. Train / test split (no separate folders -> split in memory) ----------------
train, test = df_features.randomSplit([0.75, 0.25], seed=SEED)
print("Train rows:", train.count(), " | Test rows:", test.count())

# 4. Fit linear regression -----------------------------------------------------
linreg = LinearRegression(featuresCol="features", labelCol="label")
model = linreg.fit(train)
pred = model.transform(test)

# 5. Evaluate ----------------------------------------------------------------------
evaluator = RegressionEvaluator(labelCol="label", predictionCol="prediction")
rmse = evaluator.setMetricName("rmse").evaluate(pred)
mae  = evaluator.setMetricName("mae").evaluate(pred)
r2   = evaluator.setMetricName("r2").evaluate(pred)

print("\n--- Linear Regression Results ---")
print("RMSE (days):", round(rmse, 3))
print("MAE  (days):", round(mae, 3))
print("R^2        :", round(r2, 4))

print("\nCoefficients:")
for name, coef in zip(feature_cols, model.coefficients):
    print(f"  {name:20s}: {round(coef, 4)}")
print("Intercept:", round(model.intercept, 4))

# 6. Inspect a few predictions -------------------------------------------------------
print("\nSample predictions (actual vs predicted day-of-year):")
pred.select("label", "prediction").show(10, truncate=False)

# 7. Save model ----------------------------------------------------------------------
model.write().overwrite().save(MODEL_PATH)
print(f"Saved Linear Regression model to: {MODEL_PATH}")

spark.stop()
