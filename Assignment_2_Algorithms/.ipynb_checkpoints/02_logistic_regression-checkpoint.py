"""
Algorithm 2 - Logistic Regression
Predicts whether a phenophase observation is ACTIVE (phenophaseStatus == 'yes')
from site cluster, phenophase type, month and observation intensity.

Since there are no pre-made train/val/test folders, the split is done in
memory with DataFrame.randomSplit() directly on the analytical dataset.

Depends on: 01_kmeans_clustering.py having been run first (reads its
            site -> cluster lookup table).

Run:  python 02_logistic_regression.py
"""

import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler, Imputer
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# ----------------------------------------------------------------------------
# EDIT THESE PATHS FOR YOUR MACHINE
# ----------------------------------------------------------------------------
ANALYTICAL_PARQUET = r"C:\Users\madhu\Downloads\NEON_phenology_analytical"
SITE_CLUSTER_PATH  = r"C:\Users\madhu\Downloads\NEON_ml_outputs\site_cluster_mapping"
MODEL_PATH         = r"C:\Users\madhu\Downloads\NEON_ml_outputs\logreg_model"
SEED = 42
# ----------------------------------------------------------------------------

os.environ["HADOOP_HOME"] = r"C:\hadoop"

spark = (
    SparkSession.builder
    .appName("NEON Phenology - Logistic Regression")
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
    .withColumn("cluster", F.col("cluster").cast("double"))
)
print("Rows available for modelling:", df.count())

# 2. Feature engineering ---------------------------------------------------------
phase_indexer = StringIndexer(inputCol="phenophaseName", outputCol="phase_enc",
                               handleInvalid="keep")

imputer = Imputer(inputCols=["intensity_numeric"],
                   outputCols=["intensity_imputed"], strategy="mean")

feature_cols = ["cluster", "phase_enc", "month", "intensity_imputed"]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                         withMean=True, withStd=True)

prep_pipeline = Pipeline(stages=[phase_indexer, imputer, assembler, scaler])
prep_model = prep_pipeline.fit(df)
df_features = prep_model.transform(df).select("features", "is_active")

# 3. Train / test split (no separate folders -> split in memory) ----------------
train, test = df_features.randomSplit([0.75, 0.25], seed=SEED)
print("Train rows:", train.count(), " | Test rows:", test.count())

# 4. Fit logistic regression -----------------------------------------------------
logreg = LogisticRegression(featuresCol="features", labelCol="is_active", maxIter=100)
model = logreg.fit(train)
pred = model.transform(test)

# 5. Evaluate ----------------------------------------------------------------------
evaluator = MulticlassClassificationEvaluator(labelCol="is_active", predictionCol="prediction")
accuracy  = evaluator.setMetricName("accuracy").evaluate(pred)
precision = evaluator.setMetricName("weightedPrecision").evaluate(pred)
recall    = evaluator.setMetricName("weightedRecall").evaluate(pred)
f1        = evaluator.setMetricName("f1").evaluate(pred)

print("\n--- Logistic Regression Results ---")
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 score :", round(f1, 4))

print("\nCoefficients:")
for name, coef in zip(feature_cols, model.coefficients):
    print(f"  {name:20s}: {round(coef, 4)}")
print("Intercept:", round(model.intercept, 4))

# 6. Confusion matrix ---------------------------------------------------------------
print("\nConfusion matrix (rows = actual, cols = predicted):")
pred.groupBy("is_active").pivot("prediction").count().orderBy("is_active").show()

# 7. Save model ----------------------------------------------------------------------
model.write().overwrite().save(MODEL_PATH)
print(f"Saved Logistic Regression model to: {MODEL_PATH}")

spark.stop()
