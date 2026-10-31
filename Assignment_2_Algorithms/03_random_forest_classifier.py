"""
Algorithm 3 - Random Forest Classifier
Predicts the full 3-class phenophaseStatus label (yes / no / missed) from
site cluster, phenophase type, month and observation intensity.

Depends on: 01_kmeans_clustering.py having been run first (reads its
            site -> cluster lookup table).

Run:  python 03_random_forest_classifier.py
"""

import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import StringIndexer, VectorAssembler, Imputer
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.mllib.evaluation import MulticlassMetrics

# ----------------------------------------------------------------------------
# EDIT THESE PATHS FOR YOUR MACHINE
# ----------------------------------------------------------------------------
ANALYTICAL_PARQUET = r"C:\Users\madhu\Downloads\NEON_phenology_analytical"
SITE_CLUSTER_PATH  = r"C:\Users\madhu\Downloads\NEON_ml_outputs\site_cluster_mapping"
MODEL_PATH         = r"C:\Users\madhu\Downloads\NEON_ml_outputs\rf_model"
SEED = 42
NUM_TREES = 150
MAX_DEPTH = 8
# ----------------------------------------------------------------------------

os.environ["HADOOP_HOME"] = r"C:\hadoop"

spark = (
    SparkSession.builder
    .appName("NEON Phenology - Random Forest Classifier")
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
    .filter(F.col("phenophaseStatus").isNotNull())
    .filter(F.col("month").isNotNull())
    .withColumn("cluster", F.col("cluster").cast("double"))
)
print("Rows available for modelling:", df.count())
print("Class balance (phenophaseStatus):")
df.groupBy("phenophaseStatus").count().orderBy(F.desc("count")).show()

# 2. Feature engineering ---------------------------------------------------------
phase_indexer  = StringIndexer(inputCol="phenophaseName", outputCol="phase_enc",
                                handleInvalid="keep")
status_indexer = StringIndexer(inputCol="phenophaseStatus", outputCol="status_enc",
                                handleInvalid="keep")
imputer = Imputer(inputCols=["intensity_numeric"],
                   outputCols=["intensity_imputed"], strategy="mean")

feature_cols = ["cluster", "phase_enc", "month", "intensity_imputed"]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

prep_pipeline = Pipeline(stages=[phase_indexer, status_indexer, imputer, assembler])
prep_model = prep_pipeline.fit(df)
df_features = prep_model.transform(df).select("features", "status_enc")

status_labels = prep_model.stages[1].labels   # index -> original class name
print("Class label order:", list(enumerate(status_labels)))

# 3. Train / test split (no separate folders -> split in memory) ----------------
train, test = df_features.randomSplit([0.75, 0.25], seed=SEED)
print("Train rows:", train.count(), " | Test rows:", test.count())

# 4. Fit Random Forest -----------------------------------------------------------
rf = RandomForestClassifier(
    featuresCol="features", labelCol="status_enc",
    numTrees=NUM_TREES, maxDepth=MAX_DEPTH, seed=SEED,
)
rf_model = rf.fit(train)
pred = rf_model.transform(test)

# 5. Evaluate ------------------------------------------------------------------------
evaluator = MulticlassClassificationEvaluator(labelCol="status_enc", predictionCol="prediction")
accuracy      = evaluator.setMetricName("accuracy").evaluate(pred)
f1_weighted   = evaluator.setMetricName("f1").evaluate(pred)          # class-frequency weighted

# macro-F1 (unweighted mean of per-class F1) via pyspark.mllib MulticlassMetrics
pred_labels_rdd = pred.select("prediction", "status_enc").rdd.map(lambda r: (float(r[0]), float(r[1])))
metrics = MulticlassMetrics(pred_labels_rdd)
labels = sorted(df_features.select("status_enc").distinct().rdd.map(lambda r: r[0]).collect())
f1_per_class = [metrics.fMeasure(label) for label in labels]
f1_macro = sum(f1_per_class) / len(f1_per_class)

print("\n--- Random Forest Classifier Results ---")
print("Accuracy          :", round(accuracy, 4))
print("F1 (weighted)     :", round(f1_weighted, 4))
print("F1 (macro)        :", round(f1_macro, 4))
for label, f1c in zip(labels, f1_per_class):
    class_name = status_labels[int(label)]
    print(f"  F1 for class '{class_name}': {round(f1c, 4)}")

# 6. Feature importances ---------------------------------------------------------------
print("\nFeature importances:")
for name, imp in sorted(zip(feature_cols, rf_model.featureImportances.toArray()),
                         key=lambda x: -x[1]):
    print(f"  {name:20s}: {round(imp, 4)}")

# 7. Confusion matrix -------------------------------------------------------------------
print("\nConfusion matrix (rows = actual status_enc, cols = predicted status_enc):")
pred.groupBy("status_enc").pivot("prediction").count().orderBy("status_enc").show()
print("Label mapping:", list(enumerate(status_labels)))

# 8. Save model --------------------------------------------------------------------------
rf_model.write().overwrite().save(MODEL_PATH)
print(f"Saved Random Forest model to: {MODEL_PATH}")

spark.stop()
