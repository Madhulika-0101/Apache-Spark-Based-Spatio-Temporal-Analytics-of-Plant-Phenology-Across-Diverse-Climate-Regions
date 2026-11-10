"""
Algorithm 1 - K-Means Clustering
Groups the 47 NEON sites into climate-driven phenology behaviour clusters.

Input : the analytical Parquet dataset produced in Part 1 of the pipeline
         (partitioned by year, siteID -- columns: uid, siteID, plotID,
         individualID, species, date, year, month, dayOfYear, phenophaseName,
         phenophaseStatus, is_active, is_missed, phenophaseIntensity,
         intensity_numeric, phenophaseIntensityDefinition, dataQF)
Output : a site -> cluster lookup table, written to SITE_CLUSTER_PATH.
         Scripts 02, 03 and 04 read this file and join it in as a feature.

Run:  python 01_kmeans_clustering.py
"""

import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

# ----------------------------------------------------------------------------
# EDIT THESE PATHS FOR YOUR MACHINE
# ----------------------------------------------------------------------------
ANALYTICAL_PARQUET = r"C:\Users\madhu\Downloads\NEON_phenology_analytical"
SITE_CLUSTER_PATH   = r"C:\Users\madhu\Downloads\NEON_ml_outputs\site_cluster_mapping"
MODEL_PATH          = r"C:\Users\madhu\Downloads\NEON_ml_outputs\kmeans_model"
K_FINAL = 3
# ----------------------------------------------------------------------------

os.environ["HADOOP_HOME"] = r"C:\hadoop"

spark = (
    SparkSession.builder
    .appName("NEON Phenology - KMeans Clustering")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .config("spark.sql.shuffle.partitions", "200")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# 1. Load the de-duplicated analytical dataset -------------------------------
phenology_raw = spark.read.parquet(ANALYTICAL_PARQUET)
phenology = phenology_raw.dropDuplicates(["uid"])
print("Rows after de-duplication:", phenology.count())

# 2. Build the site-level feature table ---------------------------------------
site_summary = (
    phenology
    .filter(F.col("is_active") == 1)
    .groupBy("siteID")
    .agg(
        F.countDistinct("uid").alias("observations"),
        F.countDistinct("species").alias("species_count"),
        F.countDistinct("individualID").alias("individual_count"),
        F.countDistinct("phenophaseName").alias("phenophase_count"),
        F.avg("dayOfYear").alias("mean_day_of_year"),
        F.avg("intensity_numeric").alias("mean_intensity"),
    )
    .na.fill(0)          # sites with no intensity values get mean_intensity = 0
)
print("Number of sites:", site_summary.count())
site_summary.show(10, truncate=False)

# 3. Assemble + standardize features ------------------------------------------
feature_cols = [
    "observations", "species_count", "individual_count",
    "phenophase_count", "mean_day_of_year", "mean_intensity",
]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")
scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                         withMean=True, withStd=True)

site_assembled = assembler.transform(site_summary)
scaler_model = scaler.fit(site_assembled)
site_vec = scaler_model.transform(site_assembled)

# 4. Choose k via silhouette score ---------------------------------------------
evaluator = ClusteringEvaluator(featuresCol="features", metricName="silhouette")
print("\nk | silhouette score")
for k in range(2, 7):
    km = KMeans(k=k, seed=42, featuresCol="features")
    model = km.fit(site_vec)
    sil = evaluator.evaluate(model.transform(site_vec))
    print(f"{k} | {round(sil, 4)}")

# 5. Fit the final model ---------------------------------------------------------
kmeans_final = KMeans(k=K_FINAL, seed=42, featuresCol="features", predictionCol="cluster")
kmeans_model = kmeans_final.fit(site_vec)
site_clustered = kmeans_model.transform(site_vec)

final_sil = evaluator.evaluate(site_clustered)
print(f"\nFinal silhouette score (k={K_FINAL}):", round(final_sil, 4))

# 6. Inspect cluster profile ------------------------------------------------------
print("\nCluster sizes:")
site_clustered.groupBy("cluster").count().orderBy("cluster").show()

print("Cluster profile (mean of each feature):")
site_clustered.groupBy("cluster").agg(
    *[F.round(F.avg(c), 2).alias(c) for c in feature_cols]
).orderBy("cluster").show(truncate=False)

# 7. Persist the site -> cluster lookup for downstream scripts --------------------
site_cluster_lookup = site_clustered.select("siteID", "cluster")
(
    site_cluster_lookup
    .coalesce(1)
    .write.mode("overwrite")
    .parquet(SITE_CLUSTER_PATH)
)
print(f"\nSaved site->cluster mapping to: {SITE_CLUSTER_PATH}")

# 8. Persist the fitted model (optional, for re-use / scoring new sites) ----------
kmeans_model.write().overwrite().save(MODEL_PATH)
print(f"Saved KMeans model to: {MODEL_PATH}")

spark.stop()
