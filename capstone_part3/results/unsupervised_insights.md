# Unsupervised Learning Results

## Methodology
The 48,187 usable traffic rows were cleaned by retaining rows with a valid traffic volume and imputing missing clustering features with the median. Features were standardized with `StandardScaler` and included hour (plus sine/cosine time encoding), temperature, rainfall, weather severity, and traffic volume.

K-Means was evaluated for K=2 through K=10 using `random_state=42` and `n_init=10`. Each silhouette score is based on a reproducible sample of up to 5,000 rows. Agglomerative clustering used Ward linkage with three clusters on the reproducible 2,000-row position sample. Both methods use the same standardized data and, for comparison, the same sample.

Congestion labels reuse Task 1 thresholds from the training-only quartiles: Low <= 1186; Medium <= 3377; High <= 4939; Severe > 4939 vehicles.

## K-Means model selection
The selected model is **K=3**. It achieved the maximum evaluated silhouette score of **0.3314** among K=2--10. K=3 and K=4 both have the same silhouette value when shown to four decimals (0.3314), but K=3 is retained by the script's index-based maximum selection.

## Three K-Means traffic clusters
- **Cluster 0: Medium congestion** — n=14453; mean traffic 3167.4 vehicles; mean hour 19.9 (evening); temperature 282.7; rainfall 0.80; weather severity 1.15; most common weather Clouds.
- **Cluster 1: Low congestion** — n=13896; mean traffic 893.3 vehicles; mean hour 3.0 (night); temperature 278.8; rainfall 0.15; weather severity 1.23; most common weather Clear.
- **Cluster 2: Severe congestion** — n=19838; mean traffic 4984.3 vehicles; mean hour 11.1 (morning); temperature 281.8; rainfall 0.12; weather severity 1.22; most common weather Clouds.

- **Cluster 0 (Medium):** 14,453 observations centered at 19.9 (evening), with 3,167.4 mean vehicles.
- **Cluster 1 (Low):** 13,896 observations centered at 3.0 (night), with 893.3 mean vehicles.
- **Cluster 2 (Severe):** 19,838 observations centered at 11.1 (morning), with 4,984.3 mean vehicles.

## Three hierarchical (Ward) traffic clusters
The hierarchical profiles describe the 2,000-row reproducible sample:
- **Cluster 0: High congestion** — n=897; mean traffic 3801.2 vehicles; mean hour 18.0 (evening); temperature 281.8; rainfall 0.08; weather severity 1.08.
- **Cluster 1: Low congestion** — n=523; mean traffic 868.4 vehicles; mean hour 2.9 (night); temperature 279.1; rainfall 0.12; weather severity 1.15.
- **Cluster 2: High congestion** — n=580; mean traffic 4704.4 vehicles; mean hour 9.4 (morning); temperature 283.3; rainfall 0.17; weather severity 1.38.

- **Cluster 0 (High):** 897 observations centered at 18.0 (evening), mean traffic 3,801.2.
- **Cluster 1 (Low):** 523 observations centered at 2.9 (night), mean traffic 868.4.
- **Cluster 2 (High):** 580 observations centered at 9.4 (morning), mean traffic 4,704.4.

## Model comparison
- Agglomerative Clustering (Ward): **0.2848**
- K-Means: **0.3334**

K-Means separates the shared sample better: 0.3334 versus 0.2848, a difference of 0.0486. K-Means is the preferred result for this run. Both silhouette values indicate moderate separation rather than strongly distinct natural groups.

## Association rules
The rules below use time of day, weekday/weekend, and weather to describe the quartile-based congestion categories. Each has 1% or greater joint support; associations are descriptive and do not establish causation.
1. When time of day is afternoon and day type is weekend and weather is clouds, congestion was high in 84.3% of matching observations (support 2.0%, lift 3.35).
2. When time of day is afternoon and day type is weekend and weather is clear, congestion was high in 84.3% of matching observations (support 1.2%, lift 3.35).
3. When time of day is afternoon and day type is weekend, congestion was high in 82.7% of matching observations (support 4.7%, lift 3.29).
4. When time of day is night and day type is weekday and weather is mist, congestion was low in 79.1% of matching observations (support 2.7%, lift 3.17).
5. When time of day is night and weather is mist, congestion was low in 76.5% of matching observations (support 3.6%, lift 3.07).

## Generated charts

### K-Means elbow evaluation
![K-Means elbow evaluation](charts/kmeans_elbow.png)

### K-Means silhouette evaluation
![K-Means silhouette evaluation](charts/kmeans_silhouette.png)

### K-Means PCA projection
![K-Means PCA projection](charts/kmeans_pca_clusters.png)

### Hierarchical dendrogram
![Hierarchical dendrogram](charts/hierarchical_dendrogram.png)

### Hierarchical PCA projection
![Hierarchical PCA projection](charts/hierarchical_pca_clusters.png)

## Conclusions
The data form three interpretable traffic regimes: low-volume nighttime traffic, moderate evening traffic, and high-to-severe daytime traffic. The K-Means result is operationally clearer and has the better silhouette score on the common sample. These clusters describe observed combinations of time, weather, and traffic volume; they do not establish causation.
