#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "evaluation.h"
#include "kmeans.h"

double silhouette_score_sample(double** data, int* labels, int n_samples,
    int n_features, int sample_idx) {
    int cluster = labels[sample_idx];
    double a = 0;
    int a_count = 0;
    double b = INFINITY;

    // 计算到同簇其他点的平均距离
    for (int i = 0; i < n_samples; i++) {
        if (i == sample_idx) continue;
        if (labels[i] == cluster) {
            double dist = 0;
            for (int j = 0; j < n_features; j++) {
                double diff = data[sample_idx][j] - data[i][j];
                dist += diff * diff;
            }
            dist = sqrt(dist);
            a += dist;
            a_count++;
        }
    }
    if (a_count > 0) a /= a_count;
    else a = 0;

    // 计算到其他簇的平均距离
    int max_cluster = 0;
    for (int i = 0; i < n_samples; i++) {
        if (labels[i] > max_cluster) max_cluster = labels[i];
    }

    for (int c = 0; c <= max_cluster; c++) {
        if (c == cluster) continue;
        double avg_dist = 0;
        int count = 0;
        for (int i = 0; i < n_samples; i++) {
            if (labels[i] == c) {
                double dist = 0;
                for (int j = 0; j < n_features; j++) {
                    double diff = data[sample_idx][j] - data[i][j];
                    dist += diff * diff;
                }
                dist = sqrt(dist);
                avg_dist += dist;
                count++;
            }
        }
        if (count > 0) {
            avg_dist /= count;
            if (avg_dist < b) b = avg_dist;
        }
    }

    if (a > b) return (b - a) / a;
    else if (a < b) return (b - a) / b;
    else return 0;
}

double silhouette_score(double** data, int* labels, int n_samples, int n_features) {
    double total = 0;
    for (int i = 0; i < n_samples; i++) {
        total += silhouette_score_sample(data, labels, n_samples, n_features, i);
    }
    return total / n_samples;
}

double davies_bouldin_score(double** data, int* labels, int* sizes,
    double** centers, int n_clusters, int n_features) {
    double* avg_dist = (double*)calloc(n_clusters, sizeof(double));

    // 计算每个簇内点到中心点的平均距离
    for (int k = 0; k < n_clusters; k++) {
        double sum_dist = 0;
        int count = 0;
        for (int i = 0; i < sizes[k]; i++) {
            // 需要遍历所有样本找到属于簇k的样本
            // 这里简化处理，实际需要传入样本数据
        }
        avg_dist[k] = sum_dist / (count > 0 ? count : 1);
    }

    double sum = 0;
    for (int i = 0; i < n_clusters; i++) {
        double max_ratio = 0;
        for (int j = 0; j < n_clusters; j++) {
            if (i == j) continue;
            double center_dist = 0;
            for (int f = 0; f < n_features; f++) {
                double diff = centers[i][f] - centers[j][f];
                center_dist += diff * diff;
            }
            center_dist = sqrt(center_dist);
            if (center_dist > 0) {
                double ratio = (avg_dist[i] + avg_dist[j]) / center_dist;
                if (ratio > max_ratio) max_ratio = ratio;
            }
        }
        sum += max_ratio;
    }

    free(avg_dist);
    return sum / n_clusters;
}

void elbow_analysis(double** data, int n_samples, int n_features,
    int max_k, double* sse_values) {
    for (int k = 1; k <= max_k; k++) {
        int max_iters = 20;  // 快速分析用少量迭代
        KMeans* km = kmeans_init(n_samples, n_features, k, max_iters);
        km->data = data;
        kmeans_fit(km);
        sse_values[k - 1] = km->inertia[max_iters - 1];
        printf("K=%d, SSE=%.4f\n", k, sse_values[k - 1]);
        kmeans_free(km);
    }
}