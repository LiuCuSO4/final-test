#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "kmeans.h"

KMeans* kmeans_init(int n_samples, int n_features, int n_clusters, int max_iters) {
    KMeans* km = (KMeans*)malloc(sizeof(KMeans));
    km->n_samples = n_samples;
    km->n_features = n_features;
    km->n_clusters = n_clusters;
    km->max_iters = max_iters;

    // 分配内存
    km->data = NULL;  // 外部传入
    km->centers = (double**)malloc(n_clusters * sizeof(double*));
    for (int i = 0; i < n_clusters; i++) {
        km->centers[i] = (double*)calloc(n_features, sizeof(double));
    }
    km->labels = (int*)malloc(n_samples * sizeof(int));
    km->inertia = (double*)malloc(max_iters * sizeof(double));

    return km;
}

void kmeans_init_centers_random(KMeans* km) {
    srand((unsigned int)time(NULL));
    // 随机选择n_clusters个不同样本作为初始中心
    int* used = (int*)calloc(km->n_samples, sizeof(int));
    int selected = 0;

    while (selected < km->n_clusters) {
        int idx = rand() % km->n_samples;
        if (!used[idx]) {
            used[idx] = 1;
            for (int j = 0; j < km->n_features; j++) {
                km->centers[selected][j] = km->data[idx][j];
            }
            selected++;
        }
    }
    free(used);
}

void kmeans_assign_labels(KMeans* km) {
    for (int i = 0; i < km->n_samples; i++) {
        double min_dist = INFINITY;
        int best_cluster = 0;

        for (int k = 0; k < km->n_clusters; k++) {
            double dist = 0;
            for (int j = 0; j < km->n_features; j++) {
                double diff = km->data[i][j] - km->centers[k][j];
                dist += diff * diff;
            }
            if (dist < min_dist) {
                min_dist = dist;
                best_cluster = k;
            }
        }
        km->labels[i] = best_cluster;
    }
}

void kmeans_update_centers(KMeans* km) {
    // 重置中心点
    int* counts = (int*)calloc(km->n_clusters, sizeof(int));
    for (int k = 0; k < km->n_clusters; k++) {
        for (int j = 0; j < km->n_features; j++) {
            km->centers[k][j] = 0;
        }
    }

    // 累加每个簇的样本
    for (int i = 0; i < km->n_samples; i++) {
        int k = km->labels[i];
        counts[k]++;
        for (int j = 0; j < km->n_features; j++) {
            km->centers[k][j] += km->data[i][j];
        }
    }

    // 计算平均值
    for (int k = 0; k < km->n_clusters; k++) {
        if (counts[k] > 0) {
            for (int j = 0; j < km->n_features; j++) {
                km->centers[k][j] /= counts[k];
            }
        }
    }
    free(counts);
}

double kmeans_compute_inertia(KMeans* km) {
    double inertia = 0;
    for (int i = 0; i < km->n_samples; i++) {
        int k = km->labels[i];
        double dist = 0;
        for (int j = 0; j < km->n_features; j++) {
            double diff = km->data[i][j] - km->centers[k][j];
            dist += diff * diff;
        }
        inertia += dist;
    }
    return inertia;
}

void kmeans_fit(KMeans* km) {
    kmeans_init_centers_random(km);

    for (int iter = 0; iter < km->max_iters; iter++) {
        // 保存旧中心点用于收敛判断
        double** old_centers = (double**)malloc(km->n_clusters * sizeof(double*));
        for (int k = 0; k < km->n_clusters; k++) {
            old_centers[k] = (double*)malloc(km->n_features * sizeof(double));
            memcpy(old_centers[k], km->centers[k], km->n_features * sizeof(double));
        }

        // 分配标签
        kmeans_assign_labels(km);

        // 更新中心点
        kmeans_update_centers(km);

        // 计算惯量
        km->inertia[iter] = kmeans_compute_inertia(km);

        // 检查收敛（中心点变化小于阈值）
        double max_change = 0;
        for (int k = 0; k < km->n_clusters; k++) {
            double change = 0;
            for (int j = 0; j < km->n_features; j++) {
                double diff = old_centers[k][j] - km->centers[k][j];
                change += diff * diff;
            }
            if (change > max_change) max_change = change;
        }

        // 释放旧中心点
        for (int k = 0; k < km->n_clusters; k++) {
            free(old_centers[k]);
        }
        free(old_centers);

        if (max_change < 1e-6) {
            printf("收敛于第 %d 次迭代\n", iter + 1);
            break;
        }

        if ((iter + 1) % 10 == 0) {
            printf("迭代 %d, 惯量: %.4f\n", iter + 1, km->inertia[iter]);
        }
    }
}

int kmeans_predict(KMeans* km, double* sample) {
    int best_cluster = 0;
    double min_dist = INFINITY;

    for (int k = 0; k < km->n_clusters; k++) {
        double dist = 0;
        for (int j = 0; j < km->n_features; j++) {
            double diff = sample[j] - km->centers[k][j];
            dist += diff * diff;
        }
        if (dist < min_dist) {
            min_dist = dist;
            best_cluster = k;
        }
    }
    return best_cluster;
}

void kmeans_free(KMeans* km) {
    if (km) {
        for (int i = 0; i < km->n_clusters; i++) {
            free(km->centers[i]);
        }
        free(km->centers);
        free(km->labels);
        free(km->inertia);
        free(km);
    }
}