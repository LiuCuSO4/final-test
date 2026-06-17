#pragma once
#ifndef KMEANS_H
#define KMEANS_H

typedef struct {
    int n_samples;      // 样本数
    int n_features;     // 特征数
    int n_clusters;     // 聚类数（K值）
    int max_iters;      // 最大迭代次数
    double** data;      // 数据矩阵 [n_samples][n_features]
    double** centers;   // 聚类中心 [n_clusters][n_features]
    int* labels;        // 每个样本的簇标签
    double* inertia;    // 每次迭代的惯量（误差平方和）
} KMeans;

// 初始化KMeans对象
KMeans* kmeans_init(int n_samples, int n_features, int n_clusters, int max_iters);

// 随机初始化聚类中心
void kmeans_init_centers_random(KMeans* km);

// 分配每个样本到最近的簇
void kmeans_assign_labels(KMeans* km);

// 更新聚类中心
void kmeans_update_centers(KMeans* km);

// 计算当前惯量（SSE）
double kmeans_compute_inertia(KMeans* km);

// 训练主函数
void kmeans_fit(KMeans* km);

// 预测新样本的簇标签
int kmeans_predict(KMeans* km, double* sample);

// 释放内存
void kmeans_free(KMeans* km);

#endif