#pragma once
#ifndef EVALUATION_H
#define EVALUATION_H

// 计算轮廓系数（单个样本）
double silhouette_score_sample(double** data, int* labels, int n_samples,
    int n_features, int sample_idx);

// 计算平均轮廓系数
double silhouette_score(double** data, int* labels, int n_samples, int n_features);

// 计算类内距离和类间距离比
double davies_bouldin_score(double** data, int* labels, int* sizes,
    double** centers, int n_clusters, int n_features);

// 肘部法则：计算不同K值的SSE
void elbow_analysis(double** data, int n_samples, int n_features,
    int max_k, double* sse_values);

#endif