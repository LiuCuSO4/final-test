#pragma once
#ifndef REPORT_H
#define REPORT_H

#include "kmeans.h"

typedef struct {
    int cluster_id;
    int size;           // 簇大小
    double percentage;  // 占比
    double* center;     // 中心点特征值
    char* health_label; // 健康标签
} ClusterInfo;

// 生成健康标签（基于中心点特征）
char* generate_health_label(double* center, int n_features, char** feature_names);

// 生成完整报告
void generate_report(KMeans* km, double** data, int n_samples,
    int n_features, char** feature_names, const char* output_dir);

// 打印簇统计信息
void print_cluster_stats(ClusterInfo* clusters, int n_clusters, int n_features);

#endif