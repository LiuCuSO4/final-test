#pragma once
#ifndef DATA_IO_H
#define DATA_IO_H

// 从CSV读取数据
// 返回: 数据矩阵，通过参数返回行数和列数
double** read_csv(const char* filename, int* n_samples, int* n_features);

// 读取特征名称（CSV第一行）
char** read_feature_names(const char* filename, int* n_features);

// 保存聚类结果
void save_results(const char* filename, double** data, int* labels,
    int n_samples, int n_features, char** feature_names);

// 保存聚类中心
void save_centers(const char* filename, double** centers, int n_clusters,
    int n_features, char** feature_names);

#endif