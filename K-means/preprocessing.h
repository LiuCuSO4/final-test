#pragma once
#ifndef PREPROCESSING_H
#define PREPROCESSING_H

typedef struct {
    double* mean;   // 均值
    double* std;    // 标准差
    int n_features;
} StandardScaler;

// 创建标准化器
StandardScaler* scaler_create(int n_features);

// 计算均值和标准差
void scaler_fit(StandardScaler* scaler, double** data, int n_samples);

// 标准化数据
void scaler_transform(StandardScaler* scaler, double** data, int n_samples);

// 释放标准化器
void scaler_free(StandardScaler* scaler);

// Min-Max归一化（备用）
void minmax_normalize(double** data, int n_samples, int n_features);

#endif