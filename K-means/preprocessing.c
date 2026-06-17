#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "preprocessing.h"

StandardScaler* scaler_create(int n_features) {
    StandardScaler* scaler = (StandardScaler*)malloc(sizeof(StandardScaler));
    scaler->n_features = n_features;
    scaler->mean = (double*)calloc(n_features, sizeof(double));
    scaler->std = (double*)calloc(n_features, sizeof(double));
    return scaler;
}

void scaler_fit(StandardScaler* scaler, double** data, int n_samples) {
    // 计算均值
    for (int j = 0; j < scaler->n_features; j++) {
        double sum = 0;
        for (int i = 0; i < n_samples; i++) {
            sum += data[i][j];
        }
        scaler->mean[j] = sum / n_samples;
    }

    // 计算标准差
    for (int j = 0; j < scaler->n_features; j++) {
        double sum_sq = 0;
        for (int i = 0; i < n_samples; i++) {
            double diff = data[i][j] - scaler->mean[j];
            sum_sq += diff * diff;
        }
        scaler->std[j] = sqrt(sum_sq / n_samples);
        if (scaler->std[j] < 1e-10) scaler->std[j] = 1;  // 避免除零
    }
}

void scaler_transform(StandardScaler* scaler, double** data, int n_samples) {
    for (int i = 0; i < n_samples; i++) {
        for (int j = 0; j < scaler->n_features; j++) {
            data[i][j] = (data[i][j] - scaler->mean[j]) / scaler->std[j];
        }
    }
}

void scaler_free(StandardScaler* scaler) {
    if (scaler) {
        free(scaler->mean);
        free(scaler->std);
        free(scaler);
    }
}

void minmax_normalize(double** data, int n_samples, int n_features) {
    for (int j = 0; j < n_features; j++) {
        double min_val = data[0][j], max_val = data[0][j];
        for (int i = 1; i < n_samples; i++) {
            if (data[i][j] < min_val) min_val = data[i][j];
            if (data[i][j] > max_val) max_val = data[i][j];
        }
        double range = max_val - min_val;
        if (range < 1e-10) range = 1;
        for (int i = 0; i < n_samples; i++) {
            data[i][j] = (data[i][j] - min_val) / range;
        }
    }
}