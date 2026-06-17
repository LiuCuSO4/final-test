#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "data_io.h"

double** read_csv(const char* filename, int* n_samples, int* n_features) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("无法打开文件: %s\n", filename);
        return NULL;
    }

    char line[1024];
    int row = 0;
    int col = 0;

    // 先统计行数和列数
    *n_samples = 0;
    *n_features = 0;

    while (fgets(line, sizeof(line), file)) {
        if (row == 0) {
            // 统计第一行的列数
            char* token = strtok(line, ",");
            while (token) {
                (*n_features)++;
                token = strtok(NULL, ",");
            }
        }
        row++;
    }
    *n_samples = row - 1;  // 减去表头行

    rewind(file);

    // 分配内存
    double** data = (double**)malloc((*n_samples) * sizeof(double*));
    for (int i = 0; i < *n_samples; i++) {
        data[i] = (double*)malloc((*n_features) * sizeof(double));
    }

    // 跳过表头
    fgets(line, sizeof(line), file);

    // 读取数据
    int i = 0;
    while (fgets(line, sizeof(line), file) && i < *n_samples) {
        char* token = strtok(line, ",");
        int j = 0;
        while (token && j < *n_features) {
            data[i][j] = atof(token);
            token = strtok(NULL, ",");
            j++;
        }
        i++;
    }

    fclose(file);
    return data;
}

char** read_feature_names(const char* filename, int* n_features) {
    FILE* file = fopen(filename, "r");
    if (!file) {
        printf("无法打开文件: %s\n", filename);
        return NULL;
    }

    char line[1024];
    if (!fgets(line, sizeof(line), file)) {
        fclose(file);
        return NULL;
    }

    // 统计列数
    *n_features = 0;
    char* token = strtok(line, ",");
    while (token) {
        (*n_features)++;
        token = strtok(NULL, ",");
    }

    // 分配内存并复制特征名
    char** feature_names = (char**)malloc((*n_features) * sizeof(char*));
    rewind(file);
    fgets(line, sizeof(line), file);

    int j = 0;
    token = strtok(line, ",");
    while (token && j < *n_features) {
        feature_names[j] = (char*)malloc((strlen(token) + 1) * sizeof(char));
        strcpy(feature_names[j], token);
        j++;
        token = strtok(NULL, ",");
    }

    fclose(file);
    return feature_names;
}

void save_results(const char* filename, double** data, int* labels,
    int n_samples, int n_features, char** feature_names) {
    FILE* file = fopen(filename, "w");
    if (!file) {
        printf("无法保存文件: %s\n", filename);
        return;
    }

    // 写入表头
    for (int j = 0; j < n_features; j++) {
        fprintf(file, "%s,", feature_names[j]);
    }
    fprintf(file, "cluster_label\n");

    // 写入数据
    for (int i = 0; i < n_samples; i++) {
        for (int j = 0; j < n_features; j++) {
            fprintf(file, "%.2f,", data[i][j]);
        }
        fprintf(file, "%d\n", labels[i]);
    }

    fclose(file);
    printf("结果已保存到: %s\n", filename);
}

void save_centers(const char* filename, double** centers, int n_clusters,
    int n_features, char** feature_names) {
    FILE* file = fopen(filename, "w");
    if (!file) {
        printf("无法保存文件: %s\n", filename);
        return;
    }

    // 写入表头
    fprintf(file, "cluster_id,");
    for (int j = 0; j < n_features; j++) {
        fprintf(file, "%s", feature_names[j]);
        if (j < n_features - 1) fprintf(file, ",");
    }
    fprintf(file, "\n");

    // 写入聚类中心
    for (int k = 0; k < n_clusters; k++) {
        fprintf(file, "%d,", k + 1);
        for (int j = 0; j < n_features; j++) {
            fprintf(file, "%.4f", centers[k][j]);
            if (j < n_features - 1) fprintf(file, ",");
        }
        fprintf(file, "\n");
    }

    fclose(file);
    printf("聚类中心已保存到: %s\n", filename);
}