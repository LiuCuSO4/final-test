#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "report.h"
#include "kmeans.h"

char* generate_health_label(double* center, int n_features, char** feature_names) {
    // 这是一个简化的标签生成函数
    // 实际应用中可以根据具体特征值组合生成更有意义的标签
    char* label = (char*)malloc(100 * sizeof(char));

    // 假设特征顺序: 年龄、BMI、收缩压、舒张压、血糖、血脂、运动、睡眠
    // 这里根据标准化后的中心点值（均值0，标准差1）判断
    if (n_features >= 2) {
        double bmi = center[1];
        double bp = n_features >= 3 ? center[2] : 0;

        if (bmi > 0.8 && bp > 0.5) {
            sprintf(label, "代谢高风险型（肥胖+血压偏高）");
        }
        else if (bmi > 0.8) {
            sprintf(label, "肥胖风险型");
        }
        else if (bp > 0.8) {
            sprintf(label, "高血压风险型");
        }
        else if (n_features >= 5 && center[4] > 0.6) {
            sprintf(label, "血糖异常风险型");
        }
        else if (n_features >= 7 && center[6] < -0.5) {
            sprintf(label, "运动不足型");
        }
        else if (n_features >= 8 && center[7] < -0.5) {
            sprintf(label, "睡眠不足型");
        }
        else if (bmi < -0.5 && bp < -0.3) {
            sprintf(label, "健康优质型");
        }
        else {
            sprintf(label, "一般健康型");
        }
    }
    else {
        sprintf(label, "待分析型");
    }

    return label;
}

void generate_report(KMeans* km, double** data, int n_samples,
    int n_features, char** feature_names, const char* output_dir) {
    char filename[256];
    sprintf(filename, "%s/health_report.txt", output_dir);

    FILE* report = fopen(filename, "w");
    if (!report) {
        printf("无法创建报告文件\n");
        return;
    }

    fprintf(report, "========================================\n");
    fprintf(report, "    体检人群健康画像聚类分析报告\n");
    fprintf(report, "========================================\n\n");

    fprintf(report, "【基本信息】\n");
    fprintf(report, "总样本数: %d\n", n_samples);
    fprintf(report, "分析特征数: %d\n", n_features);
    fprintf(report, "聚类数量(K值): %d\n", km->n_clusters);
    fprintf(report, "最终惯量(SSE): %.4f\n\n", km->inertia[km->max_iters - 1]);

    // 统计各簇信息
    int* cluster_sizes = (int*)calloc(km->n_clusters, sizeof(int));
    for (int i = 0; i < n_samples; i++) {
        cluster_sizes[km->labels[i]]++;
    }

    fprintf(report, "【人群分群结果】\n");
    for (int k = 0; k < km->n_clusters; k++) {
        fprintf(report, "\n--- 群组 %d ---\n", k + 1);
        fprintf(report, "人数: %d (占比 %.1f%%)\n", cluster_sizes[k],
            100.0 * cluster_sizes[k] / n_samples);

        // 生成健康标签
        char* label = generate_health_label(km->centers[k], n_features, feature_names);
        fprintf(report, "健康标签: %s\n", label);
        free(label);

        fprintf(report, "特征中心值:\n");
        for (int j = 0; j < n_features && j < 10; j++) {
            fprintf(report, "  %s: %.4f\n", feature_names[j], km->centers[k][j]);
        }
    }

    fprintf(report, "\n【健康建议】\n");
    for (int k = 0; k < km->n_clusters; k++) {
        fprintf(report, "\n群组 %d 建议:\n", k + 1);
        if (cluster_sizes[k] > 0) {
            // 根据中心点特征给出建议
            if (km->centers[k][1] > 0.5) {
                fprintf(report, "  - BMI偏高，建议控制饮食、增加运动\n");
            }
            if (km->centers[k][2] > 0.5) {
                fprintf(report, "  - 血压偏高，建议低盐饮食、定期监测\n");
            }
            if (km->n_features >= 5 && km->centers[k][4] > 0.4) {
                fprintf(report, "  - 血糖偏高，建议控制糖分摄入\n");
            }
            if (km->n_features >= 7 && km->centers[k][6] < -0.3) {
                fprintf(report, "  - 运动不足，建议每周至少150分钟中等强度运动\n");
            }
            if (km->n_features >= 8 && km->centers[k][7] < -0.3) {
                fprintf(report, "  - 睡眠不足，建议保持7-8小时规律睡眠\n");
            }
        }
    }

    fprintf(report, "\n========================================\n");
    fprintf(report, "报告生成时间: %s\n", __DATE__ " " __TIME__);
    fprintf(report, "========================================\n");

    fclose(report);
    free(cluster_sizes);
    printf("健康报告已保存到: %s\n", filename);
}

void print_cluster_stats(ClusterInfo* clusters, int n_clusters, int n_features) {
    printf("\n===== 聚类统计 =====\n");
    for (int k = 0; k < n_clusters; k++) {
        printf("簇 %d: 人数=%d (%.1f%%) 标签=%s\n",
            clusters[k].cluster_id,
            clusters[k].size,
            clusters[k].percentage,
            clusters[k].health_label);
    }
}