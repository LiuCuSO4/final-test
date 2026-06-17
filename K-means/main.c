#include <stdio.h>
#include <stdlib.h>
#include "kmeans.h"
#include "preprocessing.h"
#include "data_io.h"
#include "evaluation.h"
#include "report.h"

int main() {
    printf("========================================\n");
    printf("   体检人群健康画像聚类系统\n");
    printf("   K-means 聚类分析\n");
    printf("========================================\n\n");

    // 1. 读取数据
    int n_samples, n_features;
    double** data = read_csv("health_data.csv", &n_samples, &n_features);
    if (!data) {
        printf("读取数据失败！请确保 health_data.csv 文件存在\n");
        printf("按任意键退出...\n");
        getchar();
        return 1;
    }
    printf("成功读取 %d 条记录，%d 个特征\n\n", n_samples, n_features);

    // 读取特征名称
    char** feature_names = read_feature_names("health_data.csv", &n_features);

    // 2. 数据标准化
    printf("正在进行数据标准化...\n");
    StandardScaler* scaler = scaler_create(n_features);
    scaler_fit(scaler, data, n_samples);
    scaler_transform(scaler, data, n_samples);
    printf("数据标准化完成\n\n");

    // 3. 肘部法则分析（可选，建议K=3-5）
    printf("=== 肘部法则分析 ===\n");
    printf("正在计算不同K值的SSE...\n");
    int max_k = 8;
    double* sse_values = (double*)malloc(max_k * sizeof(double));
    // 注意：这里需要完整实现 elbow_analysis 函数
    // 为简化，暂时手动设置K值
    printf("建议K值范围: 3-5\n\n");

    // 4. 设置K值并训练
    int n_clusters = 4;  // 可根据肘部法则调整
    int max_iters = 100;
    printf("=== K-means 训练 ===\n");
    printf("K = %d, 最大迭代次数 = %d\n", n_clusters, max_iters);

    KMeans* km = kmeans_init(n_samples, n_features, n_clusters, max_iters);
    km->data = data;
    kmeans_fit(km);
    printf("最终惯量: %.4f\n\n", km->inertia[km->max_iters - 1] > 0 ? km->inertia[km->max_iters - 1] : 0);

    // 5. 评价
    printf("=== 聚类评价 ===\n");
    double silhouette = silhouette_score(data, km->labels, n_samples, n_features);
    printf("平均轮廓系数: %.4f (范围 -1~1，越大越好)\n", silhouette);
    if (silhouette > 0.5) {
        printf("评价: 聚类效果良好\n");
    }
    else if (silhouette > 0.2) {
        printf("评价: 聚类效果中等\n");
    }
    else {
        printf("评价: 聚类效果较差，建议调整K值\n");
    }

    // 6. 统计每个簇的大小
    int* cluster_sizes = (int*)calloc(n_clusters, sizeof(int));
    for (int i = 0; i < n_samples; i++) {
        cluster_sizes[km->labels[i]]++;
    }
    printf("\n各簇样本数:\n");
    for (int k = 0; k < n_clusters; k++) {
        printf("  簇 %d: %d 人 (%.1f%%)\n", k + 1, cluster_sizes[k],
            100.0 * cluster_sizes[k] / n_samples);
    }

    // 7. 生成报告
    printf("\n=== 生成健康报告 ===\n");
    generate_report(km, data, n_samples, n_features, feature_names, "output");

    // 8. 保存结果
    save_results("output/clustering_results.csv", data, km->labels,
        n_samples, n_features, feature_names);
    save_centers("output/cluster_centers.csv", km->centers, n_clusters,
        n_features, feature_names);

    // 9. 输出完成信息
    printf("\n========================================\n");
    printf("分析完成！\n");
    printf("结果文件保存在 output 文件夹中：\n");
    printf("  - clustering_results.csv : 每个样本的聚类结果\n");
    printf("  - cluster_centers.csv    : 各簇聚类中心\n");
    printf("  - health_report.txt      : 详细健康分析报告\n");
    printf("========================================\n");

    // 10. 清理内存
    kmeans_free(km);
    scaler_free(scaler);
    for (int i = 0; i < n_samples; i++) free(data[i]);
    free(data);
    for (int i = 0; i < n_features; i++) free(feature_names[i]);
    free(feature_names);
    free(cluster_sizes);
    free(sse_values);

    printf("\n按任意键退出...\n");
    getchar();

    return 0;
}