# 三模态重排，线上得分 0.315

本目录归档实际提交所得 0.315 的 `resuls.zip` 及本地验证报告。压缩包有 1,000 个同名 TXT。SHA-256 为 `e54c1147e88a5c7b47394a06d1e1d4babf3ba72ff78cb1066255d0df4cbdc06e`。

`previous-results.zip` 保存最终重排前的预测，包含此前的类别融合、双轮车与球类补框。最终重排使用深度归一化权重的 1024、1280 推理结果和原基线权重的 1024 推理结果。所选类别、规则及系数记录在 `validation.json`。最终步骤只更新置信度。

在本仓库根目录准备官方测试数据路径 `data/Test1000/{visible,infrared,depth}`，并准备一个含有原版权重的 `baseline-0.256` 本地检出目录。按以下命令生成预测包：

```shell
python experiments/depthnorm-fusion/view-rerank-0.315/rebuild.py . ../baseline-0.256 outputs/view-rerank-0.315
```

重排脚本以已保存的前序预测包为输入。原始数据留在本地。
