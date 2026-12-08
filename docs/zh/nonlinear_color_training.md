# 白点条件化非线性彩色曲面

[English](../nonlinear_color_training.md) | **简体中文** · [文档首页](README.md)

优化版提供 `train_color_surfaces`、`ConditionalColorSyncModel` 和 `sync_color_runtime`，运行入口为 [`run_optimized_simulation.py`](../../scripts/run_optimized_simulation.py)。原有 `CCMSyncModel` 与 `sync_runtime` 保留作为矩阵路径。

## 原矩阵路径为何落后

原模型将 M 的第二列固定为 `[0,1,0]ᵀ`，对 G 归一化输入只有六个自由参数。固定光源后，主副摄色度之间是仿射关系，即两个关于 `(r/g,b/g)` 的一次函数。增加白点曲面阶数只改变光源之间的系数变化，无法增加单光源下的颜色非线性。

默认光谱数据中，原联合微调的训练平均角度由 `6.8317°` 降至 `5.1511°`，测试平均角度为 `5.0133°`。训练误差与测试误差接近，结果不能简单归因于验证异常或过拟合。已有矩阵方向、运行求解与指标一致性测试继续通过。

即便原始 RGB 存在完整线性映射，逐色块 G 归一化后的关系通常还含有 G 通道分母，固定中间列的仿射模型也不能完整表达。真实相机光谱差异进一步限制全局颜色映射。

## 优化结构

两张彩色曲面直接学习副摄到主摄的 G 归一化色度：

```text
q = ((r2/g2, b2/g2) - color_center) / color_scale
p = (AWBSync(main_white_point) - white_center) / white_scale
Φ = polynomial(q, color_degree) ⊗ polynomial(p, white_degree)
(r1/g1, b1/g1) = Φ @ coefficients
y = [r1/g1, 1, b1/g1] @ main_awb @ main_ccm
```

色度非线性表达单光源下的曲率，白点交叉项表达颜色映射随光源变化。特征中心与尺度改善高阶基的数值条件；它们只从实际拟合的训练折计算。

这一结构扩展了原矩阵方案的表达能力。它需要逐像素计算，不能仅导出一个 `3×3` CCM。白点更新时可以通过 `effective_coefficients()` 折叠白点维度，运行时只保留两个彩色多项式。多个曲面的平均也合并到同一组系数，不增加多模型运行调用。

## 训练集内部选择

接口仅接受训练白点、配对 RGB 和主摄 AWB/CCM，不接受外部验证色块：

```python
trained = train_color_surfaces(
    main_white_points,
    sub_white_points,
    main_rgb,
    sub_rgb,
    main_ccm,
    main_awb=actual_main_awb,  # 可省略；共享或逐光源矩阵
)
```

默认将训练光源按固定 `selection_seed=2026` 分成三折。每折分别拟合 AWB、特征归一化与彩色模型，再预测未参与该折训练的光源。二维曲面和正则候选固定在代码中：

- `(颜色阶数, 白点阶数)`：`(2,1)、(3,0)、(3,1)、(3,2)、(4,0)、(4,1)、(4,2)、(5,1)`。
- `l2`：`0.001、0.01、0.1`。
- 角度项权重固定为 1，RGB 项权重候选为 `0、0.1、1`。

各候选先做色度最小二乘初始化，再优化每光源平均弧度角度平方、全局归一化 RGB 平方误差与非常数系数 L2。默认对全部残差项提供解析导数。RGB 能量在每次训练开始时固定；权重为零时，固定 G=1 的输出结构仍限制整体尺度。

选型以内部验证平均角度为第一指标，P95 用于打破同值。还评估前三个不同阶数组合的等权平均；只有其内部验证平均角度更低时才采用。最终用全部训练光源重新拟合选中的成员，并合并成一组系数。

默认 `seed=13` 的内部选型为：

| 颜色阶数 | 白点阶数 | L2 | RGB 权重 |
| ---: | ---: | ---: | ---: |
| 5 | 1 | 0.001 | 0.1 |
| 4 | 2 | 0.01 | 1 |
| 4 | 1 | 0.01 | 0.1 |

合并后内部验证平均角度为约 `2.5227°`，测试集平均角度为 `2.5096°`。候选分数、折索引、失败信息与优化停止原因全部写入训练报告。

模型合并后保存 252 个彩色系数，其中 216 个基系数可非零，其余高阶交叉项补零。白点更新时折叠为 42 个有效彩色系数，另有共享 AWB 的 12 个系数。这与三阶基线的参数和运行预算不同。

## 完整运行示例

安装项目后可直接执行：

```python
import json
import numpy as np

from awb_ccm_sync import (
    ConditionalColorSyncModel,
    awb_matrix_from_white_point,
    sync_color_runtime,
    train_color_surfaces,
)
from awb_ccm_sync.spectral_simulation import generate_spectral_dataset

data = generate_spectral_dataset(noise_std=0.0005, seed=13)
trained = train_color_surfaces(
    main_white_points=data.train_main_white_points,
    sub_white_points=data.train_sub_white_points,
    main_rgb=data.train_main_rgb,
    sub_rgb=data.train_sub_rgb,
    main_ccm=data.main_ccm,
)
point = data.validation_main_white_points[0]
output = sync_color_runtime(
    main_white_point=point,
    main_awb=awb_matrix_from_white_point(point),
    main_ccm=data.main_ccm,
    sub_rgb=data.validation_sub_rgb[0],
    awb_model=trained.awb_model,
    color_model=trained.model,
    chunk_size=65536,  # 共享白点时，每块最多处理的像素数。
)
payload = {
    "awb_sync": trained.awb_model.to_dict(),
    "color_sync": trained.model.to_dict(),
    "training": trained.report,
}
encoded = json.dumps(payload, allow_nan=False)
restored = ConditionalColorSyncModel.from_dict(json.loads(encoded)["color_sync"])
sub_point = trained.awb_model.predict(point, clip=True)
np.testing.assert_allclose(
    restored.predict(data.validation_sub_rgb[0], sub_point),
    trained.model.predict(data.validation_sub_rgb[0], sub_point),
)
print(output.shape)  # (24, 3)
```

## 性能与实验选型

默认保留平均角度选型与等权曲面平均。`analytic_jacobian=False` 可复现原数值差分训练路径。报告记录导数类型、优化器评估次数与实际残差调用次数；仅看 SciPy 的 `nfev` 不能统计数值导数的全部探测调用。

共享白点时，`predict(..., chunk_size=65536)` 先折叠白点维度，再按每块最多 65,536 个像素计算彩色基。接口接受图像形状并保持输出形状。输出数组仍随图像大小增长，临时彩色特征内存随块大小增长；逐光源标定批次继续使用向量化计算。`sync_color_runtime` 传递同名参数。

复现完整训练计时与推理内存测量：

```bash
python scripts/profile_color_surfaces.py --repeats 3 --output reports/optimization_profile.json
```

[性能报告](../../reports/optimization_profile.json) 对比相同平均角度选型配置的两种训练路径，以及 921,600 个连续存储 float64 像素的整批与分块推理。计时是当前环境的本地测量；内存为 `tracemalloc` 跟踪的输出及临时数组峰值，不含预分配输入，也不代表进程 RSS。

| 本机测量，重复三次 | 原计算方式 | 优化后 |
| --- | ---: | ---: |
| 完整训练耗时中位数 | 18.600 s | 12.442 s |
| 最终重新拟合的残差调用数 | 1,998 | 18 |
| 921,600 像素推理耗时中位数 | 166.4 ms | 99.5 ms |
| 跟踪的推理数组峰值 | 344.5 MiB | 55.6 MiB |

完整训练耗时降低 33.1%，推理数组峰值降低 83.9%。本次测量中，整批与分块输出完全一致；两种导数路径的平均角度、P95 差异小于 0.00001°。块大小应按目标硬件与工作负载选择，计时改善是当前环境的测量结果。

`selection_policy="balanced"` 是实验选项，按内部均值 + 0.15 × 最差 10% 色块均值 + 0.03 × 最差光源均值选型，筛选阶数加权 L2、测试固定 5° 尺度的四次角度项，并拟合凸组合权重。所有评分均使用训练折。命令行通过 `--selection-policy balanced` 启用。AWB 默认二阶；Python 接口的 `awb_degrees=(2,3,4)` 可启用训练集内部 AWB 选型。

本轮精度实验未设为默认：二阶 AWB 配合 balanced 选型，在已查看的种子 13 验证集上平均约 2.5114°、P95 6.2728°、RGB RMSE 0.08683。P95 略好，但平均角度与 RGB 误差变差，见 [实验报告](../../reports/experimental_balanced.json)。因此本轮交付训练和内存优化，保留原精度配置。

## 结果与边界

| 默认测试集指标 | 原矩阵联合方案 | 三阶多项式 | 优化版 |
| --- | ---: | ---: | ---: |
| 平均角度 | 5.0133° | 2.7452° | **2.5096°** |
| P95 | 10.6219° | **5.6401°** | 6.3343° |
| 最大角度 | 15.5488° | **11.0777°** | 11.3503° |
| 相对 RGB RMSE | 0.16323 | 0.09540 | **0.08575** |

优化版实现了平均角度与 RGB RMSE 的改善，P95 和最大角度尚未超过三阶多项式。种子 7、13、29 的优化版平均角度均低于原表中的其他方案；这不代表所有光源或所有色块都更好。

基线结果保持固定；新增同阶曲面消融保留选中成员的颜色阶数、L2、RGB 权重和平均，只移除白点交叉项。它用于检查改善是否仅来自提高颜色阶数。结果位于 [完整报告](../../reports/method_comparison.json)。

当前实验只保持光源独立，训练与测试共用 ColorChecker 的 24 种反射率。还需验证新材质、目标模组、曝光链路和非线性模块的硬件实现。颜色输入按 G 归一化，接口输出也处在对应色度/颜色域；亮度尺度需要另行对齐。模型导出白点范围，运行时没有静默裁剪彩色色度或白点特征。

## 导出与回归

`ConditionalColorSyncModel.to_dict()` 导出 `model_type="conditional_color_surfaces"`、`version=1`、阶数、系数、特征中心/尺度与白点范围。`from_dict()` 校验形状、有限值、尺度与版本；该格式与原六系数 CCM 模型明确区分。

[`test_color_surfaces.py`](../../tests/test_color_surfaces.py) 检查已知非线性恢复、导出、曝光缩放不变性、运行矩阵顺序、凸组合、完整解析导数与数值差分一致、分块结果与特征批次上界、无效参数及优化失败。跨方案测试检查外部验证色块无法改变训练参数，以及默认配置保持原精度。
