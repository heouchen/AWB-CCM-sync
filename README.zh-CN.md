# AWB · CCM Sync

[English](README.md) | **简体中文**

**面向多摄成像的白平衡与颜色一致性参考实现。**

**验证集平均角度 2.5096° · 比固定 `3 × 3` 矩阵降低 49.0% · 比三阶多项式降低 8.6%。**

[精度对比](#验证结果) · [快速开始](#快速开始) · [技术文档](docs/zh/README.md)

## 验证结果

公开光谱仿真：**51 个训练光源 · 8 个独立验证光源 · 24 个色块**。共用 AWB，线性 RGB 按 G 归一化，`seed=13`，噪声标准差 `0.0005`；数值越低越好。

| 方案 | 平均角度 ↓ | 角度 P95 ↓ | 相对 RGB RMSE ↓ |
| --- | ---: | ---: | ---: |
| **本项目：白点条件化非线性彩色曲面** | **2.5096°** | 6.3343° | **0.08575** |
| 直接三阶色度多项式 | 2.7452° | **5.6401°** | 0.09540 |
| 直接二阶色度多项式 | 3.1740° | 6.3757° | 0.10819 |
| 根多项式 RPCC | 3.2744° | 6.4610° | 0.11753 |
| 固定 `3 × 3` 矩阵，9 参数 | 4.9187° | 11.6504° | 0.18737 |
| 白点条件化矩阵，联合损失 | 5.0133° | 10.6219° | 0.16323 |
| 分光源矩阵 + 白点插值 | 6.9282° | 20.6140° | 0.17288 |

本方案在该对比中具有最低的平均角度和 RGB RMSE。相比三阶基线，平均角度降低 **8.6%**，RGB RMSE 降低 **10.1%**；三阶基线的 P95 更低。相比白点条件化矩阵路径，平均角度降低 **49.9%**。

结果验证同一组 ColorChecker 反射率在新光源下的泛化，来自仿真而非目标量产模组实测。基线参数固定，非线性方案在训练集内部选择阶数、正则和 RGB 权重；各方案参数预算不同。

[完整对照与协议](docs/zh/method_comparison.md) · [JSON 报告](reports/method_comparison.json) · [种子 7](reports/method_comparison_seed7.json) · [种子 29](reports/method_comparison_seed29.json)

## 运行路径

![跨摄像头颜色同步](assets/readme-banner.svg)

以主摄当前 AWB 和 CCM 为目标，对齐副摄颜色，提供标定、离线训练和可复现评估：

- **矩阵同步：** 根据白点生成 `3 × 3` 映射，支持范围裁剪、条件数检查和 CCM 回退。
- **非线性颜色同步：** 两张白点条件化彩色曲面，使用解析梯度训练，按固定大小像素块推理，需要逐像素处理模块。

默认保留原选型和精度。本机三次测量中，完整训练耗时降低 **33.1%**；在 921,600 像素、`chunk_size=65536` 下，推理数组峰值降低 **83.9%**。详见 [测量结果与复现](docs/zh/nonlinear_color_training.md#性能与实验选型)。

## 快速开始

需要 **Python 3.10+**，在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

# 复现精度对比，默认输出英文。
awb-ccm-compare --format table --output reports/method_comparison.json

# 验证矩阵路径并运行回归测试。
awb-ccm-spectral --ccm-loss hybrid
python -m pytest -q
```

Windows 使用 `.venv\Scripts\Activate.ps1` 激活。仍可通过 `python scripts/compare_methods.py` 等仓库脚本运行。

## 技术文档

| 文档 | 内容 |
| --- | --- |
| [系统设计](docs/zh/algorithm_details.md) | 数据域、矩阵方向、运行路径与集成。 |
| [非线性曲面训练](docs/zh/nonlinear_color_training.md) | 模型选型、运行接口与完整示例。 |
| [矩阵联合微调](docs/zh/angular_loss_training.md) | 角度/RGB 损失、权重和优化保护。 |
| [数据契约](docs/zh/data_schema.md) | 标定数据配对与模型导出。 |
| [光谱评估](docs/zh/public_spectral_simulation.md) | 数据来源、验证光源、指标和边界。 |

项目文档及报告默认使用英文。通过 `awb-ccm-compare --language zh --format table` 展示中文摘要，或阅读 [中文文档](docs/zh/README.md)。语言切换保持方法 ID、数值指标与模型参数一致。
