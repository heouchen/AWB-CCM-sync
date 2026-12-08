# 技术文档

[English](../README.md) | **简体中文** · [项目首页](../../README.zh-CN.md)

AWB · CCM Sync 在线性颜色域中，将副摄输出对齐主摄参考。先阅读系统设计，按成像链路支持的运算选择运行路径，再接入训练与评估。

| 文档 | 用途 |
| --- | --- |
| [系统设计](algorithm_details.md) | 范围、矩阵约定、架构与工程集成。 |
| [非线性曲面训练](nonlinear_color_training.md) | 白点条件化曲面、训练集内部选型与运行示例。 |
| [矩阵联合微调](angular_loss_training.md) | 六系数曲面、角度/RGB 加权目标与保护。 |
| [数据契约](data_schema.md) | 标定字段、数组形状与导出格式。 |
| [方案对照](method_comparison.md) | 全部实测方案、消融、复现与逐光源指标。 |
| [光谱评估](public_spectral_simulation.md) | 光谱来源、虚拟采集、独立验证光源与边界。 |

矩阵路径更新 AWB/CCM；非线性路径逐像素评估彩色多项式，需要相应处理模块。两种路径都基于 G 归一化输入，曝光尺度应独立对齐。

实现位于 [`src/awb_ccm_sync`](../../src/awb_ccm_sync)。报告保留配置、模型参数、优化状态与逐光源结果。英文为默认语言，中文文档使用相同 API 名称和评估数值。
