# 公开光谱数据仿真说明

[English](../public_spectral_simulation.md) | **简体中文** · [文档首页](README.md)

`scripts/run_spectral_simulation.py` 使用公开光谱数据构建虚拟主副摄采集链路，比手写 RGB 合成数据更接近真实物理过程。

## 数据来源

数据通过 `colour-science` Python 包读取，不在运行时下载网络文件。`colour-science` 是 BSD-3-Clause 许可的开源色彩科学库，包含常用色彩科学算法和数据集。

当前仿真使用：

- 光源 SPD：`colour.SDS_ILLUMINANTS`，包括 CIE A/B/C/D/E、荧光灯 FL 系列、高压放电灯 HP 系列、典型 LED、ISO 7589 光源等。
- 色卡反射率：`colour.SDS_COLOURCHECKERS["BabelColor Average"]`，对应 BabelColor ColorChecker 平均光谱数据。
- 相机光谱响应：`colour.MSDS_CAMERA_SENSITIVITIES` 中的 `Nikon 5100 (NPL)` 和 `Sigma SDMerill (NPL)`，来源于 Darrodi、Finlayson、Goodman 和 Mackiewicz 的 NPL 相机光谱灵敏度参考数据。

代码统一使用 400-700 nm、10 nm 间隔，并对插值产生的极小负值做 0 裁剪。

## 虚拟采集模型

对每个光源、色块、相机通道计算：

```math
X_{i,c,l,q}
=
\sum_{\lambda}
E_l(\lambda)
\rho_c(\lambda)
S_{i,q}(\lambda)
\Delta\lambda
```

其中：

- `E_l(lambda)`：光源 SPD。
- `rho_c(lambda)`：ColorChecker 色块反射率。
- `S_i,q(lambda)`：相机通道光谱响应。
- `Delta lambda`：采样间隔。

每个光源和相机使用 `neutral 8 (.23 D)` 灰块的 G 通道做曝光归一化。这样 AWB/CCM 评估集中在色度一致性，而不是 AE 亮度尺度。

## 训练与验证拆分

默认保留 8 个 hold-out 光源验证：

```text
D55, D75, FL4, FL10, LED-B2, LED-V1, HP3, ISO 7589 Photoflood
```

`colour.SDS_ILLUMINANTS` 中其余 51 个光源用于训练 AWB sync 和 CCM sync。

## 运行

```bash
python3 scripts/run_spectral_simulation.py
```

可调参数：

```bash
python3 scripts/run_spectral_simulation.py --noise-std 0.0005 --l2 1e-6 --awb-degree 2 --ccm-degree 2
```

默认 `--ccm-loss hybrid`：最小二乘初始化后，联合优化最终同步输出的弧度角度平方和全局相对 RGB 平方误差，权重均为 1。可对照：

```bash
python3 scripts/run_spectral_simulation.py --ccm-loss coefficient
python3 scripts/run_spectral_simulation.py --ccm-loss rgb
python3 scripts/run_spectral_simulation.py --ccm-loss angular
python3 scripts/run_spectral_simulation.py --ccm-loss hybrid --ccm-rgb-weight 1.0
```

四种模式共享数据拆分、模型阶数和最小二乘初始化。后三种在最终输出层微调，`--ccm-rgb-weight` 调整 RGB 项权重。训练接口说明见 [angular_loss_training.md](angular_loss_training.md)。

输出指标包括：

- `awb_naive_mean_error`：直接把主摄白点当副摄白点的平均误差。
- `awb_sync_mean_error` / `awb_sync_p95_error`：AWB sync 在 hold-out 光源上的白点误差。
- `chroma_rmse_*`：G 归一化色度 RMSE。
- `color_rmse_*`：在 G 归一化输入上通过 AWB/CCM 后的相对 RGB RMSE。
- `max_condition_number`：验证集中 `M * AWB2` 的最大条件数。
- `awb_sync_mean_angle_deg` / `awb_sync_p95_angle_deg`：完整 `[r/g,1,b/g]` 白点向量的角度误差。
- `color_angle_mean_deg_synced` / `color_angle_p95_deg_synced` / `color_angle_max_deg_synced`：同步后最终线性 RGB 的夹角误差。
- `color_rmse_coefficient` / `color_angle_*_coefficient`：本次训练的原始系数最小二乘模型在同一验证集上的结果。
- `ccm_loss` / `ccm_refinement`：训练模式和微调报告，后者仅使用训练集；系数模式为 `null`。
- `per_illuminant`：逐光源基线与微调 RGB/角度误差、灰块角度；`per_patch_angle_mean_deg_synced`：逐色块平均角度。

默认参数、seed=13 的验证结果（2026-12-06，colour-science 0.4.7）：

| 方案 | 平均角度 ° | 角度 P95 ° | 相对 RGB RMSE |
| --- | ---: | ---: | ---: |
| 系数最小二乘 | 7.0811 | 21.1393 | 0.17780 |
| 最终输出纯角度 | 4.3672 | 9.2341 | 0.21835 |
| 最终输出 RGB | 5.5184 | 13.0807 | 0.15592 |
| 最终输出角度 + RGB | 5.0133 | 10.6219 | 0.16323 |

联合损失兼顾角度与 RGB，纯角度方案的 RGB 幅度误差会增大。默认联合方案的 FL10 RGB RMSE 从 0.13619 升到 0.16470，因此逐光源报告必须和全局均值一起检查。真实项目应在训练集内部按光源/采集批次分组选择权重，最后评估独立测试集。

## 当前限制

- 数据来自公开光谱表，不是目标手机模组实测数据。
- 只模拟理想兰伯特反射，没有镜头 shading、flare、IR 泄漏、传感器串扰、噪声模型、压缩或 ISP 非线性。
- 当前只使用两台公开 DSLR 相机响应模拟主副摄差异，不能代表具体手机摄像头。
- 只验证色卡和灰块，不覆盖真实场景的空间结构、混合光、局部光照和切摄时序。
- 角度按线性输出计算，允许 CCM 后的负通道，不包含色域裁剪或 tone mapping；RGB 夹角不等于感知色差。
