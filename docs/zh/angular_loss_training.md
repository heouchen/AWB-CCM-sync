# CCM 最终输出角度与 RGB 联合训练

[English](../angular_loss_training.md) | **简体中文** · [文档首页](README.md)

`refine_ccm_model` 使用配对训练色块，联合微调白点条件化 CCM 的六个系数曲面。最小二乘提供初始化，离线优化使用 SciPy，微调结果仍是 `CCMSyncModel`，可以沿用现有参数导出和运行时求解。

## 训练链路

先用灰块拟合 AWB，再拟合每个光源的局部 M 与六个系数曲面。微调使用 AWB 模型预测的副摄白点选择 M，并模拟主副摄最终同步输出：

```math
\hat p_{2,j}=\operatorname{AWBSync}(p_{1,j}),
\quad
C_{2,j}=(M(\hat p_{2,j})A_{2,j})^{-1}A_{1,j}C_{1,j},
```

```math
\hat y_{2,c,j}=\tilde x_{2,c,j}A_{2,j}C_{2,j},
\qquad
y_{1,c,j}=\tilde x_{1,c,j}A_{1,j}C_{1,j}.
```

训练 RGB 内部按 G 归一化。`clip=True` 与 `sync_runtime` 默认裁剪行为一致：AWB 输入按 AWB 模型范围裁剪，M 的条件坐标按 CCM 模型范围裁剪，AWB2 使用 AWB 预测白点。实际主摄 AWB 可传入；省略时使用白点推导的对角矩阵。

正常求解时 `A2 @ C2 = inv(M) @ A1 @ C1`，因此只改善 AWB 白点角度未必改善最终颜色。直接优化最终输出可以同时考虑 M 的逆映射和实际主摄颜色链路。

## 损失与权重

RGB 夹角使用完整三维方向：

```math
\theta(a,b)=\arccos\frac{a\cdot b}{\|a\|\|b\|}.
```

报告采用度数，训练采用弧度平方。实现使用单位向量的 chord/atan2 计算角度，再构造范数等于角度的三维残差，避免精确匹配附近 `arccos` 的数值问题。RGB 可以包含线性 CCM 输出的负通道；零向量没有方向，接口拒绝其角度计算。

令光源权重为 `alpha_j`，原始色块权重为 `beta_jc`：

```math
w_{jc}=\alpha_j\frac{\beta_{jc}}{\sum_c\beta_{jc}},
\qquad
s^2=\frac{\sum_{j,c}w_{jc}\|y_{1,c,j}\|^2}{\sum_{j,c}w_{jc}}.
```

全部色块权重为零的光源被排除。默认光源与色块权重均为 1，因此每个光源贡献其色块平均误差。零权重样本不参与误差或目标能量计算；输入数组仍必须满足形状、有限值和正 G 的要求。

联合目标：

```math
L=
\lambda_\theta\sum_{j,c}w_{jc}\theta(\hat y_{2,c,j},y_{1,c,j})^2
+\lambda_{\rm rgb}\sum_{j,c}w_{jc}
\frac{\|\hat y_{2,c,j}-y_{1,c,j}\|^2}{s^2}
+\lambda_{\rm l2}\sum_{k=1}^{6}\|\Theta_{k,\mathrm{nonconstant}}\|^2.
```

默认 `angular_weight=1`、`rgb_weight=1`、`l2=1e-6`。全局目标能量 s 在训练开始时固定；每个色块单独除以自身颜色长度会改变误差权重，不能与这里的全局相对 RGB 项等同。统一放大光源权重还会改变数据项与 L2 的比例，应随数据权重一起选择正则参数。

纯角度对整体颜色向量尺度不敏感。G=1 的矩阵结构限制了映射尺度的自由度，但仍需要最终 RGB 幅度约束。

## 接口

```python
from awb_ccm_sync import refine_ccm_model

result = refine_ccm_model(
    initial_model=ccm_model,
    main_white_points=training_main_white_points,  # (n_illuminants, 2)
    main_rgb=training_main_rgb,                    # (n_illuminants, n_patches, 3)
    sub_rgb=training_sub_rgb,                      # 同光源、同色块、相同形状
    awb_model=awb_model,
    main_ccm=training_main_ccm,                    # (3,3) 或 (n_illuminants,3,3)
    main_awb=training_main_awb,                    # 可省略；形状同 main_ccm
    sample_weight=illuminant_weights,             # 可省略；(n_illuminants,)
    patch_weight=patch_weights,                   # 可省略；(n_patches,) 或二维
    angular_weight=1.0,
    rgb_weight=1.0,
    l2=1e-6,
    clip=True,
    cond_max=1e4,
    max_nfev=250,
)
ccm_model = result.model
model_payload = ccm_model.to_dict()
training_report = result.report.to_dict()
```

六个初始化曲面必须具有相同阶数和输入范围，系数形状需与多项式基匹配。接口不改变阶数、训练范围或矩阵固定第二列 `[0,1,0]^T`。

训练报告包含有效光源/色块数量、损失权重、初始/最终训练目标、加权平均角度和加权相对 RGB RMSE、训练最终最大条件数、优化器 `nfev` 与停止原因。训练报告使用训练权重；仿真验证报告的色块指标采用原有等权汇总。

超出 `cond_max` 或奇异的试探矩阵使用比初始残差更大的有限惩罚，让优化器缩小步长。初始化无效时抛出 `ValueError`；未收敛、最终结果无效或训练目标增加时抛出 `RuntimeError`。调用者保留初始化模型便于排查，不会得到一个看似成功的无效导出。

条件数保护覆盖有效训练光源；验证光源、外推白点和硬件定点化仍应独立检查。运行时继续使用 `solve_ccm2` 的保护与 fallback。

## 仿真与验证

两条仿真通路默认采用 `hybrid`，同时报告原始系数最小二乘基线。`--ccm-loss` 支持：

| 模式 | 行为 |
| --- | --- |
| `coefficient` | 仅局部矩阵与系数曲面最小二乘，保留原始通路。 |
| `rgb` | 在最终输出层优化全局相对 RGB 平方误差。 |
| `angular` | 在最终输出层优化弧度角度平方。 |
| `hybrid` | 最终输出角度平方 + 全局相对 RGB 平方误差。 |

```bash
python3 scripts/run_spectral_simulation.py --ccm-loss hybrid --ccm-rgb-weight 1
python3 scripts/run_simulation.py --ccm-loss coefficient
```

公开光谱仿真的固定训练/验证拆分与结果见 [public_spectral_simulation.md](public_spectral_simulation.md)。默认联合损失改善全局平均角度和 RGB RMSE，个别光源仍可能退化。

真实模组接入时，应使用对应训练光源的实际主摄 AWB/CCM，保留独立光源/采集批次测试集，并在训练集内部选择损失权重和正则参数。评估全局与逐光源 RGB/角度、灰块、肤色等关键色块、矩阵条件数、亮度/感知色差和切摄稳定性。仅使用 RGB 角度无法解决同白点异光谱，也不能替代真实曝光一致性和感知色差评估。
