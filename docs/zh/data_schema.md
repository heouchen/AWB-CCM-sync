# AWB/CCM Sync 数据契约

[English](../data_schema.md) | **简体中文** · [文档首页](README.md)

本文定义参考实现期望的数据形态。工程落地时可以使用 CSV、Parquet、JSONL 或数据库表，但字段语义应保持一致。

## 1. 色块与灰块统计表

每行表示一个相机、一个光源、一个 ROI 的线性 RGB 统计值。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `illuminant_id` | string | 是 | 单次光源采集的唯一 ID，主副摄同一光源必须一致。 |
| `camera_id` | string | 是 | 相机 ID，例如 `main`、`sub` 或具体模组名。 |
| `sample_type` | string | 是 | `grey` 或 `color_checker`。 |
| `patch_id` | string | 是 | 灰块 ID 或 24 色卡块 ID。 |
| `r` / `g` / `b` | float | 是 | 扣黑、线性化、LSC/通道顺序一致后的 RGB ROI 统计值。 |
| `weight` | float | 否 | 样本权重；真实数据通常高于虚拟数据。 |
| `source` | string | 否 | `real` 或 `virtual`。 |
| `exposure_time_us` | float | 否 | 曝光时间，用于排查主副摄曝光比例和异常帧。 |
| `analog_gain` / `digital_gain` | float | 否 | 增益信息，用于数据清洗。 |
| `illuminant_label` | string | 否 | 例如 `A`、`TL84`、`D65`、`LED_mix`。 |
| `cct` | float | 否 | 色温标签，不能替代光源唯一 ID。 |
| `data_version` | string | 否 | 标定数据、色卡、光谱或 ISP 前处理版本。 |

硬性约束：

- `r/g/b` 必须来自扣黑后的线性域，且 `g > 0`。
- 同一个 `illuminant_id` 下，主副摄应有同一组 `patch_id`。
- AWB sync 至少需要灰块主副摄配对；CCM sync 需要每个光源下的 24 色卡主副摄配对。
- 饱和、欠曝、反光、阴影、ROI 定位异常的数据应在进入训练前剔除。

## 2. 训练中间量

AWB sync 训练样本：

```text
main_white_point = (main_grey.r / main_grey.g, main_grey.b / main_grey.g)
sub_white_point  = (sub_grey.r  / sub_grey.g,  sub_grey.b  / sub_grey.g)
```

CCM sync 单光源训练样本：

```text
main_patch = (main_patch.r / main_patch.g, 1, main_patch.b / main_patch.g)
sub_patch  = (sub_patch.r  / sub_patch.g,  1, sub_patch.b  / sub_patch.g)
```

每个 `illuminant_id` 先拟合一个局部 `M_j`，再使用 `{sub_white_point_j, M_j}` 拟合白点条件化的 `M(p2)`。

最终输出微调还需要保留按光源配对的色块和对应主摄颜色链路：

| 接口参数 | 形状 | 说明 |
| --- | --- | --- |
| `main_white_points` | `(n_illuminants, 2)` | 主摄灰块白点，顺序与色块光源轴一致。 |
| `main_rgb` / `sub_rgb` | `(n_illuminants, n_patches, 3)` | 主副摄同光源、同色块的线性 RGB；接口内部按 G 归一化。 |
| `main_ccm` | `(3,3)` 或 `(n_illuminants,3,3)` | 全局共享或逐光源的主摄 CCM。 |
| `main_awb` | `(3,3)` 或 `(n_illuminants,3,3)` | 可选的实际主摄 AWB；省略时由主摄白点推导。 |
| `sample_weight` | `(n_illuminants,)` | 可选光源权重，默认 1。 |
| `patch_weight` | `(n_patches,)` 或 `(n_illuminants,n_patches)` | 可选色块权重，各光源内部归一化后与光源权重相乘。 |

所有输入应为有限值，RGB 的 G 通道必须为正。零权重可排除有效形状中的色块或光源；缺失/无效 ROI 应先清洗。微调不接收验证集；参数与权重定义见 [angular_loss_training.md](angular_loss_training.md)。

## 3. 模型导出建议

导出参数至少应包含：

- `awb_sync`：`f_grey_rg` 和 `f_grey_bg` 的多项式阶数、系数、输入范围。
- `ccm_sync`：`m11/m13/m21/m23/m31/m33` 六个系数面的多项式阶数、系数、输入范围。
- `guards`：白点裁剪范围、`M * AWB2` 条件数阈值、正则化参数、fallback CCM。
- `metadata`：训练光源列表、真实/虚拟数据权重、色卡版本、光谱版本、模组或三刺激值版本、导出时间和模型版本。
- `training`：损失模式、角度/RGB 权重、L2、训练前后误差和目标值、最大条件数及优化状态，可由 `CCMRefinementReport.to_dict()` 保存。

参考实现中的 `AWBSyncModel.to_dict()` 与 `CCMSyncModel.to_dict()` 可作为轻量 JSON 导出的基础格式；微调后的模型沿用该格式，训练报告单独保存。

非线性优化版使用 `ConditionalColorSyncModel.to_dict()`，导出 `model_type="conditional_color_surfaces"` 与版本、颜色/白点阶数、曲面系数、特征中心/尺度、白点范围；训练报告另存内部验证折、候选配置、选择结果和优化状态。它需要逐像素计算，不能作为原 CCM 参数格式加载。接口与模型定义见 [非线性曲面训练](nonlinear_color_training.md)。

`sample_weight` 和 `patch_weight` 属于矩阵微调接口；非线性 `train_color_surfaces` 当前采用等权光源和色块贡献，不提供这些权重参数。报告默认使用英文标签；`--language zh` 仅切换展示，方法 ID、指标和模型字段保持一致。
