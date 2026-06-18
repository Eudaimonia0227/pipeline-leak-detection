# MultiFusion-LeakDetect: 多源数据融合的输油管线泄漏检测系统

> 融合深度学习智能模型、STA/LTA 机理模型与 D-S 证据理论，实现输油管线泄漏的高精度、低误报检测。

## 简介

本项目面向输油管线泄漏检测场景，围绕压力、流量等多源传感器时序数据，构建了从数据降噪、特征工程、智能检测、机理检测、证据融合到可视化展示的完整流水线。

核心思路：智能模型（MFCANN）擅长从历史数据中学习复杂的非线性泄漏模式，机理模型（STA/LTA）基于物理规律提供可解释的异常证据，D-S 证据融合则综合多源判断，有效降低单一模型的误报与漏报风险。

## 系统架构

```mermaid
flowchart TD
    A["原始压力/流量数据"] --> B["EMD 降噪与信号平滑"]
    B --> C["标准化 · 特征构造 · 滑动窗口划分"]
    C --> D["MFCANN 智能检测模型"]
    C --> E["压力 STA/LTA 机理模型"]
    C --> F["流量 STA/LTA 机理模型"]
    D -->|"prob_smart"| G["D-S 证据融合"]
    E -->|"prob_mech"| G
    F -->|"prob_flow"| G
    G -->|"prob_fused"| H{"泄漏报警判定"}
    H --> I["Streamlit 可视化展示"]

    style D fill:#4A90D9,color:#fff
    style E fill:#E8A838,color:#fff
    style F fill:#E8A838,color:#fff
    style G fill:#5CB85C,color:#fff
```

## 目录结构

```text
.
├── config_files/                # 数据集与训练参数配置
│   ├── default_config.py        # 默认配置基类
│   ├── SMALL_Config.py          # small 数据集配置
│   ├── SEADATA_Config.py        # seadata 数据集配置
│   ├── BN_Config.py             # 滨南数据集配置
│   ├── BNPRO_Config.py          # 滨南增强数据集配置
│   └── ZLZ_Config.py            # ZLZ 数据集配置
├── dataloader/                  # 数据加载、预处理与增强
│   ├── common.py                # 通用 CSV/NPZ 加载与窗口划分
│   └── augmentations.py         # 自监督数据增强（弱增强/强增强）
├── models/                      # MFCANN 智能检测模型
│   ├── architectures/mfcann.py  # 网络整体结构
│   └── blocks/                  # 基础模块
│       ├── mfcab.py             # 多尺度卷积注意力模块 (MFCAB)
│       ├── attention.py         # 模块内/模块间注意力
│       └── covariance.py        # 协方差池化
├── baselines/                   # 基线对比模型 (LSTM, Transformer, MFCANN 等)
├── core/                        # 工具模块（日志、IO、实验目录管理）
├── DataPreprocessing/           # 数据集构建脚本
├── pic/                         # 训练曲线、融合结果等可视化图像
├── results/                     # 实验指标、预测结果与融合结果
├── logs/                        # 训练与实验日志
├── starter.py                   # 智能模型训练入口
├── trainer.py                   # 训练/验证/测试主循环
├── cont_loss.py                 # 自监督对比学习损失函数
├── LS_main_new.py               # 压力 STA/LTA 机理检测模型
├── flow_stalta_model.py         # 流量 STA/LTA 机理检测模型
├── ds_fusion.py                 # D-S 证据融合
├── plot_fusion_results.py       # 融合结果可视化绘图
├── pipeline_one_click.py        # 一键运行完整流程
├── realtime_visualization_app.py # Streamlit 实时检测可视化
├── analyze_data.py              # 数据分析辅助脚本
└── rebuild.py                   # 数据重建工具
```

## 环境依赖

- Python >= 3.8
- PyTorch >= 1.10
- NumPy
- Pandas
- scikit-learn
- Matplotlib
- Streamlit（可视化界面）

安装示例：

```bash
pip install torch numpy pandas scikit-learn matplotlib streamlit
```

## 快速开始

### 一键运行完整流程

使用 `pipeline_one_click.py` 可以一次完成智能模型训练、机理模型检测、D-S 融合和结果绘图：

```bash
python pipeline_one_click.py \
  --dataset small \
  --mode tl \
  --seed 2025 \
  --smart-data-path ./Data/smalldenoise \
  --enable-flow-stalta \
  --mechanism-input ./Data/smalldenoise/test.csv \
  --fusion-output-dir ./results/fusion \
  --fusion-figure-output-dir ./pic/fusion_figures
```

运行结束后会在 `results/` 下生成智能模型、机理模型和融合的全部结果，在 `pic/` 下生成对应的可视化图像。

### 分步运行

如果需要单独调试某个环节，可按以下步骤依次执行。

**第一步：训练智能检测模型**

```bash
python starter.py --dataset small --mode tl --seed 2025 --model mfcann
```

训练完成后会生成：

```text
logs/<timestamp>.log
results/<run_name>/metrics.json
results/<run_name>/predictions.npz
experiments_logs/<run_name>/<timestamp>/saved_models/ckp_last.pt
```

**第二步：运行压力机理模型**

```bash
python LS_main_new.py \
  --input_path ./Data/smalldenoise/test.csv \
  --output_dir ./results/mechanism_model
```

**第三步：运行流量 STA/LTA 模型**

```bash
python flow_stalta_model.py \
  --input_path ./Data/smalldenoise/test.csv \
  --output_dir ./results/flow_stalta_model \
  --score_mode signed_residual
```

**第四步：D-S 证据融合**

```bash
python ds_fusion.py \
  --mechanism_csv ./results/mechanism_model/mechanism_detection_results.csv \
  --flow_csv ./results/flow_stalta_model/flow_stalta_detection_results.csv \
  --smart_result ./results/<run_name>/predictions.npz \
  --output_dir ./results/fusion
```

**第五步：结果可视化**

```bash
# 智能模型结果绘图
python pic/plot_results.py \
  --result results/<run_name>/metrics.json \
  --pred results/<run_name>/predictions.npz \
  --out pic/figures

# 融合结果绘图
python plot_fusion_results.py \
  --fusion-csv ./results/fusion/ds_fusion_results.csv \
  --metrics ./results/fusion/ds_fusion_metrics.json \
  --out ./pic/fusion_figures
```

**第六步：启动 Streamlit 可视化界面**

```bash
# 实时检测模拟
streamlit run realtime_visualization_app.py
```

## 核心模块说明

### MFCANN 智能检测模型

MFCANN（Multi-scale Feature Convolutional Attention Neural Network）是本项目提出的深度时序分类网络，结构如下：

```mermaid
flowchart LR
    X["输入序列\n(B, C, L)"] --> R1["ResidualBlock #1"]
    R1 --> R2["ResidualBlock #2"]
    R2 --> Pool["AdaptiveAvgPool1d"]
    Pool --> FC["Linear → 分类输出"]

    subgraph ResidualBlock
        direction TB
        M1["MFCAB × 3"] --> RES["残差连接 + ReLU"]
    end

    subgraph MFCAB
        direction TB
        BN["Bottleneck Conv1×1"]
        BN --> C1["Conv k=9"]
        BN --> C2["Conv k=19"]
        BN --> C3["Conv k=29"]
        MP["MaxPool1d"] --> C4["Conv 1×1"]
        AP["AvgPool1d"] --> C5["Conv 1×1"]
        C1 & C2 & C3 & C4 & C5 --> CAT["Concat → BN → ReLU"]
        CAT --> IA["IntraModule Attention × 5"]
        CAT --> IEA["InterModule Attention"]
        IA & IEA --> OUT["加权输出"]
    end
```

模型对窗口化的多变量时序做二分类，输出 `P(normal)` 和 `P(leak)`，其中 `P(leak)` 作为智能模型证据参与后续融合。

**支持的训练模式：**

| 参数 | 模式 | 说明 |
|------|------|------|
| `--mode tl` | 监督训练 | 直接使用标签进行交叉熵分类训练 |
| `--mode sl` | 自监督学习 | 使用对比损失学习表征，不进行分类 |
| `--mode ft` | 微调 | 加载自监督预训练权重后进行有监督微调 |

### 压力 STA/LTA 机理模型

基于短时平均（STA）与长时平均（LTA）的压差突变检测逻辑。分别计算 `pressure1` 和 `pressure2` 的 `LTA - STA` 差值，当两路压差同时超过触发阈值时判定为泄漏，并通过 Isotonic Regression 做概率校准输出 `prob_mech`。

主要参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--sta_window` | 50 | 短时平均窗口大小 |
| `--lta_window` | 500 | 长时平均窗口大小 |
| `--threshold_p1` | 0.002 | pressure1 触发阈值 |
| `--threshold_p2` | 0.002 | pressure2 触发阈值 |
| `--off_threshold_p1` | -0.0006 | pressure1 关闭阈值 |
| `--off_threshold_p2` | -0.0003 | pressure2 关闭阈值 |

### 流量 STA/LTA 机理模型

根据 `flow1 - flow2` 构造流量残差信号，对其计算 STA/LTA 异常分数。支持三种流量证据模式：

| 参数值 | 说明 |
|--------|------|
| `signed_residual` | 有符号流量残差 (flow1 - flow2) |
| `abs_residual` | 绝对值流量残差 |
| `loss_ratio` | 流量损失比率 |

主要参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--sta_window` | 20 | 短时平均窗口 |
| `--lta_window` | 200 | 长时平均窗口 |
| `--smooth_window` | 25 | 分数平滑窗口 |
| `--score_mode` | `signed_residual` | 流量证据类型 |
| `--threshold_mode` | `best_f1` | 阈值选取策略（`best_f1` 或 `normal_quantile`） |

### D-S 证据融合

将智能模型 `prob_smart`、压力机理 `prob_mech`、流量机理 `prob_flow` 作为独立证据源，通过 Dempster-Shafer 组合规则进行融合。

融合输出字段：

| 字段 | 说明 |
|------|------|
| `prob_fused` | 融合后的泄漏概率 |
| `prob_fused_normal` | 融合后的正常概率 |
| `prob_fused_uncertainty` | 融合不确定性 |
| `conflict` | 证据冲突程度 |
| `pred_fused` | 最终融合判决 (0/1) |

可选参数 `--alpha_mech`、`--alpha_smart`、`--alpha_flow` 用于调节各证据源的权重指数。

### 自监督对比学习增强

训练数据经过弱增强（缩放扰动）和强增强（时间片段置换+抖动）生成两种视图，通过 InfoNCE 风格的对比损失拉近同一原始样本的两种增强表示、拉远不同样本，提升特征鲁棒性。

## 数据集配置

通过 `--dataset` 参数选择预定义的数据集配置，当前支持：

| 数据集名 | 配置文件 | 说明 |
|----------|----------|------|
| `small` | `SMALL_Config.py` | EMD 降噪后的小样本数据集 |
| `seadata` | `SEADATA_Config.py` | 海洋传感器数据集 |
| `binnan` | `BN_Config.py` | 滨南数据集 |
| `binnanpro` | `BNPRO_Config.py` | 滨南增强数据集 |
| `zlz` | `ZLZ_Config.py` | ZLZ 数据集 |

如需自定义数据集，可在 `config_files/` 下新建配置类并注册到 `__init__.py`。

## 复现注意事项

1. 所有命令默认在项目根目录下执行。
2. 使用 `small` 数据集前，请确认 `config_files/SMALL_Config.py` 中的数据路径与本地实际路径一致。
3. `results/` 和 `pic/` 中的历史结果按时间戳命名，重新运行实验不会覆盖旧结果。
4. 推荐的代码阅读顺序：`pipeline_one_click.py` → `starter.py` → `dataloader/common.py` → `models/` → `LS_main_new.py` → `flow_stalta_model.py` → `ds_fusion.py`。

## License

MIT
