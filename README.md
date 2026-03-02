# ChartingByMachines — 基于深度学习的中国A股月度收益率预测

## 项目概述

本项目复现并扩展了论文 **[Charting By Machines](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3853436)**（Scott Murray, Yusen Xia, Houping Xiao）的研究方法，将其应用于**中国A股市场**。核心思想是利用深度学习模型（前馈神经网络、卷积神经网络、LSTM 及其组合）对股票过去 1~12 个月的累积收益率（技术图表模式）进行学习，从而预测未来月度股票收益率。

原始论文代码基于 TensorFlow/Keras，本项目同时提供了 **PyTorch 版本**的完整实现。

---

## 项目流水线

整个项目由以下几个阶段组成，各阶段的 Notebook 相互串联：

```
原始数据 (CSMAR)
    │
    ├──→ [1] 数据预处理 ──→ 特征工程样本文件
    │         │
    │         ├── Charting Data copy.ipynb        (简化版：仅生成 CR1~CR12)
    │         └── Charting Data_CR12NEW.ipynb      (增强版：CR + 标准化/正态/排秩变换)
    │
    ├──→ [2] 模型训练与预测
    │         │
    │         ├── Charting Model.ipynb              (Keras/TensorFlow 版)
    │         └── MLForecasts_PyTorch.ipynb          (PyTorch 版，主导 Notebook)
    │
    ├──→ [3] 模型优化与评估
    │         │
    │         └── Charting Optimation.ipynb          (Spearman 相关系数选择最优配置)
    │
    └──→ [4] 论文结果生成
              │
              └── Charting Sampleforpaper.ipynb      (论文用最终结果样本)
```

---

## 详细说明

### 阶段一：数据预处理与特征工程

#### Charting Data copy.ipynb（简化版数据准备）

**输入：** `TRDNEW_Mnth.xlsx`（CSMAR 月个股回报率数据）

**核心操作：**
- 从 CSMAR 原始月度回报率数据（`Mretwd`：考虑现金红利再投资的月回报率）出发
- 按股票（`Stkcd`）分组，使用滚动窗口计算过去 1~12 个月的复利累积收益率：

$$CR_k = \prod_{i=1}^{k}(1 + r_{t-i}) - 1, \quad k = 1, 2, \ldots, 12$$

- 生成目标变量 `target`：下一个月的收益率（shift(-1)）
- 过滤并清洗数据

**输出：** `sample4fit.xlsx`

#### Charting Data_CR12NEW.ipynb（增强版数据准备）

在简化版基础上，增加了多种收益率变换以支持更多因变量实验：

| 变量名 | 含义 | 计算方式 |
|--------|------|----------|
| `target` | 原始下月收益率 | `Mretwd.shift(-1)` |
| `r_std` | 截面标准化收益率 | $(r - \bar{r}_t) / \sigma_t$ |
| `r_norm` | 逆正态变换收益率 | 先排秩 → 分位数 → 正态逆 CDF |
| `r_pct` | 百分位排秩收益率 | 月度截面百分位排秩 |

**输出：** `sampleforfits1205.xlsx`（包含 `Stkcd`, `Trdmnt`, `Mretwd`, `Msmvosd`, CR1~CR12, `target`, `r_std`, `r_norm`, `r_pct`）

---

### 阶段二：深度学习模型训练与预测

#### MLForecasts_PyTorch.ipynb（主导 Notebook，PyTorch 版）

这是项目的**核心 Notebook**，定义了 5 种深度学习架构，并执行三个主要任务：

##### 模型架构

| 架构代号 | 名称 | 结构描述 |
|----------|------|----------|
| `nn` | 前馈神经网络 (FFNN) | Input → Dense(ReLU) → Dropout → Dense(ReLU) → Dropout → Dense(ReLU) → Dropout → Output(Linear) |
| `cnn` | 卷积神经网络 (CNN) | Input → Conv1D → ReLU → MaxPool → Dense(ReLU) → Dropout → Output(Linear) |
| `lstm` | 长短期记忆 (LSTM) | Input → LSTM → Output(Linear) |
| `cnn_lstm` | CNN→LSTM | Input → Conv1D → ReLU → MaxPool → LSTM → Dense(ReLU) → Dropout → Output(Linear) |
| `lstm_cnn` | LSTM→CNN | Input → LSTM → Conv1D → ReLU → MaxPool → Dense(ReLU) → Dropout → Output(Linear) |

##### 超参数设置

| 参数 | 值 | 说明 |
|------|-----|------|
| `batch_size` | 32768 | 批量大小 |
| `filters` | 64 | CNN 卷积核数量 |
| `kernel_size` | 5 | 卷积核大小（MomRev 部分为 2） |
| `lstm_num` | 32 | LSTM 隐藏单元数 |
| `hidden_dims` | 64 | 全连接层隐藏节点数 |
| `epochs` | 100 | 最大训练轮数 |
| `dropout` | 0.2 | Dropout 比率 |
| `learning_rate` | 0.001 | Adam 学习率 |

##### 训练基础设施

- **EarlyStopping**：基于验证集 MAE，`patience=5`，自动恢复最佳权重
- **样本权重**：支持三种加权方式
  - `EW`：等权重（所有样本权重=1）
  - `EWPM`：月度等权重（每月内每只股票权重=1/N）
  - `EWPMVW`：市值加权
- **GPU 加速**：自动检测 CUDA 设备
- **随机种子固定**：`seed=44`，确保可重复性

##### 任务 1：优化期模型拟合 (Optimization Period Fits)

**目的：** 在 200101-201512 训练期内寻找最优模型配置。

**时间分割策略：**
- **训练样本**：偶数年的偶数月 + 奇数年的奇数月
- **预测样本**：偶数年的奇数月 + 奇数年的偶数月
- 每个配置运行 **10 次**（Monte Carlo 采样），70/30 训练/验证随机分割

**实验组合：**
- 架构 × 损失函数 × 权重 × 因变量
- 示例：`cnn_lstm × mse × {EW, EWPM, EWPMVW} × target`

**输出路径：**
```
MLForecasts/OptimizationPeriod1205/{ARCH}_{LOSS}_{DEPVAR}_{WEIGHT}/
    └── {period}/
        ├── v1/ ~ v10/
        │   ├── Forecast.csv
        │   ├── LossFunction.csv
        │   └── {period}.pth (模型权重)
        └── mean/
            └── Forecast.csv (10次平均)
```

##### 任务 2：主要预测 (Main Forecasts)

**目的：** 使用选定的最优配置，在多个扩展训练窗口上训练模型，生成样本外预测。

**时间设计：**
- **训练期**：200101-201512（严格在测试期之前）
- **测试期**：201601-202412（用于样本外评估）
- **扩展窗口**：`200012-201512`, `200012-201612`, ..., `200012-202508`（共 11 个逐步扩展的训练窗口）

**特征：** CR1~CR12

**每个窗口运行 10 次，结果取平均。**

**输出路径：**
```
MLForecasts/Main/{ARCH}_{LOSS}_{DEPVAR}_{WEIGHT}/
    └── {period}/
        ├── v1/ ~ v10/
        │   └── Forecast.csv
        └── mean/
            └── Forecast.csv
```

##### 任务 3：动量-反转预测 (MomRev)

**目的：** 使用动量（Mom）和反转（Rev）两个变量替代 CR1~CR12 进行预测，作为对比实验。

**区别：**
- 特征仅有 2 个：`Mom`, `Rev`
- `kernel_size = 2`（而非主模型的 5）
- 每个配置运行 **30 次**

**输出路径：**
```
MLForecasts/MomRev/{ARCH}_{LOSS}_{DEPVAR}_{WEIGHT}/
    └── {period}/
        ├── v1/ ~ v30/
        └── mean/
```

##### 任务 4：单特征影响分析 (Monthly Mean Analysis)

**目的：** 分析每个 CumRet 特征的边际贡献。对于每个特征，保留其真实值，将其余 11 个特征替换为当月截面均值，然后使用已训练的模型进行预测。

**输出路径：**
```
MLForecasts/Main/{config}/{period}/
    ├── v1/ ~ v30/
    │   └── Forecast_MonthlyMean_CumRet{i}.csv
    └── mean/
        └── Forecast_MonthlyMean_CumRet{i}.csv
```

#### Charting Model.ipynb（TensorFlow/Keras 版）

与 PyTorch 版功能相同，使用 `tensorflow.keras` 实现。包含 `my_model()` 工厂函数，支持相同的 5 种架构。训练流程使用 Keras 的 `model.fit()` API、`EarlyStopping` 和 `ModelCheckpoint` 回调函数。

---

### 阶段三：模型优化与评估

#### Charting Optimation.ipynb

**目的：** 汇总优化期所有模型配置的预测结果，通过统计指标选择最优配置。

**核心操作：**
1. 读取 `sampleforfits1205.xlsx`，筛选优化期数据
2. 合并各模型配置的 `Forecast.csv` 预测结果
3. 对每种配置，逐月计算**截面 Spearman 秩相关系数**（预测值 vs 实际收益率）
4. 取所有月的平均相关系数作为最终评估指标
5. 输出排名，确定最优的 (架构, 损失函数, 权重, 因变量) 组合

**评估指标：**

$$\text{Score} = \frac{1}{T} \sum_{t=1}^{T} \rho_s(\hat{r}_t, r_t)$$

其中 $\rho_s$ 为 Spearman 秩相关系数，$\hat{r}_t$ 为第 $t$ 月所有股票的预测值向量，$r_t$ 为实际收益率向量。

**输出：** `SampleForOptimization.csv`, `OptimizationResults.csv`

---

### 阶段四：论文结果生成

#### Charting Sampleforpaper.ipynb

预期用于从最优模型配置生成论文所需的最终结果表格和图表（目前为空白，待完成）。

---

## 数据说明

### 原始数据来源

所有数据来自 **CSMAR（国泰安）数据库**（中央财经大学授权）：

| 文件 | 说明 |
|------|------|
| `TRDNEW_Mnth.xlsx` / `TRDNEW_Mnth1208.xlsx` | 月个股回报率数据 |
| `TRD_Co.xlsx` | 上市公司基本信息 |
| `sampleforfits1205.xlsx` / `sampleforfits1208.xlsx` / `sampleforfits1209.xlsx` | 特征工程后的训练样本（不同版本） |

### 核心数据字段

| 字段 | 含义 |
|------|------|
| `Stkcd` / `permno` | 股票代码 |
| `Trdmnt` / `Month` | 交易月份（YYYYMM 格式） |
| `Mretwd` | 考虑现金红利再投资的月个股回报率 |
| `Msmvosd` | 月个股流通市值 |
| `CR1` ~ `CR12` | 过去 1~12 个月累积收益率 |
| `target` | 目标变量：下月收益率 |
| `r_std` | 截面标准化收益率 |
| `r_norm` | 逆正态变换收益率 |
| `r_pct` | 百分位排秩收益率 |
| `Mom` / `Rev` | 动量/反转因子 |

---

## 目录结构

```
Charting/
│
├── README.md                           # 本文件
│
├── 数据文件
│   ├── TRDNEW_Mnth.xlsx                # CSMAR 月度回报率原始数据
│   ├── TRDNEW_Mnth1208.xlsx            # 同上（更新版本）
│   ├── TRD_Co.xlsx                     # 公司基本信息
│   ├── sampleforfits1205.xlsx          # 处理后的训练样本
│   ├── sampleforfits1208.xlsx          # 同上（不同日期版本）
│   └── sampleforfits1209.xlsx          # 同上（不同日期版本）
│
├── Notebook 文件
│   ├── Charting Data copy.ipynb        # 数据预处理（简化版）
│   ├── Charting Data_CR12NEW.ipynb     # 数据预处理（增强版）
│   ├── Charting Model.ipynb            # 模型训练（Keras 版）
│   ├── MLForecasts_PyTorch.ipynb       # 模型训练（PyTorch 版，主导）
│   ├── Charting Optimation.ipynb       # 模型优化与评估
│   └── Charting Sampleforpaper.ipynb   # 论文结果生成
│
├── 输出目录（运行后生成）
│   ├── processed/                      # 中间处理文件
│   └── MLForecasts/                    # 模型预测结果
│       ├── OptimizationPeriod1205/     # 优化期实验结果
│       ├── Main/                       # 主要预测结果
│       └── MomRev/                     # 动量-反转预测结果
│
└── 原始数据压缩包
    ├── 公司文件155300517...zip
    ├── 月个股回报率文件155457242...zip
    └── 月个股回报率文件205536186...zip
```

---

## 使用方法

### 环境依赖

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn scipy openpyxl
```

### 执行顺序

1. **数据准备**：运行 `Charting Data_CR12NEW.ipynb`，从原始 CSMAR 数据生成特征工程样本
2. **修改路径**：在 `MLForecasts_PyTorch.ipynb` 中将 `basedir` 设置为你的项目根目录
3. **模型训练**：
   - 先运行"优化期"部分，找到最优模型配置
   - 再运行"主要预测"部分，生成样本外预测
   - 可选：运行 MomRev 和单特征影响分析
4. **模型评估**：运行 `Charting Optimation.ipynb`，通过 Spearman 相关系数评估各配置

### 关键配置项

在 `MLForecasts_PyTorch.ipynb` 中可调整：

```python
basedir = r"你的项目路径"                              # 项目根目录
OptimizationPeriodStart, OptimizationPeriodEnd = 200101, 201512  # 优化期
TestPeriodStart, TestPeriodEnd = 201601, 202412                  # 测试期
architectureList = ['nn', 'cnn', 'lstm', 'cnn_lstm', 'lstm_cnn']  # 模型架构
lossfunctionList = ['mae', 'mse']                                  # 损失函数
WeightVarList = ['EW', 'EWPM', 'EWPMVW']                         # 样本权重
DepVarList = ['target', 'r_std', 'r_norm', 'r_pct']              # 因变量
N = 10  # Monte Carlo 运行次数
```

---

## 方法论要点

1. **时序严格性**：训练期与测试期严格分离，避免前视偏差（look-ahead bias）
2. **Monte Carlo 集成**：每个配置运行多次（10~30次），取预测均值以降低随机性
3. **交叉验证策略**：优化期内使用"偶年偶月+奇年奇月 vs 偶年奇月+奇年偶月"的交叉分割
4. **扩展窗口**：主要预测使用递增的训练窗口，模拟真实投资场景中的信息积累
5. **多维度实验**：系统性地比较架构、损失函数、样本权重和因变量变换的所有组合

---

## 参考文献

Murray, S., Xia, Y., & Xiao, H. (2021). *Charting by Machines*. SSRN Working Paper. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3853436
