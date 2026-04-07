# Machine Learning Lab

学习 L1/L2 正则化和激活函数的实验环境。

## 环境配置

### 方式一：Conda（推荐）

```bash
# 创建虚拟环境
conda create -n ml_lab python=3.10

# 激活环境
conda activate ml_lab

# 安装依赖
pip install -r requirements.txt
```

### 方式二：venv（Python 内置）

```bash
# 创建虚拟环境
python -m venv ml_lab_env

# 激活环境
# macOS/Linux:
source ml_lab_env/bin/activate
# Windows:
ml_lab_env\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 方式三：virtualenv

```bash
# 安装 virtualenv（如未安装）
pip install virtualenv

# 创建虚拟环境
virtualenv ml_lab_env

# 激活环境（同 venv）
source ml_lab_env/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 方式四：Poetry

```bash
# 安装 Poetry（如未安装）
curl -sSL https://install.python-poetry.org | python3 -

# 初始化项目并安装依赖
poetry init
poetry add numpy matplotlib scikit-learn streamlit plotly

# 激活环境
poetry shell
```

## 实验内容

### 1. L1/L2 正则化对比 (`lab_regularization.py`)
- 展示 L1 和 L2 正则化对权重向量的不同影响
- L1 倾向于产生稀疏权重（部分权重为0）
- L2 倾向于产生较小但非零的权重

### 2. 激活函数对比 (`lab_activation.py`)
- 对比 Sigmoid、ReLU、Tanh 和无激活函数的训练效果
- 可视化各激活函数的形状及其导数
- 展示不同激活函数对模型收敛的影响

### 3. 交互式可视化实验室 (`interactive_lab.py`)
- 🎯 **激活函数可视化**: 多选对比，可调参数
- ⚖️ **权重向量与正则化**: 手动调整权重，对比 L1/L2 效果
- 🧠 **神经网络训练**: 选择激活函数，实时查看决策边界
- 🖼️ **CNN 卷积网络**: 可视化卷积操作，自定义卷积核，查看特征图
- 🔄 **RNN 循环网络**: 序列处理，隐藏状态演化，权重影响
- 🕸️ **GAT 图注意力**: 图结构可视化，注意力权重，多头注意力

## 运行实验

```bash
# 静态脚本
python lab_regularization.py
python lab_activation.py

# 交互式 Web 界面 (推荐)
streamlit run interactive_lab.py
```
