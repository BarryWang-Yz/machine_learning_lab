"""
交互式机器学习可视化实验室
- 可调节参数的L1/L2正则化对比
- 可选择激活函数的神经网络训练
- 可调节权重向量的可视化
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="ML Interactive Lab", layout="wide")


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivative(x, alpha=0.01):
    return np.where(x > 0, 1, alpha)

def linear(x):
    return x

def linear_derivative(x):
    return np.ones_like(x)

def elu(x, alpha=1.0):
    return np.where(x > 0, x, alpha * (np.exp(x) - 1))

def elu_derivative(x, alpha=1.0):
    return np.where(x > 0, 1, alpha * np.exp(x))


ACTIVATIONS = {
    'Linear (No Activation)': {'func': linear, 'deriv': linear_derivative},
    'Sigmoid': {'func': sigmoid, 'deriv': sigmoid_derivative},
    'Tanh': {'func': tanh, 'deriv': tanh_derivative},
    'ReLU': {'func': relu, 'deriv': relu_derivative},
    'Leaky ReLU': {'func': leaky_relu, 'deriv': leaky_relu_derivative},
    'ELU': {'func': elu, 'deriv': elu_derivative},
}


def page_activation_functions():
    st.header("🎯 激活函数可视化")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("选择激活函数")
        selected_activations = st.multiselect(
            "选择要对比的激活函数",
            list(ACTIVATIONS.keys()),
            default=['Sigmoid', 'Tanh', 'ReLU']
        )
        
        st.subheader("参数设置")
        x_range = st.slider("X轴范围", 1.0, 10.0, 5.0, 0.5)
        show_derivative = st.checkbox("显示导数", value=True)
        
        if 'Leaky ReLU' in selected_activations:
            leaky_alpha = st.slider("Leaky ReLU α", 0.01, 0.5, 0.1, 0.01)
        else:
            leaky_alpha = 0.1
            
        if 'ELU' in selected_activations:
            elu_alpha = st.slider("ELU α", 0.5, 2.0, 1.0, 0.1)
        else:
            elu_alpha = 1.0
    
    with col2:
        x = np.linspace(-x_range, x_range, 500)
        
        if show_derivative:
            fig = make_subplots(rows=1, cols=2, subplot_titles=("激活函数 f(x)", "导数 f'(x)"))
        else:
            fig = go.Figure()
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        
        for idx, name in enumerate(selected_activations):
            color = colors[idx % len(colors)]
            
            if name == 'Leaky ReLU':
                y = leaky_relu(x, leaky_alpha)
                dy = leaky_relu_derivative(x, leaky_alpha)
            elif name == 'ELU':
                y = elu(x, elu_alpha)
                dy = elu_derivative(x, elu_alpha)
            else:
                y = ACTIVATIONS[name]['func'](x)
                dy = ACTIVATIONS[name]['deriv'](x)
            
            if show_derivative:
                fig.add_trace(go.Scatter(x=x, y=y, name=name, line=dict(color=color, width=2)), row=1, col=1)
                fig.add_trace(go.Scatter(x=x, y=dy, name=f"{name}'", line=dict(color=color, width=2, dash='dash'), showlegend=False), row=1, col=2)
            else:
                fig.add_trace(go.Scatter(x=x, y=y, name=name, line=dict(color=color, width=2)))
        
        fig.update_layout(height=500, legend=dict(orientation="h", yanchor="bottom", y=1.02))
        if show_derivative:
            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5, row=1, col=1)
            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5, row=1, col=2)
            fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5, row=1, col=1)
            fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5, row=1, col=2)
        else:
            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
            fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
        
        st.plotly_chart(fig, use_container_width=True)
    
    with st.expander("💡 激活函数特点说明"):
        st.markdown("""
        | 激活函数 | 输出范围 | 特点 |
        |---------|---------|------|
        | Linear | (-∞, +∞) | 无非线性，多层等价于单层 |
        | Sigmoid | (0, 1) | 适合概率输出，有梯度消失问题 |
        | Tanh | (-1, 1) | 零中心化，比Sigmoid收敛快 |
        | ReLU | [0, +∞) | 计算简单，现代网络首选，有死亡神经元问题 |
        | Leaky ReLU | (-∞, +∞) | 解决ReLU死亡问题 |
        | ELU | (-α, +∞) | 负区域平滑，更好的收敛性 |
        """)


def page_weight_visualization():
    st.header("⚖️ 权重向量可视化")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("权重向量设置")
        
        n_features = st.slider("特征数量", 2, 10, 5)
        
        st.markdown("**调整各维度权重:**")
        weights = []
        for i in range(n_features):
            w = st.slider(f"w{i+1}", -3.0, 3.0, np.random.uniform(-1, 1), 0.1, key=f"w_{i}")
            weights.append(w)
        weights = np.array(weights)
        
        st.subheader("正则化")
        reg_type = st.radio("正则化类型", ["None", "L1 (Lasso)", "L2 (Ridge)"])
        if reg_type != "None":
            lambda_val = st.slider("λ (正则化强度)", 0.0, 2.0, 0.5, 0.1)
        else:
            lambda_val = 0
    
    with col2:
        fig = make_subplots(rows=1, cols=2, subplot_titles=("权重向量", "正则化惩罚"))
        
        colors = ['#1f77b4' if w >= 0 else '#d62728' for w in weights]
        fig.add_trace(
            go.Bar(x=[f"w{i+1}" for i in range(n_features)], y=weights, marker_color=colors, name="权重"),
            row=1, col=1
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)
        
        l1_norm = np.sum(np.abs(weights))
        l2_norm = np.sum(weights ** 2)
        
        if reg_type == "L1 (Lasso)":
            penalty = lambda_val * l1_norm
            penalty_breakdown = lambda_val * np.abs(weights)
        elif reg_type == "L2 (Ridge)":
            penalty = lambda_val * l2_norm
            penalty_breakdown = lambda_val * weights ** 2
        else:
            penalty = 0
            penalty_breakdown = np.zeros_like(weights)
        
        fig.add_trace(
            go.Bar(x=[f"w{i+1}" for i in range(n_features)], y=penalty_breakdown, marker_color='orange', name="惩罚"),
            row=1, col=2
        )
        
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("L1 Norm (Σ|w|)", f"{l1_norm:.3f}")
        col_b.metric("L2 Norm (Σw²)", f"{l2_norm:.3f}")
        col_c.metric("总惩罚项", f"{penalty:.3f}")
        
        st.subheader("L1 vs L2 几何解释")
        theta = np.linspace(0, 2*np.pi, 100)
        
        fig2 = make_subplots(rows=1, cols=2, subplot_titles=("L1 约束 (菱形)", "L2 约束 (圆形)"))
        
        w1_l1 = np.concatenate([np.linspace(0, 1, 25), np.linspace(1, 0, 25), 
                                np.linspace(0, -1, 25), np.linspace(-1, 0, 25)])
        w2_l1 = np.concatenate([np.linspace(1, 0, 25), np.linspace(0, -1, 25), 
                                np.linspace(-1, 0, 25), np.linspace(0, 1, 25)])
        
        fig2.add_trace(go.Scatter(x=w1_l1, y=w2_l1, fill='toself', fillcolor='rgba(255,0,0,0.2)', 
                                  line=dict(color='red', width=2), name='L1'), row=1, col=1)
        
        fig2.add_trace(go.Scatter(x=np.cos(theta), y=np.sin(theta), fill='toself', 
                                  fillcolor='rgba(255,165,0,0.2)', line=dict(color='orange', width=2), name='L2'), row=1, col=2)
        
        if n_features >= 2:
            w1_plot = weights[0] / (np.max(np.abs(weights)) + 0.01)
            w2_plot = weights[1] / (np.max(np.abs(weights)) + 0.01)
            fig2.add_trace(go.Scatter(x=[w1_plot], y=[w2_plot], mode='markers', 
                                      marker=dict(size=15, color='blue', symbol='star'), name='当前权重'), row=1, col=1)
            fig2.add_trace(go.Scatter(x=[w1_plot], y=[w2_plot], mode='markers', 
                                      marker=dict(size=15, color='blue', symbol='star'), showlegend=False), row=1, col=2)
        
        fig2.update_xaxes(range=[-1.5, 1.5])
        fig2.update_yaxes(range=[-1.5, 1.5])
        fig2.update_layout(height=400)
        st.plotly_chart(fig2, use_container_width=True)


def page_neural_network():
    st.header("🧠 神经网络训练可视化")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("网络配置")
        activation_name = st.selectbox("隐藏层激活函数", list(ACTIVATIONS.keys()), index=3)
        hidden_size = st.slider("隐藏层神经元数", 2, 16, 8)
        learning_rate = st.slider("学习率", 0.1, 3.0, 1.0, 0.1)
        epochs = st.slider("训练轮数", 100, 5000, 2000, 100)
        
        st.subheader("数据设置")
        data_type = st.radio("数据类型", ["XOR问题", "圆形分类", "螺旋分类"])
        n_samples = st.slider("样本数量", 50, 500, 200, 50)
        
        train_button = st.button("🚀 开始训练", type="primary", use_container_width=True)
    
    X, y = generate_data(data_type, n_samples)
    
    with col2:
        if train_button or 'nn_results' not in st.session_state:
            with st.spinner("训练中..."):
                results = train_network(X, y, hidden_size, activation_name, learning_rate, epochs)
                st.session_state.nn_results = results
                st.session_state.nn_X = X
                st.session_state.nn_y = y
        
        if 'nn_results' in st.session_state:
            results = st.session_state.nn_results
            X_plot = st.session_state.nn_X
            y_plot = st.session_state.nn_y
            
            fig = make_subplots(rows=1, cols=2, subplot_titles=("训练损失", "决策边界"))
            
            fig.add_trace(go.Scatter(y=results['loss_history'], mode='lines', 
                                     line=dict(color='blue', width=2), name='Loss'), row=1, col=1)
            
            x_min, x_max = X_plot[:, 0].min() - 0.5, X_plot[:, 0].max() + 0.5
            y_min, y_max = X_plot[:, 1].min() - 0.5, X_plot[:, 1].max() + 0.5
            xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
            grid = np.column_stack([xx.ravel(), yy.ravel()])
            Z = results['model'].forward(grid).reshape(xx.shape)
            
            fig.add_trace(go.Contour(x=np.linspace(x_min, x_max, 100), y=np.linspace(y_min, y_max, 100),
                                     z=Z, colorscale='RdBu', showscale=False, opacity=0.6, 
                                     contours=dict(showlines=False)), row=1, col=2)
            fig.add_trace(go.Contour(x=np.linspace(x_min, x_max, 100), y=np.linspace(y_min, y_max, 100),
                                     z=Z, colorscale='RdBu', showscale=False, 
                                     contours=dict(start=0.5, end=0.5, size=0.1), 
                                     line=dict(color='black', width=2)), row=1, col=2)
            
            y_flat = y_plot.flatten()
            fig.add_trace(go.Scatter(x=X_plot[y_flat==0, 0], y=X_plot[y_flat==0, 1], mode='markers',
                                     marker=dict(size=8, color='blue', line=dict(width=1, color='black')), 
                                     name='Class 0'), row=1, col=2)
            fig.add_trace(go.Scatter(x=X_plot[y_flat==1, 0], y=X_plot[y_flat==1, 1], mode='markers',
                                     marker=dict(size=8, color='red', line=dict(width=1, color='black')), 
                                     name='Class 1'), row=1, col=2)
            
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("最终损失", f"{results['loss_history'][-1]:.4f}")
            col_b.metric("准确率", f"{results['accuracy']*100:.1f}%")
            col_c.metric("激活函数", activation_name)


def generate_data(data_type, n_samples):
    np.random.seed(42)
    
    if data_type == "XOR问题":
        X = np.random.randn(n_samples, 2)
        y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int).reshape(-1, 1)
    elif data_type == "圆形分类":
        r1 = np.random.uniform(0, 1, n_samples // 2)
        theta1 = np.random.uniform(0, 2 * np.pi, n_samples // 2)
        X1 = np.column_stack([r1 * np.cos(theta1), r1 * np.sin(theta1)])
        
        r2 = np.random.uniform(1.5, 2.5, n_samples // 2)
        theta2 = np.random.uniform(0, 2 * np.pi, n_samples // 2)
        X2 = np.column_stack([r2 * np.cos(theta2), r2 * np.sin(theta2)])
        
        X = np.vstack([X1, X2])
        y = np.vstack([np.zeros((n_samples // 2, 1)), np.ones((n_samples // 2, 1))])
    else:
        n = n_samples // 2
        theta1 = np.linspace(0, 2*np.pi, n) + np.random.randn(n) * 0.2
        r1 = np.linspace(0.5, 2, n)
        X1 = np.column_stack([r1 * np.cos(theta1), r1 * np.sin(theta1)])
        
        theta2 = np.linspace(0, 2*np.pi, n) + np.pi + np.random.randn(n) * 0.2
        r2 = np.linspace(0.5, 2, n)
        X2 = np.column_stack([r2 * np.cos(theta2), r2 * np.sin(theta2)])
        
        X = np.vstack([X1, X2])
        y = np.vstack([np.zeros((n, 1)), np.ones((n, 1))])
    
    indices = np.random.permutation(len(X))
    return X[indices], y[indices]


class SimpleNN:
    def __init__(self, input_size, hidden_size, output_size, activation_name):
        self.activation = ACTIVATIONS[activation_name]['func']
        self.activation_deriv = ACTIVATIONS[activation_name]['deriv']
        
        np.random.seed(42)
        self.W1 = np.random.randn(input_size, hidden_size) * 0.5
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.5
        self.b2 = np.zeros((1, output_size))
    
    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.activation(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2
    
    def backward(self, X, y, lr):
        m = X.shape[0]
        dz2 = self.a2 - y
        dW2 = (self.a1.T @ dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        da1 = dz2 @ self.W2.T
        dz1 = da1 * self.activation_deriv(self.z1)
        dW1 = (X.T @ dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1


def train_network(X, y, hidden_size, activation_name, learning_rate, epochs):
    nn = SimpleNN(2, hidden_size, 1, activation_name)
    loss_history = []
    
    for _ in range(epochs):
        y_pred = nn.forward(X)
        loss = -np.mean(y * np.log(y_pred + 1e-15) + (1 - y) * np.log(1 - y_pred + 1e-15))
        loss_history.append(loss)
        nn.backward(X, y, learning_rate)
    
    y_pred_final = (nn.forward(X) > 0.5).astype(int)
    accuracy = np.mean(y_pred_final == y)
    
    return {'model': nn, 'loss_history': loss_history, 'accuracy': accuracy}


def page_cnn_visualization():
    st.header("🖼️ CNN 卷积神经网络可视化")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("输入图像")
        image_type = st.selectbox("选择图像", ["边缘检测示例", "渐变图像", "棋盘格", "随机噪声"])
        image_size = st.slider("图像大小", 8, 32, 16)
        
        st.subheader("卷积核设置")
        kernel_type = st.selectbox("卷积核类型", 
            ["自定义", "边缘检测(水平)", "边缘检测(垂直)", "边缘检测(Sobel)", "模糊", "锐化"])
        kernel_size = st.selectbox("卷积核大小", [3, 5], index=0)
        stride = st.slider("步长 (Stride)", 1, 3, 1)
        padding = st.slider("填充 (Padding)", 0, 2, 0)
        
        if kernel_type == "自定义":
            st.markdown("**自定义卷积核:**")
            kernel_values = []
            cols = st.columns(kernel_size)
            for i in range(kernel_size):
                row = []
                for j in range(kernel_size):
                    with cols[j]:
                        val = st.number_input(f"({i},{j})", -5.0, 5.0, 0.0, 0.5, key=f"k_{i}_{j}")
                        row.append(val)
                kernel_values.append(row)
            kernel = np.array(kernel_values)
        else:
            kernel = get_predefined_kernel(kernel_type, kernel_size)
    
    with col2:
        input_image = generate_sample_image(image_type, image_size)
        output_image = apply_convolution(input_image, kernel, stride, padding)
        
        fig = make_subplots(rows=1, cols=3, subplot_titles=("输入图像", f"卷积核 ({kernel_size}x{kernel_size})", "输出特征图"))
        
        fig.add_trace(go.Heatmap(z=input_image[::-1], colorscale='Gray', showscale=False), row=1, col=1)
        fig.add_trace(go.Heatmap(z=kernel[::-1], colorscale='RdBu', showscale=True, zmid=0), row=1, col=2)
        fig.add_trace(go.Heatmap(z=output_image[::-1], colorscale='Viridis', showscale=False), row=1, col=3)
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("输入尺寸", f"{input_image.shape[0]}x{input_image.shape[1]}")
        col_b.metric("输出尺寸", f"{output_image.shape[0]}x{output_image.shape[1]}")
        out_size = (input_image.shape[0] - kernel_size + 2*padding) // stride + 1
        col_c.metric("计算公式", f"({image_size}-{kernel_size}+2×{padding})/{stride}+1={out_size}")
        
        st.subheader("卷积过程动画")
        step = st.slider("卷积步骤", 0, max(0, (output_image.shape[0] * output_image.shape[1]) - 1), 0)
        visualize_conv_step(input_image, kernel, output_image, stride, padding, step)
    
    with st.expander("💡 CNN 核心概念"):
        st.markdown("""
        | 概念 | 说明 |
        |-----|------|
        | **卷积核/滤波器** | 小矩阵，滑动提取局部特征 |
        | **步长 (Stride)** | 卷积核每次移动的像素数 |
        | **填充 (Padding)** | 在图像边缘补零，控制输出尺寸 |
        | **特征图** | 卷积后的输出，表示检测到的特征强度 |
        | **池化** | 下采样，减少参数，增加平移不变性 |
        """)


def get_predefined_kernel(kernel_type, size):
    if kernel_type == "边缘检测(水平)":
        k = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
    elif kernel_type == "边缘检测(垂直)":
        k = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
    elif kernel_type == "边缘检测(Sobel)":
        k = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    elif kernel_type == "模糊":
        k = np.ones((3, 3)) / 9
    elif kernel_type == "锐化":
        k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    else:
        k = np.zeros((3, 3))
    
    if size == 5 and k.shape[0] == 3:
        k_new = np.zeros((5, 5))
        k_new[1:4, 1:4] = k
        k = k_new
    return k


def generate_sample_image(image_type, size):
    if image_type == "边缘检测示例":
        img = np.zeros((size, size))
        img[:, size//2:] = 1
        img[size//3:2*size//3, size//4:3*size//4] = 0.5
    elif image_type == "渐变图像":
        img = np.linspace(0, 1, size).reshape(1, -1).repeat(size, axis=0)
    elif image_type == "棋盘格":
        img = np.zeros((size, size))
        img[::2, ::2] = 1
        img[1::2, 1::2] = 1
    else:
        np.random.seed(42)
        img = np.random.rand(size, size)
    return img


def apply_convolution(image, kernel, stride, padding):
    if padding > 0:
        image = np.pad(image, padding, mode='constant', constant_values=0)
    
    k_size = kernel.shape[0]
    out_size = (image.shape[0] - k_size) // stride + 1
    output = np.zeros((out_size, out_size))
    
    for i in range(out_size):
        for j in range(out_size):
            region = image[i*stride:i*stride+k_size, j*stride:j*stride+k_size]
            output[i, j] = np.sum(region * kernel)
    
    return output


def visualize_conv_step(input_img, kernel, output_img, stride, padding, step):
    if padding > 0:
        padded = np.pad(input_img, padding, mode='constant', constant_values=0)
    else:
        padded = input_img
    
    k_size = kernel.shape[0]
    out_h, out_w = output_img.shape
    
    row = step // out_w
    col = step % out_w
    
    if row >= out_h:
        row = out_h - 1
        col = out_w - 1
    
    fig = make_subplots(rows=1, cols=2, subplot_titles=(f"输入区域 (位置 {row},{col})", "卷积计算"))
    
    fig.add_trace(go.Heatmap(z=padded[::-1], colorscale='Gray', showscale=False), row=1, col=1)
    
    y_start = row * stride
    x_start = col * stride
    fig.add_shape(type="rect", x0=x_start-0.5, y0=padded.shape[0]-y_start-k_size-0.5,
                  x1=x_start+k_size-0.5, y1=padded.shape[0]-y_start-0.5,
                  line=dict(color="red", width=3), row=1, col=1)
    
    region = padded[y_start:y_start+k_size, x_start:x_start+k_size]
    conv_result = region * kernel
    fig.add_trace(go.Heatmap(z=conv_result[::-1], colorscale='RdBu', showscale=True, zmid=0), row=1, col=2)
    
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown(f"**计算**: Σ(输入×卷积核) = **{output_img[row, col]:.3f}**")


def page_rnn_visualization():
    st.header("🔄 RNN 循环神经网络可视化")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("序列设置")
        seq_type = st.selectbox("序列类型", ["正弦波", "方波", "锯齿波", "自定义"])
        seq_length = st.slider("序列长度", 5, 20, 10)
        
        if seq_type == "自定义":
            custom_seq = st.text_input("输入序列 (逗号分隔)", "0.1, 0.5, 0.9, 0.5, 0.1")
            try:
                sequence = np.array([float(x.strip()) for x in custom_seq.split(",")])
            except:
                sequence = np.array([0.1, 0.5, 0.9, 0.5, 0.1])
        else:
            sequence = generate_sequence(seq_type, seq_length)
        
        st.subheader("RNN 参数")
        hidden_size = st.slider("隐藏状态维度", 1, 8, 4)
        
        st.markdown("**权重矩阵:**")
        w_xh = st.slider("W_xh (输入→隐藏)", -2.0, 2.0, 0.5, 0.1)
        w_hh = st.slider("W_hh (隐藏→隐藏)", -1.0, 1.0, 0.8, 0.1)
        w_hy = st.slider("W_hy (隐藏→输出)", -2.0, 2.0, 1.0, 0.1)
        
        activation = st.selectbox("激活函数", ["Tanh", "ReLU", "Sigmoid"])
    
    with col2:
        hidden_states, outputs = run_rnn(sequence, hidden_size, w_xh, w_hh, w_hy, activation)
        
        fig = make_subplots(rows=2, cols=2, 
                           subplot_titles=("输入序列", "隐藏状态演化", "输出序列", "RNN 展开图"),
                           specs=[[{}, {}], [{}, {"type": "scatter"}]])
        
        fig.add_trace(go.Scatter(y=sequence, mode='lines+markers', name='输入', 
                                 line=dict(color='blue', width=2)), row=1, col=1)
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
        for i in range(min(hidden_size, 4)):
            fig.add_trace(go.Scatter(y=hidden_states[:, i], mode='lines', name=f'h[{i}]',
                                     line=dict(color=colors[i], width=2)), row=1, col=2)
        
        fig.add_trace(go.Scatter(y=outputs, mode='lines+markers', name='输出',
                                 line=dict(color='red', width=2)), row=2, col=1)
        fig.add_trace(go.Scatter(y=sequence, mode='lines', name='输入(参考)',
                                 line=dict(color='blue', width=1, dash='dash')), row=2, col=1)
        
        visualize_rnn_unrolled(fig, len(sequence))
        
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("隐藏状态热力图")
        fig2 = go.Figure(data=go.Heatmap(z=hidden_states.T, colorscale='RdBu', zmid=0,
                                         x=[f't={i}' for i in range(len(sequence))],
                                         y=[f'h[{i}]' for i in range(hidden_size)]))
        fig2.update_layout(height=250, xaxis_title="时间步", yaxis_title="隐藏单元")
        st.plotly_chart(fig2, use_container_width=True)
    
    with st.expander("💡 RNN 核心概念"):
        st.markdown("""
        | 概念 | 说明 |
        |-----|------|
        | **隐藏状态 h_t** | 网络的"记忆"，包含历史信息 |
        | **W_xh** | 输入到隐藏层的权重 |
        | **W_hh** | 隐藏层到隐藏层的权重（时间循环） |
        | **W_hy** | 隐藏层到输出的权重 |
        | **梯度消失/爆炸** | W_hh 连乘导致的训练问题 |
        | **LSTM/GRU** | 使用门控机制解决长期依赖问题 |
        """)
        st.latex(r"h_t = \tanh(W_{xh} \cdot x_t + W_{hh} \cdot h_{t-1})")
        st.latex(r"y_t = W_{hy} \cdot h_t")


def generate_sequence(seq_type, length):
    t = np.linspace(0, 2*np.pi, length)
    if seq_type == "正弦波":
        return np.sin(t)
    elif seq_type == "方波":
        return np.sign(np.sin(t))
    else:
        return (t % np.pi) / np.pi


def run_rnn(sequence, hidden_size, w_xh, w_hh, w_hy, activation):
    act_func = {'Tanh': np.tanh, 'ReLU': lambda x: np.maximum(0, x), 'Sigmoid': sigmoid}[activation]
    
    W_xh = np.full((hidden_size, 1), w_xh)
    W_hh = np.eye(hidden_size) * w_hh
    W_hy = np.full((1, hidden_size), w_hy / hidden_size)
    
    h = np.zeros(hidden_size)
    hidden_states = []
    outputs = []
    
    for x in sequence:
        h = act_func(W_xh.flatten() * x + W_hh @ h)
        y = W_hy @ h
        hidden_states.append(h.copy())
        outputs.append(y[0])
    
    return np.array(hidden_states), np.array(outputs)


def visualize_rnn_unrolled(fig, seq_len):
    display_len = min(seq_len, 6)
    x_positions = np.linspace(0, 1, display_len)
    
    for i, x in enumerate(x_positions):
        fig.add_annotation(x=x, y=0.8, text=f"h_{i}", showarrow=False,
                          font=dict(size=12), row=2, col=2)
        fig.add_annotation(x=x, y=0.2, text=f"x_{i}", showarrow=False,
                          font=dict(size=12), row=2, col=2)
        if i < len(x_positions) - 1:
            fig.add_annotation(x=(x + x_positions[i+1])/2, y=0.8, text="→",
                              showarrow=False, font=dict(size=16), row=2, col=2)
    
    fig.update_xaxes(showticklabels=False, showgrid=False, row=2, col=2)
    fig.update_yaxes(showticklabels=False, showgrid=False, range=[0, 1], row=2, col=2)


def page_gat_visualization():
    st.header("🕸️ GAT 图注意力网络可视化")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.subheader("图结构设置")
        graph_type = st.selectbox("图类型", ["社交网络", "分子结构", "随机图", "自定义"])
        n_nodes = st.slider("节点数量", 4, 12, 6)
        
        st.subheader("GAT 参数")
        n_heads = st.slider("注意力头数", 1, 4, 2)
        feature_dim = st.slider("特征维度", 2, 8, 4)
        
        st.subheader("选择节点")
        focus_node = st.selectbox("聚焦节点", list(range(n_nodes)), index=0)
        
        show_attention = st.checkbox("显示注意力权重", value=True)
        attention_temp = st.slider("注意力温度", 0.1, 2.0, 1.0, 0.1)
    
    adj_matrix, node_features, positions = generate_graph(graph_type, n_nodes, feature_dim)
    attention_weights = compute_attention(node_features, adj_matrix, attention_temp)
    
    with col2:
        fig = make_subplots(rows=1, cols=2, subplot_titles=("图结构与注意力", "注意力权重矩阵"),
                           specs=[[{"type": "scatter"}, {"type": "heatmap"}]])
        
        for i in range(n_nodes):
            for j in range(n_nodes):
                if adj_matrix[i, j] > 0:
                    weight = attention_weights[focus_node, j] if i == focus_node else 0.2
                    color = f'rgba(255, 0, 0, {weight})' if i == focus_node else 'rgba(150, 150, 150, 0.3)'
                    width = 1 + weight * 5 if i == focus_node else 1
                    fig.add_trace(go.Scatter(
                        x=[positions[i][0], positions[j][0]],
                        y=[positions[i][1], positions[j][1]],
                        mode='lines', line=dict(color=color, width=width),
                        showlegend=False, hoverinfo='skip'
                    ), row=1, col=1)
        
        node_colors = ['red' if i == focus_node else 'lightblue' for i in range(n_nodes)]
        node_sizes = [25 if i == focus_node else 15 for i in range(n_nodes)]
        
        fig.add_trace(go.Scatter(
            x=[p[0] for p in positions], y=[p[1] for p in positions],
            mode='markers+text', marker=dict(size=node_sizes, color=node_colors, line=dict(width=2, color='black')),
            text=[f'{i}' for i in range(n_nodes)], textposition='middle center',
            textfont=dict(size=10, color='black'), showlegend=False
        ), row=1, col=1)
        
        masked_attention = attention_weights.copy()
        masked_attention[adj_matrix == 0] = np.nan
        
        fig.add_trace(go.Heatmap(
            z=masked_attention, colorscale='Reds', showscale=True,
            x=[f'{i}' for i in range(n_nodes)],
            y=[f'{i}' for i in range(n_nodes)],
            hoverongaps=False
        ), row=1, col=2)
        
        fig.update_layout(height=450)
        fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, row=1, col=1)
        fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, row=1, col=1)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader(f"节点 {focus_node} 的邻居注意力分布")
        neighbors = np.where(adj_matrix[focus_node] > 0)[0]
        if len(neighbors) > 0:
            neighbor_attention = attention_weights[focus_node, neighbors]
            fig2 = go.Figure(go.Bar(
                x=[f'节点 {n}' for n in neighbors],
                y=neighbor_attention,
                marker_color='coral'
            ))
            fig2.update_layout(height=250, xaxis_title="邻居节点", yaxis_title="注意力权重")
            st.plotly_chart(fig2, use_container_width=True)
        
        st.subheader("多头注意力可视化")
        multi_head_attention = compute_multi_head_attention(node_features, adj_matrix, n_heads, attention_temp)
        
        cols = st.columns(n_heads)
        for h in range(n_heads):
            with cols[h]:
                st.markdown(f"**Head {h+1}**")
                head_att = multi_head_attention[h, focus_node, :]
                head_att_masked = head_att.copy()
                head_att_masked[adj_matrix[focus_node] == 0] = 0
                
                fig_head = go.Figure(go.Bar(y=head_att_masked, marker_color=f'rgb({50+h*60}, {100+h*30}, {200-h*40})'))
                fig_head.update_layout(height=150, margin=dict(l=20, r=20, t=20, b=20),
                                       xaxis_title="节点", showlegend=False)
                st.plotly_chart(fig_head, use_container_width=True)
    
    with st.expander("💡 GAT 核心概念"):
        st.markdown("""
        | 概念 | 说明 |
        |-----|------|
        | **图结构** | 节点和边的集合，边表示节点间关系 |
        | **注意力机制** | 动态计算邻居节点的重要性权重 |
        | **多头注意力** | 多组独立注意力，捕获不同类型关系 |
        | **消息传递** | 节点聚合邻居信息更新自身表示 |
        | **邻接矩阵** | 表示图连接关系的矩阵 |
        """)
        st.latex(r"\alpha_{ij} = \frac{\exp(\text{LeakyReLU}(a^T[Wh_i || Wh_j]))}{\sum_{k \in N_i} \exp(\text{LeakyReLU}(a^T[Wh_i || Wh_k]))}")


def generate_graph(graph_type, n_nodes, feature_dim):
    np.random.seed(42)
    
    if graph_type == "社交网络":
        adj = np.zeros((n_nodes, n_nodes))
        for i in range(n_nodes):
            n_connections = np.random.randint(2, min(4, n_nodes))
            connections = np.random.choice([j for j in range(n_nodes) if j != i], 
                                          size=min(n_connections, n_nodes-1), replace=False)
            for j in connections:
                adj[i, j] = adj[j, i] = 1
    elif graph_type == "分子结构":
        adj = np.zeros((n_nodes, n_nodes))
        for i in range(n_nodes - 1):
            adj[i, i+1] = adj[i+1, i] = 1
        if n_nodes > 3:
            adj[0, n_nodes-1] = adj[n_nodes-1, 0] = 1
    elif graph_type == "随机图":
        adj = (np.random.rand(n_nodes, n_nodes) > 0.6).astype(float)
        adj = np.triu(adj, 1)
        adj = adj + adj.T
    else:
        adj = np.ones((n_nodes, n_nodes)) - np.eye(n_nodes)
    
    np.fill_diagonal(adj, 1)
    
    features = np.random.randn(n_nodes, feature_dim)
    
    angles = np.linspace(0, 2*np.pi, n_nodes, endpoint=False)
    positions = [(np.cos(a), np.sin(a)) for a in angles]
    
    return adj, features, positions


def compute_attention(features, adj_matrix, temperature=1.0):
    n_nodes = features.shape[0]
    
    scores = features @ features.T
    scores = scores / temperature
    
    scores[adj_matrix == 0] = -1e9
    
    attention = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    attention = attention / (attention.sum(axis=1, keepdims=True) + 1e-9)
    
    return attention


def compute_multi_head_attention(features, adj_matrix, n_heads, temperature=1.0):
    n_nodes = features.shape[0]
    multi_head = np.zeros((n_heads, n_nodes, n_nodes))
    
    for h in range(n_heads):
        np.random.seed(h)
        W = np.random.randn(features.shape[1], features.shape[1]) * 0.5
        transformed = features @ W
        multi_head[h] = compute_attention(transformed, adj_matrix, temperature)
    
    return multi_head


def main():
    st.title("🔬 机器学习交互实验室")
    st.markdown("---")
    
    st.sidebar.markdown("### 基础模块")
    page = st.sidebar.radio(
        "选择实验模块",
        ["🎯 激活函数可视化", "⚖️ 权重向量与正则化", "🧠 神经网络训练",
         "🖼️ CNN 卷积网络", "🔄 RNN 循环网络", "🕸️ GAT 图注意力"],
        index=0
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("💡 调整左侧参数，右侧图表会实时更新")
    
    if page == "🎯 激活函数可视化":
        page_activation_functions()
    elif page == "⚖️ 权重向量与正则化":
        page_weight_visualization()
    elif page == "🧠 神经网络训练":
        page_neural_network()
    elif page == "🖼️ CNN 卷积网络":
        page_cnn_visualization()
    elif page == "🔄 RNN 循环网络":
        page_rnn_visualization()
    elif page == "🕸️ GAT 图注意力":
        page_gat_visualization()


if __name__ == "__main__":
    main()
