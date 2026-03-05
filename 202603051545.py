import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
import warnings
import io

warnings.filterwarnings('ignore')

# 尝试导入必要的库，处理缺失情况
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False

try:
    from prophet import Prophet
    import logging
    logging.getLogger('prophet').setLevel(logging.ERROR)
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

import streamlit as st

# ==========================================
# 1. 核心功能函数
# ==========================================

def load_data(file):
    """加载数据并提取数值列"""
    if file.name.endswith('.csv'):
        df = pd.read_csv(file)
    elif file.name.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file)
    elif file.name.endswith('.txt'):
        # 尝试多种分隔符
        try:
            df = pd.read_csv(file, sep='\s+', header=None)
            if df.shape[1] == 1:
                df.columns = ['value']
            else:
                df = pd.read_csv(file, header=None)
        except:
            df = pd.read_csv(file, header=None)
    else:
        raise ValueError("不支持的文件格式")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        raise ValueError("文件中未找到数值列")

    # 返回所有数值列的DataFrame
    df_numeric = df[numeric_cols].dropna().reset_index(drop=True)
    return df_numeric

def create_features(data, lag_days=30):
    """构建 XGBoost 特征"""
    df = pd.DataFrame(data)
    df.columns = ['value']
    # 动态调整 lag_days，防止超过数据长度
    actual_lag = min(lag_days, len(data) - 1)
    if actual_lag < 1:
        return pd.DataFrame() # 数据太少无法构建特征
        
    for i in range(1, actual_lag + 1):
        df[f'lag_{i}'] = df['value'].shift(i)
    
    # 滚动窗口也动态调整
    for window in [7, 14, 30]:
        if window < len(data):
            df[f'rolling_mean_{window}'] = df['value'].shift(1).rolling(window=min(window, len(data)-1)).mean()
            df[f'rolling_std_{window}'] = df['value'].shift(1).rolling(window=min(window, len(data)-1)).std()
    
    df = df.dropna()
    return df

def run_xgb_model(train, test, full_series):
    if not XGB_AVAILABLE:
        return None, None, None, "XGBoost 库未安装"
    
    # 动态调整滞后天数，最大不超过训练集长度的 1/3 或 30
    lag_days = min(30, max(1, len(train) // 3))
    
    df_feat = create_features(full_series, lag_days=lag_days)
    if df_feat.empty:
        return None, None, None, "训练集数据不足以构建 XGBoost 特征"
        
    feature_cols = [c for c in df_feat.columns if c != 'value']
    
    # 计算有效的训练集起始点 (减去 dropna 丢失的行)
    valid_train_count = len(train) - lag_days - 2 # 预留一点余量给 rolling window
    
    if valid_train_count <= 0:
        return None, None, None, "训练集长度不足以生成有效特征"

    X_train = df_feat.iloc[:valid_train_count][feature_cols]
    y_train = df_feat.iloc[:valid_train_count]['value']
    
    # 测试集部分
    test_start = valid_train_count
    test_end = test_start + len(test)
    
    # 确保不越界
    if test_end > len(df_feat):
        test_end = len(df_feat)
        
    if test_start >= len(df_feat):
        return None, None, None, "测试集索引超出特征范围"

    X_test = df_feat.iloc[test_start:test_end][feature_cols]
    y_test = df_feat.iloc[test_start:test_end]['value']

    if len(X_test) == 0:
        return None, None, None, "测试集为空"

    model = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.01, subsample=0.8, random_state=42, verbosity=0)
    model.fit(X_train, y_train)
    
    y_pred_test = model.predict(X_test)
    
    # 预测目标点 (下一个点)
    # 需要构建最后一行的特征
    last_vals = full_series.iloc[-(lag_days+5):].values # 多取一点防越界
    new_row = {}
    for i in range(1, lag_days + 1):
        if i <= len(last_vals):
            new_row[f'lag_{i}'] = last_vals[-i]
        else:
            new_row[f'lag_{i}'] = np.nan # 填充缺失
            
    for window in [7, 14, 30]:
        w = min(window, len(last_vals))
        if w > 0:
            new_row[f'rolling_mean_{window}'] = np.mean(last_vals[-w:])
            new_row[f'rolling_std_{window}'] = np.std(last_vals[-w:])
        else:
            new_row[f'rolling_mean_{window}'] = 0
            new_row[f'rolling_std_{window}'] = 0
            
    # 处理可能的 NaN (如果数据太短)
    X_target = pd.DataFrame([new_row])[feature_cols].fillna(method='ffill', axis=1).fillna(0)
    
    try:
        pred_target = model.predict(X_target)[0]
    except:
        pred_target = np.nan
        
    return y_pred_test, pred_target, y_test.values, None

def run_lstm_model(train, test, full_series):
    if not LSTM_AVAILABLE:
        return None, None, None, "TensorFlow 未安装"
    
    # 动态时间步长
    time_steps = min(20, len(train) // 2)
    if time_steps < 2:
        return None, None, None, "训练集太短，无法构建 LSTM 序列"

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train.values.reshape(-1, 1))
    full_scaled = scaler.transform(full_series.values.reshape(-1, 1))

    def create_seq(data, steps):
        X, y = [], []
        for i in range(len(data) - steps):
            X.append(data[i:(i+steps), 0])
            y.append(data[i+steps, 0])
        return np.array(X), np.array(y)

    X_train, y_train = create_seq(train_scaled, time_steps)
    if len(X_train) == 0:
        return None, None, None, "训练序列生成失败"

    X_train = X_train.reshape((X_train.shape[0], time_steps, 1))

    model = Sequential([
        LSTM(32, return_sequences=True, input_shape=(time_steps, 1)),
        Dropout(0.2),
        LSTM(16, return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=15, batch_size=16, verbose=0, callbacks=[EarlyStopping(patience=3)])

    # 评估
    X_full, y_full = create_seq(full_scaled, time_steps)
    if len(X_full) == 0:
        return None, None, None, "全量序列生成失败"
        
    X_full = X_full.reshape((X_full.shape[0], time_steps, 1))
    
    start_idx = len(train) - time_steps
    end_idx = start_idx + len(test)
    
    if end_idx > len(X_full):
        end_idx = len(X_full)
    if start_idx >= len(X_full):
        return None, None, None, "索引越界"
        
    y_pred_scaled = model.predict(X_full, verbose=0)
    y_pred_test = scaler.inverse_transform(y_pred_scaled[start_idx:end_idx]).flatten()
    y_test_actual = scaler.inverse_transform(y_full[start_idx:end_idx].reshape(-1, 1)).flatten()

    # 预测目标
    last_seq = full_scaled[-time_steps:].reshape(1, time_steps, 1)
    pred_target = scaler.inverse_transform(model.predict(last_seq, verbose=0))[0, 0]

    return y_pred_test, pred_target, y_test_actual, None

def run_prophet_model(train, test):
    if not PROPHET_AVAILABLE:
        return None, None, None, "Prophet 未安装"
    
    df_train = pd.DataFrame({
        'ds': pd.date_range(start='2023-01-01', periods=len(train), freq='D'),
        'y': train.values
    })
    
    model = Prophet(changepoint_prior_scale=0.05)
    model.fit(df_train)
    
    future = model.make_future_dataframe(periods=len(test) + 1)
    forecast = model.predict(future)
    
    y_pred_test = forecast['yhat'].iloc[len(train):len(train)+len(test)].values
    pred_target = forecast['yhat'].iloc[-1]
    
    return y_pred_test, pred_target, None, None

# ==========================================
# 2. Streamlit 界面逻辑
# ==========================================

st.set_page_config(page_title="自由参数时间序列预测", layout="wide")
st.title("📊 自由参数时间序列预测平台")
st.markdown("""
**功能特点：**
- 📂 **本地上传**：支持 CSV, Excel, TXT。
- 📊 **数据截取**：可自由选择数据范围（如索引2000~3000）。
- 🎚️ **完全自由**：训练集长度可设为 **任意正整数** (只要不超过数据总量)。
- 🤖 **多模型融合**：自动运行 XGBoost, LSTM, Prophet 并动态加权。
- 📉 **智能适配**：自动根据数据量调整模型参数，防止报错。
""")

uploaded_file = st.file_uploader("1. 上传数据文件", type=['csv', 'xlsx', 'xls', 'txt'])

if uploaded_file:
    try:
        data_df = load_data(uploaded_file)
        total_len = len(data_df)
        numeric_cols = data_df.columns.tolist()
        st.success(f"✅ 数据加载成功！共 **{total_len}** 条记录，包含 **{len(numeric_cols)}** 个数值列：{', '.join(numeric_cols)}")

        # 显示前几行
        with st.expander("查看数据预览"):
            st.dataframe(data_df.head())
            for col in numeric_cols:
                st.write(f"**{col} 数据趋势**")
                st.line_chart(data_df[col])

        st.divider()
        st.subheader("2. 参数设置")

        # 新增：列选择功能
        st.markdown("#### 📊 选择要预测的列")
        selected_cols = st.multiselect(
            "选择一个或多个数值列进行预测",
            options=numeric_cols,
            default=numeric_cols[0] if len(numeric_cols) > 0 else None,
            help="可以选择多个列，系统会为每一列单独进行预测"
        )

        if not selected_cols:
            st.warning("⚠️ 请至少选择一个列进行预测！")
            st.stop()

        st.divider()
        st.markdown("#### 📊 数据范围选择")
        
        # 新增：数据范围截取功能
        st.markdown("#### 📊 数据范围选择")
        col_range1, col_range2 = st.columns(2)
        with col_range1:
            data_start = st.number_input(
                "数据起始索引 (Start Index)",
                min_value=0,
                max_value=total_len - 1,
                value=0,
                step=1,
                help="从哪个索引开始使用数据（0表示从第一条数据开始）"
            )
        with col_range2:
            data_end = st.number_input(
                "数据结束索引 (End Index)",
                min_value=1,
                max_value=total_len,
                value=total_len,
                step=1,
                help="到哪个索引结束（不包含该索引），total_len表示使用全部数据"
            )

        # 验证数据范围
        if data_start >= data_end:
            st.error("❌ 错误：起始索引必须小于结束索引！")
            data_end = data_start + 1

        # 截取数据
        data_df = data_df.iloc[data_start:data_end].reset_index(drop=True)
        total_len = len(data_df)
        st.success(f"✅ 已截取数据，当前使用范围：索引 {data_start} 到 {data_end-1}，共 {total_len} 条记录")
        
        st.divider()
        st.markdown("#### 🎚️ 模型参数设置")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # 训练集长度：最小 10 (保证能构建特征)，最大 total - test - 1
            max_train = total_len - 10 # 预留至少 10 个给测试和预测
            default_train = min(3300, max_train) if total_len > 3300 else max_train
            
            train_size = st.number_input(
                "训练集长度 (Train Size)", 
                min_value=10, 
                max_value=max_train, 
                value=int(default_train), 
                step=1,
                help="您可以输入任意整数，只要 训练集 + 测试集 < 当前数据量"
            )
        
        with col2:
            # 测试集长度
            max_test = total_len - train_size - 1
            if max_test < 1:
                st.error("训练集设置过大，没有剩余空间给测试集和目标预测点！请减小训练集长度。")
                max_test = 1
            
            default_test = min(119, max_test) if max_test >= 119 else max_test
            
            test_size = st.number_input(
                "测试集长度 (Test Size)", 
                min_value=1, 
                max_value=max_test, 
                value=int(default_test), 
                step=1
            )

        # 实时计算剩余空间
        remaining = total_len - train_size - test_size
        target_index = train_size + test_size # 0-based index of the target
        
        if remaining < 1:
            st.error(f"❌ 错误：训练集 ({train_size}) + 测试集 ({test_size}) = {train_size+test_size}，已超过或等于总数据量 ({total_len})，无法进行预测。请调整长度。")
        else:
            # 计算原始数据索引
            original_train_start = data_start
            original_train_end = data_start + train_size - 1
            original_test_start = data_start + train_size
            original_test_end = data_start + target_index - 1
            original_target = data_start + target_index
            
            st.info(f"💡 **配置确认**: 训练集 [原始索引 {original_train_start}:{original_train_end}], 测试集 [原始索引 {original_test_start}:{original_test_end}], **预测目标：原始索引 {original_target}**。剩余数据缓冲：{remaining-1} 条。")
            
            if st.button("🚀 开始运行多模型预测"):
                # 为每个选定的列分别进行预测
                all_results = {}

                for col_name in selected_cols:
                    st.divider()
                    st.write(f"### 📊 正在预测列：{col_name}")

                    # 提取当前列的数据
                    data_series = data_df[col_name]

                    train_series = data_series.iloc[:train_size]
                    test_series = data_series.iloc[train_size:train_size+test_size]
                    full_series = data_series.iloc[:train_size+test_size] # 用于构建特征的历史数据

                    results = {}
                    y_true = test_series.values

                    st.write(f"### 🔄 {col_name} - 模型训练中...")
                    progress_bar = st.progress(0)

                    # 1. XGBoost
                    with st.spinner(f'{col_name} - 运行 XGBoost (自适应特征工程)...'):
                        xgb_test, xgb_target, _, err = run_xgb_model(train_series, test_series, full_series)
                        if err:
                            st.warning(f"⚠️ {col_name} - XGBoost: {err}")
                        else:
                            min_len = min(len(xgb_test), len(y_true))
                            results['XGBoost'] = {'test': xgb_test[:min_len], 'target': xgb_target}
                        progress_bar.progress(33)

                    # 2. LSTM
                    with st.spinner(f'{col_name} - 运行 LSTM (深度序列学习)...'):
                        lstm_test, lstm_target, lstm_y_true, err = run_lstm_model(train_series, test_series, full_series)
                        if err:
                            st.warning(f"⚠️ {col_name} - LSTM: {err}")
                        else:
                            # 对齐长度
                            if 'XGBoost' in results:
                                current_min = min(len(results['XGBoost']['test']), len(lstm_test))
                            else:
                                current_min = len(lstm_test)

                            # 更新所有结果为最短公共长度
                            common_len = current_min
                            if 'XGBoost' in results:
                                results['XGBoost']['test'] = results['XGBoost']['test'][:common_len]
                            results['LSTM'] = {'test': lstm_test[:common_len], 'target': lstm_target}
                            y_true = y_true[:common_len] if 'y_true' in locals() else y_true # 简化处理，统一用最短
                            # 重新截取 y_true 以匹配最短模型
                            # 注意：这里为了简化逻辑，我们在最后统一做一次所有结果的对齐
                        progress_bar.progress(66)

                    # 3. Prophet
                    with st.spinner(f'{col_name} - 运行 Prophet (趋势分解)...'):
                        prop_test, prop_target, _, err = run_prophet_model(train_series, test_series)
                        if err:
                            st.warning(f"⚠️ {col_name} - Prophet: {err}")
                        else:
                            results['Prophet'] = {'test': prop_test, 'target': prop_target}
                        progress_bar.progress(100)

                # ==========================================
                # 3. 结果聚合与加权
                # ==========================================
                if len(results) == 0:
                    st.error("所有模型运行失败，请检查数据或库安装情况。")
                else:
                    # 统一长度：找到所有成功模型测试结果的最小长度
                    min_common_len = min([len(v['test']) for v in results.values()])
                    y_true_final = test_series.values[:min_common_len]
                    
                    for name in results:
                        results[name]['test'] = results[name]['test'][:min_common_len]
                    
                    # 计算 MAE 和 权重
                    weights = {}
                    maes = {}
                    total_inv = 0
                    
                    st.divider()
                    st.subheader("📊 模型性能评估 (基于测试集 MAE)")
                    
                    cols = st.columns(len(results))
                    idx = 0
                    for name, data in results.items():
                        mae = mean_absolute_error(y_true_final, data['test'])
                        maes[name] = mae
                        inv_mae = 1.0 / (mae + 1e-6)
                        weights[name] = inv_mae
                        total_inv += inv_mae
                        
                        with cols[idx]:
                            st.metric(f"{name}", f"MAE: {mae:.6f}", f"权重贡献: {inv_mae:.2f}")
                        idx += 1
                    
                    # 归一化权重
                    for name in weights:
                        weights[name] /= total_inv
                    
                    # 计算集成预测
                    ensemble_pred = 0
                    st.divider()
                    st.subheader(f"🎯 预测结果：第 {target_index+1} 个数据")
                    
                    res_cols = st.columns(len(results) + 1)
                    idx = 0
                    for name, data in results.items():
                        contribution = weights[name] * data['target']
                        ensemble_pred += contribution
                        with res_cols[idx]:
                            st.metric(f"{name}", f"{data['target']:.9f}", f"权重: {weights[name]:.4f}")
                        idx += 1
                    
                    with res_cols[-1]:
                        st.metric("**集成预测**", f"{ensemble_pred:.9f}", delta="Final Result", delta_color="normal")
                    
                    # 可视化
                    st.divider()
                    st.subheader("📈 预测趋势对比")
                    fig, ax = plt.subplots(figsize=(14, 7))
                    
                    # 绘制测试集真实值
                    x_axis = range(train_size, train_size + len(y_true_final))
                    ax.plot(x_axis, y_true_final, label='真实值 (测试集)', color='black', linewidth=2, marker='o', markersize=4)
                    
                    colors = {'XGBoost': 'blue', 'LSTM': 'green', 'Prophet': 'orange'}
                    for name, data in results.items():
                        ax.plot(x_axis, data['test'], label=f'{name} (MAE={maes[name]:.4f})', linestyle='--', color=colors.get(name, 'gray'), alpha=0.7)
                    
                    # 标记预测点
                    target_x = train_size + len(y_true_final) # 下一个点的位置
                    ax.scatter(target_x, ensemble_pred, color='red', s=200, marker='*', zorder=10, label=f'集成预测：{ensemble_pred:.9f}')
                    ax.axvline(x=train_size, color='gray', linestyle=':', label='训练/测试分界')
                    
                    ax.set_title(f'多模型融合预测 - 目标：第 {target_index+1} 个数据 (训练集:{train_size}, 测试集:{len(y_true_final)})')
                    ax.set_xlabel('时间步索引')
                    ax.set_ylabel('数值')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)

                    # 保存当前列的结果
                    all_results[col_name] = {
                        'ensemble_pred': ensemble_pred,
                        'maes': maes,
                        'weights': weights,
                        'individual_results': results
                    }

                # 所有列预测完成后的汇总
                st.divider()
                st.subheader("📋 所有列预测结果汇总")

                # 创建汇总表格
                summary_data = []
                for col_name in selected_cols:
                    if col_name in all_results:
                        summary_data.append({
                            '列名': col_name,
                            '集成预测值': f"{all_results[col_name]['ensemble_pred']:.9f}",
                            'XGBoost预测': f"{all_results[col_name]['individual_results'].get('XGBoost', {}).get('target', 'N/A'):.9f}" if 'XGBoost' in all_results[col_name]['individual_results'] else 'N/A',
                            'LSTM预测': f"{all_results[col_name]['individual_results'].get('LSTM', {}).get('target', 'N/A'):.9f}" if 'LSTM' in all_results[col_name]['individual_results'] else 'N/A',
                            'Prophet预测': f"{all_results[col_name]['individual_results'].get('Prophet', {}).get('target', 'N/A'):.9f}" if 'Prophet' in all_results[col_name]['individual_results'] else 'N/A'
                        })

                summary_df = pd.DataFrame(summary_data)
                st.dataframe(summary_df, use_container_width=True)

                # 下载汇总结果
                csv = summary_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 下载预测结果汇总 (CSV)",
                    data=csv,
                    file_name=f'预测结果汇总_{pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")}.csv',
                    mime='text/csv'
                )

    except Exception as e:
        st.error(f"发生错误：{str(e)}")
        st.exception(e) # 显示详细堆栈以便调试

else:
    st.info("👆 请上传文件以开始分析。支持 CSV, Excel, TXT 格式。")
