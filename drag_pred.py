import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from xgboost import XGBRegressor

# 设置 matplotlib 支持中文显示 (可选，视系统而定)
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei'] 
plt.rcParams['axes.unicode_minus'] = False

# ---------------------------
# 1. 读取数据
# ---------------------------
#以此路径为例，请根据实际情况修改
xlsx_path = "/Users/liyang/VScodeProjects/mlnn/drag_data.xlsx" 

# 动态读取：假设最后一列总是 y，前面是 X
def load_sheet(path, sheet_idx):
    df = pd.read_excel(path, sheet_name=sheet_idx, header=None)
    X = df.iloc[:, :-1] # 所有行，除最后一列外的所有列
    y = df.iloc[:, -1].astype(float) # 所有行，最后一列
    return X, y

X_train, y_train = load_sheet(xlsx_path, 0)
X_test, y_test = load_sheet(xlsx_path, 1)

print(f"训练集维度: {X_train.shape}, 测试集维度: {X_test.shape}")

# 自动识别列类型（或者保持你原来的硬编码，如果数据结构固定）
# 这里保持你原来的逻辑，但改用动态索引
numerical_cols = list(range(X_train.shape[1] - 1)) # 假设前 N-1 列是数值
categorical_cols = [X_train.shape[1] - 1]          # 假设倒数第 1 列是分类 (即原来的第30列)

# ---------------------------
# 2. 预处理
# ---------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# 题目要求：交叉验证设置超参
cv = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = "neg_mean_squared_error"

# ---------------------------
# 3. 模型定义与参数网格
# ---------------------------
# 定义模型列表，方便批量处理
models_config = [
    {
        "name": "RandomForest",
        "model": RandomForestRegressor(random_state=42),
        "params": {
            "reg__n_estimators": [50, 100, 200],
            "reg__max_depth": [None, 10, 20]
        }
    },
    {
        "name": "GradientBoosting",
        "model": GradientBoostingRegressor(random_state=42),
        "params": {
            "reg__n_estimators": [100, 200],
            "reg__learning_rate": [0.1, 0.05],
            "reg__max_depth": [3, 5]
        }
    },
    {
        "name": "XGBoost",
        "model": XGBRegressor(objective='reg:squarederror', random_state=42, n_jobs=-1),
        "params": {
            "reg__n_estimators": [100, 200],
            "reg__learning_rate": [0.1, 0.05],
            "reg__max_depth": [3, 5, 7]
        }
    }
]

best_models = {}
results_storage = []

# ---------------------------
# 4. 训练与交叉验证
# ---------------------------
for config in models_config:
    print(f"\n>>> 正在训练: {config['name']} ...")
    
    pipeline = Pipeline([
        ("preproc", preprocessor),
        ("reg", config['model']) # 统一命名步骤为 reg
    ])
    
    gs = GridSearchCV(
        pipeline, 
        config['params'], 
        cv=cv, 
        scoring=scoring, 
        n_jobs=-1, 
        return_train_score=True
    )
    
    gs.fit(X_train, y_train)
    
    print(f"  最佳参数: {gs.best_params_}")
    print(f"  最佳CV均值MSE: {-gs.best_score_:.4f}")
    
    best_models[config['name']] = gs.best_estimator_
    results_storage.append((config['name'], gs))

# ---------------------------
# 5. 最终评估 (核心修改部分)
# ---------------------------
# 题目要求：报告所有测试样本误差的均值及其方差
# 包含：平方误差 (Squared Error) 和 相对误差 (Relative Error)

evaluation_results = []

print("\n" + "="*50)
print("最终测试集评估报告")
print("="*50)

for name, model in best_models.items():
    y_pred = model.predict(X_test)
    
    # 1. 计算平方误差向量 (SE)
    squared_errors = (y_test - y_pred) ** 2
    
    # 2. 计算相对误差向量 (RE) = |y_true - y_pred| / |y_true|
    # 加一个小常数防止除以0
    relative_errors = np.abs((y_test - y_pred) / (np.abs(y_test) + 1e-9))
    
    # 统计指标
    se_mean = np.mean(squared_errors) # 即 MSE
    se_var = np.var(squared_errors)   # 平方误差的方差
    
    re_mean = np.mean(relative_errors) # 平均相对误差 (MAPE 的小数形式)
    re_var = np.var(relative_errors)   # 相对误差的方差
    
    evaluation_results.append({
        "Model": name,
        "SE_Mean (MSE)": se_mean,
        "SE_Variance": se_var,
        "RE_Mean (MAPE)": re_mean,
        "RE_Variance": re_var
    })
    
    print(f"模型: {name}")
    print(f"  - 平方误差 (SE) -> 均值: {se_mean:.4f}, 方差: {se_var:.4f}")
    print(f"  - 相对误差 (RE) -> 均值: {re_mean:.4f}, 方差: {re_var:.4f}")
    print("-" * 30)

# ---------------------------
# 6. 选择最佳模型并保存
# ---------------------------
# 通常以 MSE (SE_Mean) 为标准选择最佳模型
best_model_name = min(evaluation_results, key=lambda x: x["SE_Mean (MSE)"])["Model"]
best_model_obj = best_models[best_model_name]

print(f"\n🏆 综合表现最佳模型: {best_model_name}")

# 保存详细预测结果
y_pred_final = best_model_obj.predict(X_test)
out_df = X_test.reset_index(drop=True).copy()
out_df["y_true"] = y_test.reset_index(drop=True)
out_df["y_pred"] = y_pred_final
out_df["squared_error"] = (y_test.values - y_pred_final) ** 2
out_df["relative_error"] = np.abs((y_test.values - y_pred_final) / (y_test.values + 1e-9))

out_df.to_csv("test_results_detailed.csv", index=False)
print("详细预测结果已保存至 test_results_detailed.csv")

# ---------------------------
# 7. 绘图 (保留你的可视化风格)
# ---------------------------
# 简单的模型对比柱状图
metrics_df = pd.DataFrame(evaluation_results).set_index("Model")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# MSE 对比
metrics_df["SE_Mean (MSE)"].plot(kind="bar", ax=axes[0], color='#3b82f6', rot=0)
axes[0].set_title("Mean Squared Error ")
axes[0].set_ylabel("MSE")
axes[0].grid(axis='y', linestyle='--')

# Relative Error 对比
metrics_df["RE_Mean (MAPE)"].plot(kind="bar", ax=axes[1], color='#10b981', rot=0)
axes[1].set_title("Mean Relative Error")
axes[1].set_ylabel("MRE")
axes[1].grid(axis='y', linestyle='--')

plt.tight_layout()
plt.savefig("final_comparison.png")
plt.show()
