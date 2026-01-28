import pandas as pd
import numpy as np

# 读取CSV文件，假设文件路径正确
df_weights = pd.read_csv('C:/Users/YUNZHOU/Desktop/data final weights.csv')

# 提取final_weight列并转换为numpy数组
weights = df_weights['final_weight'].to_numpy()

# ========== 参数设置 ============
# 设置 q 的值和 tau
q = 3  # 不再使用 q-ROF 算法，改为TOPSIS

# 语言变量映射
lang_map = {
    'EH': (0.9, 0.1),
    'VH': (0.8, 0.0),
    'H': (0.7, 0.3),
    'MH': (0.6, 0.4),
    'M': (0.5, 0.5),
    'ML': (0.4, 0.6),
    'L': (0.3, 0.7),
    'VL': (0.2, 0.8),
    'EL': (0.1, 0.9)
}

# ========== 读取所有专家表单 ==========
file_path = 'C:/Users/YUNZHOU/Desktop/data evaluation.xlsx'  # 更新路径
expert_sheets = [f'e{i}' for i in range(1, 7)]
criteria_order = None
all_data = []

for sheet in expert_sheets:
    df = pd.read_excel(file_path, sheet_name=sheet, index_col=0)
    if criteria_order is None:
        criteria_order = df.index.tolist()
    df = df.loc[criteria_order]
    all_data.append(df)

# ========== 聚合专家意见 ==========
alternatives = all_data[0].columns
aggregated_scores = pd.DataFrame(index=criteria_order, columns=alternatives, dtype=float)

for alt in alternatives:
    for crit in criteria_order:
        score_list = []
        for df in all_data:
            lang = df.loc[crit, alt]
            mu, nu = lang_map[lang]
            score_list.append(mu)  # 使用mu作为决策矩阵的一部分
        aggregated_scores.loc[crit, alt] = np.mean(score_list)  # 聚合

# ========== 标准化决策矩阵 ==========
normalized_scores = aggregated_scores / aggregated_scores.max(axis=0)

# ========== 加权标准化决策矩阵 ==========
weighted_scores = normalized_scores * weights

# ========== 计算理想解和负理想解 ==========
ideal_solution = weighted_scores.max(axis=0)
negative_ideal_solution = weighted_scores.min(axis=0)

# ========== 计算每个选项到理想解和负理想解的距离 ==========
distance_to_ideal = np.sqrt(((weighted_scores - ideal_solution) ** 2).sum(axis=0))
distance_to_negative_ideal = np.sqrt(((weighted_scores - negative_ideal_solution) ** 2).sum(axis=0))

# ========== 计算相似度 ==========
relative_closeness = distance_to_negative_ideal / (distance_to_ideal + distance_to_negative_ideal)

# ========== 输出最终得分 ==========
print("最终得分（TOPSIS方法）：")
for alt, score_val in relative_closeness.items():
    print(f"{alt}: {score_val:.6f}")
