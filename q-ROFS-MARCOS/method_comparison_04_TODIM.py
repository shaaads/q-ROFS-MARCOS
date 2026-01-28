import pandas as pd
import numpy as np

# 读取CSV文件，假设文件路径正确
df_weights = pd.read_csv('C:/Users/YUNZHOU/Desktop/data final weights.csv')

# 提取final_weight列并转换为numpy数组
weights = df_weights['final_weight'].to_numpy()

# ========== 参数设置 ===========
q = 3  # 设定 q 的值
tau = 1  # 假设 tau 的值为 1，您可以根据需要修改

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


# ========== q-ROF 运算 ==========
def qrof_wa(mu_list, nu_list, w):
    epsilon = 1e-10
    mu_q = [max(min(mu ** q, 1.0), 0.0) for mu in mu_list]
    nu_q = [max(min(nu ** q, 1.0), 0.0) for nu in nu_list]

    prod_term = np.prod([max(1 - mu_q[i], epsilon) ** w[i] for i in range(len(w))])
    mu_agg = max(min((1 - prod_term) ** (1 / q), 1.0), 0.0)
    nu_agg = max(min(np.prod([nu_list[i] ** w[i] for i in range(len(w))]), 1.0), 0.0)

    return mu_agg, nu_agg


# ========== 新得分函数 ==========
def score(mu, nu):
    # 使用新的得分公式：S(A) = 1/2 * (mu^q - nu^q + tau^q * (mu^q - nu^q) / (1 + exp(-tau^q * (mu^q - nu^q))))
    mu_q = mu ** q
    nu_q = nu ** q
    score_value = mu_q - nu_q  # 基本得分

    # 使用exp_term来平滑得分
    exp_term = np.exp(-tau ** q * (mu_q - nu_q))
    score_value = score_value + (tau ** q * score_value) / (1 + exp_term)

    return 0.5 * score_value  # 返回最终得分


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
aggregated_mu = pd.DataFrame(index=criteria_order, columns=alternatives, dtype=float)
aggregated_nu = pd.DataFrame(index=criteria_order, columns=alternatives, dtype=float)

for alt in alternatives:
    for crit in criteria_order:
        mu_list = []
        nu_list = []
        for df in all_data:
            lang = df.loc[crit, alt]
            mu, nu = lang_map[lang]
            mu_list.append(mu)
            nu_list.append(nu)

        mu_agg, nu_agg = qrof_wa(mu_list, nu_list, [1 / 6] * 6)
        aggregated_mu.loc[crit, alt] = mu_agg
        aggregated_nu.loc[crit, alt] = nu_agg

# ========== 标准化：C34 为 cost 型 ==========
for alt in alternatives:
    mu = aggregated_mu.loc['C34', alt]
    nu = aggregated_nu.loc['C34', alt]
    aggregated_mu.loc['C34', alt] = nu
    aggregated_nu.loc['C34', alt] = mu

# ========== 计算加权 q-ROFWA 得分 ==========
final_scores = {}
for alt in alternatives:
    mu_list = aggregated_mu[alt].values
    nu_list = aggregated_nu[alt].values
    mu_final, nu_final = qrof_wa(mu_list, nu_list, weights)

    # 使用新的得分函数
    s = score(mu_final, nu_final)

    final_scores[alt] = (s + 1) / 2  # 将 [-1,1] 映射到 [0,1]

# ========== TODIM：构造理想/反理想解 ==========
mu_ai = aggregated_mu.max(axis=1)
nu_ai = aggregated_nu.min(axis=1)
mu_aai = aggregated_mu.min(axis=1)
nu_aai = aggregated_nu.max(axis=1)


# TODIM 方法：计算与理想解和反理想解的距离
def calculate_distance(mu, nu, mu_ref, nu_ref):
    return np.sqrt(np.sum((mu - mu_ref) ** 2 + (nu - nu_ref) ** 2))


# 计算理想解和反理想解的得分
mu_ai_agg, nu_ai_agg = qrof_wa(mu_ai.values, nu_ai.values, weights)
mu_aai_agg, nu_aai_agg = qrof_wa(mu_aai.values, nu_aai.values, weights)

# 计算每个备选方案与理想解和反理想解的距离
distances_to_ai = {}
distances_to_aai = {}

for alt in alternatives:
    mu_alt = aggregated_mu[alt].values
    nu_alt = aggregated_nu[alt].values
    distance_to_ai = calculate_distance(mu_alt, nu_alt, mu_ai_agg, nu_ai_agg)
    distance_to_aai = calculate_distance(mu_alt, nu_alt, mu_aai_agg, nu_aai_agg)

    distances_to_ai[alt] = distance_to_ai
    distances_to_aai[alt] = distance_to_aai

# ========== TODIM 综合得分 ==========
scores_todim = {}
for alt in alternatives:
    score = distances_to_aai[alt] / (distances_to_ai[alt] + distances_to_aai[alt])
    scores_todim[alt] = score

# ========== 输出最终得分 ==========
print("最终得分（基于 TODIM 方法）：")
for alt, score_val in scores_todim.items():
    print(f"{alt}: {score_val:.6f}")
