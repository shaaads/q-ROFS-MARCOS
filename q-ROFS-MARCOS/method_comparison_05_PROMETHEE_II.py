import pandas as pd
import numpy as np

# 读取CSV文件，假设文件路径正确
df_weights = pd.read_csv('C:/Users/YUNZHOU/Desktop/data final weights.csv')

# 提取final_weight列并转换为numpy数组
weights = df_weights['final_weight'].to_numpy()

# ========== 参数设置 ===========
q = 3  # 设定 q 的值
tau = 1  # 假设 tau 的值为 1，您可以根据需要修改

# ========== 语言变量映射 ==========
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

        # 聚合 q-ROFWA
        mu_agg = np.mean(mu_list)
        nu_agg = np.mean(nu_list)

        aggregated_mu.loc[crit, alt] = mu_agg
        aggregated_nu.loc[crit, alt] = nu_agg

# ========== 计算正流与负流 ==========
def preference_function(mu, nu, alpha=1):
    # 偏好函数，这里使用一个线性函数作为示例
    return max(0, mu - nu)

def calculate_flows(aggregated_mu, aggregated_nu, weights):
    positive_flows = {}
    negative_flows = {}

    for alt in aggregated_mu.columns:
        positive_flow = 0
        negative_flow = 0

        for crit in aggregated_mu.index:
            pref = preference_function(aggregated_mu.loc[crit, alt], aggregated_nu.loc[crit, alt])
            positive_flow += pref * weights[criteria_order.index(crit)]
            negative_flow += -pref * weights[criteria_order.index(crit)]

        positive_flows[alt] = positive_flow
        negative_flows[alt] = negative_flow

    return positive_flows, negative_flows

# 计算每个替代方案的正流和负流
positive_flows, negative_flows = calculate_flows(aggregated_mu, aggregated_nu, weights)

# ========== 计算总优越性 ==========
def calculate_net_flow(positive_flows, negative_flows):
    net_flows = {}
    for alt in positive_flows.keys():
        net_flows[alt] = positive_flows[alt] - negative_flows[alt]
    return net_flows

# 计算每个替代方案的总优越性
net_flows = calculate_net_flow(positive_flows, negative_flows)

# ========== 排序替代方案 ==========
sorted_alternatives = sorted(net_flows.items(), key=lambda x: x[1], reverse=True)

# ========== 输出最终得分 ==========
print("最终得分（考虑 PROMETHEE II）:")
for alt, net_flow in sorted_alternatives:
    print(f"{alt}: {net_flow:.6f}")
