import numpy as np
import matplotlib.pyplot as plt
from math import pi
import matplotlib.colormaps as cm  # 改用 colormaps

# 新数据
q_values = np.array([1, 2, 3, 5, 7, 10])  # q值，作为图例
stats = np.array([
    [0.514610, 0.521566, 0.537370, 0.538778, 0.485308, 0.513751, 0.539144, 0.524293, 0.516511, 0.535170, 0.557272, 0.564687, 0.526197, 0.554010, 0.571383, 0.578741],  # A1
    [0.521590, 0.524845, 0.538612, 0.542683, 0.490336, 0.516872, 0.541680, 0.527341, 0.519844, 0.539240, 0.562613, 0.569169, 0.534514, 0.561328, 0.578669, 0.585354],  # A2
    [0.514706, 0.514212, 0.524260, 0.530489, 0.486572, 0.507539, 0.528297, 0.516428, 0.509477, 0.526878, 0.548786, 0.553701, 0.526603, 0.548751, 0.564688, 0.570366],  # A3
    [0.497682, 0.493411, 0.498727, 0.506851, 0.476310, 0.489476, 0.503631, 0.495773, 0.488768, 0.501920, 0.520728, 0.523116, 0.506578, 0.521094, 0.535017, 0.539397],  # A4
    [0.489855, 0.484626, 0.487881, 0.495916, 0.473281, 0.482559, 0.492775, 0.487318, 0.480203, 0.489994, 0.506183, 0.506887, 0.496401, 0.506028, 0.518312, 0.521643],  # A5
    [0.488321, 0.483438, 0.485310, 0.491983, 0.476695, 0.482805, 0.489568, 0.486139, 0.479784, 0.486006, 0.498716, 0.497925, 0.492631, 0.497762, 0.507671, 0.509585]   # A6
])

# 转置数据，Axx为一条线，q值为角度
stats = stats.T

# 计算角度
angles = np.linspace(0, 2 * np.pi, len(q_values), endpoint=False).tolist()

# 闭合图形
stats = np.concatenate((stats, stats[:, [0]]), axis=1)
angles += angles[:1]

# 动态生成颜色列表，确保颜色数量足够
num_lines = len(stats)
colors = cm.get_cmap('tab20', num_lines)  # 使用 'tab20' 颜色映射，自动适应线条数量

# 绘图
fig, ax = plt.subplots(figsize=(6, 6))

# 绘制每条曲线，形成多边形
for i in range(len(stats)):
    ax.plot(np.concatenate([angles, [angles[0]]]), np.concatenate([stats[i], [stats[i][0]]]), linewidth=2, linestyle='-', color=colors(i / num_lines), label=f'A{i+1}')  # 形成多边形

    # 在每个点上绘制圆圈以突出显示
    ax.scatter(angles[:-1], stats[i][:-1], color=colors(i / num_lines), s=80, zorder=5)  # s=80 控制圆圈大小

# 设置标签
ax.set_xticks(angles[:-1])
ax.set_xticklabels(q_values, fontsize=10)  # x轴的标签是q值

# 设置rmin和rmax来缩小中心的留白
ax.set_ylim(0.45, 0.6)  # 设置显示的半径范围

# 添加图例
plt.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))

# 显示图形
plt.show()
