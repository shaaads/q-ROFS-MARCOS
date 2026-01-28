import matplotlib
matplotlib.use('TkAgg')  # 强制使用 TkAgg 后端
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import matplotlib.colors as mcolors

# 读取CSV文件，第一列作为行索引
file_path = r'C:\Users\YUNZHOU\Desktop\mabac_rank_spearman_corr_matrix_inc.csv'
df = pd.read_csv(file_path, index_col=0)

# 转换为数值（防止有字符串）
df = df.apply(pd.to_numeric, errors="coerce").round(3)

# 自定义颜色映射
cmap = mcolors.LinearSegmentedColormap.from_list("my_cmap", [
    "#0C4E9B",  # 深蓝色
    "#6B98C4",  # 浅蓝色
    "#A9C5E1",  # 非常浅蓝色
    "#FFCC00",  # 黄色
    "#CC9900",  # 暗黄色
    "#C00000",  # 红色
    "#631315"   # 深红色
])

# 设置字体为 Arial
plt.rcParams['font.family'] = 'Arial'

# 画热力图
plt.figure(figsize=(10, 8))
sns.set(font_scale=1.0)  # 调整字体比例，减少注释字体大小

sns.heatmap(df,
            annot=True, fmt='.3f',  # 显示三位小数
            annot_kws={"size": 8},  # 数字字体大小
            cmap=cmap, linewidths=0.5,
            cbar_kws={'label': ''})  # 颜色条无标签

# 坐标轴字体和旋转
plt.xticks(rotation=45, ha='right', fontsize=12, fontfamily="Arial")
plt.yticks(rotation=0, fontsize=12, fontfamily="Arial")

# 去掉横纵坐标标题
plt.xlabel("")
plt.ylabel("")

# 整体标题，每个单词首字母大写，不加粗
title_text = "Spearman Rank Correlation Among Weighting Schemes (Single Criterion Increase)"
plt.title(title_text, fontsize=14, fontfamily="Arial")

# 保存并展示
plt.tight_layout()
plt.savefig(r'C:\Users\YUNZHOU\Desktop\correlation_heatmap.png', dpi=300)
plt.show()
