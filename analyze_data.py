import pandas as pd

file1 = r'd:\混输管线项目代码\exp\Data\data_zhenglizhuang\ZLF108-5.xlsx'
file2 = r'd:\混输管线项目代码\exp\Data\data_zhenglizhuang\ZLF108-6.xlsx'

df1 = pd.read_excel(file1)
df2 = pd.read_excel(file2)

print("=== ZLF108-5.xlsx 分析报告 ===")
print(f"数据形状: {df1.shape}")
print(f"列名: {list(df1.columns)}")
print("\n描述性统计:")
print(df1.describe())
print(f"\n缺失值数量: {df1.isnull().sum().sum()}")
print(f"每列缺失值: \n{df1.isnull().sum()}")

print("\n=== ZLF108-6.xlsx 分析报告 ===")
print(f"数据形状: {df2.shape}")
print(f"列名: {list(df2.columns)}")
print("\n描述性统计:")
print(df2.describe())
print(f"\n缺失值数量: {df2.isnull().sum().sum()}")
print(f"每列缺失值: \n{df2.isnull().sum()}")

print("\n=== 对比分析 ===")
print(f"形状对比: ZLF108-5 {df1.shape} vs ZLF108-6 {df2.shape}")
print(f"列数相同: {len(df1.columns) == len(df2.columns)}")
print(f"列名相同: {set(df1.columns) == set(df2.columns)}")
print("数值差异 (均值):")
for col in ['jk_hy', 'jk_wd', 'label']:
    mean1 = df1[col].mean()
    mean2 = df2[col].mean()
    print(f"{col}: ZLF108-5 {mean1:.4f} vs ZLF108-6 {mean2:.4f} (差值: {mean1 - mean2:.4f})")
print(f"缺失值对比: ZLF108-5 {df1.isnull().sum().sum()} vs ZLF108-6 {df2.isnull().sum().sum()}")