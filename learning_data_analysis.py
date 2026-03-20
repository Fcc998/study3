import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
import sys
import io
warnings.filterwarnings('ignore')

# 设置UTF-8编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# 1. 生成示例数据
# ============================================
def generate_sample_data():
    """生成在线教育学习数据示例"""
    np.random.seed(42)
    
    # 生成30天的数据
    start_date = datetime(2024, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(30)]
    
    data = []
    student_ids = [f'S{str(i).zfill(3)}' for i in range(1, 51)]  # 50个学生
    course_ids = [f'C{str(i).zfill(2)}' for i in range(1, 11)]   # 10门课程
    
    for date in dates:
        # 每天随机选择20-40个学生有学习记录
        daily_students = np.random.choice(student_ids, size=np.random.randint(20, 41), replace=False)
        for student_id in daily_students:
            course_id = np.random.choice(course_ids)
            
            # 生成学习时长（包含一些异常值用于演示清洗）
            duration = np.random.normal(2.5, 1.5)  # 平均2.5小时，标准差1.5
            
            # 故意添加一些异常数据
            if np.random.random() < 0.05:  # 5%的概率为0
                duration = 0
            elif np.random.random() < 0.03:  # 3%的概率超过24小时
                duration = np.random.uniform(25, 30)
            
            duration = max(0, duration)  # 确保非负
            
            # 完成状态（学习时长越长，完成概率越高）
            completion_prob = min(0.95, duration / 5)  # 时长越长，完成率越高
            status = '已完成' if np.random.random() < completion_prob else '未完成'
            
            data.append({
                '学员ID': student_id,
                '课程ID': course_id,
                '学习时长': round(duration, 2),
                '完成状态': status,
                '学习日期': date.strftime('%Y-%m-%d')
            })
    
    df = pd.DataFrame(data)
    df.to_csv('learning_data.csv', index=False, encoding='utf-8-sig')
    print(f"[OK] 已生成 {len(df)} 条学习数据记录")
    return df

# ============================================
# 2. 数据清洗
# ============================================
def clean_data(df):
    """清洗异常数据：时长为0或超过24小时"""
    print("\n" + "="*50)
    print("数据清洗报告")
    print("="*50)
    
    original_count = len(df)
    print(f"原始数据量: {original_count} 条")
    
    # 查看异常数据
    zero_duration = df[df['学习时长'] == 0]
    excessive_duration = df[df['学习时长'] > 24]
    
    print(f"\n异常数据发现:")
    print(f"  - 学习时长为0的记录: {len(zero_duration)} 条")
    print(f"  - 学习时长超过24小时的记录: {len(excessive_duration)} 条")
    
    if len(zero_duration) > 0:
        print(f"\n时长为0的样本:")
        print(zero_duration.head(3).to_string(index=False))
    
    if len(excessive_duration) > 0:
        print(f"\n时长超过24小时的样本:")
        print(excessive_duration.head(3).to_string(index=False))
    
    # 清洗数据：移除异常值
    df_cleaned = df[(df['学习时长'] > 0) & (df['学习时长'] <= 24)].copy()
    cleaned_count = len(df_cleaned)
    removed_count = original_count - cleaned_count
    
    print(f"\n清洗结果:")
    print(f"  - 保留数据: {cleaned_count} 条 ({cleaned_count/original_count*100:.1f}%)")
    print(f"  - 移除数据: {removed_count} 条 ({removed_count/original_count*100:.1f}%)")
    
    # 转换日期格式
    df_cleaned['学习日期'] = pd.to_datetime(df_cleaned['学习日期'])
    df_cleaned['周'] = df_cleaned['学习日期'].dt.isocalendar().week
    df_cleaned['年月日'] = df_cleaned['学习日期'].dt.date
    
    return df_cleaned

# ============================================
# 3. 按周统计平均学习时长
# ============================================
def weekly_analysis(df):
    """按周统计每周平均学习时长"""
    print("\n" + "="*50)
    print("每周平均学习时长统计")
    print("="*50)
    
    weekly_stats = df.groupby('周').agg({
        '学习时长': ['mean', 'sum', 'count'],
        '学员ID': 'nunique'
    }).round(2)
    
    weekly_stats.columns = ['平均学习时长(小时)', '总学习时长(小时)', '学习次数', '活跃学员数']
    weekly_stats = weekly_stats.reset_index()
    
    print(weekly_stats.to_string(index=False))
    
    # 计算总体统计
    overall_avg = df['学习时长'].mean()
    print(f"\n总体平均学习时长: {overall_avg:.2f} 小时/次")
    
    return weekly_stats

# ============================================
# 4. 每日学习时长趋势折线图
# ============================================
def plot_daily_trend(df):
    """绘制每日学习时长趋势折线图"""
    print("\n" + "="*50)
    print("每日学习时长趋势分析")
    print("="*50)
    
    # 按日期统计
    daily_stats = df.groupby('年月日').agg({
        '学习时长': ['sum', 'mean', 'count']
    }).reset_index()
    daily_stats.columns = ['日期', '总学习时长', '平均学习时长', '学习人次']
    daily_stats['日期'] = pd.to_datetime(daily_stats['日期'])
    daily_stats = daily_stats.sort_values('日期')
    
    # 创建图表
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    
    # 图1: 每日总学习时长
    axes[0].plot(daily_stats['日期'], daily_stats['总学习时长'], 
                 marker='o', linewidth=2, markersize=6, color='#2E86AB')
    axes[0].set_title('每日总学习时长趋势', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('日期', fontsize=11)
    axes[0].set_ylabel('总学习时长(小时)', fontsize=11)
    axes[0].grid(True, alpha=0.3)
    axes[0].fill_between(daily_stats['日期'], daily_stats['总学习时长'], alpha=0.3, color='#2E86AB')
    
    # 图2: 每日平均学习时长
    axes[1].plot(daily_stats['日期'], daily_stats['平均学习时长'], 
                 marker='s', linewidth=2, markersize=6, color='#A23B72')
    axes[1].set_title('每日平均学习时长趋势', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('日期', fontsize=11)
    axes[1].set_ylabel('平均学习时长(小时)', fontsize=11)
    axes[1].grid(True, alpha=0.3)
    axes[1].fill_between(daily_stats['日期'], daily_stats['平均学习时长'], alpha=0.3, color='#A23B72')
    
    # 图3: 每日学习人次
    axes[2].plot(daily_stats['日期'], daily_stats['学习人次'], 
                 marker='^', linewidth=2, markersize=6, color='#F18F01')
    axes[2].set_title('每日学习人次趋势', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('日期', fontsize=11)
    axes[2].set_ylabel('学习人次', fontsize=11)
    axes[2].grid(True, alpha=0.3)
    axes[2].fill_between(daily_stats['日期'], daily_stats['学习人次'], alpha=0.3, color='#F18F01')
    
    plt.tight_layout()
    plt.savefig('daily_learning_trend.png', dpi=150, bbox_inches='tight')
    print("[OK] 图表已保存: daily_learning_trend.png")
    plt.show()
    
    # 分析意义
    print("\n分析意义:")
    print("-" * 40)
    
    # 计算趋势
    first_week_avg = daily_stats.head(7)['总学习时长'].mean()
    last_week_avg = daily_stats.tail(7)['总学习时长'].mean()
    trend = "上升" if last_week_avg > first_week_avg else "下降"
    
    print(f"1. 趋势分析: 整体呈现{trend}趋势")
    print(f"   - 第一周平均总时长: {first_week_avg:.1f}小时")
    print(f"   - 最后一周平均总时长: {last_week_avg:.1f}小时")
    
    # 找出峰值和谷值
    max_day = daily_stats.loc[daily_stats['总学习时长'].idxmax()]
    min_day = daily_stats.loc[daily_stats['总学习时长'].idxmin()]
    print(f"\n2. 极值分析:")
    print(f"   - 学习高峰: {max_day['日期'].strftime('%Y-%m-%d')} ({max_day['总学习时长']:.1f}小时)")
    print(f"   - 学习低谷: {min_day['日期'].strftime('%Y-%m-%d')} ({min_day['总学习时长']:.1f}小时)")
    
    # 波动性分析
    volatility = daily_stats['总学习时长'].std()
    print(f"\n3. 波动性分析:")
    print(f"   - 标准差: {volatility:.2f}")
    if volatility < 10:
        print(f"   - 学习时长相对稳定，波动较小")
    elif volatility < 20:
        print(f"   - 学习时长有一定波动，建议关注影响因素")
    else:
        print(f"   - 学习时长波动较大，需要深入分析原因")
    
    return daily_stats

# ============================================
# 5. 课程完成率饼图
# ============================================
def plot_completion_rate(df):
    """绘制课程完成率饼图"""
    print("\n" + "="*50)
    print("课程完成率分析")
    print("="*50)
    
    # 统计完成状态
    completion_counts = df['完成状态'].value_counts()
    completion_pct = df['完成状态'].value_counts(normalize=True) * 100
    
    print("完成状态统计:")
    for status in completion_counts.index:
        print(f"  - {status}: {completion_counts[status]}次 ({completion_pct[status]:.1f}%)")
    
    # 创建饼图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 饼图1: 按次数统计
    colors = ['#4CAF50', '#FF5722']
    wedges, texts, autotexts = axes[0].pie(
        completion_counts.values, 
        labels=completion_counts.index,
        autopct='%1.1f%%',
        colors=colors,
        explode=(0.05, 0),
        shadow=True,
        startangle=90,
        textprops={'fontsize': 12}
    )
    axes[0].set_title('学习次数完成率分布', fontsize=14, fontweight='bold')
    
    # 饼图2: 按学员统计（去重）
    student_completion = df.groupby('学员ID')['完成状态'].apply(
        lambda x: '已完成' if (x == '已完成').sum() / len(x) >= 0.5 else '未完成'
    ).value_counts()
    
    wedges2, texts2, autotexts2 = axes[1].pie(
        student_completion.values,
        labels=student_completion.index,
        autopct='%1.1f%%',
        colors=colors,
        explode=(0.05, 0),
        shadow=True,
        startangle=90,
        textprops={'fontsize': 12}
    )
    axes[1].set_title('学员完成率分布(按人统计)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('completion_rate.png', dpi=150, bbox_inches='tight')
    print("[OK] 图表已保存: completion_rate.png")
    plt.show()
    
    # 饼图优缺点分析
    print("\n饼图展示课程完成率的优缺点分析:")
    print("=" * 50)
    
    print("\n[优点]")
    print("-" * 40)
    print("1. 直观性强")
    print("   - 一眼就能看出完成与未完成的占比关系")
    print("   - 颜色区分明显，易于理解")
    
    print("\n2. 比例清晰")
    print("   - 百分比标注直接显示各部分占比")
    print("   - 适合展示二元分类数据（完成/未完成）")
    
    print("\n3. 视觉效果好")
    print("   - 适合在报告中展示")
    print("   - 非技术人员也能快速理解")
    
    print("\n[缺点]")
    print("-" * 40)
    print("1. 类别限制")
    print("   - 只适合展示2-3个类别")
    print("   - 如果完成状态细分（优秀/良好/及格/不及格），会显得拥挤")
    
    print("\n2. 精确度问题")
    print("   - 相近比例的扇区难以准确比较")
    print("   - 例如 48% 和 52% 在视觉上差异不明显")
    
    print("\n3. 信息密度低")
    print("   - 只能展示比例，无法展示具体数值")
    print("   - 无法展示趋势变化（需要配合其他图表）")
    
    print("\n4. 对比困难")
    print("   - 多个饼图之间难以直接对比")
    print("   - 不适合展示时间序列数据")
    
    print("\n[改进建议]")
    print("-" * 40)
    print("- 可配合柱状图展示具体数值")
    print("- 使用环形图增加中心信息展示")
    print("- 对于时间趋势，建议使用堆叠柱状图或折线图")
    
    return completion_counts

# ============================================
# 主程序
# ============================================
def main():
    print("="*60)
    print("在线教育学习数据分析系统")
    print("="*60)
    
    # 1. 生成数据
    df = generate_sample_data()
    
    # 2. 数据清洗
    df_cleaned = clean_data(df)
    
    # 3. 按周统计
    weekly_stats = weekly_analysis(df_cleaned)
    
    # 4. 每日趋势
    daily_stats = plot_daily_trend(df_cleaned)
    
    # 5. 完成率分析
    completion_stats = plot_completion_rate(df_cleaned)
    
    print("\n" + "="*60)
    print("[OK] 数据分析完成！")
    print("="*60)
    print("\n生成的文件:")
    print("  - learning_data.csv (原始数据)")
    print("  - daily_learning_trend.png (每日趋势图)")
    print("  - completion_rate.png (完成率饼图)")

if __name__ == "__main__":
    main()
