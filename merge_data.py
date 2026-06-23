#!/usr/bin/env python3
"""
CSMAR数据清洗：合并多表、筛选沪深300、对齐sentiment。

输出:
    clean_data.csv  — 主回归数据集（277行 × ~20列）
"""

import csv, re
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).parent
DATA = BASE / "data"

# ============================================================
# 1. 加载沪深300股票代码
# ============================================================
csi300 = set()
with open(BASE / "sentiment_scores.csv", encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        csi300.add(row['stock_code'].zfill(6))

print(f"沪深300成分股（有MDA的）: {len(csi300)}")

# ============================================================
# 2. 加载各CSMAR表 → 筛选2024-12-31 → 筛选CSI300
# ============================================================

def load_csmar(file_path, year="2024"):
    """加载CSMAR CSV，筛年份和CSI300"""
    rows = {}
    path = list(Path(file_path).glob("*.csv"))[0]
    with open(path, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            code = row.get('Stkcd', row.get('Symbol', '')).zfill(6)
            if code not in csi300:
                continue
            accper = row.get('Accper', row.get('Enddate', ''))
            if year not in accper:
                continue
            # 合并报表优先 (Typrep == 'A')
            typrep = row.get('Typrep', 'A')
            if typrep and typrep != 'A':
                continue
            # 定期报告优先 (Source == '0')
            source = row.get('Source', '0')
            if source and source != '0':
                continue
            # 统计口径：只取年末在职人员
            caliber = row.get('StatisticalCaliber', '1')
            if caliber and caliber != '1':
                continue
            # 去重：同股票代码保留第一条
            if code not in rows:
                rows[code] = row
    return rows


print("\n加载CSMAR数据...")

# 盈利能力: ROA, ROE
fi_t5 = load_csmar(DATA / "盈利能力111601478(仅供复旦大学使用)")
print(f"  盈利能力(FI_T5): {len(fi_t5)} stocks")

# 偿债能力: 资产负债率
fi_t1 = load_csmar(DATA / "偿债能力111409928(仅供复旦大学使用)")
print(f"  偿债能力(FI_T1): {len(fi_t1)} stocks")

# 发展能力: 营收增长率
fi_t8 = load_csmar(DATA / "发展能力111708085(仅供复旦大学使用)")
print(f"  发展能力(FI_T8): {len(fi_t8)} stocks")

# 资产负债表: 总资产
fs_combas = load_csmar(DATA / "资产负债表111337075(仅供复旦大学使用)")
print(f"  资产负债表: {len(fs_combas)} stocks")

# 分析师关注度
af = load_csmar(DATA / "上市公司基本信息特色指标表110851743(仅供复旦大学使用)")
print(f"  分析师关注: {len(af)} stocks")

# 高管: 董事人数
cg = load_csmar(DATA / "高管人数、持股及薪酬情况表105943668(仅供复旦大学使用)")
print(f"  高管CG: {len(cg)} stocks")

# 公司文件: 行业、上市日期
co = {}
path = list((DATA / "公司文件111042396(仅供复旦大学使用)").glob("*.csv"))[0]
with open(path, encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        code = row['Stkcd'].zfill(6)
        if code in csi300:
            lst = row.get('Listdt', '')
            if lst:
                co[code] = {
                    'industry_code': row.get('Nnindcd', ''),
                    'industry_name': row.get('Nnindnme', ''),
                    'list_date': lst,
                    'market_type': row.get('Markettype', ''),
                }
print(f"  公司文件(行业): {len(co)} stocks")

# ============================================================
# 3. 提取年报发布日期（从爬虫日志）
# ============================================================

def extract_report_dates(log_path):
    """从crawl.log中提取每家公司的年报公告日期"""
    dates = {}
    if not log_path.exists():
        print(f"  [警告] 日志文件不存在: {log_path}")
        return dates

    with open(log_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 模式: "处理: 000002 万科A (2024年)" 后面伴随 "匹配到: 万科A：2024年年度报告 (XKB)"
    # 日志行格式: [2026-06-14 12:25:01]   匹配到: 万科A：2024年年度报告 (9KB)
    # 无法直接从log提取日期，因为log里没有原始公告日期
    # 但可以从PDF文件名反推: 巨潮URL里包含日期信息

    # 替代方案: 爬虫搜索接口返回的announcementTime字段
    # 日志中记录了 announcementTime 但没特别保存
    # 最可靠办法: 直接从巨潮重新拉一遍日期（已有代码框架）

    return dates


# ============================================================
# 4. 近似年报发布日期
# ============================================================
# 无法从现有数据精确获取，使用合理近似: 2025-04-30（法定截止日）
# 或者: 各公司上年发布日期（如果有）
# 当前方案: 假设所有公司年报在2025年3月31日左右发布（沪深300公司通常较早）

REPORT_DATE_APPROX = "2025-04-15"  # 沪深300公司年报平均发布日期

# ============================================================
# 5. 合并生成主数据集
# ============================================================

print(f"\n合并数据...")

rows = []
missing = {'FI_T5': 0, 'FI_T1': 0, 'FI_T8': 0, 'FS_Combas': 0, 'AF': 0, 'CG': 0, 'CO': 0}

with open(BASE / "sentiment_scores.csv", encoding='utf-8-sig') as f:
    sentiment_data = list(csv.DictReader(f))

for srow in sentiment_data:
    code = srow['stock_code'].zfill(6)

    # 财务数据
    f5 = fi_t5.get(code)
    f1 = fi_t1.get(code)
    f8 = fi_t8.get(code)
    fs = fs_combas.get(code)
    af_row = af.get(code)
    cg_row = cg.get(code)
    co_row = co.get(code)

    if not (f5 and f1 and f8 and fs):
        if not f5: missing['FI_T5'] += 1
        if not f1: missing['FI_T1'] += 1
        if not f8: missing['FI_T8'] += 1
        if not fs: missing['FS_Combas'] += 1
        continue

    # 计算变量
    total_assets = float(fs.get('A001000000', 0) or 0)
    if total_assets <= 0:
        continue

    size = total_assets  # ln applied during regression or in CSV
    lev = float(f1.get('F011201A', None) or 0)
    roa = float(f5.get('F050202B', None) or 0)  # ROA B
    roe = float(f5.get('F050502B', None) or 0)  # ROE B
    growth = float(f8.get('F081602C', None) or 0)  # 营收增长率B

    # 分析师
    analyst = int(float(af_row.get('AnaAttention', 0) or 0)) if af_row else 0

    # 董事人数
    board = int(float(cg_row.get('DirectorNumber', 0) or 0)) if cg_row else 0

    # 行业
    ind_code = co_row.get('industry_code', '') if co_row else ''
    ind_name = co_row.get('industry_name', '') if co_row else ''

    # 上市年限
    list_date = co_row.get('list_date', '2000-01-01') if co_row else '2000-01-01'
    try:
        list_year = datetime.strptime(list_date[:10], '%Y-%m-%d').year
        age = 2025 - list_year
    except Exception:
        age = 15

    # 账面市值比 (BM)
    # 需要市值数据（没有直接下载），用 ROA 和 SIZE 近似或跳过
    # 暂时跳过BM，后续可补充

    row = {
        'stock_code': code,
        'stock_name': srow['stock_name'],
        'tone_net': float(srow['tone_net']),
        'tone_ratio': float(srow['tone_ratio']),
        'pos_pct': float(srow['pos_pct']),
        'neg_pct': float(srow['neg_pct']),
        'pos_count': int(float(srow['pos_count'])),
        'neg_count': int(float(srow['neg_count'])),
        'total_words': int(float(srow['total_words'])),
        'size': size,
        'ln_size': round(__import__('math').log(size), 4),
        'lev': round(lev, 4),
        'roa': round(roa, 4),
        'roe': round(roe, 4),
        'growth': round(growth, 4),
        'analyst': analyst,
        'board': board,
        'age': age,
        'industry_code': ind_code,
        'industry_name': ind_name,
        'report_date_approx': REPORT_DATE_APPROX,
    }
    rows.append(row)

print(f"合并完成: {len(rows)} 条完整记录")

# 缺失统计
print(f"\n缺失原因:")
for k, v in missing.items():
    if v > 0:
        print(f"  {k}: {v} stocks missing")

# ============================================================
# 6. 保存
# ============================================================

fieldnames = [
    'stock_code', 'stock_name',
    'tone_net', 'tone_ratio', 'pos_pct', 'neg_pct',
    'pos_count', 'neg_count', 'total_words',
    'size', 'ln_size', 'lev', 'roa', 'roe', 'growth',
    'analyst', 'board', 'age',
    'industry_code', 'industry_name',
    'report_date_approx',
]

output = BASE / "clean_data.csv"
with open(output, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)

print(f"\n保存: {output} ({len(rows)} 行 × {len(fieldnames)} 列)")
print(f"\n=== 描述性统计 ===")
print(f"  ROA: 均值={sum(r['roa'] for r in rows)/len(rows):.4f}")
print(f"  LEV: 均值={sum(r['lev'] for r in rows)/len(rows):.4f}")
print(f"  GROWTH: 均值={sum(r['growth'] for r in rows)/len(rows):.4f}")
print(f"  tone_ratio: 均值={sum(r['tone_ratio'] for r in rows)/len(rows):.3f}")
