#!/usr/bin/env python3
"""
V2: 整合2025 ROA + 新版行业分类，更新 clean_data.csv
"""

import csv, math
from pathlib import Path

BASE = Path(__file__).parent
DATA = BASE / "data"

# ── 加载 CSI300 ──
csi300 = set()
with open(BASE / "sentiment_scores.csv", encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        csi300.add(row['stock_code'].zfill(6))

# ── 加载旧版 clean_data (已有2024数据+report_date) ──
old_rows = {}
with open(BASE / "clean_data.csv", encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for r in reader:
        old_rows[r['stock_code']] = r

# ── 加载 2025 ROA ──
roa_2025 = {}
path_2025 = list((DATA / "盈利能力112926948(仅供复旦大学使用)").glob("*.csv"))[0]
with open(path_2025, encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        code = row['Stkcd'].zfill(6)
        if code not in csi300:
            continue
        if '2025' not in row.get('Accper', ''):
            continue
        typrep = row.get('Typrep', 'A')
        if typrep and typrep != 'A':
            continue
        # ROA B = 净利润/总资产平均余额（学术惯例用B）
        roa_a = float(row.get('F050201B', 0) or 0)
        roa_b = float(row.get('F050202B', 0) or 0)
        if code not in roa_2025:
            roa_2025[code] = {'roa_2025_a': roa_a, 'roa_2025_b': roa_b}
print(f"2025 ROA: {len(roa_2025)} stocks")

# ── 加载新版行业分类 ──
# 新版TRD_Co字段更多: Indcd, Indnme, Nindcd, Nindnme, Nnindcd, Nnindnme, IndcdZX, IndnmeZX
# Nnindcd/Nnindnme = 2012版证监会行业分类（最新常用）
industry_new = {}
path_ind = list((DATA / "公司文件113229272(仅供复旦大学使用)").glob("*.csv"))[0]
with open(path_ind, encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        code = row['Stkcd'].zfill(6)
        if code not in csi300:
            continue
        # 优先用 Nnindnme (2012版)，其次 Indnme
        ind_name = row.get('Nnindnme', '') or row.get('Indnme', '')
        ind_code = row.get('Nnindcd', '') or row.get('Indcd', '')
        market = row.get('Markettype', '')
        if code not in industry_new:
            industry_new[code] = {
                'ind_name': ind_name,
                'ind_code': ind_code,
                'market_type': market,
            }
print(f"新版行业: {len(industry_new)} stocks (共{csi300.__len__()}只CSI300)")

# ── 合并并输出 ──
def get_board_by_code(code):
    c = code[:3]
    if c in ('600','601','603','605'): return '沪市主板'
    elif c in ('000','001'): return '深市主板'
    elif c == '002': return '中小板'
    elif c == '300': return '创业板'
    elif c == '688': return '科创板'
    return '其他'

rows = []
for code in sorted(csi300):
    old = old_rows.get(code)
    if not old:
        continue  # 之前合并时就没完整财务数据的，跳过

    # 2025 ROA
    r5 = roa_2025.get(code, {})
    roa_2025_val = r5.get('roa_2025_b', None)  # ROA B (平均余额,学术惯例)

    # 行业: 优先新版细类 → 旧版 → 板块近似
    ind = industry_new.get(code, {})
    ind_name = ind.get('ind_name', '') or old.get('industry_name', '')
    ind_code = ind.get('ind_code', '') or old.get('industry_code', '')
    if not ind_name or ind_name == '':
        ind_name = get_board_by_code(code)
        ind_code = get_board_by_code(code)

    row = {
        'stock_code': code,
        'stock_name': old.get('stock_name', ''),
        # 情绪
        'tone_net': float(old['tone_net']),
        'tone_ratio': float(old['tone_ratio']),
        'pos_pct': float(old['pos_pct']),
        'neg_pct': float(old['neg_pct']),
        'pos_count': int(float(old['pos_count'])),
        'neg_count': int(float(old['neg_count'])),
        'total_words': int(float(old['total_words'])),
        # 财务 (2024)
        'size': float(old['size']),
        'ln_size': float(old['ln_size']),
        'lev': float(old['lev']),
        'roa': float(old['roa']),
        'roe': float(old['roe']),
        'growth': float(old['growth']),
        # 财务 (2025)
        'roa_2025': round(roa_2025_val, 6) if roa_2025_val is not None else '',
        # 治理
        'analyst': int(float(old['analyst'])),
        'board': int(float(old['board'])),
        'age': int(float(old['age'])),
        # 行业
        'industry_code': ind_code,
        'industry_name': ind_name,
        # 事件
        'report_date': old.get('report_date', ''),
    }
    rows.append(row)

# ── 输出 ──
fieldnames = list(rows[0].keys())
output = BASE / "clean_data.csv"
with open(output, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

# ── 统计 ──
valid_roa = [r['roa_2025'] for r in rows if r['roa_2025'] != '']
industries = {}
for r in rows:
    ind = r['industry_name'][:20]  # 截断长行业名
    industries[ind] = industries.get(ind, 0) + 1

print(f"\n输出: {output} ({len(rows)}行 × {len(fieldnames)}列)")
print(f"2025 ROA 覆盖率: {len(valid_roa)}/{len(rows)}")
if valid_roa:
    print(f"2025 ROA 均值: {sum(valid_roa)/len(valid_roa):.4f}")

# 行业分布 (Top 15)
print(f"\n行业分布 (Top 15):")
for k, v in sorted(industries.items(), key=lambda x: -x[1])[:15]:
    print(f"  {k}: {v}")

# ROA变化
roa_24 = []
roa_25 = []
for r in rows:
    if r['roa_2025'] != '':
        roa_24.append(r['roa'])
        roa_25.append(r['roa_2025'])
if roa_24:
    print(f"\nROA变化: 2024均值={sum(roa_24)/len(roa_24):.4f} → 2025均值={sum(roa_25)/len(roa_25):.4f}")
