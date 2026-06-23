#!/usr/bin/env python3
"""
面板分析: 2022-2024三年MD&A情绪 → 面板回归

步骤:
  1. 对每年MDA跑词典法情绪
  2. 合并三年CSMAR财务数据
  3. 面板回归: △Tone → △ROA, Firm FE
"""

import csv, re, math
from pathlib import Path
from collections import defaultdict

import jieba
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

BASE = Path(__file__).parent
MDA_DIR = BASE / "mda"
DATA_DIR = BASE / "data"

# ── 加载词典 ──
def load_set(path):
    with open(path) as f:
        return {l.strip() for l in f if l.strip()}

POS = load_set(BASE / "dict_formal_pos.txt")
NEG = load_set(BASE / "dict_formal_neg.txt")

def compute_tone(text):
    words = jieba.lcut(text)
    pos_c = sum(1 for w in words if w in POS)
    neg_c = sum(1 for w in words if w in NEG)
    total = max(len(words), 1)
    if pos_c + neg_c == 0:
        return 0.5, 0.0
    ratio = (pos_c - neg_c) / (pos_c + neg_c)
    net = (pos_c - neg_c) / total
    return ratio, net

# ── 1. 跑三年词典法 ──
print("=" * 60)
print("1. 三年词典法情绪计算")
print("=" * 60)

sentiment = {}  # {stock_code: {year: {tone_ratio, tone_net, ...}}}
for year in [2022, 2023, 2024]:
    files = sorted(MDA_DIR.glob(f"*_{year}_mda.txt"))
    n_ok = 0
    for f in files:
        code = f.name.split('_')[0].zfill(6)
        text = f.read_text(encoding='utf-8')
        if len(text) < 200:
            continue
        ratio, net = compute_tone(text)
        sentiment.setdefault(code, {})[year] = {
            'tone_ratio': round(ratio, 4),
            'tone_net': round(net, 6),
        }
        n_ok += 1
    print(f"  {year}: {n_ok} 只")

# ── 2. 加载三年财务数据 ──
print(f"\n{'='*60}")
print("2. 合并CSMAR财务数据")
print("=" * 60)

# 字段映射: (文件夹关键词, csv列名, 变量名)
FINANCIAL_TABLES = [
    ("盈利能力111601478", {'F050202B': 'roa', 'F050502B': 'roe'}, 'Accper'),
    ("偿债能力111409928", {'F011201A': 'lev'}, 'Accper'),
    ("发展能力111708085", {'F081602C': 'growth'}, 'Accper'),
    ("资产负债表111337075", {'A001000000': 'size'}, 'Accper'),
    ("上市公司基本信息特色指标表110851743", {'AnaAttention': 'analyst'}, 'Accper'),
]

def load_financial_data():
    """加载所有年份的财务数据, 仅保留CSI300成分股"""
    csi300 = set(sentiment.keys())
    fin = defaultdict(lambda: defaultdict(dict))  # fin[code][year] = {roa, lev, ...}

    for folder_keyword, field_map, date_col in FINANCIAL_TABLES:
        matches = [d for d in DATA_DIR.glob("*") if folder_keyword in d.name]
        if not matches:
            continue
        csv_file = list(matches[0].glob("*.csv"))[0]
        with open(csv_file, encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                code = row.get('Stkcd', '').zfill(6)
                if code not in csi300:
                    continue
                accper = row.get(date_col, '')
                year = int(accper[:4])
                if year not in [2022, 2023, 2024]:
                    continue
                typrep = row.get('Typrep', 'A')
                if typrep and typrep != 'A':
                    continue
                source = row.get('Source', '0')
                if source and source != '0':
                    continue
                if code in fin and year in fin[code] and any(k in fin[code][year] for k in field_map):
                    continue
                for csv_col, var_name in field_map.items():
                    val = row.get(csv_col, '')
                    if val and val != '':
                        try:
                            fin[code][year][var_name] = float(val)
                        except ValueError:
                            pass
    return fin

financial = load_financial_data()

# ── 3. 构建面板 ──
print(f"\n{'='*60}")
print("3. 构建面板数据集")
print("=" * 60)

rows = []
for code in sentiment:
    for year in [2022, 2023, 2024]:
        s = sentiment[code].get(year)
        f = financial.get(code, {}).get(year)
        if not s or not f:
            continue
        # 需要至少roa, lev, size, growth
        if 'roa' not in f or 'lev' not in f or 'size' not in f or 'growth' not in f:
            continue
        row = {
            'stock_code': code,
            'year': year,
            'tone_ratio': s['tone_ratio'],
            'tone_net': s['tone_net'],
            'roa': f['roa'],
            'lev': f['lev'],
            'size': f['size'],
            'ln_size': math.log(max(f['size'], 1)),
            'growth': f['growth'],
        }
        if 'roe' in f: row['roe'] = f['roe']
        if 'analyst' in f: row['analyst'] = f['analyst']
        rows.append(row)

df = pd.DataFrame(rows)
print(f"  面板观测: {len(df)} (股票×年)")
print(f"  股票数: {df['stock_code'].nunique()}")
print(f"  年份: {sorted(df['year'].unique())}")

# 添加板块分类
def get_board(c):
    c = str(c)[:3]
    if c in ('600','601','603','605'): return 'SH_Main'
    elif c in ('000','001'): return 'SZ_Main'
    elif c == '002': return 'SME'
    elif c == '300': return 'ChiNext'
    elif c == '688': return 'STAR'
    return 'Other'
df['board'] = df['stock_code'].apply(get_board)

# 添加前一年ROA (lag)
df = df.sort_values(['stock_code', 'year'])
df['roa_lag'] = df.groupby('stock_code')['roa'].shift(1)

# 添加年内变化量 (first difference)
for col in ['tone_ratio', 'tone_net', 'roa', 'lev', 'ln_size', 'growth']:
    df[f'd_{col}'] = df.groupby('stock_code')[col].diff()

# 正常/异常语调分解 (pooled over years)
df_tone = df[['tone_ratio', 'roa', 'ln_size', 'lev', 'growth']].dropna()
X_tone = sm.add_constant(df_tone[['roa', 'ln_size', 'lev', 'growth']])
y_tone = df_tone['tone_ratio']
m_tone = sm.OLS(y_tone, X_tone).fit()
df['normal_tone'] = m_tone.predict(sm.add_constant(df[['roa','ln_size','lev','growth']].fillna(0)))
df['abnormal_tone'] = df['tone_ratio'] - df['normal_tone']

print(f"  语调分解 R²: {m_tone.rsquared:.3f}")

# ── 4. 面板回归 ──
print(f"\n{'='*60}")
print("4. 面板回归")
print("=" * 60)

def panel_reg(y, x_vars, data, title, entity_effects=False, time_effects=True):
    """面板OLS"""
    sub = data[[y] + x_vars].dropna().copy()
    X_vars_clean = [v for v in x_vars if v != 'board']
    X = sub[X_vars_clean]

    # 实体固定效应
    if entity_effects:
        dummies = pd.get_dummies(data.loc[sub.index, 'stock_code'], drop_first=True).astype(float)
        dummies.index = sub.index
        X = pd.concat([X, dummies], axis=1)

    # 时间固定效应
    if time_effects and 'year' not in X_vars_clean:
        yr_dummies = pd.get_dummies(data.loc[sub.index, 'year'], prefix='yr', drop_first=True).astype(float)
        yr_dummies.index = sub.index
        X = pd.concat([X, yr_dummies], axis=1)

    X = sm.add_constant(X)
    y_data = sub[y]
    m = sm.OLS(y_data, X.astype(float)).fit(cov_type='cluster', cov_kwds={'groups': data.loc[sub.index, 'stock_code']})

    n_entities = data.loc[sub.index, 'stock_code'].nunique() if entity_effects else len(sub)
    print(f"\n  [{title}]")
    print(f"  观测: {len(sub)}, 股票: {n_entities}, R²: {m.rsquared:.3f}, AdjR²: {m.rsquared_adj:.3f}")

    # 只打印非FE变量
    key_vars = ['tone_ratio', 'tone_net', 'roa', 'roa_lag', 'normal_tone', 'abnormal_tone',
                'd_tone_ratio', 'd_tone_net', 'd_roa',
                'ln_size', 'lev', 'growth', 'd_ln_size', 'd_lev', 'd_growth']
    for var in X_vars_clean:
        if var in m.params.index:
            p = m.pvalues[var]
            s = '***' if p<0.01 else ('**' if p<0.05 else ('*' if p<0.1 else ''))
            print(f"  {var:<22s} {m.params[var]:>10.6f}  p={p:.4f} {s}")

    return m

# 只保留有连续两年数据的股票
df_panel = df[df['roa_lag'].notna()].copy()
print(f"  面板有效观测: {len(df_panel)}, 股票: {df_panel['stock_code'].nunique()}")

# 方程P1: Pooled OLS — ROA[t] ~ tone[t-1] + ROA[t-1]
panel_reg('roa', ['tone_ratio', 'roa_lag', 'ln_size', 'lev', 'growth', 'board'],
          df_panel, 'P1: Pooled OLS + lag_roa', time_effects=True)

# 方程P2: Entity FE — 跨期ROA变化
panel_reg('roa', ['tone_ratio', 'roa_lag', 'ln_size', 'lev', 'growth'],
          df_panel, 'P2: Entity FE + Year FE', entity_effects=True, time_effects=True)

# 方程P3: First Difference — ΔROA ~ ΔTone
df_diff = df.dropna(subset=['d_tone_ratio', 'd_roa']).copy()
panel_reg('d_roa', ['d_tone_ratio', 'd_ln_size', 'd_lev', 'd_growth'],
          df_diff, 'P3: First Difference — ΔROA ~ ΔTone', time_effects=True)

# 方程P4a: 正常语调 → ROA (不含基础变量，因为normal_tone是它们的线性组合)
panel_reg('roa', ['normal_tone', 'roa_lag'],
          df_panel, 'P4a: 正常语调 → ROA + Entity FE + Year FE',
          entity_effects=True, time_effects=True)

# 方程P4b: 异常语调 → ROA (含基础变量，abnormal_tone与它们正交)
panel_reg('roa', ['abnormal_tone', 'roa_lag', 'ln_size', 'lev', 'growth'],
          df_panel, 'P4b: 异常语调 → ROA + Entity FE + Year FE',
          entity_effects=True, time_effects=True)

# 方程P4c: 两者同时放入 (仅放roa_lag，不放其他基础变量)
panel_reg('roa', ['normal_tone', 'abnormal_tone', 'roa_lag'],
          df_panel, 'P4c: 正常+异常语调 同时放入 + Entity FE + Year FE',
          entity_effects=True, time_effects=True)

# 方程P5: ΔTone → 未来ΔROA (严格的前瞻检验)
df_panel['roa_lead'] = df.groupby('stock_code')['roa'].shift(-1)
df_panel['d_roa_fwd'] = df_panel['roa_lead'] - df_panel['roa']
panel_reg('d_roa_fwd', ['tone_ratio', 'roa', 'ln_size', 'lev', 'growth'],
          df_panel.dropna(subset=['d_roa_fwd']),
          'P5: 前瞻 — 情绪[t] → ΔROA[t→t+1]', time_effects=True)

# ── 5. 汇总 ──
print(f"\n{'='*60}")
print("5. 汇总统计")
print("=" * 60)

print(f"\n逐年tone_ratio均值:")
for y in [2022, 2023, 2024]:
    sub = df[df['year'] == y]['tone_ratio']
    print(f"  {y}: mean={sub.mean():.3f}, std={sub.std():.3f}, n={len(sub)}")

print(f"\n逐年ROA均值:")
for y in [2022, 2023, 2024]:
    sub = df[df['year'] == y]['roa']
    print(f"  {y}: mean={sub.mean():.4f}, std={sub.std():.4f}")

print(f"\ntone_ratio 面板自相关:")
print(f"  tone[t] vs tone[t-1]: r={df_panel['tone_ratio'].corr(df_panel['tone_ratio']):.3f}")

# 语调变化方向与ROA变化方向的一致性
df_diff_valid = df_diff.dropna(subset=['d_tone_ratio', 'd_roa'])
same_dir = ((df_diff_valid['d_tone_ratio'] > 0) & (df_diff_valid['d_roa'] > 0)) | \
           ((df_diff_valid['d_tone_ratio'] < 0) & (df_diff_valid['d_roa'] < 0))
prop = same_dir.sum() / len(same_dir)
print(f"  ΔTone 与 ΔROA 同向比例: {prop:.1%}" if not np.isnan(prop) else "")

print("\n完成!")
