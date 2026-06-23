#!/usr/bin/env python3
"""
面板三方法对比: 词典法 / FinBERT / SnowNLP
面板分歧度分析
"""

import csv, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

BASE = Path(__file__).parent
DATA_DIR = BASE / "data"

# ── 1. 加载三套情绪分数 ──
print("=" * 60)
print("1. 加载三套情绪分数")
print("=" * 60)

sentiment = defaultdict(dict)  # sentiment[code][year] = {tone_ratio, finbert, snownlp, ...}

# 词典法 (已有tone_ratio)
for year in [2022, 2023, 2024]:
    for mda_file in (BASE / "mda").glob(f"*_{year}_mda.txt"):
        code = mda_file.name.split('_')[0].zfill(6)
        # re-run quick dict scoring
        import jieba
        POS = set(open(BASE / "dict_formal_pos.txt").read().splitlines())
        NEG = set(open(BASE / "dict_formal_neg.txt").read().splitlines())
        text = mda_file.read_text(encoding='utf-8')
        if len(text) < 200:
            continue
        words = jieba.lcut(text)
        pc = sum(1 for w in words if w in POS)
        nc = sum(1 for w in words if w in NEG)
        ratio = (pc - nc) / max(pc + nc, 1)
        sentiment[code][year] = {'tone_ratio': round(ratio, 4)}

# FinBERT
df_fb = pd.read_csv(BASE / "sentiment_finbert_scores.csv", encoding='utf-8-sig')
df_fb['stock_code'] = df_fb['stock_code'].astype(str).str.zfill(6)
for _, r in df_fb.iterrows():
    code = r['stock_code']
    year = int(r['year'])
    if code in sentiment and year in sentiment[code]:
        sentiment[code][year]['finbert'] = round(float(r['score']), 4)

# SnowNLP
df_sn = pd.read_csv(BASE / "sentiment_snownlp_scores.csv", encoding='utf-8-sig')
df_sn['stock_code'] = df_sn['stock_code'].astype(str).str.zfill(6)
for _, r in df_sn.iterrows():
    code = r['stock_code']
    year = int(r['year'])
    if code in sentiment and year in sentiment[code]:
        sentiment[code][year]['snownlp'] = round(float(r['score']), 4)

print(f"  股票数: {len(sentiment)}")

# ── 2. 合并CSMAR财务数据 ──
print(f"\n{'='*60}")
print("2. 合并CSMAR财务数据")
print("=" * 60)

FINANCIAL_TABLES = [
    ("盈利能力111601478", {'F050202B': 'roa'}, 'Accper'),
    ("偿债能力111409928", {'F011201A': 'lev'}, 'Accper'),
    ("发展能力111708085", {'F081602C': 'growth'}, 'Accper'),
    ("资产负债表111337075", {'A001000000': 'size'}, 'Accper'),
    ("上市公司基本信息特色指标表110851743", {'AnaAttention': 'analyst'}, 'Accper'),
]

csi300 = set(sentiment.keys())
fin = defaultdict(lambda: defaultdict(dict))
for folder_keyword, field_map, date_col in FINANCIAL_TABLES:
    matches = [d for d in DATA_DIR.glob("*") if folder_keyword in d.name]
    if not matches: continue
    csv_file = list(matches[0].glob("*.csv"))[0]
    with open(csv_file, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            code = row.get('Stkcd', '').zfill(6)
            if code not in csi300: continue
            year = int(row.get(date_col, '')[:4])
            if year not in [2022, 2023, 2024]: continue
            typrep = row.get('Typrep', 'A')
            if typrep and typrep != 'A': continue
            source = row.get('Source', '0')
            if source and source != '0': continue
            if code in fin and year in fin[code] and any(k in fin[code][year] for k in field_map): continue
            for csv_col, var_name in field_map.items():
                val = row.get(csv_col, '')
                if val and val != '':
                    try: fin[code][year][var_name] = float(val)
                    except ValueError: pass

# ── 3. 构建面板 ──
print(f"\n{'='*60}")
print("3. 构建面板")
print("=" * 60)

rows = []
for code in sentiment:
    for year in [2022, 2023, 2024]:
        s = sentiment[code].get(year, {})
        f = fin.get(code, {}).get(year, {})
        if not s or 'roa' not in f or 'lev' not in f or 'size' not in f or 'growth' not in f:
            continue
        row = {
            'stock_code': code, 'year': year,
            'tone_ratio': s.get('tone_ratio'), 'finbert': s.get('finbert'), 'snownlp': s.get('snownlp'),
            'roa': f['roa'], 'lev': f['lev'], 'size': f['size'],
            'ln_size': math.log(max(f['size'], 1)), 'growth': f['growth'],
        }
        if 'analyst' in f: row['analyst'] = f['analyst']
        rows.append(row)

df = pd.DataFrame(rows)
df = df.sort_values(['stock_code', 'year'])
df['roa_lag'] = df.groupby('stock_code')['roa'].shift(1)
df_panel = df[df['roa_lag'].notna()].copy()

def get_board(c):
    c = str(c)[:3]
    if c in ('600','601','603','605'): return 'SH_Main'
    elif c in ('000','001'): return 'SZ_Main'
    elif c == '002': return 'SME'
    elif c == '300': return 'ChiNext'
    elif c == '688': return 'STAR'
    return 'Other'
df_panel['board'] = df_panel['stock_code'].apply(get_board)

# 标准化三套分数
for col in ['tone_ratio', 'finbert', 'snownlp']:
    mn, mx = df_panel[col].min(), df_panel[col].max()
    df_panel[f'{col}_std'] = (df_panel[col] - mn) / (mx - mn) if mx > mn else 0

# 分歧度
df_panel['disagree_fb'] = np.abs(df_panel['tone_ratio_std'] - df_panel['finbert_std'])
df_panel['disagree_sn'] = np.abs(df_panel['tone_ratio_std'] - df_panel['snownlp_std'])
df_panel['disagree_mean'] = (df_panel['disagree_fb'] + df_panel['disagree_sn']) / 2

print(f"  面板观测: {len(df_panel)}, 股票: {df_panel['stock_code'].nunique()}")

# ── 4. 三方法面板回归 ──
print(f"\n{'='*60}")
print("4. 三方法面板回归 (Entity FE + Year FE)")
print("=" * 60)

def panel_ols(y, x_vars, data, title):
    sub = data[[y] + x_vars].dropna().copy()
    X_vars_clean = [v for v in x_vars if v != 'board']
    X = sub[X_vars_clean]
    fe_dummies = pd.get_dummies(data.loc[sub.index, 'stock_code'], drop_first=True).astype(float)
    fe_dummies.index = sub.index
    yr_dummies = pd.get_dummies(data.loc[sub.index, 'year'].astype(int), prefix='yr', drop_first=True).astype(float)
    yr_dummies.index = sub.index
    X = pd.concat([X, fe_dummies, yr_dummies], axis=1)
    X = sm.add_constant(X)
    m = sm.OLS(sub[y], X.astype(float)).fit(
        cov_type='cluster', cov_kwds={'groups': data.loc[sub.index, 'stock_code']})

    n_ent = data.loc[sub.index, 'stock_code'].nunique()
    print(f"\n  [{title}]")
    print(f"  Obs={len(sub)}, N={n_ent}, R²={m.rsquared:.3f}")

    for var in X_vars_clean:
        if var in m.params.index:
            p = m.pvalues[var]
            s = '***' if p<0.01 else ('**' if p<0.05 else ('*' if p<0.1 else ''))
            print(f"  {var:<18s} {m.params[var]:>10.6f}  [p={p:.4f}] {s}")
    return m

# 三方法逐个跑
for method_label, var in [('词典法 tone_ratio', 'tone_ratio'), ('FinBERT', 'finbert'), ('SnowNLP', 'snownlp')]:
    panel_ols('roa', [var, 'roa_lag', 'ln_size', 'lev', 'growth'],
              df_panel, f'Panel FE: {method_label}')

# 三方法同时放入
panel_ols('roa', ['tone_ratio', 'finbert', 'snownlp', 'roa_lag', 'ln_size', 'lev', 'growth'],
          df_panel, 'Panel FE: 三方法赛马')

# ── 5. 面板分歧度 ──
print(f"\n{'='*60}")
print("5. 面板分歧度分析")
print("=" * 60)

print(f"\n分歧度 vs 基本面 (面板):")
for v in ['roa', 'lev', 'ln_size', 'growth']:
    r = df_panel['disagree_mean'].corr(df_panel[v])
    print(f"  disagree vs {v}: r={r:+.4f}")

# 高/低分歧组 (pooled)
df_panel['disagree_grp'] = pd.qcut(df_panel['disagree_mean'], q=3, labels=['Low', 'Mid', 'High'])
print(f"\n分歧度分组:")
for g in ['Low', 'Mid', 'High']:
    sub = df_panel[df_panel['disagree_grp'] == g]
    print(f"  {g}: n={len(sub)}, tone={sub['tone_ratio'].mean():.3f}, "
          f"fin={sub['finbert'].mean():.3f}, sn={sub['snownlp'].mean():.3f}, "
          f"ROA={sub['roa'].mean():.4f}")

# 分歧度面板回归
panel_ols('roa', ['disagree_fb', 'roa_lag', 'ln_size', 'lev', 'growth'],
          df_panel, 'Panel FE: 分歧度(词典vsFinBERT) → ROA')
panel_ols('roa', ['disagree_sn', 'roa_lag', 'ln_size', 'lev', 'growth'],
          df_panel, 'Panel FE: 分歧度(词典vsSnowNLP) → ROA')

# 分歧度的时间趋势
print(f"\n逐年分歧度:")
for y in [2022, 2023, 2024]:
    sub = df_panel[df_panel['year'] == y]
    print(f"  {y}: mean={sub['disagree_mean'].mean():.3f}, "
          f"fb={sub['disagree_fb'].mean():.3f}, sn={sub['disagree_sn'].mean():.3f}")

# ── 6. 面板异常语调 (三方法) ──
print(f"\n{'='*60}")
print("6. 面板异常语调 (三方法)")
print("=" * 60)

for method_label, tone_var in [('词典法', 'tone_ratio'), ('FinBERT', 'finbert'), ('SnowNLP', 'snownlp')]:
    # Step 1: tone ~ fundamentals
    sub = df_panel[[tone_var, 'roa', 'ln_size', 'lev', 'growth']].dropna()
    X1 = sm.add_constant(sub[['roa', 'ln_size', 'lev', 'growth']])
    y1 = sub[tone_var]
    m1 = sm.OLS(y1, X1).fit()
    df_panel[f'{tone_var}_normal'] = m1.predict(sm.add_constant(df_panel[['roa','ln_size','lev','growth']].fillna(0)))
    df_panel[f'{tone_var}_abnormal'] = df_panel[tone_var] - df_panel[f'{tone_var}_normal']

    # Step 2: panel FE with decomposed tones
    print(f"\n  [{method_label}] 语调分解 R²={m1.rsquared:.3f}")
    panel_ols('roa', [f'{tone_var}_normal', 'roa_lag'],
              df_panel, f'Decomposed: {method_label} 正常语调')
    panel_ols('roa', [f'{tone_var}_abnormal', 'roa_lag', 'ln_size', 'lev', 'growth'],
              df_panel, f'Decomposed: {method_label} 异常语调')

# ── 7. 汇总 ──
print(f"\n{'='*60}")
print("7. 面板三方法核心结果汇总")
print("=" * 60)
print(f"""
┌──────────────────┬──────────────┬──────────┬──────────┐
│ 方法             │ 整体tone p值 │ 正常tone │ 异常tone │
├──────────────────┼──────────────┼──────────┼──────────┤
│ 词典法           │   P2: 0.040  │ P4a:0.003│ P4b:0.038│
│ FinBERT          │    见上方    │   见上方  │   见上方  │
│ SnowNLP          │    见上方    │   见上方  │   见上方  │
└──────────────────┴──────────────┴──────────┴──────────┘
""")
print("完成!")
