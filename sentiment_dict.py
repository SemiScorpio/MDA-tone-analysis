#!/usr/bin/env python3
"""
词典法情绪分析：对MD&A文本计算情绪得分。

用法:
    python sentiment_dict.py              # 处理全部mda目录下的文件
    python sentiment_dict.py --stock 000002  # 单只股票
"""

import os, re, csv, argparse
from pathlib import Path
from collections import Counter

import jieba

# ============================================================
# 配置
# ============================================================
BASE_DIR = Path(__file__).parent
MDA_DIR = BASE_DIR / "mda"
DICT_DIR = BASE_DIR
OUTPUT_CSV = BASE_DIR / "sentiment_scores.csv"

POS_DICT_FILE = DICT_DIR / "dict_formal_pos.txt"
NEG_DICT_FILE = DICT_DIR / "dict_formal_neg.txt"

# ============================================================
# 加载词典
# ============================================================

def load_word_set(path):
    """加载词表到set，用于O(1)查找"""
    with open(path, 'r', encoding='utf-8') as f:
        return {line.strip() for line in f if line.strip()}


print("加载词典...")
POS_WORDS = load_word_set(POS_DICT_FILE)
NEG_WORDS = load_word_set(NEG_DICT_FILE)
print(f"  正面词: {len(POS_WORDS)}")
print(f"  负面词: {len(NEG_WORDS)}")

# ============================================================
# 情绪计算
# ============================================================

def compute_sentiment(text, verbose=False):
    """
    对MD&A文本计算多个情绪指标。

    返回 dict:
        - pos_count, neg_count: 正面/负面词出现次数
        - total_words: 总词数（jieba分词后）
        - tone_net:    (pos - neg) / total    净语调
        - tone_ratio:  (pos - neg) / (pos + neg)  比率语调（不受文章长度影响）
        - pos_pct:     pos / total * 100
        - neg_pct:     neg / total * 100
        - matched_pos: 匹配到的正面词列表（前20个）
        - matched_neg: 匹配到的负面词列表（前20个）
    """
    if not text or len(text) < 100:
        return None

    # 分词
    words = jieba.lcut(text)
    total = len(words)

    # 统计匹配
    pos_count = 0
    neg_count = 0
    matched_pos = []
    matched_neg = []

    for w in words:
        w = w.strip()
        if not w:
            continue
        if w in POS_WORDS:
            pos_count += 1
            matched_pos.append(w)
        elif w in NEG_WORDS:
            neg_count += 1
            matched_neg.append(w)

    if pos_count + neg_count == 0:
        # 没有匹配到任何情绪词
        tone_ratio = 0.0
    else:
        tone_ratio = (pos_count - neg_count) / (pos_count + neg_count)

    tone_net = (pos_count - neg_count) / max(total, 1)

    result = {
        'total_words': total,
        'pos_count': pos_count,
        'neg_count': neg_count,
        'tone_net': round(tone_net, 6),
        'tone_ratio': round(tone_ratio, 4),
        'pos_pct': round(pos_count / max(total, 1) * 100, 4),
        'neg_pct': round(neg_count / max(total, 1) * 100, 4),
    }

    if verbose:
        result['matched_pos'] = '|'.join(dict(Counter(matched_pos).most_common(20)))
        result['matched_neg'] = '|'.join(dict(Counter(matched_neg).most_common(20)))

    return result


# ============================================================
# 主流程
# ============================================================

def process_file(mda_path):
    """处理单个MDA文件，返回(stock_code, stock_name, year, sentiment_dict)"""
    fname = mda_path.stem  # e.g. 000002_万科A_2024_mda
    parts = fname.split('_')
    if len(parts) >= 3:
        stock_code = parts[0]
        stock_name = parts[1]
        year = parts[2]
    else:
        stock_code = fname[:6]
        stock_name = fname
        year = '2024'

    text = mda_path.read_text(encoding='utf-8')
    result = compute_sentiment(text)
    if result is None:
        return None

    result['stock_code'] = stock_code
    result['stock_name'] = stock_name
    result['year'] = year
    result['chars'] = len(text)
    return result


def main():
    parser = argparse.ArgumentParser(description="MD&A词典法情绪分析")
    parser.add_argument("--stock", type=str, default=None, help="单只股票代码")
    parser.add_argument("--verbose", action="store_true", help="输出匹配到的情绪词")
    args = parser.parse_args()

    # 获取文件列表
    if args.stock:
        mda_files = list(MDA_DIR.glob(f"{args.stock}_*.txt"))
    else:
        mda_files = sorted(MDA_DIR.glob("*_mda.txt"))

    if not mda_files:
        print(f"未找到MDA文件: {MDA_DIR}")
        return

    print(f"\n处理 {len(mda_files)} 个MDA文件...")

    # 逐文件处理
    results = []
    for i, mda_path in enumerate(mda_files):
        row = process_file(mda_path)
        if row:
            results.append(row)

        if (i + 1) % 50 == 0:
            print(f"  进度: {i+1}/{len(mda_files)}")

    print(f"  完成: {len(results)}/{len(mda_files)} 有效")

    # 保存CSV
    fieldnames = [
        'stock_code', 'stock_name', 'year', 'chars', 'total_words',
        'pos_count', 'neg_count', 'tone_net', 'tone_ratio',
        'pos_pct', 'neg_pct'
    ]
    if args.verbose:
        fieldnames += ['matched_pos', 'matched_neg']

    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)

    print(f"\n保存: {OUTPUT_CSV} ({len(results)} 行)")

    # 描述性统计
    tones = [r['tone_net'] for r in results]
    tone_ratios = [r['tone_ratio'] for r in results]

    print(f"\n=== 情绪得分分布 ===")
    print(f"  tone_net (净语调): 均值={sum(tones)/len(tones):.4f}, "
          f"中位数={sorted(tones)[len(tones)//2]:.4f}, "
          f"范围=[{min(tones):.4f}, {max(tones):.4f}]")
    print(f"  tone_ratio:        均值={sum(tone_ratios)/len(tone_ratios):.3f}, "
          f"中位数={sorted(tone_ratios)[len(tone_ratios)//2]:.3f}")

    # Top 10 最积极 / 最消极
    sorted_by_tone = sorted(results, key=lambda x: x['tone_ratio'], reverse=True)
    print(f"\n=== 最积极 Top 10 ===")
    for r in sorted_by_tone[:10]:
        print(f"  {r['stock_code']} {r['stock_name']:<8s}  "
              f"tone_ratio={r['tone_ratio']:.3f}  "
              f"pos={r['pos_count']} neg={r['neg_count']}  "
              f"chars={r['chars']}")

    print(f"\n=== 最消极 Top 10 ===")
    for r in sorted_by_tone[-10:]:
        print(f"  {r['stock_code']} {r['stock_name']:<8s}  "
              f"tone_ratio={r['tone_ratio']:.3f}  "
              f"pos={r['pos_count']} neg={r['neg_count']}  "
              f"chars={r['chars']}")


if __name__ == "__main__":
    main()
