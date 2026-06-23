#!/usr/bin/env python3
"""
FinBERT / BERT 情绪分析：对MD&A文本用深度学习模型打分。

用法:
    python sentiment_bert.py                     # 默认: 用SnowNLP(轻量,CPU可跑)
    python sentiment_bert.py --model finbert      # FinBERT-large (需要A6000)
    python sentiment_bert.py --model bert         # bert-base-chinese 微调版
    python sentiment_bert.py --model all          # 全部方法对比

输出:
    sentiment_bert_scores.csv   — 每只股票的情绪分数
    sentiment_compare.csv       — 与词典法的分歧度对比 (--model all时)
"""

import os, csv, json, argparse, time
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm

# ============================================================
# 配置
# ============================================================
BASE_DIR = Path(__file__).parent
MDA_DIR = BASE_DIR / "mda"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32  # A6000 48GB 可以开到64-128
MAX_LENGTH = 512  # BERT 最大序列长度

# ============================================================
# Method 1: SnowNLP (轻量级，CPU即可)
# ============================================================

def snownlp_sentiment(texts):
    """
    用SnowNLP逐句打分，取均值。
    优点: 无需GPU、中文原生支持、速度极快。
    局限: 非金融专用，对正式文本的语境理解弱于BERT。
    """
    from snownlp import SnowNLP

    scores = []
    for text in tqdm(texts, desc="SnowNLP"):
        # SnowNLP期望短文本，长文本拆句后取均值更稳定
        sentences = text.replace("\n", "。").split("。")
        sent_scores = []
        for s in sentences:
            s = s.strip()
            if len(s) > 5:
                try:
                    sent_scores.append(SnowNLP(s).sentiments)
                except Exception:
                    pass
        if sent_scores:
            scores.append(np.mean(sent_scores))
        else:
            scores.append(0.5)  # 中性
    return scores


# ============================================================
# Method 2: FinBERT (HuggingFace transformers)
# ============================================================

def load_finbert_model():
    """
    加载中文金融BERT模型。

    备选模型 (按推荐顺序):
    1. AI4Finance-FinBERT-Chinese (如果可用)
    2. bert-base-chinese + 自行微调的分类器
    3. uer/roberta-base-finetuned-jd-binary-chinese (电商评论情绪,作为approximation)

    由于中文FinBERT没有单一权威版本，这里使用:
    - 主模型: google-bert/bert-base-chinese
    - 分类头: 用通用中文情绪分类器近似 (lxyuan/distilbert-base-multilingual-cased-sentiments-student)
      或者直接做zero-shot / prompting

    更严谨的做法是用姚加权等(2021)的标注数据微调bert-base-chinese，
    但需要标注数据。作为替代，我们使用以下方案:
    """
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    # 方案A: 多语言情绪模型 (支持中文)
    model_name = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model, "multilingual-sentiment"


def load_chinese_bert_model():
    """
    加载 bert-base-chinese 做特征提取 + 简单的线性分类。
    如果用户有标注数据可微调，这里先给一个推理框架。
    """
    from transformers import AutoTokenizer, AutoModel

    model_name = "google-bert/bert-base-chinese"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model, "bert-base-chinese"


def bert_sentiment(texts, tokenizer, model, model_type, batch_size=BATCH_SIZE):
    """
    用BERT模型对文本列表逐条/批量打分。
    返回 [score1, score2, ...] 范围 [0, 1]
    """
    scores = []

    for i in tqdm(range(0, len(texts), batch_size), desc=f"BERT({model_type})"):
        batch_texts = texts[i:i + batch_size]

        # 截断到 max_length
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():
            if "sentiment" in model_type:
                # 情绪分类模型 (输出 logits: [neg, pos])
                outputs = model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                # 取正面概率 (index=2 为positive, 需确认模型标签映射)
                # lxyuan 模型: 0=negative, 1=neutral, 2=positive
                batch_scores = probs[:, 2].cpu().numpy()
            else:
                # bert-base-chinese: 取 [CLS] 向量，暂无分类头
                # 这里输出占位值，实际使用需先微调
                outputs = model(**inputs)
                cls_embedding = outputs.last_hidden_state[:, 0, :]
                batch_scores = cls_embedding.norm(dim=-1).cpu().numpy()

        scores.extend(batch_scores.tolist())

    return scores


# ============================================================
# Method 3: LLM 打分 (DeepSeek / Qwen 等)
# ============================================================

def llm_sentiment(texts, api_key=None, model_name="deepseek-chat"):
    """
    用LLM API对MD&A文本逐段打分。
    优点: 理解力最强，能处理复杂语义和语调操纵
    缺点: 需要API key，有成本
    """
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key or os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com"
    )

    scores = []
    prompt_template = (
        "你是一个金融分析师。请阅读以下上市公司年报'管理层讨论与分析'章节的摘录，"
        "判断管理层的整体语调是积极、消极还是中性。"
        "请只返回一个0到1之间的数字，0表示非常消极，0.5表示中性，1表示非常积极。"
        "不要返回任何其他文字，只返回数字。\n\n"
        "摘录:\n{text}\n\n语调分数:"
    )

    for text in tqdm(texts, desc="LLM"):
        # 截取前2000字符（API有上下文限制）
        excerpt = text[:2000]
        prompt = prompt_template.format(text=excerpt)

        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=10
            )
            score_str = response.choices[0].message.content.strip()
            score = float(score_str)
            score = max(0.0, min(1.0, score))
            scores.append(score)
        except Exception as e:
            print(f"  LLM error: {e}")
            scores.append(0.5)

    return scores


# ============================================================
# 结果合并与对比
# ============================================================

def load_dict_scores():
    """加载词典法得分"""
    dict_csv = BASE_DIR / "sentiment_scores.csv"
    if not dict_csv.exists():
        print("[警告] 词典法结果不存在，跳过对比")
        return {}
    mapping = {}
    with open(dict_csv, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            key = row['stock_code']
            mapping[key] = {
                'tone_net': float(row['tone_net']),
                'tone_ratio': float(row['tone_ratio']),
                'pos_pct': float(row['pos_pct']),
                'neg_pct': float(row['neg_pct']),
            }
    return mapping


def save_comparison(mda_files, dict_scores, bert_scores, output_path):
    """保存词典法 vs BERT 对比结果"""
    with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow([
            'stock_code', 'stock_name', 'year',
            'dict_tone_net', 'dict_tone_ratio',
            'bert_score',
            'disagreement',
            'chars'
        ])

        for mda_path, b_score in zip(mda_files, bert_scores):
            fname = mda_path.stem
            parts = fname.split('_')
            code = parts[0]
            name = parts[1] if len(parts) > 1 else ''
            year = parts[2] if len(parts) > 2 else ''
            chars = mda_path.stat().st_size

            d = dict_scores.get(code, {})
            dict_tone = d.get('tone_ratio', None)

            if dict_tone is not None and b_score is not None:
                # 分歧度: 词典法tone_ratio在[0,1], BERT score也在[0,1]
                disagreement = abs(dict_tone - b_score)
            else:
                disagreement = None

            writer.writerow([
                code, name, year,
                round(dict_tone, 4) if dict_tone else '',
                round(d.get('tone_net', 0), 6) if d else '',
                round(b_score, 4),
                round(disagreement, 4) if disagreement is not None else '',
                chars
            ])

    print(f"对比结果保存: {output_path}")


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="BERT情绪分析")
    parser.add_argument("--model", type=str, default="snownlp",
                        choices=["snownlp", "finbert", "bert", "llm", "all"],
                        help="模型选择 (默认snownlp, CPU可跑)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help=f"批量大小 (默认{BATCH_SIZE})")
    parser.add_argument("--limit", type=int, default=0,
                        help="限制处理数量 (0=全部)")
    parser.add_argument("--api-key", type=str, default=None,
                        help="LLM API key (--model llm时需要)")
    parser.add_argument("--year", type=str, default=None,
                        help="指定年份，如 2024（默认处理全部文件）")
    args = parser.parse_args()

    print(f"设备: {DEVICE}")
    print(f"模型: {args.model}")
    if args.year:
        print(f"年份过滤: {args.year}")

    # 加载MDA文本
    if args.year:
        mda_files = sorted(MDA_DIR.glob(f"*_{args.year}_mda.txt"))
    else:
        mda_files = sorted(MDA_DIR.glob("*_mda.txt"))
    if args.limit > 0:
        mda_files = mda_files[:args.limit]

    texts = []
    valid_files = []
    for f in mda_files:
        text = f.read_text(encoding='utf-8')
        if len(text) > 100:
            texts.append(text)
            valid_files.append(f)

    print(f"有效MDA文件: {len(texts)}/{len(mda_files)}")

    # 根据模型选择运行
    if args.model == "snownlp":
        scores = snownlp_sentiment(texts)

    elif args.model == "finbert":
        print("加载FinBERT模型...")
        tokenizer, model, mtype = load_finbert_model()
        scores = bert_sentiment(texts, tokenizer, model, mtype, args.batch_size)

    elif args.model == "bert":
        print("[错误] bert-base-chinese 是基础模型，没有情绪分类头，需微调后才可用。")
        print("请改用 --model finbert (多语言情绪分类模型)")
        return

    elif args.model == "llm":
        scores = llm_sentiment(texts, args.api_key)

    elif args.model == "all":
        # 跑全部方法
        print("\n[1/3] SnowNLP...")
        snownlp_scores = snownlp_sentiment(texts)

        print("\n[2/3] FinBERT...")
        tokenizer, model, mtype = load_finbert_model()
        bert_scores_ml = bert_sentiment(texts, tokenizer, model, mtype, args.batch_size)

        print("\n[3/3] 保存对比...")
        dict_scores = load_dict_scores()
        save_comparison(valid_files, dict_scores, bert_scores_ml,
                        BASE_DIR / "sentiment_compare.csv")

        print("\n=== 各方法相关性 ===")
        print(f"  SnowNLP vs FinBERT: {np.corrcoef(snownlp_scores, bert_scores_ml)[0,1]:.3f}")
        return

    # 保存结果
    output_path = BASE_DIR / f"sentiment_{args.model}_scores.csv"
    with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['stock_code', 'stock_name', 'year', 'score', 'chars'])
        for mda_path, score in zip(valid_files, scores):
            fname = mda_path.stem  # e.g. 000002_万 科Ａ_2024_mda
            parts = fname.split('_')
            code = parts[0]
            name = parts[1] if len(parts) > 1 else ''
            year = parts[2] if len(parts) > 2 else ''  # 提取年份
            writer.writerow([code, name, year, round(score, 6), mda_path.stat().st_size])

    print(f"\n结果保存: {output_path} ({len(scores)}行)")
    print(f"分数范围: [{min(scores):.4f}, {max(scores):.4f}]")
    print(f"均值: {np.mean(scores):.4f}, 中位数: {np.median(scores):.4f}")


if __name__ == "__main__":
    main()
