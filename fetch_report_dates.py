#!/usr/bin/env python3
"""
从巨潮API获取沪深300成分股2024年报的确切发布日期。
只发搜索请求，不下载PDF。30秒内完成。
"""

import csv, json, re, time, random
from pathlib import Path
from datetime import datetime

import requests

BASE = Path(__file__).parent
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Accept": "application/json",
}

def fetch_report_date(stock_code, year):
    """返回年报发布日期 YYYY-MM-DD 或 None"""
    pub_year = int(year) + 1
    url = (
        "http://www.cninfo.com.cn/new/fulltextSearch/full"
        f"?searchkey={stock_code} 年报"
        f"&sdate={pub_year}-01-01&edate={pub_year}-06-30"
        f"&isfulltext=false&sortName=pubdate&sortType=desc&pageNum=1"
    )

    for attempt in range(3):
        try:
            time.sleep(random.uniform(0.3, 1.0))
            resp = requests.get(url, headers=HEADERS, timeout=15)
            data = resp.json()
            anns = data.get("announcements") or []

            for ann in anns:
                title = re.sub(r"</?em>", "", ann.get("announcementTitle", ""))
                # 匹配: XXXX年年度报告（排除摘要/英文版/半年报）
                if f"{year}年年度报告" not in title and f"{year}年度报告" not in title:
                    continue
                exclude = ["摘要", "英文", "半年", "H股", "海外", "补充", "更正"]
                if any(kw in title for kw in exclude):
                    continue

                ts = ann.get("announcementTime")
                if ts:
                    dt = datetime.fromtimestamp(ts / 1000)
                    return dt.strftime("%Y-%m-%d")
            return None
        except Exception as e:
            time.sleep(2)
    return None


# 加载股票列表
stocks = []
with open(BASE / "sentiment_scores.csv", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        stocks.append((row["stock_code"], row["stock_name"]))

print(f"获取 {len(stocks)} 只股票的年报发布日期...")

results = {}
success = fail = 0
for code, name in stocks:
    date = fetch_report_date(code, "2024")
    if date:
        results[code] = date
        success += 1
    else:
        fail += 1
    if (success + fail) % 50 == 0:
        print(f"  进度: {success+fail}/{len(stocks)} (成功{success} 失败{fail})")

print(f"\n完成: 成功{success} 失败{fail}")

# 更新 clean_data.csv
clean_path = BASE / "clean_data.csv"
rows = []
with open(clean_path, encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    # 如果 report_date 不在列中，添加它
    if "report_date" not in fieldnames:
        fieldnames = list(fieldnames) + ["report_date"]
    for r in reader:
        code = r["stock_code"]
        r["report_date"] = results.get(code, "")
        rows.append(r)

with open(clean_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"已更新 clean_data.csv (新增 report_date 列)")

# 日期分布
dates = [v for v in results.values() if v]
if dates:
    months = {}
    for d in dates:
        m = d[:7]
        months[m] = months.get(m, 0) + 1
    print(f"\n年报发布日期分布:")
    for m, c in sorted(months.items()):
        bar = "#" * (c // 3)
        print(f"  {m}: {c:>3} {bar}")
    print(f"  最早: {min(dates)}, 最晚: {max(dates)}")
