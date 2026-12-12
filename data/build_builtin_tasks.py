# -*- coding: utf-8 -*-
# Version: 0.1.0
"""内蔵タスク (japanese / constraint) の生成器。

各 50 問、全プロンプト一意、すべて bench.py の checker で自動採点可能。
パラメータ (題材・数値・指定語) を変えた同型問題で構成し、
問題タイプ間の難易度差が結果を支配しないようにする。
再生成: python3 data/build_builtin_tasks.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---- japanese: 5 タイプ x 10 変種 -----------------------------------------
SUMMARIES = [
    "拡散言語モデルは文章全体を並列に推敲して生成する。自己回帰モデルより速い可能性があるが、品質では劣る場合がある。Apple Siliconでは演算が律速になりやすい。",
    "近所の図書館が改装を終えて再開した。閲覧席は以前の倍に増え、夜10時まで開館する。学習室は事前予約制になった。",
    "今年の米の作柄は平年並みだった。猛暑の影響で一等米の比率は下がったが、収量は前年を上回った。価格は高止まりしている。",
    "新しい登山道が開通した。標高差は800メートルで、途中に水場が2か所ある。冬季は積雪のため通行止めになる。",
    "市は来年度からごみ収集を週2回に減らす。分別区分は変わらない。大型ごみの申込みはオンラインのみになる。",
    "観測史上、今年の夏は平均気温が最も高かった。熱帯夜は42日を数えた。降水量は平年の7割にとどまった。",
    "地元の酒蔵が海外輸出を始めた。輸出先はまずシンガポールと台湾で、現地の飲食店向けに小瓶を出す。生産量は当面増やさない。",
    "橋の補修工事は来月から始まる。工事期間中は片側交互通行になる。完了は来年3月の予定である。",
    "大学の研究チームが新しい触媒を発表した。反応温度を200度下げられるという。実用化には5年ほどかかる見込みだ。",
    "駅前の商店街に新しいパン屋が開店した。朝7時開店で、焼きたての食パンが人気だ。日曜は定休日である。",
]
WORDS = ["拡散モデル", "図書館", "自転車", "味噌汁", "天文台",
         "港町", "実験室", "夕焼け", "郵便局", "雪山"]
DATES = [("会議は2026年12月25日14時に始まる。", "2026-12-25"),
         ("締切は2027年1月9日である。", "2027-01-09"),
         ("発売日は2026年11月3日に決まった。", "2026-11-03"),
         ("点検は2027年2月28日9時から行う。", "2027-02-28"),
         ("申込みは2026年10月17日に締め切られた。", "2026-10-17"),
         ("開幕戦は2027年3月26日に行われる。", "2027-03-26"),
         ("納期は2026年12月1日までとされた。", "2026-12-01"),
         ("誕生日は1990年5月14日である。", "1990-05-14"),
         ("観測は2027年4月8日未明に実施された。", "2027-04-08"),
         ("移転は2026年9月30日に完了した。", "2026-09-30")]
AMOUNTS = [("請求額は12,800円です。", "12800|12,800"),
           ("予算は450,000円に決まった。", "450000|450,000"),
           ("参加費は3,500円である。", "3500|3,500"),
           ("売上は98,200,000円だった。", "98200000|98,200,000"),
           ("家賃は86,000円です。", "86000|86,000"),
           ("修理代は27,450円かかった。", "27450|27,450"),
           ("寄付金は1,000,000円に達した。", "1000000|1,000,000"),
           ("運賃は640円である。", "640"),
           ("見積もりは215,900円だった。", "215900|215,900"),
           ("賞金は5,000,000円に設定された。", "5000000|5,000,000")]
TOPICS = ["猫", "雨の日の散歩", "朝食", "古い時計", "海辺の町",
          "冬の星空", "手紙を書くこと", "山登り", "図書館", "自転車通勤"]


def japanese():
    out = []
    for i in range(10):
        out.append({"task": "japanese", "id": f"jp-sum-{i}",
                    "prompt": "次の文を3つの箇条書きで要約してください。各行は「- 」で始めてください。\n\n" + SUMMARIES[i],
                    "checker": {"type": "bullet_count", "count": 3}})
        out.append({"task": "japanese", "id": f"jp-word-{i}",
                    "prompt": f"「{WORDS[i]}」という語を必ず含めて、50字以内で一文を書いてください。説明は不要です。",
                    "checker": {"type": "contains_all", "words": [WORDS[i]]}})
        out.append({"task": "japanese", "id": f"jp-date-{i}",
                    "prompt": "次の文から日付だけを YYYY-MM-DD 形式で抜き出してください。日付だけを出力してください。\n\n" + DATES[i][0],
                    "checker": {"type": "exact", "value": DATES[i][1]}})
        out.append({"task": "japanese", "id": f"jp-amt-{i}",
                    "prompt": "次の文から金額だけを数字で抜き出してください。数字だけを出力してください。\n\n" + AMOUNTS[i][0],
                    "checker": {"type": "regex", "pattern": AMOUNTS[i][1]}})
        out.append({"task": "japanese", "id": f"jp-topic-{i}",
                    "prompt": f"です・ます調で、{TOPICS[i]}について100字以内で書いてください。",
                    "checker": {"type": "max_chars", "limit": 100}})
    return out


# ---- constraint: 指定語 20 / 文字数 15 / 行頭 15 ---------------------------
TRIPLES = [("海", "時計", "約束"), ("雨", "駅", "手紙"), ("山", "本", "音楽"),
           ("月", "鍵", "旅"), ("雪", "窓", "電話"), ("川", "橋", "自転車"),
           ("森", "灯台", "地図"), ("空", "凧", "笑顔"), ("島", "船", "星"),
           ("砂漠", "水筒", "影"), ("庭", "蜂", "昼寝"), ("城", "階段", "鐘"),
           ("湖", "ボート", "霧"), ("畑", "種", "夕立"), ("港", "荷物", "汽笛"),
           ("洞窟", "懐中電灯", "滴"), ("屋根", "猫", "月明かり"),
           ("市場", "香辛料", "喧騒"), ("雪原", "橇", "息"), ("灯り", "路地", "帰り道")]
LEN_TOPICS = ["朝の散歩", "夕方の海", "雨上がりの庭", "駅前の喫茶店", "冬の朝",
              "夏祭りの夜", "古い本屋", "山の頂上", "港の朝市", "雪の日の窓辺",
              "川沿いの道", "星空の観測", "手作りの朝食", "帰省の列車", "灯台のある岬"]
HEADS = ["あいうえお", "かきくけこ", "さしすせそ", "たちつてと", "なにぬねの",
         "はひふへほ", "まみむめも", "やゆよらり", "るれろわを", "んあいうえ",
         "おかきくけ", "こさしすせ", "そたちつて", "となにぬね", "のはひふへ"]


def constraint():
    out = []
    for i, words in enumerate(TRIPLES):
        out.append({"task": "constraint", "id": f"cons-words-{i}",
                    "prompt": "次の3語をすべて含む200字以内の短い文章を書いてください: "
                              + "、".join(words) + "。文章だけを出力してください。",
                    "checker": {"type": "contains_all", "words": list(words)}})
    for i, topic in enumerate(LEN_TOPICS):
        target = (50, 80, 100)[i % 3]
        out.append({"task": "constraint", "id": f"cons-len-{i}",
                    "prompt": f"ちょうど{target}字（空白と改行を除く）で、{topic}について書いてください。文章だけを出力してください。",
                    "checker": {"type": "char_count", "target": target, "tol": 5}})
    for i, heads in enumerate(HEADS):
        out.append({"task": "constraint", "id": f"cons-heads-{i}",
                    "prompt": "5行の詩を書いてください。各行の最初の文字が順に「"
                              + "、".join(heads) + "」になるようにしてください。詩だけを出力してください。",
                    "checker": {"type": "line_heads", "heads": heads}})
    return out




# ---- bilingual: 同じ課題の日本語版と英語版の対訳ペア 50組 -----------------
# ベースが英語のモデルは英語が得なはずで、ja-en の差そのものが測定対象。
# DiffusionGemma (多言語) の ja-en 差を対照に置くことで、
# 「課題の難しさ」と「日本語ゆえの崩壊」を切り分ける。
SUMMARIES_EN = [
    "Diffusion language models generate text by refining the whole passage in parallel. They may be faster than autoregressive models, but quality can be lower. On Apple Silicon they tend to be compute-bound.",
    "The neighborhood library reopened after renovation. Reading seats have doubled, and it now stays open until 10 p.m. Study rooms require advance reservations.",
    "This year's rice harvest was about average. The share of first-grade rice fell due to extreme heat, but total yield exceeded last year's. Prices remain high.",
    "A new mountain trail has opened. The elevation gain is 800 meters, with two water sources along the way. It closes in winter due to snow.",
    "The city will reduce garbage collection to twice a week from next fiscal year. Sorting categories will not change. Large-item pickup applications will be online only.",
    "This summer was the hottest on record. There were 42 tropical nights. Rainfall was only 70 percent of average.",
    "A local sake brewery has begun exporting overseas. The first destinations are Singapore and Taiwan, with small bottles for restaurants. Production volume will not increase for now.",
    "Bridge repair work starts next month. Traffic will alternate on one lane during construction. Completion is scheduled for next March.",
    "A university research team announced a new catalyst. It can lower reaction temperatures by 200 degrees. Practical use is expected to take about five years.",
    "A new bakery opened in the shopping street by the station. It opens at 7 a.m., and its fresh bread is popular. It is closed on Sundays.",
]
WORDS_EN = ["diffusion model", "library", "bicycle", "miso soup", "observatory",
            "port town", "laboratory", "sunset", "post office", "snowy mountain"]
DATES_EN = [("The meeting starts at 2 p.m. on December 25, 2026.", "2026-12-25"),
            ("The deadline is January 9, 2027.", "2027-01-09"),
            ("The release date was set for November 3, 2026.", "2026-11-03"),
            ("Inspection will be held from 9 a.m. on February 28, 2027.", "2027-02-28"),
            ("Applications closed on October 17, 2026.", "2026-10-17"),
            ("The opening game will be held on March 26, 2027.", "2027-03-26"),
            ("The delivery deadline was set for December 1, 2026.", "2026-12-01"),
            ("Her birthday is May 14, 1990.", "1990-05-14"),
            ("The observation was conducted before dawn on April 8, 2027.", "2027-04-08"),
            ("The relocation was completed on September 30, 2026.", "2026-09-30")]
AMOUNTS_EN = [("The invoice amount is 12,800 yen.", "12800|12,800"),
              ("The budget was set at 450,000 yen.", "450000|450,000"),
              ("The participation fee is 3,500 yen.", "3500|3,500"),
              ("Sales were 98,200,000 yen.", "98200000|98,200,000"),
              ("The rent is 86,000 yen.", "86000|86,000"),
              ("The repair cost 27,450 yen.", "27450|27,450"),
              ("Donations reached 1,000,000 yen.", "1000000|1,000,000"),
              ("The fare is 640 yen.", "640"),
              ("The estimate was 215,900 yen.", "215900|215,900"),
              ("The prize was set at 5,000,000 yen.", "5000000|5,000,000")]
TOPICS_EN = ["cats", "walking on a rainy day", "breakfast", "an old clock",
             "a seaside town", "the winter night sky", "writing letters",
             "mountain climbing", "libraries", "commuting by bicycle"]


def bilingual():
    out = []
    ja = {r["id"]: r for r in japanese()}
    for i in range(10):
        pairs = [
            (f"pair-sum-{i}", ja[f"jp-sum-{i}"],
             "Summarize the following passage in exactly 3 bullet points. "
             "Start each line with '- '.\n\n" + SUMMARIES_EN[i],
             {"type": "bullet_count", "count": 3}),
            (f"pair-word-{i}", ja[f"jp-word-{i}"],
             f"Write one sentence of at most 30 words that includes the phrase "
             f"\"{WORDS_EN[i]}\". Output only the sentence.",
             {"type": "contains_all", "words": [WORDS_EN[i]]}),
            (f"pair-date-{i}", ja[f"jp-date-{i}"],
             "Extract only the date from the following sentence in YYYY-MM-DD "
             "format. Output only the date.\n\n" + DATES_EN[i][0],
             {"type": "exact", "value": DATES_EN[i][1]}),
            (f"pair-amt-{i}", ja[f"jp-amt-{i}"],
             "Extract only the amount as a number from the following sentence. "
             "Output only the number.\n\n" + AMOUNTS_EN[i][0],
             {"type": "regex", "pattern": AMOUNTS_EN[i][1]}),
            (f"pair-topic-{i}", ja[f"jp-topic-{i}"],
             f"Write about {TOPICS_EN[i]} in at most 60 words.",
             {"type": "max_words", "limit": 60}),
        ]
        for pair_id, ja_row, en_prompt, en_checker in pairs:
            out.append({"task": "bilingual", "id": pair_id + "-ja",
                        "pair_id": pair_id, "lang": "ja",
                        "prompt": ja_row["prompt"], "checker": ja_row["checker"]})
            out.append({"task": "bilingual", "id": pair_id + "-en",
                        "pair_id": pair_id, "lang": "en",
                        "prompt": en_prompt, "checker": en_checker})
    return out


if __name__ == "__main__":
    for name, rows in (("japanese", japanese()), ("constraint", constraint()),
                       ("bilingual", bilingual())):
        expect = 100 if name == "bilingual" else 50
        assert len(rows) == expect, (name, len(rows))
        assert len({r["prompt"] for r in rows}) == expect, f"{name}: prompt重複"
        assert len({r["id"] for r in rows}) == expect, f"{name}: id重複"
        (HERE / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{name}: {expect}問 (全プロンプト一意) -> {name}.jsonl")
