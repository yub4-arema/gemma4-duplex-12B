"""完結して聞こえる発話の判定（検査 5・PLAN §5-5 の「完結 LISTEN ≤3%」を見るための規則。私の決め）。

LISTEN（ユーザーの番の途中）の heard は、文末記号か、文を閉じる語尾で終わるものを「完結」とみなす。
build_points_v2（切る位置を選ぶとき）と select_matched（選ぶとき）と make_points_audio（YODAS を足すとき）で同じ規則を使う。
"""

COMPLETE_END = ("。", "！", "？", "!", "?", "w", "W", "…", "ー", "〜", "～", "」", "♪", "♫", "』")
COMPLETE_TAIL = ("わ", "ね", "よ", "た", "だ", "ます", "です", "でした", "ました", "かな", "かも", "よね", "よな",
                 "そう", "楽しみ", "ない", "ください", "ましょう", "う", "か", "な", "さ", "ぞ", "ぜ", "や",
                 "ねん", "やねん", "ん", "ええ", "いい", "ありがと", "ありがとう", "ありがとね", "よ", "ね", "わ",
                 "る", "した")


def looks_complete(text):
    t = (text or "").rstrip().rstrip("、,")
    return t.endswith(COMPLETE_END) or t.endswith(COMPLETE_TAIL)
