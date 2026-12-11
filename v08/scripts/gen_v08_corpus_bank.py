"""Large-scale compositional Japanese corpus bank generator for Tofu-LLM v0.8.

Generates a commercial-clean external corpus JSONL consumable by:
    gen_v08_scripts.py --external-corpus-jsonl <output.jsonl>

Guarantees:
- Strictly disjoint Train vs Eval vocabularies, topic_ids, and 8-gram character n-grams.
- Covers all 7 categories:
  short_gap_speak, hesitation_listen, minimal_pair, playing_yield,
  playing_continue, idle_ambient, tool_call (generic 40% / tags=[] 38% / negative_dilution 22%).
- Zero v0.7 imports, Zero Shadow VAD.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_V08_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _V08_ROOT / "src"
for _p in (_SRC_DIR, _SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ALL_CATEGORIES: tuple[str, ...] = (
    "short_gap_speak",
    "hesitation_listen",
    "minimal_pair",
    "playing_yield",
    "playing_continue",
    "idle_ambient",
    "tool_call",
)

# =============================================================================
# Strictly Disjoint Train vs Eval Compositional Vocabulary Slots
# =============================================================================

# 1) short_gap_speak
TRAIN_SPEAK_LEADINS: tuple[str, ...] = ("", "ねえ、", "あのさ、", "ちょっと、", "そういえば、", "なあ、")
TRAIN_SPEAK_TIMES: tuple[str, ...] = ("今朝", "昼すぎ", "夕方", "夜", "週末", "来週", "さっき", "明日")
TRAIN_SPEAK_ENDINGS: tuple[str, ...] = ("どうかな？", "いい方法ある？", "コツ教えて。", "どうすればいい？", "おすすめある？")
TRAIN_SPEAK_SUBJECTS: list[tuple[str, str, str, str]] = [
    ("bank_spk_coffee_tr", "ドリップコーヒーを", "苦くせずに淹れるのって", "お湯を九十度くらいに冷ましてゆっくり注ぐとまろやかになりますよ。"),
    ("bank_spk_pasta_tr", "ペペロンチーノのソースを", "乳化させて絡めるのって", "ゆで汁を少し残して火を止め、オリーブオイルを手早く混ぜるとまとまりますよ。"),
    ("bank_spk_toast_tr", "冷凍の食パンを", "ふわっと焼き上げるのって", "表面に軽く霧吹きで水をかけてからトースターで焼くと外カリ中ふわになりますよ。"),
    ("bank_spk_rice_tr", "残った冷やご飯を", "ふっくら温め直すのって", "耐熱皿に平らに広げてラップをふんわりかけ、一分ずつ温めると均一になりますよ。"),
    ("bank_spk_shoes_tr", "スニーカーの白いラバーを", "傷めず綺麗にするのって", "メラミンスポンジに少し水を含ませて優しくこすると手軽に白さが戻りますよ。"),
    ("bank_spk_knit_tr", "厚手のセーターを", "型崩れさせずにしまうのって", "ハンガーに掛けず軽くたたんで不織布の袋へ防虫剤と入れると長持ちしますよ。"),
    ("bank_spk_tomato_tr", "プチトマトを", "長持ちさせて保存するのって", "ヘタを取って水洗いし、水気を拭いてから密閉容器に入れると保ちますよ。"),
    ("bank_spk_desk_tr", "デスクワークの肩こりを", "五分でほぐす体操って", "一時間ごとに立ち上がって肩甲骨を後ろへ五回大きく回すと楽になりますよ。"),
    ("bank_spk_glass_tr", "曇ったガラスコップを", "ピカピカに磨くのって", "クエン酸を溶かしたぬるま湯に浸けてからマイクロファイバーで拭くと綺麗になりますよ。"),
    ("bank_spk_curry_tr", "作りすぎたカレーを", "風味を残して冷凍するのって", "じゃがいもを取り除いて小分けパックで急速冷凍すると解凍後も滑らかですよ。"),
    ("bank_spk_mouse_tr", "無線マウスのポインタが", "ときどき飛ぶのを直すのって", "レシーバーをハブ経由ではなく本体へ直接挿して机の面を見直すと安定しますよ。"),
    ("bank_spk_drain_tr", "キッチンの排水口を", "ぬめりにくく保つ工夫って", "洗い物の最後に常温の水で流し、週一で酸素系漂白剤を使うと清潔を保てますよ。"),
    ("bank_spk_cable_tr", "机の裏の充電配線を", "すっきりまとめるコツって", "デスク裏へケーブルトレーを付けて電源タップごと浮かせてしまうと一気に片付きますよ。"),
    ("bank_spk_words_tr", "英単語を", "忘れにくく覚えるペースって", "短い例文ごと声に出して翌朝と三日後にサッと見直すと定着しやすいですよ。"),
    ("bank_spk_umbrella_tr", "通勤用の折り畳み傘を", "選びやすくする基準って", "毎日カバンに入れるなら二百グラム以下のカーボン骨タイプが軽くて丈夫ですよ。"),
    ("bank_spk_bgm_tr", "作業に集中したいときの", "BGMジャンルの選び方って", "歌詞のないローファイや雨音などの環境音系を小さめで流すと集中が続きやすいですよ。"),
]

EVAL_SPEAK_LEADINS: tuple[str, ...] = ("", "すみません、", "ちなみに、", "ひとつだけ、", "もしよければ、", "お伺いしたいのですが、")
EVAL_SPEAK_TIMES: tuple[str, ...] = ("早朝", "正午ごろ", "夜間", "連休", "来月", "休日", "先ほど", "明後日")
EVAL_SPEAK_ENDINGS: tuple[str, ...] = ("いかがでしょうか？", "工夫はありますか？", "秘訣を知りたいです。", "対処法はありますか？", "適切でしょうか？")
EVAL_SPEAK_SUBJECTS: list[tuple[str, str, str, str]] = [
    ("bank_spk_kettle_ev", "電気ケトル内部の白い水垢を", "安全に落とす手順は", "満水にしてクエン酸を大さじ一杯入れ沸騰させ、一時間置いてからすすぐと落ちます。"),
    ("bank_spk_board_ev", "木製まな板の匂い移りを", "すっきりと防ぐ扱い方は", "切る前に表面を水で濡らし、使用後は塩を振ってタワシで洗うと匂いが残りにくいです。"),
    ("bank_spk_towel_ev", "ごわついたバスタオルを", "柔らかく洗い上げるには", "干す前に十回ほど強めに振りさばいてパイルを立たせてから日陰干しすると戻ります。"),
    ("bank_spk_lens_ev", "冬場に眼鏡が曇るのを", "確実に抑える方法は", "曇り止めクロスで両面を拭き、マスクの上端を少し内側へ折っておくと視界が保てます。"),
    ("bank_spk_flower_ev", "切り花の花瓶の水を", "なるべく清潔に保つには", "茎の切り口を水中で斜めに切り戻し、涼しい時間帯に毎日水を替えると長持ちします。"),
    ("bank_spk_rug_ev", "カーペットの家具の凹みを", "元の状態へ戻すのは", "濡れタオルを当ててスチームアイロンを少し浮かせて当てると繊維が起き上がります。"),
    ("bank_spk_zipper_ev", "金属ファスナーの滑りが", "硬くなったときの改善策は", "鉛筆の芯の黒鉛や無色のリップクリームを歯へ薄く塗って数回往復させると軽くなります。"),
    ("bank_spk_book_ev", "濡れて波打った文庫本を", "平らへ近づける方法は", "ページ間にキッチンペーパーを挟んで重しを乗せ、数日かけて湿気を抜くと整います。"),
    ("bank_spk_basil_ev", "プランターのバジルを", "元気に育てる置き場所は", "一日四時間以上しっかり日光が当たり風通しの良い南か東のベランダが最適です。"),
    ("bank_spk_sencha_ev", "急須の煎茶を", "甘みたっぷりに淹れる温度は", "湯冷ましでお湯を七十度前後まで冷まして一分ほど浸出させるとまろやかになります。"),
    ("bank_spk_nap_ev", "午後の仮眠を", "だるくならずに終える時間は", "十五分から二十分以内の短い仮眠に留めると深い眠りに入らず午後も動きやすいです。"),
    ("bank_spk_tire_ev", "自転車のタイヤ空気圧を", "点検して補充する頻度は", "月に一度ほどのペースで確認して空気を入れるとパンク予防になりペダルも軽くなります。"),
]

# 2) hesitation_listen
TRAIN_HES_FILLERS: tuple[str, ...] = ("えーと、", "うーん、", "あのー、", "えっと、", "なんだっけ、")
TRAIN_HES_LEAD_CONTEXTS: tuple[str, ...] = ("", "さっきから考えてたんだけど、", "ちょっと迷ってるんだけど、", "今ちょうど確認してて、")
TRAIN_HES_CLAUSES: list[tuple[str, str, str]] = [
    ("bank_hes_mail_tr", "届いた案内メールの日時をもう一度確かめたくて、", "添付ファイルを見れば載ってるかな？"),
    ("bank_hes_bus_tr", "駅前のコミュニティバスに乗ろうかと思ってて、", "最終って何時ごろだったかな？"),
    ("bank_hes_soup_tr", "お昼の味噌汁の具材をどうしようか悩んでて、", "豆腐とわかめ以外になにが合うかな？"),
    ("bank_hes_lamp_tr", "デスクのスタンドライトが暗く感じてきて、", "電球を替えれば明るくなるかな？"),
    ("bank_hes_folder_tr", "共有ドライブの資料の名前をど忘れしてしまって、", "更新順で並べ替えたら見つかるかな？"),
    ("bank_hes_car_tr", "週末に車で出かける前にタイヤを見ておきたくて、", "ガソリンスタンドで測ってもらえるかな？"),
    ("bank_hes_jacket_tr", "明日のジャケットに合わせるシャツを迷ってて、", "白の無地がいちばん無難かな？"),
    ("bank_hes_wind_tr", "急に風が強くなって空も曇ってきたから、", "ベランダの洗濯物取り込んだほうがいいかな？"),
    ("bank_hes_wifi_tr", "家のネット回線がさっきから不安定で繋がりにくくて、", "ルーター再起動したほうがいいのかな？"),
    ("bank_hes_dinner_tr", "冷蔵庫に豚肉とキャベツが残ってて何作ろうか迷ってて、", "生姜焼き風の炒め物が早いかな？"),
]

EVAL_HES_FILLERS: tuple[str, ...] = ("えっとですね、", "あのですね、", "うーんと、", "えーっと、", "ええとですね、")
EVAL_HES_LEAD_CONTEXTS: tuple[str, ...] = ("", "先ほどから調べておりまして、", "少し検討中なのですが、", "ただいま確認しておりまして、")
EVAL_HES_CLAUSES: list[tuple[str, str, str]] = [
    ("bank_hes_expo_ev", "来週の展示会の事前予約ページを開こうとしてるんですが、", "スマートフォンからでも申し込めますか？"),
    ("bank_hes_spice_ev", "戸棚の奥から未開封のスパイスを見つけたんですけど、", "香りづけとしてまだ使えますでしょうか？"),
    ("bank_hes_chair_ev", "在宅勤務用の椅子の高さを調整している最中で、", "足裏が床に着く高さが基本でしょうか？"),
    ("bank_hes_clock_ev", "壁掛け時計の電池を交換したばかりで時刻を合わせたくて、", "電波を受信するまで待つべきでしょうか？"),
    ("bank_hes_carry_ev", "機内持ち込み用のキャリーケースを新調しようか検討中で、", "航空会社ごとに規定が異なりますよね？"),
    ("bank_hes_tea_ev", "頂き物の紅茶葉が二種類あってどちらから開けようか悩んでて、", "保存缶に移し替えたほうがよいでしょうか？"),
    ("bank_hes_museum_ev", "上野の美術館って今週末も混雑しているかなって思いまして、", "当日窓口でも入場できますでしょうか？"),
    ("bank_hes_bread_ev", "ホームベーカリーで初めて角食パンを焼いてみたいのですが、", "強力粉の銘柄はどれでも問題ないですか？"),
]

# 3) minimal_pair
TRAIN_MP_TEMPLATES: list[tuple[str, str, str, str, str]] = [
    ("bank_mp_shibuya_tr", "明日の渋谷って雨かな？", "えーと、明日の渋谷って、", "えーと、明日の渋谷って、午後から雨降るんでしたっけ？", "明日の渋谷は午後三時ごろから弱い雨が降る予報ですよ。"),
    ("bank_mp_dinner_tr", "今夜の晩ごはん、何がいいかな？", "うーん、今夜の晩ごはん、", "うーん、今夜の晩ごはん、豚肉とキャベツで何が作れるかな？", "豚肉とキャベツなら回鍋肉や生姜焼きが手軽ですよ。"),
    ("bank_mp_train_tr", "新宿から品川は山手線が早い？", "あのー、新宿から品川って、", "あのー、新宿から品川って、山手線と埼京線どっちが早いですか？", "本数が多い山手線なら乗り換えなしで二十分ほどですよ。"),
    ("bank_mp_gift_tr", "友達へのプレゼント、何がいい？", "えっと、友達へのプレゼントで、", "えっと、友達へのプレゼントで、三千円くらいの小物ってあるかな？", "ハンドクリームやドリップコーヒーの詰め合わせが喜ばれますよ。"),
    ("bank_mp_wifi_tr", "ルーター再起動したほうがいい？", "えーと、Wi-Fiの調子が変で、", "えーと、Wi-Fiの調子が変で、ルーター再起動したほうがいいかな？", "一度電源を抜いて三十秒ほど待ってから入れ直すと改善しやすいですよ。"),
    ("bank_mp_movie_tr", "最近おすすめの映画ある？", "うーん、週末に映画を見たくて、", "うーん、週末に映画を見たくて、最近評判いい作品ってあります？", "ミステリー系やヒューマンドラマの新作が評判いいですよ。"),
    ("bank_mp_soup_tr", "昼の味噌汁、具は何がいい？", "あのさ、お昼の味噌汁なんだけど、", "あのさ、お昼の味噌汁なんだけど、豆腐とわかめ以外に何合うかな？", "油揚げや長ねぎを少し足すと香りが良くなりますよ。"),
    ("bank_mp_light_tr", "デスクの電球、LEDに替える？", "えっと、机のライトが暗くて、", "えっと、机のライトが暗くて、LED電球に替えたほうがいいかな？", "昼白色のLEDに替えると手元がくっきり見やすくなりますよ。"),
]

EVAL_MP_TEMPLATES: list[tuple[str, str, str, str, str]] = [
    ("bank_mp_museum_ev", "上野の美術館は当日券ある？", "えっとですね、上野の美術館って、", "えっとですね、上野の美術館って、今週末は当日券でも入れますか？", "週末は混雑しやすいため、事前チケットの購入がおすすめです。"),
    ("bank_mp_bread_ev", "食パンはどの強力粉がいい？", "あのですね、食パンを焼きたくて、", "あのですね、食パンを焼きたくて、強力粉って何でも大丈夫ですか？", "最初は定番のカメリアなどから試すと膨らみやすいです。"),
    ("bank_mp_run_ev", "ランニング靴の選び方ある？", "うーんと、来月から走りたくて、", "うーんと、来月から走りたくて、シューズ選びのコツありますか？", "クッション性と足幅のフィット感を重視して試着すると続けやすいです。"),
    ("bank_mp_plant_ev", "観葉植物の葉が黄色いんだけど。", "えーっと、観葉植物の葉っぱが、", "えーっと、観葉植物の葉っぱが、少し黄色くなってきちゃってさ。", "土の表面が乾いてから水やりするペースに見直すといいですよ。"),
    ("bank_mp_spice_ev", "古いスパイスはまだ使える？", "ええとですね、未開封のスパイスが、", "ええとですね、未開封のスパイスが、戸棚の奥から出てきたんですけど。", "湿気や変色がなければ香りづけとして使える場合が多いです。"),
    ("bank_mp_carry_ev", "機内持ち込みバッグの規定は？", "あのですね、キャリーケースって、", "あのですね、キャリーケースって、航空会社ごとにサイズ違いますか？", "座席数によって持ち込み可能サイズが変わるため事前の確認が安心です。"),
]

# 4) playing_yield (barge-in)
TRAIN_BARGE_PREFIXES: tuple[str, ...] = ("あ、ごめん、", "ちょっと待って、", "あ、言い間違えた、", "待って待って、")
TRAIN_BARGE_DOMAINS: list[tuple[str, str, str, list[str], str]] = [
    ("bank_barge_station_tr", "明日の渋谷の天気教えて。", "明日の渋谷は午前中が曇りで、午後三時ごろから弱い雨が降る予報なので、夕方のお出かけには傘があると安心です。", ["それじゃなくて新宿のほうだった！", "渋谷じゃなくて新宿の天気！", "新宿のほうを聞きたかったの。"], "あ、新宿ですね！新宿も午後三時ごろから小雨の予報ですよ。"),
    ("bank_barge_pasta_tr", "パスタの茹で時間ってどれくらいだっけ？", "標準的な一・六ミリのスパゲッティなら、沸騰したお湯に塩を入れておよそ七分から八分が目安になります。", ["早茹でタイプなんだけど！", "それ早茹での麺なんだよね！", "三分の早茹でパスタだった！"], "あ、早茹でタイプですね！それなら三分くらいで一度硬さを確認するのがいいですよ。"),
    ("bank_barge_sched_tr", "今日の午後って予定入ってたっけ？", "今日の午後は十四時から定例ミーティングが入っていて、そのあと十六時から設計レビューの予定になっています。", ["今日じゃなくて明日の午後を聞きたかったの。", "明日の午後の予定だった。", "明日の午後の空き状況が知りたいの。"], "失礼しました、明日の午後ですね。明日の午後は今のところ空いていますよ。"),
    ("bank_barge_curry_tr", "カレーの隠し味って何が合うかな？", "定番だとすりおろしリンゴやハチミツで甘みを出したり、インスタントコーヒーを少し足してコクを深める方法があります。", ["甘口じゃなくて辛めにしたいんだよね。", "甘くするんじゃなくてスパイシーにしたいの！", "今回は辛口寄りで作る予定なんだ。"], "なるほど、辛めですね！それならガラムマサラやカイエンペッパーを仕上げに少し足すと香りが立ちますよ。"),
    ("bank_barge_walk_tr", "東京駅から秋葉原って歩いて行ける？", "東京駅の丸の内側からだとゆっくり歩いてだいたい半時間くらいですが、山手線や京浜東北線なら二駅で四分ほどです。", ["東京駅じゃなくて神田駅からだった！", "出発は神田駅のつもりだったの。"], "あ、神田駅からですね！それなら徒歩十分ちょっとで着きますよ。"),
]

EVAL_BARGE_PREFIXES: tuple[str, ...] = ("すみません、", "あ、違います、", "恐れ入ります、", "訂正します、")
EVAL_BARGE_DOMAINS: list[tuple[str, str, str, list[str], str]] = [
    ("bank_barge_airport_ev", "羽田空港から横浜って電車でどれくらい？", "京急線を使うと羽田空港から横浜駅まで直通のエアポート急行や快特でおおよそ二十五分から三十分ほどで到着します。", ["言い間違えました、成田空港のほうです！", "羽田ではなく成田空港からなんです！"], "成田空港ですね！成田エクスプレスを使うと横浜までおよそ九十分ほどかかりますよ。"),
    ("bank_barge_battery_ev", "スマホのバッテリー長持ちさせる設定ある？", "画面の明るさを自動調整にして、バックグラウンド更新を不要なアプリだけオフにするだけでも消費を抑えられます。", ["ノートパソコンのバッテリーの話なんです！", "スマホではなくラップトップPCのほうを知りたくて！"], "あ、ノートパソコンですね！電源モードを省電力にして、充電上限を八十パーセントに設定すると劣化も抑えられますよ。"),
    ("bank_barge_parcel_ev", "コンビニから荷物を送るときのサイズ制限って？", "一般的な宅配便の規定では、縦横高さの三辺合計が百六十センチ以内、重量は二十五キロ以下と定められています。", ["ポスト投函できる小さい封筒のほうです！", "厚さの制限があるメール便の話なんです！"], "ポスト投函の便でしたら、厚さ三センチ以内かつ長辺三十四センチ以内の規格に収める必要があります。"),
    ("bank_barge_tea_ev", "紅茶を淹れるときのお湯の温度は？", "一般的な紅茶葉は九十五度から沸騰直後の熱いお湯で三分ほど蒸らすと香りと渋みのバランスが良く出ます。", ["緑茶のほうを伺いたかったんです！", "紅茶ではなく玉露の適温を知りたくて！"], "玉露ですね！それでしたら五十度から六十度ほどに冷ましたお湯でじっくり浸出させるのが最適です。"),
]

# 5) playing_continue (backchannels)
TRAIN_BACKCHANNELS: tuple[str, ...] = (
    "うん、なるほど", "へえ、そうなんだ", "うんうん", "あー、たしかに",
    "ふむふむ、なるほどね", "おお、いいね", "うん、わかる", "あー、そういうことか",
    "へえ、知らなかった", "なるほどなあ", "うんうん、それで？", "あー、いいかも",
    "へー、なるほどねえ", "うんうん、たしかに", "あー、わかるわかる", "おー、すごいじゃん",
    "ふむふむ、それでそれで？", "あー、そういうこと", "うん、いいと思う", "へえ、意外だなあ",
    "なるほどね、納得", "うん、ちょうどいいね", "あー、助かるなあ", "おっ、それはいいね",
)

EVAL_BACKCHANNELS: tuple[str, ...] = (
    "はい、わかります", "おお、すごいですね", "ええ、そうですよね", "参考になります",
    "たすかります", "はい、はい", "あ、よさそうですね", "ほお、興味深いです",
    "ええ、なるほどです", "それは助かりますね", "なるほど、よくわかります", "ええ、たしかにそうですね",
    "ほお、それは面白いですね", "はい、おっしゃる通りです", "ええ、とても参考になります", "あ、なるほどですね",
    "はい、引き続きどうぞ", "おお、それは助かります", "ええ、承知いたしました", "はい、しっかり聞いています",
)

# 6) idle_ambient
TRAIN_IDLE_PREFIXES: tuple[str, ...] = ("", "あ、", "んー、", "ふぅ、", "よし、", "おっと、")
TRAIN_IDLE_BODIES: tuple[str, ...] = (
    "",
    "鍵どこ置いたっけな…",
    "ちょっと一息つこうかな",
    "今日はわりと涼しいな",
    "そろそろお湯でも沸かそうかな",
    "肩がちょっと凝ってきたな",
    "メモ帳カバンの中だった",
    "もうひと頑張りするか",
    "スマホの充電あと少しだ",
    "マグカップ洗ってこよ",
    "カレンダーに印つけとかなきゃ",
    "窓の外ちょっと見てみよう",
    "冷蔵庫に牛乳まだあったかな",
    "靴紐ゆるんでたから結び直そう",
    "ゴミ出しの日たしか明日だよな",
)

EVAL_IDLE_PREFIXES: tuple[str, ...] = ("", "さて、", "おや、", "ふー、", "むむ、", "おっ、")
EVAL_IDLE_BODIES: tuple[str, ...] = (
    "",
    "窓を少し開けて換気しよう",
    "外が少し明るくなってきた",
    "眼鏡拭きが見当たらないなあ",
    "洗濯機もうすぐ終わる時間だ",
    "熱いお茶でも飲もうっと",
    "郵便受けあとで確認しなくちゃ",
    "加湿器の水を足しておこう",
    "観葉植物の土が乾いてきたな",
    "届いた段ボールを畳まないと",
    "文庫本のしおり挟み直そう",
    "玄関の傘立て整理しなくちゃ",
    "机のほこりを軽く払っておこう",
)

# 7) tool_call (Train vs Eval disjoint)
TRAIN_TOOL_SETS: tuple[tuple[str, ...], ...] = (
    ("set_timer", "get_weather", "add_memo"),
    ("set_alarm", "calc_math", "check_schedule"),
    ("get_weather", "check_schedule", "set_timer", "add_memo"),
)
EVAL_TOOL_SETS: tuple[tuple[str, ...], ...] = (
    ("create_reminder", "lookup_forecast", "save_note"),
    ("start_stopwatch", "convert_unit", "search_trivia"),
    ("lookup_forecast", "save_note", "create_reminder", "convert_unit"),
)
TRAIN_TAG_SETS: tuple[tuple[str, ...], ...] = (("smile", "nod"), ("smile", "thinking", "nod"), ("nod", "cheerful"))
EVAL_TAG_SETS: tuple[tuple[str, ...], ...] = (("happy", "attentive"), ("curious", "attentive"))


def _char_ngrams(text: str, n: int = 8) -> set[str]:
    clean = "".join(text.split())
    if len(clean) < n:
        return set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def _rec_all_texts(rec: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for k in (
        "user_text",
        "ai_text",
        "user_full_text_for_slice",
        "speak_text",
        "listen_text",
        "u_barge",
        "a_recover",
        "backchannel_text",
    ):
        v = rec.get(k)
        if v:
            out.append(str(v))
    return out


def _cycle_to_count(pool: list[dict[str, Any]], target: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    if not pool or target <= 0:
        return []
    out: list[dict[str, Any]] = []
    while len(out) < target:
        perm = rng.permutation(len(pool))
        for idx in perm:
            out.append(dict(pool[int(idx)]))
            if len(out) >= target:
                break
    return out


def _build_speak_records(split: str) -> list[dict[str, Any]]:
    is_eval = split == "eval"
    leadins = EVAL_SPEAK_LEADINS if is_eval else TRAIN_SPEAK_LEADINS
    times = EVAL_SPEAK_TIMES if is_eval else TRAIN_SPEAK_TIMES
    endings = EVAL_SPEAK_ENDINGS if is_eval else TRAIN_SPEAK_ENDINGS
    subjects = EVAL_SPEAK_SUBJECTS if is_eval else TRAIN_SPEAK_SUBJECTS
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tid, obj_p, cond_p, a_txt in subjects:
        for lead in leadins:
            for t_w in times:
                for end_w in endings:
                    u_txt = f"{lead}{t_w}、{obj_p}{cond_p}{end_w}"
                    if u_txt in seen:
                        continue
                    seen.add(u_txt)
                    records.append(
                        {
                            "split": split,
                            "category": "short_gap_speak",
                            "topic_id": tid,
                            "user_text": u_txt,
                            "ai_text": a_txt,
                        }
                    )
    return records


def _build_hesitation_records(split: str) -> list[dict[str, Any]]:
    is_eval = split == "eval"
    fillers = EVAL_HES_FILLERS if is_eval else TRAIN_HES_FILLERS
    leads = EVAL_HES_LEAD_CONTEXTS if is_eval else TRAIN_HES_LEAD_CONTEXTS
    clauses = EVAL_HES_CLAUSES if is_eval else TRAIN_HES_CLAUSES
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tid, mid_c, cont_c in clauses:
        for f in fillers:
            for ld in leads:
                prefix = f"{f}{ld}{mid_c}"
                if prefix in seen:
                    continue
                seen.add(prefix)
                records.append(
                    {
                        "split": split,
                        "category": "hesitation_listen",
                        "topic_id": tid,
                        "user_text": prefix,
                        "user_full_text_for_slice": f"{prefix}{cont_c}",
                        "slice_ratio": 0.60,
                    }
                )
    return records


def _build_minimal_pair_records(split: str) -> list[dict[str, Any]]:
    is_eval = split == "eval"
    templates = EVAL_MP_TEMPLATES if is_eval else TRAIN_MP_TEMPLATES
    records: list[dict[str, Any]] = []
    for tid, spk_txt, lis_txt, full_txt, ai_txt in templates:
        records.append(
            {
                "split": split,
                "category": "minimal_pair",
                "topic_id": tid,
                "speak_text": spk_txt,
                "listen_text": lis_txt,
                "user_full_text_for_slice": full_txt,
                "slice_ratio": 0.47,
                "ai_text": ai_txt,
            }
        )
    return records


def _build_playing_yield_records(split: str) -> list[dict[str, Any]]:
    is_eval = split == "eval"
    prefixes = EVAL_BARGE_PREFIXES if is_eval else TRAIN_BARGE_PREFIXES
    domains = EVAL_BARGE_DOMAINS if is_eval else TRAIN_BARGE_DOMAINS
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tid, u0, a0, barges, a_rec in domains:
        for pref in prefixes:
            for b in barges:
                u_barge = f"{pref}{b}"
                if u_barge in seen:
                    continue
                seen.add(u_barge)
                records.append(
                    {
                        "split": split,
                        "category": "playing_yield",
                        "topic_id": tid,
                        "user_text": u0,
                        "ai_text": a0,
                        "u_barge": u_barge,
                        "a_recover": a_rec,
                    }
                )
    return records


def _build_playing_continue_records(split: str) -> list[dict[str, Any]]:
    is_eval = split == "eval"
    bcs = EVAL_BACKCHANNELS if is_eval else TRAIN_BACKCHANNELS
    suffix = "ev" if is_eval else "tr"
    return [
        {
            "split": split,
            "category": "playing_continue",
            "topic_id": f"bank_bc_{suffix}_{i:03d}",
            "backchannel_text": txt,
        }
        for i, txt in enumerate(bcs, start=1)
    ]


def _build_idle_records(split: str) -> list[dict[str, Any]]:
    is_eval = split == "eval"
    prefixes = EVAL_IDLE_PREFIXES if is_eval else TRAIN_IDLE_PREFIXES
    bodies = EVAL_IDLE_BODIES if is_eval else TRAIN_IDLE_BODIES
    suffix = "ev" if is_eval else "tr"
    records: list[dict[str, Any]] = [
        {"split": split, "category": "idle_ambient", "topic_id": f"bank_idle_{suffix}_silence", "user_text": ""}
    ]
    seen: set[str] = set()
    idx = 0
    for pref in prefixes:
        for body in bodies:
            if not body:
                continue
            txt = f"{pref}{body}"
            if txt in seen:
                continue
            seen.add(txt)
            idx += 1
            records.append(
                {
                    "split": split,
                    "category": "idle_ambient",
                    "topic_id": f"bank_idle_{suffix}_{idx:03d}",
                    "user_text": txt,
                }
            )
    return records


def _build_tool_call_records(split: str, target_count: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    is_eval = split == "eval"
    generic_pool: list[dict[str, Any]] = []
    empty_tags_pool: list[dict[str, Any]] = []
    neg_pool: list[dict[str, Any]] = []

    if not is_eval:
        tool_sets = TRAIN_TOOL_SETS
        tag_sets = TRAIN_TAG_SETS
        v_idx = 0

        def _add_tr(tid: str, u_txt: str, a_txt: str, t_name: str, args: dict[str, Any]) -> None:
            nonlocal v_idx
            avail_t = list(tool_sets[v_idx % len(tool_sets)])
            if t_name not in avail_t:
                avail_t = [t_name] + avail_t[:2]
            tc = [{"name": t_name, "arguments": args}]
            avail_tags = list(tag_sets[v_idx % len(tag_sets)])
            generic_pool.append(
                {
                    "split": "train",
                    "category": "tool_call",
                    "topic_id": tid,
                    "tool_subtype": "generic_tool",
                    "user_text": u_txt,
                    "ai_text": a_txt,
                    "available_tools": avail_t,
                    "available_tags": avail_tags,
                    "tags": [avail_tags[0]] if (v_idx % 2 == 0) else [],
                    "tool_calls": tc,
                }
            )
            empty_tags_pool.append(
                {
                    "split": "train",
                    "category": "tool_call",
                    "topic_id": f"{tid}_notags",
                    "tool_subtype": "empty_tags_tool",
                    "user_text": u_txt,
                    "ai_text": a_txt,
                    "available_tools": avail_t,
                    "available_tags": [],
                    "tags": [],
                    "tool_calls": tc,
                }
            )
            v_idx += 1

        for lead in ("", "ねえ、", "ちょっと、", "あのさ、"):
            for mins in (2, 3, 5, 7, 10, 15, 20, 30, 45):
                _add_tr(
                    f"bank_tool_timer_tr_{mins}",
                    f"{lead}{mins}分のタイマーをセットして。",
                    f"了解です、{mins}分のタイマーをセットしますね。",
                    "set_timer",
                    {"minutes": mins},
                )
        for city in ("東京", "渋谷", "新宿", "横浜", "大阪", "札幌", "名古屋", "京都"):
            for day in ("今日", "明日", "明後日", "週末"):
                for lead in ("", "ねえ、", "そういえば、"):
                    _add_tr(
                        f"bank_tool_weather_tr_{city}",
                        f"{lead}{day}の{city}の天気を教えて。",
                        f"はーい、{day}の{city}の天気を調べますね。",
                        "get_weather",
                        {"city": city, "day": day},
                    )
        for memo in ("牛乳を買う", "歯医者の予約", "傘を持っていく", "電池を買ってくる", "資料を送る", "宅急便を出す"):
            for verb in ("メモしといて", "メモに残しておいて"):
                _add_tr(
                    "bank_tool_memo_tr",
                    f"「{memo}」って{verb}。",
                    f"了解です、「{memo}」をメモしておきますね。",
                    "add_memo",
                    {"text": memo},
                )
        for idx, (tid, u_txt, a_txt) in enumerate(
            [
                ("bank_tool_neg_01_tr", "タイマー使わずに感覚だけでパスタ茹でるのって難しいよね。", "そうですね、火加減や湯量で変わるので測るのが確実ですよ。"),
                ("bank_tool_neg_02_tr", "天気の話をすると、ついベランダの洗濯物を思い出しちゃうな。", "急な空模様の変化が気になるときは特にそうですよね。"),
                ("bank_tool_neg_03_tr", "メモを取る習慣をつけたいんだけど、紙とスマホどっちが続くかな？", "思い立った瞬間に開けるほうを選ぶと習慣になりやすいですよ。"),
                ("bank_tool_neg_04_tr", "目覚ましアラームが鳴る五分前に目が覚めることってよくあるよね。", "体内時計がリズムを覚えていると直前に起きることがありますよね。"),
                ("bank_tool_neg_05_tr", "暗算でサッと割り勘を計算できる人ってかっこいいよね。", "よく使う金額のパターンを覚えておくと暗算も速くなりますよ。"),
                ("bank_tool_neg_06_tr", "予定を詰め込みすぎると、週末にどっと疲れが出ちゃうんだよね。", "あえて何もしない余白の時間を作っておくとリフレッシュしやすいですよ。"),
            ]
        ):
            avail_t = list(tool_sets[idx % len(tool_sets)])
            avail_tags = list(tag_sets[idx % len(tag_sets)]) if (idx % 2 == 0) else []
            neg_pool.append(
                {
                    "split": "train",
                    "category": "tool_call",
                    "topic_id": tid,
                    "tool_subtype": "negative_dilution",
                    "user_text": u_txt,
                    "ai_text": a_txt,
                    "available_tools": avail_t,
                    "available_tags": avail_tags,
                    "tags": [avail_tags[0]] if avail_tags else [],
                    "tool_calls": [],
                }
            )
    else:
        tool_sets = EVAL_TOOL_SETS
        tag_sets = EVAL_TAG_SETS
        v_idx = 0

        def _add_ev(tid: str, u_txt: str, a_txt: str, t_name: str, args: dict[str, Any]) -> None:
            nonlocal v_idx
            avail_t = list(tool_sets[v_idx % len(tool_sets)])
            if t_name not in avail_t:
                avail_t = [t_name] + avail_t[:2]
            tc = [{"name": t_name, "arguments": args}]
            avail_tags = list(tag_sets[v_idx % len(tag_sets)])
            generic_pool.append(
                {
                    "split": "eval",
                    "category": "tool_call",
                    "topic_id": tid,
                    "tool_subtype": "generic_tool",
                    "user_text": u_txt,
                    "ai_text": a_txt,
                    "available_tools": avail_t,
                    "available_tags": avail_tags,
                    "tags": [avail_tags[0]] if (v_idx % 2 == 0) else [],
                    "tool_calls": tc,
                }
            )
            empty_tags_pool.append(
                {
                    "split": "eval",
                    "category": "tool_call",
                    "topic_id": f"{tid}_notags",
                    "tool_subtype": "empty_tags_tool",
                    "user_text": u_txt,
                    "ai_text": a_txt,
                    "available_tools": avail_t,
                    "available_tags": [],
                    "tags": [],
                    "tool_calls": tc,
                }
            )
            v_idx += 1

        for target in ("ストレッチ", "プランク", "音読", "集中作業", "コーヒー抽出"):
            for lead in ("", "すみません、", "恐れ入りますが、"):
                _add_ev(
                    "bank_tool_watch_ev",
                    f"{lead}{target}の計測を始めたいのでストップウォッチを開始してください。",
                    f"かしこまりました、{target}のストップウォッチを開始いたします。",
                    "start_stopwatch",
                    {"label": target},
                )
        for city in ("仙台", "神戸", "福岡", "広島", "金沢", "那覇"):
            for day in ("本日", "翌朝", "金曜", "日曜"):
                _add_ev(
                    f"bank_tool_forecast_ev_{city}",
                    f"{day}の{city}の気象予報を確認したいのですが。",
                    f"承知しました、{day}の{city}の気象予報を参照いたします。",
                    "lookup_forecast",
                    {"city": city, "day": day},
                )
        for note in ("電球の型番を控える", "図書館の返却期限", "健康診断の持ち物", "郵便物の発送準備"):
            _add_ev(
                "bank_tool_note_ev",
                f"「{note}」をノートへ記録してもらえますか？",
                f"かしこまりました、「{note}」をノートへ保存いたします。",
                "save_note",
                {"content": note},
            )
        for idx, (tid, u_txt, a_txt) in enumerate(
            [
                ("bank_tool_neg_01_ev", "予報が外れて急に晴れると、なんだか得した気分になりますよね。", "予定外の良い天気だと足取りも軽くなりますよね。"),
                ("bank_tool_neg_02_ev", "ノートに手書きでまとめるのとデジタルで残すの、使い分けが難しいです。", "アイデア出しは手書き、検索したい情報はデジタルと分けると快適ですよ。"),
                ("bank_tool_neg_03_ev", "料理レシピの単位がグラムと大さじで混ざっていると少し迷いますよね。", "調味料ごとに大さじ一杯の重さが違うので最初は計量すると安定します。"),
                ("bank_tool_neg_04_ev", "リマインダーに頼りすぎると、自分で覚える力が落ちそうで心配になります。", "覚える負担を外に出して大事な判断に集中できる利点もありますよ。"),
            ]
        ):
            avail_t = list(tool_sets[idx % len(tool_sets)])
            avail_tags = list(tag_sets[idx % len(tag_sets)]) if (idx % 2 == 0) else []
            neg_pool.append(
                {
                    "split": "eval",
                    "category": "tool_call",
                    "topic_id": tid,
                    "tool_subtype": "negative_dilution",
                    "user_text": u_txt,
                    "ai_text": a_txt,
                    "available_tools": avail_t,
                    "available_tags": avail_tags,
                    "tags": [avail_tags[0]] if avail_tags else [],
                    "tool_calls": [],
                }
            )

    n_gen = int(round(target_count * 0.40))
    n_empty = int(round(target_count * 0.38))
    n_neg = max(0, target_count - n_gen - n_empty)
    out = (
        _cycle_to_count(generic_pool, n_gen, rng)
        + _cycle_to_count(empty_tags_pool, n_empty, rng)
        + _cycle_to_count(neg_pool, n_neg, rng)
    )
    perm = rng.permutation(len(out))
    return [out[int(i)] for i in perm]


def generate_corpus_bank(
    output_path: Path,
    train_per_category: int = 1200,
    eval_per_category: int = 200,
    seed: int = 20261211,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    train_records: list[dict[str, Any]] = []
    train_records.extend(_cycle_to_count(_build_speak_records("train"), train_per_category, rng))
    train_records.extend(_cycle_to_count(_build_hesitation_records("train"), train_per_category, rng))
    train_records.extend(_cycle_to_count(_build_minimal_pair_records("train"), train_per_category, rng))
    train_records.extend(_cycle_to_count(_build_playing_yield_records("train"), train_per_category, rng))
    train_records.extend(_cycle_to_count(_build_playing_continue_records("train"), train_per_category, rng))
    train_records.extend(_cycle_to_count(_build_idle_records("train"), train_per_category, rng))
    train_records.extend(_build_tool_call_records("train", train_per_category, rng))

    # Collect exhaustive Train 8-grams (external train + built-in gen_v08_scripts train bank if importable)
    train_8grams: set[str] = set()
    for rec in train_records:
        for txt in _rec_all_texts(rec):
            train_8grams |= _char_ngrams(txt, 8)
    try:
        import gen_v08_scripts

        train_8grams |= gen_v08_scripts._collect_train_bank_8grams(external_corpus_path=None)
    except Exception:
        pass

    def _filter_disjoint(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        clean: list[dict[str, Any]] = []
        for r in recs:
            r_ngrams: set[str] = set()
            for txt in _rec_all_texts(r):
                r_ngrams |= _char_ngrams(txt, 8)
            if not (r_ngrams & train_8grams):
                clean.append(r)
        return clean

    eval_records: list[dict[str, Any]] = []
    for builder in (
        _build_speak_records,
        _build_hesitation_records,
        _build_minimal_pair_records,
        _build_playing_yield_records,
        _build_playing_continue_records,
        _build_idle_records,
    ):
        disjoint_pool = _filter_disjoint(builder("eval"))
        if not disjoint_pool:
            raise ValueError(f"No 8-gram-disjoint Eval records left for {builder.__name__}")
        eval_records.extend(_cycle_to_count(disjoint_pool, eval_per_category, rng))

    eval_tool_raw = _build_tool_call_records("eval", max(eval_per_category * 2, 200), rng)
    eval_tool_disjoint = _filter_disjoint(eval_tool_raw)
    if not eval_tool_disjoint:
        raise ValueError("No 8-gram-disjoint Eval records left for tool_call")
    eval_records.extend(_cycle_to_count(eval_tool_disjoint, eval_per_category, rng))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in train_records + eval_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total += 1

    return {
        "output": str(output_path),
        "train_records": len(train_records),
        "eval_records": len(eval_records),
        "total_records": total,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate large-scale Train/Eval disjoint Japanese external corpus JSONL for gen_v08_scripts.py."
    )
    p.add_argument("--output", type=Path, required=True, help="Output external corpus JSONL path.")
    p.add_argument("--train-per-category", type=int, default=1200, help="Records per category for Train split.")
    p.add_argument("--eval-per-category", type=int, default=200, help="Records per category for Eval split.")
    p.add_argument("--seed", type=int, default=20261211, help="Deterministic RNG seed.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    summary = generate_corpus_bank(
        output_path=args.output,
        train_per_category=args.train_per_category,
        eval_per_category=args.eval_per_category,
        seed=args.seed,
    )
    print(f"[gen_v08_corpus_bank] {json.dumps(summary, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
