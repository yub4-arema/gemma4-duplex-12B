"""Commercial-clean Japanese full-duplex dialogue script generator (Protocol v3 JSONL) for Tofu-LLM v0.8.

Features:
- Deterministic fixed seed (--seed)
- Strict Train/Eval speaker, topic_id, and 8-gram disjoint separation (including backchannels & idle ambient)
- Compositional natural Japanese generator scaling to thousands of unique sessions without phrase collapse
- Optional --external-corpus-jsonl loader for externally authored / LLM-generated clean-room corpora
- Equalized speaker x action assignment (Bergsma bias-corrected Cramer's V <= 0.05)
- Rev.2 Adversarial Audit timing distributions:
    * ACT_SPEAK:    80-250ms (log-normal, median ~150ms)
    * ACT_LISTEN:   80-800ms with 45% in 80-250ms overlap band (identical distribution to ACT_SPEAK)
    * ACT_YIELD:    80-200ms (log-normal, median ~130ms, ZERO fade baked into training data)
    * ACT_CONTINUE: 80-250ms overlap during EVT_PLAYING (Turn >= 1), aligned with ACT_YIELD window
    * ACT_IDLE:     ambient / non-directed speech
- Natural Minimal Pair generation (completed short utterance vs continuing hesitation, exact session count)
- Zero v0.7 imports, Zero Shadow VAD.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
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

from schema import (
    ACT_LISTEN_OVERLAP_MAX_MS,
    ActionType,
    DialogueSession,
    DialogueTurn,
    EventType,
    LicenseProvenance,
    SplitType,
    TimingAnnotation,
    write_sessions_jsonl,
)

# =============================================================================
# Strictly Disjoint Japanese Compositional Pools (Train vs Eval)
# =============================================================================

# --- Lead-ins & endings (disjoint between Train and Eval) ---
TRAIN_LEADINS: tuple[str, ...] = (
    "",
    "",
    "ねえ、",
    "あのさ、",
    "ちょっと、",
    "そういえば、",
)

EVAL_LEADINS: tuple[str, ...] = (
    "",
    "",
    "すみません、",
    "ちなみに、",
    "ひとつだけ、",
    "もしよければ、",
)

TRAIN_AI_OPENERS: tuple[str, ...] = (
    "",
    "そうですね、",
    "それなら、",
    "はい、",
)

EVAL_AI_OPENERS: tuple[str, ...] = (
    "",
    "なるほど、",
    "その場合は、",
    "たしかに、",
)

# --- Speak (short_gap_speak): (topic_id, core_variants, ai_reply_variants) ---
TRAIN_SPEAK_DOMAINS: list[tuple[str, list[str], list[str]]] = [
    (
        "weather_tr",
        [
            "明日の午後、渋谷のほうって雨降りそうかな？",
            "明日の渋谷って傘持っていったほうがいいですかね？",
            "夕方から渋谷に出かけるんだけど、天気崩れそう？",
            "明日の渋谷の天気予報ってどんな感じ？",
        ],
        [
            "明日の渋谷は午前中が曇りで、午後三時ごろから弱い雨が降る予報ですよ。",
            "夕方に向けて雲が厚くなって小雨が降る見込みなので、折り畳み傘があると安心ですよ。",
        ],
    ),
    (
        "commute_tr",
        [
            "山手線って今遅延してますか？",
            "今の時間帯、山手線は普通に動いてるかな？",
            "新宿方面の山手線って混んでたり止まってたりする？",
            "これから乗るんだけど、山手線の運行状況どうかな？",
        ],
        [
            "今のところ山手線は平常通り運転していますよ。",
            "大きな遅れは出ておらず、おおむねダイヤ通りに走っていますね。",
        ],
    ),
    (
        "cooking_tr",
        [
            "鶏むね肉をパサつかせずに焼くコツってありますか？",
            "鶏むね肉をしっとり仕上げたいんだけど、どう焼けばいい？",
            "今夜鶏むね肉を焼くんだけど、柔らかくする下ごしらえあるかな？",
            "鶏むね肉が硬くなりがちなんだけど、火加減どうすればいい？",
        ],
        [
            "焼く前に軽く塩と砂糖を揉み込んで、弱めの中火で蒸し焼きにするとしっとり仕上がりますよ。",
            "そぎ切りにして片栗粉を薄くまぶし、フタをして弱火で火を通すと柔らかく焼けますよ。",
        ],
    ),
    (
        "schedule_tr",
        [
            "明日の朝九時に会議があるんだけど、何時に起きれば余裕かな？",
            "明朝九時からの打ち合わせに間に合うには、何時起きがちょうどいい？",
            "九時開始の会議がある日って、逆算すると何時に起きるのが安全？",
            "明日九時から予定なんだけど、支度込みで何時に目覚まし掛けようかな？",
        ],
        [
            "準備と移動を考えると、七時十五分ごろに起きるとちょうど余裕が持てそうですね。",
            "身支度に一時間と移動を見込んで、七時台前半に起きると落ち着いて出発できますよ。",
        ],
    ),
    (
        "coffee_tr",
        [
            "ハンドドリップのコーヒーが少し苦すぎたんだけど、どう調整すればいい？",
            "家で淹れたコーヒーの苦味を抑えたいんだけど、コツあるかな？",
            "ドリップコーヒーが濃く出すぎたときって、どこを見直せばいい？",
            "コーヒーをまろやかに淹れたいんだけど、お湯の温度変えたほうがいい？",
        ],
        [
            "お湯の温度を少し下げて九十度くらいにするか、挽き目を少し粗くするとまろやかになりますよ。",
            "抽出時間を少し短めにして、八十八度前後のお湯でゆっくり注ぐと雑味が出にくいですよ。",
        ],
    ),
    (
        "fitness_tr",
        [
            "寝る前に五分だけできるストレッチって何がおすすめ？",
            "就寝前に軽く体をほぐしたいんだけど、簡単なストレッチあるかな？",
            "肩こりが気になる夜に、ベッドの上でできるストレッチ教えてほしいな。",
            "五分で終わるリラックス系のストレッチってどんなのがいい？",
        ],
        [
            "首と肩をゆっくり回してから、仰向けで膝を抱える腰のストレッチをするとリラックスできますよ。",
            "深呼吸しながら背中を丸めたり伸ばしたりするキャットポーズが寝る前には心地いいですよ。",
        ],
    ),
    (
        "books_tr",
        [
            "週末に一気読みできる短めのミステリー小説あるかな？",
            "休日に読み切れるテンポのいい推理小説ってどんなタイプがいい？",
            "長すぎないミステリーを探してるんだけど、ページ数の目安ある？",
            "週末の読書にちょうどいい軽めのミステリーってどんな雰囲気かな？",
        ],
        [
            "三百ページ前後の日常の謎系だと、テンポよく読み切れて週末にちょうどいいですよ。",
            "短編集の連作ミステリーなら区切りがよくて、休日の合間でも気持ちよく読み進められますよ。",
        ],
    ),
    (
        "tech_tr",
        [
            "パソコンのファンが急にうるさくなったんだけど、まず何を確認すべき？",
            "ノートPCの冷却ファンがずっと回ってるんだけど、原因の見方ある？",
            "パソコンが熱くなってファンが鳴り出したとき、最初にチェックする場所は？",
            "作業してないのにファンが全開なんだけど、どこを見ればいい？",
        ],
        [
            "タスクマネージャーでCPU使用率が高いプロセスが動いていないか見てみるのが一番早いですよ。",
            "裏で動いている同期ソフトやブラウザの重いタブがないか確認しつつ、吸気口のホコリも見ておくと安心です。",
        ],
    ),
    (
        "travel_tr",
        [
            "日帰りで鎌倉に行くなら、午前中はどこから回るのが効率いい？",
            "鎌倉を一日で観光するとき、朝一で向かうおすすめルートあるかな？",
            "休日に鎌倉へ日帰り旅行するんだけど、混雑を避ける順番ってある？",
            "鎌倉散策って長谷のほうと小町通り、どっちを先に行くのがいい？",
        ],
        [
            "朝のうちに長谷寺や大仏のほうを回ってから、お昼に小町通りへ移動すると混雑を避けやすいですよ。",
            "午前中に北鎌倉や寺社を歩いて、午後に海沿いやカフェへ抜ける流れが回りやすいですよ。",
        ],
    ),
    (
        "music_tr",
        [
            "作業に集中したいときって、どんなBGMが向いてるかな？",
            "デスクワーク中に流す音楽って、歌詞なしと環境音どっちがいい？",
            "勉強やコーディングのお供におすすめのBGMジャンルあるかな？",
            "集中力を切らさずに聴ける作業用ミュージックってどんな感じ？",
        ],
        [
            "歌詞のないローファイや環境音系のインストゥルメンタルだと、思考の邪魔になりにくいですよ。",
            "一定のテンポで流れるアンビエントや雨音ミックスを小さめの音量で流すと集中が続きやすいですよ。",
        ],
    ),
    (
        "shopping_tr",
        [
            "折り畳み傘を選ぶとき、軽さと丈夫さならどっちを優先すべき？",
            "毎日持ち歩く折り畳み傘って、何グラムくらいまでが楽かな？",
            "通勤カバン用の折り畳み傘を買うんだけど、選び方のポイントある？",
            "風に強い折り畳み傘と超軽量モデル、普段使いならどっちが便利？",
        ],
        [
            "毎日カバンに入れっぱなしにするなら、二百グラム以下の軽量モデルが続きますよ。",
            "カーボン骨を使った軽量タイプなら、持ち運びやすさと耐風性のバランスが取りやすいですよ。",
        ],
    ),
    (
        "study_tr",
        [
            "英単語がなかなか定着しないんだけど、いい覚え方ある？",
            "語学の単語帳って一回で覚えようとしないほうがいいのかな？",
            "英単語を忘れにくくする復習のタイミングってどんな感じ？",
            "短時間で効率よく英単語を頭に入れるコツってありますか？",
        ],
        [
            "一度に完璧に覚えようとせず、短い例文ごと声に出して三日連続で触れると残りやすいですよ。",
            "翌朝と三日後にサッと見直す間隔反復を回すと、少ない負担で記憶に定着しやすいですよ。",
        ],
    ),
    (
        "cleaning_tr",
        [
            "キッチンの排水口のぬめりを予防する簡単な方法ってある？",
            "シンク周りを綺麗に保つコツって何かありますか？",
            "水回りの掃除を楽にするちょっとした工夫ってあるかな？",
        ],
        [
            "洗い物の最後に熱いお湯ではなく常温の水でしっかり流し、週に一度酸素系漂白剤を使うと綺麗を保てますよ。",
            "アルミホイルを軽く丸めてゴミ受けに入れておくと、ぬめりが出にくくなってお手入れが楽になりますよ。",
        ],
    ),
    (
        "desk_tr",
        [
            "在宅ワークのデスク周りがごちゃつきがちなんだけど、整えるコツある？",
            "充電ケーブルの配線をスッキリまとめる方法って何が楽かな？",
            "机の上を広く使うために見直すべきアイテムって何かある？",
        ],
        [
            "デスク裏にケーブルトレーを付けて電源タップごと浮かせてしまうと、掃除もしやすくて一気に片付きますよ。",
            "モニターアームで画面を浮かせるだけでも手元のスペースが広がって作業しやすくなりますよ。",
        ],
    ),
]

EVAL_SPEAK_DOMAINS: list[tuple[str, list[str], list[str]]] = [
    (
        "garden_ev",
        [
            "ベランダでバジルを育てたいんですが、日当たりはどれくらい必要でしょうか？",
            "プランター栽培のバジルを元気に育てるには、日照時間は何時間ほどいりますか？",
            "家庭菜園でバジルを植えてみたくて、置き場所のコツはありますか？",
        ],
        [
            "一日四時間以上しっかり日光が当たる風通しの良い場所なら丈夫に育ちます。",
            "朝日が当たる南向きか東向きのベランダに置いて、土が乾いたらたっぷり水やりするといいですよ。",
        ],
    ),
    (
        "camera_ev",
        [
            "夜景をスマホで綺麗に撮るには、設定をどう変えればよいでしょうか？",
            "夜間の街並みをスマートフォンでブレずに写すコツはありますか？",
            "暗い場所でのスマホ撮影が白飛びしがちで、調整方法を知りたいです。",
        ],
        [
            "ナイトモードを有効にして、手すりなどに軽く固定しつつ露出を少し下げると引き締まった写真になります。",
            "レンズの指紋を拭いてから明るさスライダーを少し暗めに合わせると、光の滲みが抑えられます。",
        ],
    ),
    (
        "tea_ev",
        [
            "緑茶の渋みを抑えて甘みを引き出す淹れ方はありますか？",
            "煎茶を苦くせずに旨味たっぷりに淹れるお湯の温度を知りたいです。",
            "急須で日本茶を美味しく淹れるコツってどう思いますか？",
        ],
        [
            "湯冷ましでお湯を七十度前後まで冷ましてから、一分ほどじっくり浸出させるとまろやかな甘みが出ます。",
            "沸かしたお湯を湯呑みに一度移して温度を落としてから急須に注ぐと、渋みが和らぎます。",
        ],
    ),
    (
        "packing_ev",
        [
            "二泊三日の出張で荷物を減らす工夫はありますか？",
            "短期の国内出張でバッグを軽くまとめるコツを知りたいです。",
            "三日間のビジネス移動で衣類がかさばらないパッキング方法はありますか？",
        ],
        [
            "着回しできるインナーだけ日数分用意し、上着は一着に絞って圧縮袋を使うと大幅に軽くなります。",
            "ホテルの備品で済むアメニティを省き、充電器を多ポート一個に統合すると荷物がすっきりします。",
        ],
    ),
    (
        "sleep_ev",
        [
            "昼寝は長すぎると逆にだるくなりますよね、何分くらいが適切でしょうか？",
            "午後の仮眠で頭をスッキリさせるには、どれくらいの長さが理想ですか？",
            "ランチ後のパワーナップの最適な時間を知りたいです。",
        ],
        [
            "十五分から二十分以内の短い仮眠に留めると、深い眠りに入る前に起きられて午後も動きやすいです。",
            "横にならずに椅子にもたれて十五分ほど目を閉じるだけでも、午後の集中力が回復しやすいです。",
        ],
    ),
    (
        "bicycle_ev",
        [
            "自転車の空気はどれくらいの頻度で補充すべきでしょうか？",
            "クロスバイクやママチャリのタイヤ空気圧をチェックする間隔を知りたいです。",
            "パンク予防のために自転車の空気を入れる目安はありますか？",
        ],
        [
            "月に一度ほどのペースで空気圧を確認して入れておくと、パンク予防になってペダルも軽くなります。",
            "二週間から一か月に一度空気を入れておけば、リム打ちパンクを防げて走りやすさが保てます。",
        ],
    ),
    (
        "laundry_ev",
        [
            "白いシャツの襟元の黄ばみを落とす洗濯のコツはありますか？",
            "ワイシャツの皮脂汚れを家庭の洗濯で綺麗に落とす方法を知りたいです。",
            "部屋干しでも衣類が匂いにくくなる干し方はありますか？",
        ],
        [
            "洗濯機に入れる前にぬるま湯と中性洗剤で襟元を軽くもみ洗いしておくと、黄ばみが残りにくくなります。",
            "衣類同士の間隔を拳一つぶん空けてサーキュレーターで風を当てると、生乾き臭を防ぎやすいです。",
        ],
    ),
    (
        "stationery_ev",
        [
            "万年筆を久しぶりに使うとき、インクが出にくい場合の対処法はありますか？",
            "手帳に裏抜けしにくいボールペンの選び方を知りたいです。",
            "メモ帳を使い分けたいんですが、おすすめのサイズ感はありますか？",
        ],
        [
            "ペン先をぬるま湯にしばらく浸けて固まったインクを溶かしてから拭き取ると、書き味が戻りやすいです。",
            "ゲルインクの極細タイプや油性の低粘度インクを選ぶと、薄い手帳用紙でも裏抜けを抑えられます。",
        ],
    ),
]

# --- Hesitation (ACT_LISTEN): (topic_id, fillers, mid_clause, cont_clause, slice_ratio) ---
TRAIN_HESITATION_DOMAINS: list[tuple[str, list[str], str, str, float]] = [
    ("hes_weather_tr", ["えーと、", "うーん、", "あのー、"], "明日の午後から渋谷のほうへ出かける予定なんですけど、", "雨降りそうですかね？", 0.62),
    ("hes_dinner_tr", ["うーん、", "えっと、", "えーと、"], "今夜の晩ごはん、冷蔵庫に豚肉とキャベツがあって何にしようか迷ってて、", "炒め物がいちばん早いかな。", 0.64),
    ("hes_train_tr", ["あのー、", "えっと、", "えーと、"], "新宿から品川までこの時間帯に移動するときって、", "山手線と埼京線だとどっちが早いですか？", 0.58),
    ("hes_gift_tr", ["うーん、", "えーと、", "あのさ、"], "友達の誕生日プレゼントを三千円くらいで探してるんだけど、", "実用的な小物ってあるかな？", 0.62),
    ("hes_pc_tr", ["えっと、", "あのー、", "うーん、"], "さっきから家のWi-Fiの調子がちょっと変で繋がりにくくて、", "ルーター再起動したほうがいいのかな？", 0.60),
    ("hes_movie_tr", ["えーと、", "うーん、", "あのー、"], "週末に久しぶりで映画館に行こうかなと思ってるんですけど、", "最近評判いい作品ってあります？", 0.62),
    ("hes_cafe_tr", ["あのー、", "えっと、", "うーん、"], "駅前にできた新しいカフェで少し作業してみたくて、", "電源とか使える席ってあるのかな？", 0.60),
    ("hes_app_tr", ["えーと、", "えっと、", "うーん、"], "スマホの写真が容量いっぱいになって整理しようと思ってるんだけど、", "クラウドに逃がすのが楽かな？", 0.62),
]

EVAL_HESITATION_DOMAINS: list[tuple[str, list[str], str, str, float]] = [
    ("hes_museum_ev", ["えっとですね、", "あのですね、", "えーっと、"], "上野の美術館って今週末もかなり混んでるかなって思って、", "当日券でも入れますかね？", 0.62),
    ("hes_bread_ev", ["あのですね、", "うーんと、", "えーっと、"], "ホームベーカリーで初めて食パンを焼いてみたいんだけど、", "強力粉って何でも大丈夫かな？", 0.62),
    ("hes_run_ev", ["うーんと、", "えっとですね、", "えーっと、"], "来月から運動不足解消にランニングを始めようと思ってて、", "シューズ選びで気をつけることある？", 0.60),
    ("hes_plant_ev", ["えっとですね、", "えーっと、", "あのですね、"], "部屋に置いてる観葉植物の葉っぱが少し黄色くなってきちゃって、", "水のあげすぎなのかな？", 0.64),
    ("hes_camp_ev", ["あのですね、", "うーんと、", "えっとですね、"], "涼しくなる秋ごろにソロキャンプへ行ってみたいんですが、", "寝袋の温度帯はどれくらいがいいですか？", 0.58),
    ("hes_aquarium_ev", ["えーっと、", "あのですね、", "うーんと、"], "ベランダの水槽でメダカを飼い始めようとしてて、", "水換えの頻度は週に一回くらいで足りますか？", 0.58),
]

# --- Natural Minimal Pairs: (topic_id, speak_short_completed, listen_hesitation_prefix, listen_full_for_slice, slice_ratio, ai_reply) ---
TRAIN_MINIMAL_PAIR_BANK: list[tuple[str, str, str, str, float, str]] = [
    (
        "mp_weather_tr",
        "明日の渋谷って雨かな？",
        "えーと、明日の渋谷って、",
        "えーと、明日の渋谷って、午後から雨降るんでしたっけ？",
        0.46,
        "明日の渋谷は午後三時ごろから弱い雨が降る予報ですよ。",
    ),
    (
        "mp_dinner_tr",
        "今夜の晩ごはん、何がいいかな？",
        "うーん、今夜の晩ごはん、",
        "うーん、今夜の晩ごはん、豚肉とキャベツで何が作れるかな？",
        0.44,
        "豚肉とキャベツなら回鍋肉や生姜焼き風の炒め物が手軽ですよ。",
    ),
    (
        "mp_train_tr",
        "新宿から品川は山手線が早い？",
        "あのー、新宿から品川って、",
        "あのー、新宿から品川って、山手線と埼京線どっちが早いですか？",
        0.46,
        "本数が多い山手線なら乗り換えなしで二十分ほどですよ。",
    ),
    (
        "mp_gift_tr",
        "友達へのプレゼント、何がいい？",
        "えっと、友達へのプレゼントで、",
        "えっと、友達へのプレゼントで、三千円くらいの小物ってあるかな？",
        0.47,
        "ハンドクリームやドリップコーヒーの詰め合わせが喜ばれやすいですよ。",
    ),
    (
        "mp_wifi_tr",
        "ルーター再起動したほうがいい？",
        "えーと、Wi-Fiの調子が変で、",
        "えーと、Wi-Fiの調子が変で、ルーター再起動したほうがいいかな？",
        0.48,
        "一度電源を抜いて三十秒ほど待ってから入れ直すと改善しやすいですよ。",
    ),
    (
        "mp_movie_tr",
        "最近おすすめの映画ある？",
        "うーん、週末に映画を見たくて、",
        "うーん、週末に映画を見たくて、最近評判いい作品ってあります？",
        0.48,
        "ミステリー系やヒューマンドラマの新作が今ちょうど評判いいですよ。",
    ),
]

EVAL_MINIMAL_PAIR_BANK: list[tuple[str, str, str, str, float, str]] = [
    (
        "mp_museum_ev",
        "上野の美術館は当日券ある？",
        "えっとですね、上野の美術館って、",
        "えっとですね、上野の美術館って、今週末は当日券でも入れますか？",
        0.48,
        "週末は混雑しやすいため、公式サイトから事前に日時指定チケットを購入しておくのがおすすめです。",
    ),
    (
        "mp_bread_ev",
        "食パンはどの強力粉がいい？",
        "あのですね、食パンを焼きたくて、",
        "あのですね、食パンを焼きたくて、強力粉って何でも大丈夫ですか？",
        0.48,
        "最初は定番のカメリアなどの強力粉から試すと膨らみやすいです。",
    ),
    (
        "mp_run_ev",
        "ランニング靴の選び方ある？",
        "うーんと、来月から走りたくて、",
        "うーんと、来月から走りたくて、シューズ選びのコツありますか？",
        0.47,
        "クッション性と足幅のフィット感を重視して試着すると続けやすいです。",
    ),
    (
        "mp_plant_ev",
        "観葉植物の葉が黄色いんだけど。",
        "えーっと、観葉植物の葉っぱが、",
        "えーっと、観葉植物の葉っぱが、少し黄色くなってきちゃってさ。",
        0.48,
        "根腐れしやすいので、土の表面が乾いてから水やりするペースに見直すといいですよ。",
    ),
]

# --- Barge-in (ACT_YIELD): (topic_id, u0, a0, barge_variants, a_recover) ---
TRAIN_BARGEIN_DOMAINS: list[tuple[str, str, str, list[str], str]] = [
    (
        "barge_station_tr",
        "明日の渋谷の天気教えて。",
        "明日の渋谷は午前中が曇りで、午後三時ごろから弱い雨が降る予報なので、夕方のお出かけには傘があると安心です。",
        [
            "あ、ごめん、それじゃなくて新宿のほうだった！",
            "ちょっと待って、渋谷じゃなくて新宿の天気！",
            "あ、言い間違えた、新宿のほうを聞きたかったの。",
        ],
        "あ、新宿ですね！新宿も午後三時ごろから小雨の予報ですよ。",
    ),
    (
        "barge_timer_tr",
        "パスタの茹で時間ってどれくらいだっけ？",
        "標準的な一・六ミリのスパゲッティなら、沸騰したお湯に塩を入れておよそ七分から八分が目安になります。",
        [
            "ちょっと待って、早茹でタイプなんだけど！",
            "あ、ごめん、それ早茹での麺なんだよね！",
            "待って待って、三分の早茹でパスタだった！",
        ],
        "あ、早茹でタイプですね！それなら三分くらいで一度硬さを確認するのがいいですよ。",
    ),
    (
        "barge_meeting_tr",
        "今日の午後って予定入ってたっけ？",
        "今日の午後は十四時から定例ミーティングが入っていて、そのあと十六時から設計レビューの予定になっています。",
        [
            "あ、今日じゃなくて明日の午後を聞きたかったの。",
            "ごめん、間違えた！明日の午後の予定だった。",
            "ちょっと待って、明日の午後の空き状況が知りたいの。",
        ],
        "失礼しました、明日の午後ですね。明日の午後は今のところ空いていますよ。",
    ),
    (
        "barge_recipe_tr",
        "カレーの隠し味って何が合うかな？",
        "定番だとすりおろしリンゴやハチミツで甘みを出したり、インスタントコーヒーを少し足してコクを深める方法があります。",
        [
            "ごめん、甘口じゃなくて辛めにしたいんだよね。",
            "あ、待って、甘くするんじゃなくてスパイシーにしたいの！",
            "ちょっとストップ、今回は辛口寄りで作る予定なんだ。",
        ],
        "なるほど、辛めですね！それならガラムマサラやカイエンペッパーを仕上げに少し足すと香りが立ちますよ。",
    ),
    (
        "barge_route_tr",
        "東京駅から秋葉原って歩いて行ける？",
        "東京駅の丸の内側からだとゆっくり歩いてだいたい半時間くらいですが、山手線や京浜東北線なら二駅で四分ほどです。",
        [
            "あ、ごめん、東京駅じゃなくて神田駅からだった！",
            "ちょっと待って、出発は神田駅のつもりだったの。",
        ],
        "あ、神田駅からですね！それなら徒歩十分ちょっとで着きますよ。",
    ),
]

EVAL_BARGEIN_DOMAINS: list[tuple[str, str, str, list[str], str]] = [
    (
        "barge_flight_ev",
        "羽田空港から横浜って電車でどれくらい？",
        "京急線を使うと羽田空港から横浜駅まで直通のエアポート急行や快特でおおよそ二十五分から三十分ほどで到着します。",
        [
            "すみません、言い間違えました、成田空港のほうです！",
            "あ、違います、羽田ではなく成田空港からなんです！",
        ],
        "成田空港ですね！成田エクスプレスを使うと横浜までおよそ九十分ほどかかりますよ。",
    ),
    (
        "barge_battery_ev",
        "スマホのバッテリー長持ちさせる設定ある？",
        "画面の明るさを自動調整にして、バックグラウンド更新を不要なアプリだけオフにするだけでも消費を抑えられます。",
        [
            "あ、違います、ノートパソコンのバッテリーの話なんです！",
            "すみません、スマホではなくラップトップPCのほうを知りたくて！",
        ],
        "あ、ノートパソコンですね！電源モードを省電力にして、充電上限を八十パーセントに設定すると劣化も抑えられますよ。",
    ),
    (
        "barge_parcel_ev",
        "コンビニから荷物を送るときのサイズ制限って？",
        "一般的な宅配便の規定では、縦横高さの三辺合計が百六十センチ以内、重量は二十五キロ以下と定められています。",
        [
            "すみません、ポスト投函できる小さい封筒のほうです！",
            "あ、違います、厚さの制限があるメール便の話なんです！",
        ],
        "ポスト投函の便でしたら、厚さ三センチ以内かつ長辺三十四センチ以内の規格に収める必要があります。",
    ),
]

# --- Strictly Disjoint Backchannel Utterances (Train vs Eval, zero 8-gram overlap) ---
TRAIN_BACKCHANNEL_UTTERANCES: list[str] = [
    "うん、なるほど",
    "へえ、そうなんだ",
    "うんうん",
    "あー、たしかに",
    "ふむふむ、なるほどね",
    "おお、いいね",
    "うん、わかる",
    "あー、そういうことか",
    "へえ、知らなかった",
    "なるほどなあ",
    "うんうん、それで？",
    "あー、いいかも",
]

EVAL_BACKCHANNEL_UTTERANCES: list[str] = [
    "はい、わかります",
    "おお、すごいですね",
    "ええ、そうですよね",
    "参考になります",
    "たすかります",
    "はい、はい",
    "あ、よさそうですね",
    "ほお、興味深いです",
    "ええ、なるほどです",
    "それは助かりますね",
]

# --- Strictly Disjoint Idle / Ambient Items (Train vs Eval, zero topic_id & 8-gram overlap) ---
TRAIN_IDLE_AMBIENT_ITEMS: list[tuple[str, str]] = [
    ("idle_tr_roomtone_01", ""),
    ("idle_tr_roomtone_02", ""),
    ("idle_tr_selftalk_01", "あれ、鍵どこ置いたっけな…"),
    ("idle_tr_selftalk_02", "ふぅ、ちょっと一息つこうかな"),
    ("idle_tr_selftalk_03", "うーん、今日はわりと涼しいな"),
    ("idle_tr_selftalk_04", "そろそろお湯でも沸かそうかな"),
    ("idle_tr_selftalk_05", "んー、肩がちょっと凝ってきたな"),
    ("idle_tr_selftalk_06", "あ、メモ帳カバンの中だった"),
    ("idle_tr_selftalk_07", "よし、もうひと頑張りするか"),
    ("idle_tr_selftalk_08", "あれ、スマホの充電あと少しだ"),
]

EVAL_IDLE_AMBIENT_ITEMS: list[tuple[str, str]] = [
    ("idle_ev_roomtone_01", ""),
    ("idle_ev_roomtone_02", ""),
    ("idle_ev_selftalk_01", "さて、窓を少し開けて換気しよう"),
    ("idle_ev_selftalk_02", "おっ、外が少し明るくなってきた"),
    ("idle_ev_selftalk_03", "眼鏡拭きが見当たらないなあ"),
    ("idle_ev_selftalk_04", "あ、洗濯機もうすぐ終わる時間だ"),
    ("idle_ev_selftalk_05", "ふー、熱いお茶でも飲もうっと"),
    ("idle_ev_selftalk_06", "郵便受けあとで確認しなくちゃ"),
]

# =============================================================================
# Compositional Japanese Diversity Slots & Async Tool-Call Banks (Train vs Eval)
# =============================================================================

PROD_CATEGORY_RATIOS: dict[str, float] = {
    "short_gap_speak": 0.28,
    "hesitation_listen": 0.22,
    "playing_yield": 0.13,
    "playing_continue": 0.10,
    "tool_call": 0.16,
    "idle_ambient": 0.11,
}

# --- Additional Compositional Speak Slots (Train vs Eval disjoint vocabulary) ---
TRAIN_COMP_SPEAK_TIME: tuple[str, ...] = ("今朝", "昼すぎ", "夕方", "夜", "週末", "来週")
TRAIN_COMP_SPEAK_ENDINGS: tuple[str, ...] = ("どうかな？", "いい方法ある？", "コツ教えて。", "どうすればいい？")
TRAIN_COMP_SPEAK_TOPICS: list[tuple[str, str, str, str]] = [
    ("comp_bread_tr", "冷凍した食パンを", "トースターでふわっと焼くのって", "表面に霧吹きで軽く水をかけてから焼くと外はカリッと中はふんわりしますよ。"),
    ("comp_shoes_tr", "スニーカーの白いソールを", "傷めずに綺麗にするのって", "メラミンスポンジに少し水を含ませて優しくこすると手軽に白さが戻りますよ。"),
    ("comp_pasta_tr", "ワンパンで作るペペロンチーノを", "乳化させて美味しく仕上げるのって", "ゆで汁を少し多めに残して火を止めてからオリーブオイルを手早く混ぜるとまとまりますよ。"),
    ("comp_rice_tr", "余った冷やご飯を", "炊きたてみたいに温め直すのって", "耐熱皿に平らに広げてラップをふんわりかけ、六十秒ずつ様子を見て温めるといいですよ。"),
    ("comp_closet_tr", "季節外れの厚手ニットを", "型崩れさせずにしまうのって", "ハンガーに掛けず軽くたたんで不織布の袋に防虫剤と一緒に入れると長持ちしますよ。"),
    ("comp_tomato_tr", "買ってきたプチトマトを", "日持ちさせて保存するのって", "ヘタを取って水洗いしたあとキッチンペーパーで水気を拭き取り密閉容器に入れると保ちますよ。"),
    ("comp_desk_tr", "長時間座りっぱなしの姿勢を", "楽にリセットする体操って", "一時間ごとに立ち上がって肩甲骨を後ろに五回回すだけでも血流が良くなりますよ。"),
    ("comp_glass_tr", "キッチンの曇ったグラスを", "ピカピカに磨き上げるのって", "クエン酸を溶かしたぬるま湯に少し浸けてからマイクロファイバーで拭くと透明感が戻りますよ。"),
    ("comp_bag_tr", "毎日使うリュックの肩紐を", "疲れにくい長さに合わせるコツって", "背負ったときに底が腰骨の少し上に来る位置へ調整すると重さが分散されますよ。"),
    ("comp_ice_tr", "製氷機の氷を", "溶けにくく透明に作る工夫って", "一度沸騰させて冷ました水をゆっくり凍らせると気泡が抜けて硬い氷になりますよ。"),
    ("comp_curry_tr", "作りすぎたカレーを", "風味を落とさず冷凍するのって", "じゃがいもだけ取り除いて小分けパックで急速冷凍すると解凍後も滑らかですよ。"),
    ("comp_mouse_tr", "ワイヤレスマウスの反応が", "ときどき飛ぶのを直す方法って", "レシーバーをUSBハブではなく本体に直接挿して机の素材を変えるだけでも安定しますよ。"),
]

EVAL_COMP_SPEAK_TIME: tuple[str, ...] = ("早朝", "正午ごろ", "夜間", "連休", "来月", "休日")
EVAL_COMP_SPEAK_ENDINGS: tuple[str, ...] = ("いかがでしょうか？", "工夫はありますか？", "秘訣を知りたいです。", "対処法はありますか？")
EVAL_COMP_SPEAK_TOPICS: list[tuple[str, str, str, str]] = [
    ("comp_kettle_ev", "電気ケトルの内側の白い水垢を", "安全に落とすお手入れは", "満水にした水へクエン酸を大さじ一杯入れて沸騰させ、一時間ほど置いてからすすぐと落ちます。"),
    ("comp_wood_ev", "木製のまな板の匂い移りを", "すっきりと防ぐ扱い方は", "切る前に表面を水で濡らしておき、使用後は塩を振ってタワシで洗うと匂いが残りにくいです。"),
    ("comp_towel_ev", "ごわついたバスタオルを", "ふんわり柔らかく洗い上げるには", "干す前に十回ほど強めに振りさばいてパイルを立たせてから風通しのよい日陰に干すと戻ります。"),
    ("comp_lens_ev", "冬場にメガネが曇るのを", "手軽かつ確実に抑える手順は", "曇り止めクロスで両面を軽く拭き、マスクの上端を少し内側に折っておくと視界が保てます。"),
    ("comp_herb_ev", "切り花の花瓶の水を", "なるべく長く清潔に保つには", "茎の切り口を水中で斜めに切り戻し、毎日涼しい時間帯に水を替えると長持ちします。"),
    ("comp_rug_ev", "カーペットに付いた家具の凹みを", "元のふっくらした状態へ戻すのは", "凹んだ箇所に濡れタオルを当ててスチームアイロンを少し浮かせて当てると繊維が起き上がります。"),
    ("comp_zipper_ev", "金属ファスナーの滑りが", "硬くなってきたときの改善策は", "鉛筆の芯の黒鉛や無色のリップクリームを歯の部分に薄く塗って数回往復させると軽くなります。"),
    ("comp_book_ev", "濡れて波打った文庫本のページを", "綺麗に平らへ近づける方法は", "ページ間にキッチンペーパーを挟んで重しを乗せ、数日かけてゆっくり湿気を抜くと整います。"),
]

# --- Additional Compositional Hesitation Slots (Train vs Eval disjoint) ---
TRAIN_COMP_HES_FILLERS: tuple[str, ...] = ("えーと、", "うーん、", "あのー、", "えっと、", "なんだっけ、")
TRAIN_COMP_HES_ITEMS: list[tuple[str, str, str]] = [
    ("hes_comp_mail_tr", "さっき届いた案内メールの日時をもう一度確認したくて、", "添付のPDFを開けば載ってるかな？"),
    ("hes_comp_bus_tr", "駅前から出てるコミュニティバスに乗ろうか迷ってて、", "最終って何時ごろだったかな？"),
    ("hes_comp_soup_tr", "お昼に味噌汁を作ろうと思って具材を見てるんだけど、", "豆腐とわかめ以外になにが合うかな？"),
    ("hes_comp_light_tr", "デスクの蛍光灯がちょっと暗く感じるようになってきて、", "LEDの電球に替えたほうが明るいかな？"),
    ("hes_comp_file_tr", "共有フォルダに入れた資料のファイル名を忘れてしまって、", "更新日時で並べ替えたら見つかるかな？"),
    ("hes_comp_tire_tr", "週末に車で遠出する前に空気圧を見ておきたくて、", "ガソリンスタンドで測ってもらえるかな？"),
    ("hes_comp_shirt_tr", "明日着ていくジャケットに合うインナーを探してるんだけど、", "白の無地シャツがいちばん無難かな？"),
    ("hes_comp_rain_tr", "さっきまで晴れてたのに急に風が強くなってきて、", "ベランダの洗濯物取り込んだほうがいいかな？"),
]

EVAL_COMP_HES_FILLERS: tuple[str, ...] = ("えっとですね、", "あのですね、", "うーんと、", "えーっと、", "ええとですね、")
EVAL_COMP_HES_ITEMS: list[tuple[str, str, str]] = [
    ("hes_comp_ticket_ev", "来週の展示会の事前予約ページを開こうとしてるんですが、", "スマートフォンからでも申し込めますか？"),
    ("hes_comp_spice_ev", "棚の奥から未開封のスパイスを見つけたんですけど、", "賞味期限が切れていても香りづけに使えますか？"),
    ("hes_comp_chair_ev", "在宅勤務用の椅子の高さを少しずつ調整している最中で、", "足裏が床に着く高さが基本でしょうか？"),
    ("hes_comp_clock_ev", "壁掛け時計の電池を交換したばかりで時刻を合わせたくて、", "電波を受信するまで少し待ったほうがいいですか？"),
    ("hes_comp_bag_ev", "機内持ち込み用のキャリーケースを新調しようか検討中で、", "航空会社ごとにサイズ規定が違いますよね？"),
    ("hes_comp_tea_ev", "頂き物の紅茶葉が二種類あってどちらから開けようか悩んでて、", "香りが飛びにくい保存缶に移すべきでしょうか？"),
]

# --- Additional Compositional Idle Self-Talk Slots (Train vs Eval disjoint) ---
TRAIN_IDLE_PREFIXES: tuple[str, ...] = ("あ、", "んー、", "ふぅ、", "よし、", "おっと、")
TRAIN_IDLE_BODIES: tuple[str, ...] = (
    "マグカップ洗ってこよ",
    "カレンダーに印つけとかなきゃ",
    "そろそろ休憩にしようかな",
    "窓の外ちょっと見てみよう",
    "充電ケーブルどこ行ったっけ",
    "メモ用紙あと少ししかないや",
    "冷蔵庫に牛乳まだあったかな",
    "靴紐ゆるんでたから結び直そう",
    "ゴミ出しの日たしか明日だよな",
    "タイルの目地あとで拭いとこ",
)

EVAL_IDLE_PREFIXES: tuple[str, ...] = ("さて、", "おや、", "ふー、", "むむ、", "おっ、")
EVAL_IDLE_BODIES: tuple[str, ...] = (
    "加湿器の水を足しておこう",
    "観葉植物の土が乾いてきたな",
    "届いた段ボールを畳まないと",
    "眼鏡のネジ少し緩んでるかも",
    "文庫本のしおり挟み直そう",
    "玄関の傘立て整理しなくちゃ",
    "電気代の明細あとで見ようっと",
    "机のほこりを軽く払っておこう",
)

# --- Expanded Backchannel Utterances (Train vs Eval disjoint) ---
TRAIN_BACKCHANNEL_EXTRA: tuple[str, ...] = (
    "へー、なるほどねえ",
    "うんうん、たしかに",
    "あー、わかるわかる",
    "おー、すごいじゃん",
    "ふむふむ、それでそれで？",
    "あー、そういうこと",
    "うん、いいと思う",
    "へえ、意外だなあ",
    "なるほどね、納得",
    "うん、ちょうどいいね",
    "あー、助かるなあ",
    "おっ、それはいいね",
)

EVAL_BACKCHANNEL_EXTRA: tuple[str, ...] = (
    "なるほど、よくわかります",
    "ええ、たしかにそうですね",
    "ほお、それは面白いですね",
    "はい、おっしゃる通りです",
    "ええ、とても参考になります",
    "あ、なるほどですね",
    "はい、引き続きどうぞ",
    "おお、それは助かります",
    "ええ、承知いたしました",
    "はい、しっかり聞いています",
)

# --- Async Tool-Call Banks (Train vs Eval strictly disjoint) ---
# Subtype targets per blueprint:
#   generic_tool: 40%, empty_tags_tool (tags=[]): 38% (>=35%), negative_dilution: 22% (<=40%)
TRAIN_TOOL_CANDIDATE_SETS: tuple[tuple[str, ...], ...] = (
    ("set_timer", "get_weather", "add_memo"),
    ("set_alarm", "calc_math", "check_schedule"),
    ("get_weather", "check_schedule", "set_timer", "add_memo"),
    ("calc_math", "set_timer", "set_alarm"),
)

EVAL_TOOL_CANDIDATE_SETS: tuple[tuple[str, ...], ...] = (
    ("create_reminder", "lookup_forecast", "save_note"),
    ("start_stopwatch", "convert_unit", "search_trivia"),
    ("lookup_forecast", "save_note", "create_reminder", "convert_unit"),
    ("convert_unit", "start_stopwatch", "search_trivia"),
)

TRAIN_TAG_CANDIDATE_SETS: tuple[tuple[str, ...], ...] = (
    ("smile", "nod"),
    ("smile", "thinking", "nod"),
    ("nod", "cheerful"),
)

EVAL_TAG_CANDIDATE_SETS: tuple[tuple[str, ...], ...] = (
    ("happy", "attentive"),
    ("curious", "attentive"),
)

TRAIN_TOOL_TIME_SLOTS: tuple[tuple[str, int], ...] = (
    ("三分", 3),
    ("五分", 5),
    ("十分", 10),
    ("十五分", 15),
    ("二十分", 20),
    ("三十分", 30),
)

TRAIN_TOOL_CITIES: tuple[str, ...] = ("東京", "渋谷", "新宿", "横浜", "大阪", "札幌")
TRAIN_TOOL_DAYS: tuple[str, ...] = ("今日", "明日", "明後日", "週末")
TRAIN_TOOL_MEMOS: tuple[str, ...] = (
    "牛乳を買う",
    "歯医者の予約",
    "傘を持っていく",
    "クリーニングを受け取る",
    "電池を買ってくる",
    "資料を送る",
)
TRAIN_TOOL_CALCS: tuple[tuple[str, str, str], ...] = (
    ("千八百円を三人で割ったら", "1800 / 3", "600円"),
    ("二千四百円の二割引きって", "2400 * 0.8", "1920円"),
    ("四百五十円を四つ買うと", "450 * 4", "1800円"),
    ("三千六百円を五人で分けると", "3600 / 5", "720円"),
)
TRAIN_TOOL_ALARMS: tuple[str, ...] = ("六時三十分", "七時ちょうど", "七時十五分", "八時十分", "九時前")

TRAIN_TOOL_NEG_DILUTION: list[tuple[str, str, str]] = [
    ("tool_neg_timer_tr", "タイマー使わずに感覚だけでパスタ茹でるのって難しいよね。", "そうですね、火加減や湯量で変わるので慣れるまでは測るのが確実ですよ。"),
    ("tool_neg_weather_tr", "天気の話をすると、ついベランダの洗濯物を思い出しちゃうな。", "急な空模様の変化が気になるときは特にそうですよね。"),
    ("tool_neg_memo_tr", "メモを取る習慣をつけたいんだけど、紙とスマホどっちが続くかな？", "思い立った瞬間に開けるほうを選ぶと、無理なく習慣になりやすいですよ。"),
    ("tool_neg_alarm_tr", "目覚ましアラームが鳴る五分前に目が覚めることってよくあるよね。", "体内時計がリズムを覚えていると、鳴る直前に起きることがありますよね。"),
    ("tool_neg_calc_tr", "暗算でサッと割り勘を計算できる人ってかっこいいよね。", "よく使う金額のパターンを覚えておくと暗算も速くなりますよ。"),
    ("tool_neg_sched_tr", "予定を詰め込みすぎると、週末にどっと疲れが出ちゃうんだよね。", "あえて何もしない余白の時間を作っておくとリフレッシュしやすいですよ。"),
    ("tool_neg_clock_tr", "腕時計を外して過ごすと、時間の流れがゆっくりに感じるな。", "時刻を頻繁に見ないだけでも気持ちが落ち着きますよね。"),
    ("tool_neg_rain_tr", "雨の日の朝って、いつもより少しだけ静かに聞こえる気がする。", "雨音が周囲の雑音をマスクしてくれるので、静けさを感じやすいんですよ。"),
]

EVAL_TOOL_STOPWATCH_TARGETS: tuple[str, ...] = ("ストレッチ", "プランク", "音読", "集中作業", "コーヒー抽出")
EVAL_TOOL_CITIES: tuple[str, ...] = ("仙台", "名古屋", "京都", "神戸", "福岡", "広島")
EVAL_TOOL_DAYS: tuple[str, ...] = ("本日", "翌朝", "金曜", "日曜")
EVAL_TOOL_NOTES: tuple[str, ...] = (
    "電球の型番を控える",
    "図書館の返却期限",
    "クリーニングの引換券",
    "健康診断の持ち物",
    "郵便物の発送準備",
)
EVAL_TOOL_UNITS: tuple[tuple[str, str, str], ...] = (
    ("三マイルをキロメートルへ換算", "3 mi to km", "約四・八三キロメートル"),
    ("五十グラムをオンスへ変換", "50 g to oz", "約一・七六オンス"),
    ("華氏七十七度を摂氏へ変換", "77 F to C", "二十五度"),
    ("二リットルをミリリットルへ換算", "2 L to mL", "二千ミリリットル"),
)
EVAL_TOOL_REMINDERS: tuple[tuple[str, str], ...] = (
    ("十五時に宅配便の受け取り", "15:00"),
    ("十八時にゴミ出しの準備", "18:00"),
    ("二十時に服薬の確認", "20:00"),
    ("九時三十分に会議リンク確認", "09:30"),
)

EVAL_TOOL_NEG_DILUTION: list[tuple[str, str, str]] = [
    ("tool_neg_forecast_ev", "予報が外れて急に晴れると、なんだか得した気分になりますよね。", "予定外の良い天気だと足取りも軽くなりますよね。"),
    ("tool_neg_note_ev", "ノートに手書きでまとめるのとデジタルで残すの、使い分けが難しいです。", "アイデア出しは手書き、検索したい情報はデジタルと分けると快適ですよ。"),
    ("tool_neg_unit_ev", "料理レシピの単位がグラムと大さじで混ざっていると少し迷いますよね。", "調味料ごとに大さじ一杯の重さが違うので、最初は計量すると安定します。"),
    ("tool_neg_reminder_ev", "リマインダーに頼りすぎると、自分で覚える力が落ちそうで心配になります。", "覚える負担を外に出して大事な判断に集中できる利点もありますよ。"),
    ("tool_neg_watch_ev", "ストップウォッチを見ずに自分の感覚で一分を測るのは意外と難しいですね。", "集中しているときほど実際より短く感じやすいものです。"),
    ("tool_neg_trivia_ev", "ちょっとした豆知識を知っていると、雑談の話題が広がって楽しいですよね。", "日常の素朴な疑問から会話が弾むことはよくありますよね。"),
]

DEFAULT_PROFILES: dict[str, dict[str, Any]] = {
    "headset_clean": {"rt60_ms_range": [100.0, 160.0], "snr_db_range": [25.0, 35.0]},
    "laptop_room": {"rt60_ms_range": [140.0, 240.0], "snr_db_range": [18.0, 30.0]},
    "living_room_far": {"rt60_ms_range": [200.0, 300.0], "snr_db_range": [15.0, 26.0]},
    "voip_compressed": {"rt60_ms_range": [100.0, 200.0], "snr_db_range": [16.0, 28.0]},
}


def load_speaker_pool(yaml_path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load speaker_pool_v08.yaml (`pip install pyyaml`).") from exc
    with yaml_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid speaker pool YAML: {yaml_path}")
    return data


def load_external_corpus(jsonl_path: Path, is_eval: bool) -> dict[str, list[dict[str, Any]]]:
    """Load optional external clean-room corpus JSONL filtered by split ('train' vs 'eval')."""
    buckets: dict[str, list[dict[str, Any]]] = {
        "short_gap_speak": [],
        "hesitation_listen": [],
        "minimal_pair": [],
        "playing_yield": [],
        "playing_continue": [],
        "idle_ambient": [],
        "tool_call": [],
    }
    target_split = "eval" if is_eval else "train"
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for _line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec_split = str(rec.get("split", target_split)).lower()
            if rec_split.startswith("eval"):
                rec_split = "eval"
            elif rec_split in ("train", "val"):
                rec_split = "train"
            if rec_split != target_split:
                continue
            cat = str(rec.get("category", "")).strip()
            if cat in buckets:
                buckets[cat].append(rec)
    return buckets


class _ShuffledCycler:
    """Sampling-without-replacement cycler over a list of items (reshuffles only when exhausted)."""

    def __init__(self, items: list[Any], rng: np.random.Generator) -> None:
        self._rng = rng
        self._items = list(items)
        self._order: list[int] = []
        self._cursor: int = 0
        if self._items:
            self._reshuffle()

    def _reshuffle(self) -> None:
        self._order = [int(i) for i in self._rng.permutation(len(self._items))]
        self._cursor = 0

    def has_items(self) -> bool:
        return len(self._items) > 0

    def next_item(self) -> Any:
        if not self._items:
            return None
        if self._cursor >= len(self._order):
            self._reshuffle()
        idx = self._order[self._cursor]
        self._cursor += 1
        return self._items[idx]


class _ExternalCorpusCycler:
    """Per-category 100% priority sampling-without-replacement cycler for external JSONL corpora."""

    def __init__(self, buckets: dict[str, list[dict[str, Any]]], rng: np.random.Generator) -> None:
        self._cyclers: dict[str, _ShuffledCycler] = {
            cat: _ShuffledCycler(items, rng) for cat, items in buckets.items()
        }

    def has_items(self, cat: str) -> bool:
        c = self._cyclers.get(cat)
        return c.has_items() if c is not None else False

    def next_item(self, cat: str) -> dict[str, Any] | None:
        c = self._cyclers.get(cat)
        if c is None or not c.has_items():
            return None
        return c.next_item()


@lru_cache(maxsize=2)
def _build_speak_pool(is_eval: bool) -> tuple[tuple[str, str, str], ...]:
    items: list[tuple[str, str, str]] = []
    domains = EVAL_SPEAK_DOMAINS if is_eval else TRAIN_SPEAK_DOMAINS
    leadins = EVAL_LEADINS if is_eval else TRAIN_LEADINS
    ai_openers = EVAL_AI_OPENERS if is_eval else TRAIN_AI_OPENERS
    for topic_id, u_cores, a_replies in domains:
        for lead in leadins:
            for u_core in u_cores:
                for ai_open in ai_openers:
                    for a_core in a_replies:
                        items.append((topic_id, f"{lead}{u_core}", f"{ai_open}{a_core}"))

    comp_times = EVAL_COMP_SPEAK_TIME if is_eval else TRAIN_COMP_SPEAK_TIME
    comp_ends = EVAL_COMP_SPEAK_ENDINGS if is_eval else TRAIN_COMP_SPEAK_ENDINGS
    comp_topics = EVAL_COMP_SPEAK_TOPICS if is_eval else TRAIN_COMP_SPEAK_TOPICS
    for topic_id, obj_phrase, cond_phrase, a_reply in comp_topics:
        for t_word in comp_times:
            for end_word in comp_ends:
                for lead in leadins[:3]:
                    u_txt = f"{lead}{t_word}、{obj_phrase}{cond_phrase}{end_word}"
                    items.append((topic_id, u_txt, a_reply))
    return tuple(items)


@lru_cache(maxsize=2)
def _build_hesitation_pool(is_eval: bool) -> tuple[tuple[str, str, str, float], ...]:
    items: list[tuple[str, str, str, float]] = []
    domains = EVAL_HESITATION_DOMAINS if is_eval else TRAIN_HESITATION_DOMAINS
    for topic_id, fillers, mid_clause, cont_clause, base_ratio in domains:
        for filler in fillers:
            prefix_txt = f"{filler}{mid_clause}"
            full_txt = f"{prefix_txt}{cont_clause}"
            items.append((topic_id, prefix_txt, full_txt, float(base_ratio)))

    comp_fillers = EVAL_COMP_HES_FILLERS if is_eval else TRAIN_COMP_HES_FILLERS
    comp_items = EVAL_COMP_HES_ITEMS if is_eval else TRAIN_COMP_HES_ITEMS
    for topic_id, mid_clause, cont_clause in comp_items:
        for filler in comp_fillers:
            prefix_txt = f"{filler}{mid_clause}"
            full_txt = f"{prefix_txt}{cont_clause}"
            items.append((topic_id, prefix_txt, full_txt, 0.60))
    return tuple(items)


@lru_cache(maxsize=2)
def _build_minimal_pair_pool(is_eval: bool) -> tuple[tuple[str, str, str, str, float, str], ...]:
    bank = EVAL_MINIMAL_PAIR_BANK if is_eval else TRAIN_MINIMAL_PAIR_BANK
    return tuple(bank)


@lru_cache(maxsize=2)
def _build_bargein_pool(is_eval: bool) -> tuple[tuple[str, str, str, str, str], ...]:
    items: list[tuple[str, str, str, str, str]] = []
    domains = EVAL_BARGEIN_DOMAINS if is_eval else TRAIN_BARGEIN_DOMAINS
    for topic_id, u0, a0, barge_variants, a_recover in domains:
        for u_barge in barge_variants:
            items.append((topic_id, u0, a0, u_barge, a_recover))
    return tuple(items)


@lru_cache(maxsize=2)
def _build_backchannel_pool(is_eval: bool) -> tuple[str, ...]:
    base = EVAL_BACKCHANNEL_UTTERANCES if is_eval else TRAIN_BACKCHANNEL_UTTERANCES
    extra = EVAL_BACKCHANNEL_EXTRA if is_eval else TRAIN_BACKCHANNEL_EXTRA
    return tuple(list(base) + list(extra))


@lru_cache(maxsize=2)
def _build_idle_pool(is_eval: bool) -> tuple[tuple[str, str], ...]:
    base = list(EVAL_IDLE_AMBIENT_ITEMS if is_eval else TRAIN_IDLE_AMBIENT_ITEMS)
    prefixes = EVAL_IDLE_PREFIXES if is_eval else TRAIN_IDLE_PREFIXES
    bodies = EVAL_IDLE_BODIES if is_eval else TRAIN_IDLE_BODIES
    tag_suffix = "ev" if is_eval else "tr"
    idx = 0
    for pref in prefixes:
        for body in bodies:
            idx += 1
            base.append((f"idle_comp_{tag_suffix}_{idx:03d}", f"{pref}{body}"))
    return tuple(base)


@lru_cache(maxsize=2)
def _build_tool_call_pool(is_eval: bool) -> dict[str, tuple[dict[str, Any], ...]]:
    """Build Train/Eval disjoint tool_call pools split into generic_tool, empty_tags_tool, negative_dilution."""
    generic_items: list[dict[str, Any]] = []
    empty_tags_items: list[dict[str, Any]] = []
    neg_items: list[dict[str, Any]] = []

    if not is_eval:
        tool_sets = TRAIN_TOOL_CANDIDATE_SETS
        tag_sets = TRAIN_TAG_CANDIDATE_SETS

        def _make_positive_rec(
            topic_id: str,
            user_text: str,
            ai_text: str,
            tool_name: str,
            arguments: dict[str, Any],
            variant_idx: int,
        ) -> None:
            avail_tools = list(tool_sets[variant_idx % len(tool_sets)])
            if tool_name not in avail_tools:
                avail_tools = [tool_name] + avail_tools[:2]
            tc = [{"name": tool_name, "arguments": arguments}]
            # Generic pool (with available_tags)
            avail_tags = list(tag_sets[variant_idx % len(tag_sets)])
            chosen_tags = [avail_tags[0]] if (variant_idx % 2 == 0) else []
            generic_items.append(
                {
                    "topic_id": topic_id,
                    "tool_subtype": "generic_tool",
                    "user_text": user_text,
                    "ai_text": ai_text,
                    "available_tools": avail_tools,
                    "available_tags": avail_tags,
                    "tags": chosen_tags,
                    "tool_calls": tc,
                }
            )
            # Empty-tags pool (tags=[] and available_tags=[])
            empty_tags_items.append(
                {
                    "topic_id": f"{topic_id}_notags",
                    "tool_subtype": "empty_tags_tool",
                    "user_text": user_text,
                    "ai_text": ai_text,
                    "available_tools": avail_tools,
                    "available_tags": [],
                    "tags": [],
                    "tool_calls": tc,
                }
            )

        v_idx = 0
        for label, mins in TRAIN_TOOL_TIME_SLOTS:
            for suffix in ("タイマーをセットして", "タイマーお願いできる？", "タイマーかけておいて"):
                _make_positive_rec(
                    f"tool_timer_tr_{mins}",
                    f"{label}の{suffix}",
                    f"了解です、{label}のタイマーをセットしますね。",
                    "set_timer",
                    {"minutes": mins},
                    v_idx,
                )
                v_idx += 1
        for city in TRAIN_TOOL_CITIES:
            for day in TRAIN_TOOL_DAYS:
                _make_positive_rec(
                    f"tool_weather_tr_{city}",
                    f"{day}の{city}の天気を教えて。",
                    f"はーい、{day}の{city}の天気を調べますね。",
                    "get_weather",
                    {"city": city, "day": day},
                    v_idx,
                )
                v_idx += 1
        for memo in TRAIN_TOOL_MEMOS:
            for verb in ("メモしといて", "メモに残しておいて"):
                _make_positive_rec(
                    "tool_memo_tr",
                    f"「{memo}」って{verb}。",
                    f"了解です、「{memo}」をメモしておきますね。",
                    "add_memo",
                    {"text": memo},
                    v_idx,
                )
                v_idx += 1
        for expr_jp, expr_code, _ans in TRAIN_TOOL_CALCS:
            _make_positive_rec(
                "tool_calc_tr",
                f"{expr_jp}いくらになるか計算してみて。",
                "すぐ計算してみますね。",
                "calc_math",
                {"expression": expr_code},
                v_idx,
            )
            v_idx += 1
        for alarm_t in TRAIN_TOOL_ALARMS:
            _make_positive_rec(
                "tool_alarm_tr",
                f"明日の朝、{alarm_t}にアラームをセットして。",
                f"はーい、明朝{alarm_t}にアラームを入れておきますね。",
                "set_alarm",
                {"time": alarm_t},
                v_idx,
            )
            v_idx += 1

        for idx, (tid, u_txt, a_txt) in enumerate(TRAIN_TOOL_NEG_DILUTION):
            avail_tools = list(tool_sets[idx % len(tool_sets)])
            avail_tags = list(tag_sets[idx % len(tag_sets)]) if (idx % 2 == 0) else []
            neg_items.append(
                {
                    "topic_id": tid,
                    "tool_subtype": "negative_dilution",
                    "user_text": u_txt,
                    "ai_text": a_txt,
                    "available_tools": avail_tools,
                    "available_tags": avail_tags,
                    "tags": [avail_tags[0]] if avail_tags else [],
                    "tool_calls": [],
                }
            )
    else:
        tool_sets = EVAL_TOOL_CANDIDATE_SETS
        tag_sets = EVAL_TAG_CANDIDATE_SETS

        def _make_eval_positive_rec(
            topic_id: str,
            user_text: str,
            ai_text: str,
            tool_name: str,
            arguments: dict[str, Any],
            variant_idx: int,
        ) -> None:
            avail_tools = list(tool_sets[variant_idx % len(tool_sets)])
            if tool_name not in avail_tools:
                avail_tools = [tool_name] + avail_tools[:2]
            tc = [{"name": tool_name, "arguments": arguments}]
            avail_tags = list(tag_sets[variant_idx % len(tag_sets)])
            chosen_tags = [avail_tags[0]] if (variant_idx % 2 == 0) else []
            generic_items.append(
                {
                    "topic_id": topic_id,
                    "tool_subtype": "generic_tool",
                    "user_text": user_text,
                    "ai_text": ai_text,
                    "available_tools": avail_tools,
                    "available_tags": avail_tags,
                    "tags": chosen_tags,
                    "tool_calls": tc,
                }
            )
            empty_tags_items.append(
                {
                    "topic_id": f"{topic_id}_notags",
                    "tool_subtype": "empty_tags_tool",
                    "user_text": user_text,
                    "ai_text": ai_text,
                    "available_tools": avail_tools,
                    "available_tags": [],
                    "tags": [],
                    "tool_calls": tc,
                }
            )

        v_idx = 0
        for target in EVAL_TOOL_STOPWATCH_TARGETS:
            _make_eval_positive_rec(
                "tool_stopwatch_ev",
                f"{target}の計測を始めたいのでストップウォッチを開始してください。",
                f"かしこまりました、{target}のストップウォッチを開始いたします。",
                "start_stopwatch",
                {"label": target},
                v_idx,
            )
            v_idx += 1
        for city in EVAL_TOOL_CITIES:
            for day in EVAL_TOOL_DAYS:
                _make_eval_positive_rec(
                    f"tool_forecast_ev_{city}",
                    f"{day}の{city}の気象予報を確認したいのですが。",
                    f"承知しました、{day}の{city}の気象予報を参照いたします。",
                    "lookup_forecast",
                    {"city": city, "day": day},
                    v_idx,
                )
                v_idx += 1
        for note in EVAL_TOOL_NOTES:
            _make_eval_positive_rec(
                "tool_note_ev",
                f"「{note}」をノートへ記録してもらえますか？",
                f"かしこまりました、「{note}」をノートへ保存いたします。",
                "save_note",
                {"content": note},
                v_idx,
            )
            v_idx += 1
        for unit_jp, unit_expr, _ans in EVAL_TOOL_UNITS:
            _make_eval_positive_rec(
                "tool_unit_ev",
                f"{unit_jp}をお願いできますか？",
                "ただいま単位の換算を実行いたします。",
                "convert_unit",
                {"query": unit_expr},
                v_idx,
            )
            v_idx += 1
        for rem_txt, rem_time in EVAL_TOOL_REMINDERS:
            _make_eval_positive_rec(
                "tool_reminder_ev",
                f"{rem_txt}のリマインダーを作成してください。",
                f"承知しました、{rem_time}に通知するよう設定いたします。",
                "create_reminder",
                {"title": rem_txt, "time": rem_time},
                v_idx,
            )
            v_idx += 1

        for idx, (tid, u_txt, a_txt) in enumerate(EVAL_TOOL_NEG_DILUTION):
            avail_tools = list(tool_sets[idx % len(tool_sets)])
            avail_tags = list(tag_sets[idx % len(tag_sets)]) if (idx % 2 == 0) else []
            neg_items.append(
                {
                    "topic_id": tid,
                    "tool_subtype": "negative_dilution",
                    "user_text": u_txt,
                    "ai_text": a_txt,
                    "available_tools": avail_tools,
                    "available_tags": avail_tags,
                    "tags": [avail_tags[0]] if avail_tags else [],
                    "tool_calls": [],
                }
            )

    return {
        "generic_tool": tuple(generic_items),
        "empty_tags_tool": tuple(empty_tags_items),
        "negative_dilution": tuple(neg_items),
    }


def _sample_speak_item(
    is_eval: bool,
    rng: np.random.Generator,
    ext: list[dict[str, Any]] | _ExternalCorpusCycler,
    builtin_cycler: _ShuffledCycler | None = None,
) -> tuple[str, str, str]:
    if isinstance(ext, _ExternalCorpusCycler):
        rec = ext.next_item("short_gap_speak")
        if rec is not None:
            return (
                str(rec.get("topic_id", f"ext_speak_{'ev' if is_eval else 'tr'}")),
                str(rec["user_text"]),
                str(rec.get("ai_text", "")),
            )
    elif ext:
        rec = ext[int(rng.integers(0, len(ext)))]
        return (
            str(rec.get("topic_id", f"ext_speak_{'ev' if is_eval else 'tr'}")),
            str(rec["user_text"]),
            str(rec.get("ai_text", "")),
        )
    if builtin_cycler is not None and builtin_cycler.has_items():
        return builtin_cycler.next_item()
    pool = _build_speak_pool(is_eval)
    return pool[int(rng.integers(0, len(pool)))]


def _sample_hesitation_item(
    is_eval: bool,
    rng: np.random.Generator,
    ext: list[dict[str, Any]] | _ExternalCorpusCycler,
    builtin_cycler: _ShuffledCycler | None = None,
) -> tuple[str, str, str, float]:
    if isinstance(ext, _ExternalCorpusCycler):
        rec = ext.next_item("hesitation_listen")
        if rec is not None:
            return (
                str(rec.get("topic_id", f"ext_hes_{'ev' if is_eval else 'tr'}")),
                str(rec["user_text"]),
                str(rec.get("user_full_text_for_slice", rec["user_text"])),
                float(rec.get("slice_ratio", 0.48)),
            )
    elif ext:
        rec = ext[int(rng.integers(0, len(ext)))]
        return (
            str(rec.get("topic_id", f"ext_hes_{'ev' if is_eval else 'tr'}")),
            str(rec["user_text"]),
            str(rec.get("user_full_text_for_slice", rec["user_text"])),
            float(rec.get("slice_ratio", 0.48)),
        )
    if builtin_cycler is not None and builtin_cycler.has_items():
        topic_id, prefix_txt, full_txt, base_ratio = builtin_cycler.next_item()
    else:
        pool = _build_hesitation_pool(is_eval)
        topic_id, prefix_txt, full_txt, base_ratio = pool[int(rng.integers(0, len(pool)))]
    sl_ratio = float(np.clip(base_ratio + float(rng.uniform(-0.04, 0.04)), 0.45, 0.72))
    return topic_id, prefix_txt, full_txt, round(sl_ratio, 3)


def _sample_minimal_pair_item(
    is_eval: bool,
    rng: np.random.Generator,
    ext: list[dict[str, Any]] | _ExternalCorpusCycler,
    builtin_cycler: _ShuffledCycler | None = None,
) -> tuple[str, str, str, str, float, str]:
    if isinstance(ext, _ExternalCorpusCycler):
        rec = ext.next_item("minimal_pair")
        if rec is not None:
            return (
                str(rec.get("topic_id", f"ext_mp_{'ev' if is_eval else 'tr'}")),
                str(rec["speak_text"]),
                str(rec["listen_text"]),
                str(rec.get("user_full_text_for_slice", rec["listen_text"])),
                float(rec.get("slice_ratio", 0.47)),
                str(rec.get("ai_text", "")),
            )
    elif ext:
        rec = ext[int(rng.integers(0, len(ext)))]
        return (
            str(rec.get("topic_id", f"ext_mp_{'ev' if is_eval else 'tr'}")),
            str(rec["speak_text"]),
            str(rec["listen_text"]),
            str(rec.get("user_full_text_for_slice", rec["listen_text"])),
            float(rec.get("slice_ratio", 0.47)),
            str(rec.get("ai_text", "")),
        )
    if builtin_cycler is not None and builtin_cycler.has_items():
        topic_id, spk_txt, lis_prefix, lis_full, sl_ratio, ai_reply = builtin_cycler.next_item()
    else:
        bank = _build_minimal_pair_pool(is_eval)
        topic_id, spk_txt, lis_prefix, lis_full, sl_ratio, ai_reply = bank[int(rng.integers(0, len(bank)))]
    jittered_ratio = round(float(np.clip(sl_ratio + float(rng.uniform(-0.03, 0.03)), 0.36, 0.62)), 3)
    return topic_id, spk_txt, lis_prefix, lis_full, jittered_ratio, ai_reply


def _sample_bargein_item(
    is_eval: bool,
    rng: np.random.Generator,
    ext: list[dict[str, Any]] | _ExternalCorpusCycler,
    builtin_cycler: _ShuffledCycler | None = None,
) -> tuple[str, str, str, str, str]:
    if isinstance(ext, _ExternalCorpusCycler):
        rec = ext.next_item("playing_yield")
        if rec is not None:
            return (
                str(rec.get("topic_id", f"ext_barge_{'ev' if is_eval else 'tr'}")),
                str(rec["user_text"]),
                str(rec["ai_text"]),
                str(rec["u_barge"]),
                str(rec.get("a_recover", "")),
            )
    elif ext:
        rec = ext[int(rng.integers(0, len(ext)))]
        return (
            str(rec.get("topic_id", f"ext_barge_{'ev' if is_eval else 'tr'}")),
            str(rec["user_text"]),
            str(rec["ai_text"]),
            str(rec["u_barge"]),
            str(rec.get("a_recover", "")),
        )
    if builtin_cycler is not None and builtin_cycler.has_items():
        return builtin_cycler.next_item()
    pool = _build_bargein_pool(is_eval)
    return pool[int(rng.integers(0, len(pool)))]


def _sample_backchannel_text(
    is_eval: bool,
    rng: np.random.Generator,
    ext: list[dict[str, Any]] | _ExternalCorpusCycler,
    builtin_cycler: _ShuffledCycler | None = None,
) -> str:
    if isinstance(ext, _ExternalCorpusCycler):
        rec = ext.next_item("playing_continue")
        if rec is not None:
            return str(rec.get("backchannel_text", rec.get("user_text", "")))
    elif ext:
        rec = ext[int(rng.integers(0, len(ext)))]
        return str(rec.get("backchannel_text", rec.get("user_text", "")))
    if builtin_cycler is not None and builtin_cycler.has_items():
        return str(builtin_cycler.next_item())
    pool = _build_backchannel_pool(is_eval)
    return pool[int(rng.integers(0, len(pool)))]


def _sample_idle_item(
    is_eval: bool,
    rng: np.random.Generator,
    ext: list[dict[str, Any]] | _ExternalCorpusCycler,
    builtin_cycler: _ShuffledCycler | None = None,
) -> tuple[str, str]:
    if isinstance(ext, _ExternalCorpusCycler):
        rec = ext.next_item("idle_ambient")
        if rec is not None:
            return (
                str(rec.get("topic_id", f"ext_idle_{'ev' if is_eval else 'tr'}")),
                str(rec.get("user_text", "")),
            )
    elif ext:
        rec = ext[int(rng.integers(0, len(ext)))]
        return (
            str(rec.get("topic_id", f"ext_idle_{'ev' if is_eval else 'tr'}")),
            str(rec.get("user_text", "")),
        )
    if builtin_cycler is not None and builtin_cycler.has_items():
        return builtin_cycler.next_item()
    pool = _build_idle_pool(is_eval)
    return pool[int(rng.integers(0, len(pool)))]


def _sample_tool_call_item(
    is_eval: bool,
    rng: np.random.Generator,
    ext: list[dict[str, Any]] | _ExternalCorpusCycler,
    builtin_tool_cyclers: dict[str, _ShuffledCycler] | None = None,
) -> dict[str, Any]:
    if isinstance(ext, _ExternalCorpusCycler):
        rec = ext.next_item("tool_call")
        if rec is not None:
            return {
                "topic_id": str(rec.get("topic_id", f"ext_tool_{'ev' if is_eval else 'tr'}")),
                "tool_subtype": str(rec.get("tool_subtype", "generic_tool")),
                "user_text": str(rec["user_text"]),
                "ai_text": str(rec.get("ai_text", "")),
                "available_tools": list(rec.get("available_tools", [])),
                "available_tags": list(rec.get("available_tags", [])),
                "tags": list(rec.get("tags", [])),
                "tool_calls": list(rec.get("tool_calls", [])),
            }
    elif ext:
        rec = ext[int(rng.integers(0, len(ext)))]
        return {
            "topic_id": str(rec.get("topic_id", f"ext_tool_{'ev' if is_eval else 'tr'}")),
            "tool_subtype": str(rec.get("tool_subtype", "generic_tool")),
            "user_text": str(rec["user_text"]),
            "ai_text": str(rec.get("ai_text", "")),
            "available_tools": list(rec.get("available_tools", [])),
            "available_tags": list(rec.get("available_tags", [])),
            "tags": list(rec.get("tags", [])),
            "tool_calls": list(rec.get("tool_calls", [])),
        }

    # Blueprint target mix: generic_tool 40%, empty_tags_tool 38% (>=35%), negative_dilution 22% (<=40%)
    r = float(rng.random())
    if r < 0.40:
        subtype = "generic_tool"
    elif r < 0.78:
        subtype = "empty_tags_tool"
    else:
        subtype = "negative_dilution"

    if builtin_tool_cyclers is not None and subtype in builtin_tool_cyclers and builtin_tool_cyclers[subtype].has_items():
        return dict(builtin_tool_cyclers[subtype].next_item())
    pools = _build_tool_call_pool(is_eval)
    sub_pool = pools[subtype]
    return dict(sub_pool[int(rng.integers(0, len(sub_pool)))])


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation, pure Python)."""
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def sample_act_speak_ms(rng: np.random.Generator) -> float:
    """Rev.2 audit: ACT_SPEAK trigger offset in [80, 250]ms, log-normal median ~150ms."""
    val = 150.0 * float(np.exp(rng.normal(0.0, 0.28)))
    return round(float(np.clip(val, 80.0, 250.0)), 1)


def sample_stratified_speak_ms(n: int, rng: np.random.Generator) -> list[float]:
    """Stratified quantile sampling of ACT_SPEAK [80, 250]ms log-normal distribution."""
    if n <= 0:
        return []
    vals: list[float] = []
    for i in range(n):
        u = (i + float(rng.uniform(0.0, 1.0))) / float(n)
        z = _norm_ppf(u)
        val = 150.0 * math.exp(0.28 * z)
        vals.append(round(float(np.clip(val, 80.0, 250.0)), 1))
    arr = np.array(vals, dtype=np.float64)
    rng.shuffle(arr)
    return [float(x) for x in arr]


def sample_act_listen_ms(rng: np.random.Generator, force_overlap: bool = False) -> float:
    """Rev.2 audit: ACT_LISTEN pause in [80, 800]ms with 45% in [80, 250]ms overlap band.

    The overlap band uses the EXACT same distribution and upper bound (250ms) as ACT_SPEAK
    so silence duration in [80, 250]ms provides zero class shortcut.
    """
    if force_overlap or float(rng.random()) < 0.45:
        return sample_act_speak_ms(rng)
    return round(float(rng.uniform(ACT_LISTEN_OVERLAP_MAX_MS + 0.5, 800.0)), 1)


def sample_stratified_listen_ms(
    n: int,
    rng: np.random.Generator,
    overlap_ratio: float = 0.45,
) -> list[float]:
    """Stratified quantile sampling of ACT_LISTEN [80, 800]ms so overlap band matches ACT_SPEAK even at small n."""
    if n <= 0:
        return []
    n_overlap = int(round(n * overlap_ratio))
    n_non_overlap = max(0, n - n_overlap)
    overlap_vals = sample_stratified_speak_ms(n_overlap, rng)
    non_overlap_vals: list[float] = []
    if n_non_overlap > 0:
        lo = ACT_LISTEN_OVERLAP_MAX_MS + 0.5
        hi = 800.0
        span = hi - lo
        for i in range(n_non_overlap):
            u = (i + float(rng.uniform(0.0, 1.0))) / float(n_non_overlap)
            non_overlap_vals.append(round(lo + u * span, 1))
    combined = np.array(overlap_vals + non_overlap_vals, dtype=np.float64)
    rng.shuffle(combined)
    return [float(x) for x in combined]


def sample_act_yield_ms(rng: np.random.Generator) -> float:
    """Rev.2 audit: ACT_YIELD trigger offset in [80, 200]ms, log-normal median ~130ms (NO fade)."""
    val = 130.0 * float(np.exp(rng.normal(0.0, 0.22)))
    return round(float(np.clip(val, 80.0, 200.0)), 1)


def sample_act_continue_overlap_ms(rng: np.random.Generator) -> float:
    """ACT_CONTINUE overlap window strictly matched to ACT_YIELD [80, 200]ms distribution."""
    return sample_act_yield_ms(rng)


def _stratified_uniform(
    n: int,
    lo: float,
    hi: float,
    rng: np.random.Generator,
    decimals: int = 2,
) -> list[float]:
    """Stratified quantile sampling on [lo, hi] so small-sample class distributions align."""
    if n <= 0:
        return []
    span = float(hi) - float(lo)
    vals = [round(float(lo) + ((i + float(rng.uniform(0.0, 1.0))) / float(n)) * span, decimals) for i in range(n)]
    arr = np.array(vals, dtype=np.float64)
    rng.shuffle(arr)
    return [float(x) for x in arr]


def sample_stratified_yield_ms(n: int, rng: np.random.Generator) -> list[float]:
    """Stratified quantile sampling of ACT_YIELD / ACT_CONTINUE [80, 200]ms log-normal distribution."""
    if n <= 0:
        return []
    vals: list[float] = []
    for i in range(n):
        u = (i + float(rng.uniform(0.0, 1.0))) / float(n)
        z = _norm_ppf(u)
        val = 130.0 * math.exp(0.22 * z)
        vals.append(round(float(np.clip(val, 80.0, 200.0)), 1))
    arr = np.array(vals, dtype=np.float64)
    rng.shuffle(arr)
    return [float(x) for x in arr]


def _char_ngrams(text: str, n: int = 8) -> set[str]:
    clean = "".join(text.split())
    if len(clean) < n:
        return set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def _collect_train_bank_8grams(external_corpus_path: Path | None = None, n: int = 8) -> set[str]:
    """Collect exhaustive character n-grams across all built-in (and optional external) Train text pools."""
    ngrams: set[str] = set()
    for _tid, u_txt, a_txt in _build_speak_pool(False):
        ngrams |= _char_ngrams(u_txt, n)
        ngrams |= _char_ngrams(a_txt, n)
    for _tid, prefix_txt, full_txt, _ratio in _build_hesitation_pool(False):
        ngrams |= _char_ngrams(prefix_txt, n)
        ngrams |= _char_ngrams(full_txt, n)
    for _tid, spk_txt, lis_prefix, lis_full, _ratio, ai_reply in _build_minimal_pair_pool(False):
        for txt in (spk_txt, lis_prefix, lis_full, ai_reply):
            ngrams |= _char_ngrams(txt, n)
    for _tid, u0, a0, u_barge, a_recover in _build_bargein_pool(False):
        for txt in (u0, a0, u_barge, a_recover):
            ngrams |= _char_ngrams(txt, n)
    for bc in _build_backchannel_pool(False):
        ngrams |= _char_ngrams(bc, n)
    for _tid, idle_txt in _build_idle_pool(False):
        ngrams |= _char_ngrams(idle_txt, n)
    for sub_pool in _build_tool_call_pool(False).values():
        for rec in sub_pool:
            ngrams |= _char_ngrams(str(rec["user_text"]), n)
            ngrams |= _char_ngrams(str(rec["ai_text"]), n)
    if external_corpus_path is not None:
        ext_train = load_external_corpus(external_corpus_path, is_eval=False)
        for recs in ext_train.values():
            for rec in recs:
                for key in (
                    "user_text",
                    "ai_text",
                    "user_full_text_for_slice",
                    "speak_text",
                    "listen_text",
                    "u_barge",
                    "a_recover",
                    "backchannel_text",
                ):
                    val = rec.get(key)
                    if val:
                        ngrams |= _char_ngrams(str(val), n)
    return ngrams


def _verify_eval_disjoint_8grams(
    eval_sessions: list[DialogueSession],
    train_8grams: set[str],
    n: int = 8,
) -> None:
    """Self-audit guard: raise ValueError if any generated Eval turn shares an 8-gram with the Train bank."""
    leaks: list[str] = []
    for sess in eval_sessions:
        for turn in sess.turns:
            for txt in (
                turn.user_text,
                turn.ai_text,
                turn.user_full_text_for_slice or "",
                turn.ai_prev_playing_text or "",
            ):
                if not txt:
                    continue
                hit = _char_ngrams(txt, n) & train_8grams
                if hit:
                    sample = sorted(hit)[0]
                    leaks.append(f"{sess.session_id}:t{turn.turn_index}('{sample}')")
    if leaks:
        raise ValueError(
            f"Eval self-audit detected {len(leaks)} 8-gram overlap(s) with Train bank: {', '.join(leaks[:8])}"
        )


def sample_symmetric_acoustics(
    profile_name: str,
    profiles_cfg: dict[str, dict[str, Any]],
    rng: np.random.Generator,
) -> dict[str, float]:
    cfg = profiles_cfg.get(profile_name, DEFAULT_PROFILES["laptop_room"])
    rt60_lo, rt60_hi = cfg.get("rt60_ms_range", [100.0, 300.0])
    snr_lo, snr_hi = cfg.get("snr_db_range", [15.0, 35.0])
    return {
        "trim_threshold_db": round(float(rng.uniform(-45.0, -30.0)), 2),
        "edge_margin_ms": round(float(rng.uniform(20.0, 50.0)), 1),
        "snr_db": round(float(rng.uniform(max(15.0, float(snr_lo)), min(35.0, float(snr_hi)))), 2),
        "rt60_ms": round(float(rng.uniform(max(100.0, float(rt60_lo)), min(300.0, float(rt60_hi)))), 1),
    }


def _make_timing(
    acoustics: dict[str, float],
    decision_offset_ms: float | None = None,
    pause_ms: float | None = None,
    overlap_ms: float | None = None,
) -> TimingAnnotation:
    return TimingAnnotation(
        decision_offset_ms=decision_offset_ms,
        pause_ms=pause_ms,
        overlap_ms=overlap_ms,
        trim_threshold_db=acoustics["trim_threshold_db"],
        edge_margin_ms=acoustics["edge_margin_ms"],
        snr_db=acoustics["snr_db"],
        rt60_ms=acoustics["rt60_ms"],
        playback_fade_ms=0.0,
        simulated_latency_ms=0.0,
        is_training_clean=True,
    )


def generate_sessions(
    split: SplitType,
    num_sessions: int,
    seed: int,
    pool_cfg: dict[str, Any],
    category_ratios: dict[str, float],
    external_corpus_path: Path | None = None,
) -> list[DialogueSession]:
    rng = np.random.default_rng(seed)
    is_eval = split in (SplitType.EVAL_SYNTH_OOD, SplitType.EVAL_MINIMAL_PAIRS)
    speakers = pool_cfg["eval_speakers"] if is_eval else pool_cfg["train_speakers"]
    if not speakers:
        raise ValueError(f"No speakers found for split={split.value}")
    profiles_cfg = pool_cfg.get("acoustic_profiles", DEFAULT_PROFILES)
    profile_names = list(profiles_cfg.keys()) or list(DEFAULT_PROFILES.keys())
    ai_speaker_id = str(pool_cfg.get("ai_speaker", {}).get("speaker_id", "ai_tofu_v5"))

    ext_buckets: dict[str, list[dict[str, Any]]] = (
        load_external_corpus(external_corpus_path, is_eval=is_eval)
        if external_corpus_path is not None
        else {
            k: []
            for k in (
                "short_gap_speak",
                "hesitation_listen",
                "minimal_pair",
                "playing_yield",
                "playing_continue",
                "idle_ambient",
                "tool_call",
            )
        }
    )
    ext_cycler = _ExternalCorpusCycler(ext_buckets, rng)

    builtin_speak_cycler = _ShuffledCycler(list(_build_speak_pool(is_eval)), rng)
    builtin_hes_cycler = _ShuffledCycler(list(_build_hesitation_pool(is_eval)), rng)
    builtin_mp_cycler = _ShuffledCycler(list(_build_minimal_pair_pool(is_eval)), rng)
    builtin_barge_cycler = _ShuffledCycler(list(_build_bargein_pool(is_eval)), rng)
    builtin_bc_cycler = _ShuffledCycler(list(_build_backchannel_pool(is_eval)), rng)
    builtin_idle_cycler = _ShuffledCycler(list(_build_idle_pool(is_eval)), rng)
    tool_pools = _build_tool_call_pool(is_eval)
    builtin_tool_cyclers: dict[str, _ShuffledCycler] = {
        sub_k: _ShuffledCycler(list(sub_v), rng) for sub_k, sub_v in tool_pools.items()
    }

    # Build exact slot schedule so total emitted sessions NEVER exceeds num_sessions.
    # Each "minimal_pair" entry emits exactly 2 sessions (listen + speak).
    schedule: list[str] = []
    if split == SplitType.EVAL_MINIMAL_PAIRS:
        n_pairs = num_sessions // 2
        schedule.extend(["minimal_pair"] * n_pairs)
        if num_sessions % 2 == 1:
            schedule.append("hesitation_listen")
    else:
        keys = [k for k, v in category_ratios.items() if float(v) > 0.0]
        if not keys:
            raise ValueError("category_ratios must contain at least one positive weight")
        weights = np.array([float(category_ratios[k]) for k in keys], dtype=np.float64)
        weights /= weights.sum()
        counts = np.floor(weights * num_sessions).astype(int)
        rem = num_sessions - int(counts.sum())
        for i in range(rem):
            counts[i % len(keys)] += 1
        cat_counts = {k: int(c) for k, c in zip(keys, counts)}

        # Convert ~40% of hesitation_listen budget into minimal_pair (2 sessions each)
        hes_budget = cat_counts.get("hesitation_listen", 0)
        n_mp_pairs = int((hes_budget * 0.40) // 2)
        cat_counts["hesitation_listen"] = hes_budget - (2 * n_mp_pairs)

        for k, c in cat_counts.items():
            schedule.extend([k] * c)
        schedule.extend(["minimal_pair"] * n_mp_pairs)
        rng.shuffle(schedule)

    # Equalize speaker & acoustic profile assignment per category to prevent class shortcuts
    cat_speaker_cursor: dict[str, int] = {}
    cat_speaker_order: dict[str, list[dict[str, Any]]] = {}
    cat_profile_cursor: dict[str, int] = {}
    cat_profile_order: dict[str, list[str]] = {}
    for cat in set(schedule):
        order = list(speakers)
        rng.shuffle(order)
        cat_speaker_order[cat] = order
        cat_speaker_cursor[cat] = 0
        p_order = list(profile_names)
        rng.shuffle(p_order)
        cat_profile_order[cat] = p_order
        cat_profile_cursor[cat] = 0

    def next_speaker(cat: str) -> dict[str, Any]:
        idx = cat_speaker_cursor[cat]
        order = cat_speaker_order[cat]
        spk = order[idx % len(order)]
        cat_speaker_cursor[cat] = idx + 1
        return spk

    def next_profile(cat: str) -> str:
        idx = cat_profile_cursor[cat]
        order = cat_profile_order[cat]
        prof = order[idx % len(order)]
        cat_profile_cursor[cat] = idx + 1
        return str(prof)

    provenance = LicenseProvenance(
        tts_engine="Irodori-TTS-v5-Small",
        license="MIT",
        commercial_clean=True,
        source_dataset=f"v08_synth_{split.value}",
        speaker_license="MIT",
    )

    sessions: list[DialogueSession] = []
    pair_counter = 0
    seq_idx = 0

    n_speak_slots = (
        schedule.count("short_gap_speak")
        + schedule.count("minimal_pair")
        + 2 * schedule.count("playing_yield")
        + schedule.count("playing_continue")
        + schedule.count("tool_call")
    )
    n_hes_slots = schedule.count("hesitation_listen")
    n_yield_slots = schedule.count("playing_yield")
    n_continue_slots = schedule.count("playing_continue")
    speak_ms_queue = sample_stratified_speak_ms(n_speak_slots, rng)
    listen_ms_queue = sample_stratified_listen_ms(n_hes_slots, rng, overlap_ratio=0.45)
    yield_ms_queue = sample_stratified_yield_ms(n_yield_slots, rng)
    continue_ms_queue = sample_stratified_yield_ms(n_continue_slots, rng)
    yield_th_queue = _stratified_uniform(n_yield_slots, -45.0, -30.0, rng, decimals=2)
    continue_th_queue = _stratified_uniform(n_continue_slots, -45.0, -30.0, rng, decimals=2)
    yield_mg_queue = _stratified_uniform(n_yield_slots, 20.0, 50.0, rng, decimals=1)
    continue_mg_queue = _stratified_uniform(n_continue_slots, 20.0, 50.0, rng, decimals=1)
    speak_ms_idx = 0
    listen_ms_idx = 0
    yield_idx = 0
    continue_idx = 0

    def next_speak_ms() -> float:
        nonlocal speak_ms_idx
        if speak_ms_idx < len(speak_ms_queue):
            val = speak_ms_queue[speak_ms_idx]
            speak_ms_idx += 1
            return val
        return sample_act_speak_ms(rng)

    def next_listen_ms() -> float:
        nonlocal listen_ms_idx
        if listen_ms_idx < len(listen_ms_queue):
            val = listen_ms_queue[listen_ms_idx]
            listen_ms_idx += 1
            return val
        return sample_act_listen_ms(rng)

    for cat in schedule:
        spk = next_speaker(cat)
        spk_id = str(spk["speaker_id"])
        prof_name = next_profile(cat)
        sess_seed = int(rng.integers(1, 2**31 - 1))

        if cat == "short_gap_speak":
            topic_id, u_txt, a_txt = _sample_speak_item(
                is_eval, rng, ext_cycler, builtin_speak_cycler
            )
            ac = sample_symmetric_acoustics(prof_name, profiles_cfg, rng)
            t0 = DialogueTurn(
                turn_index=0,
                event_type=EventType.EVT_LISTENING,
                action=ActionType.ACT_SPEAK,
                user_text=u_txt,
                ai_text=a_txt,
                user_style_caption="自然な日常会話の口調",
                ai_style_caption="明るく親切な日常会話の口調",
                timing=_make_timing(ac, decision_offset_ms=next_speak_ms()),
            )
            sessions.append(
                DialogueSession(
                    session_id=f"v08_{split.value}_{seq_idx:05d}",
                    split=split,
                    category=cat,
                    topic_id=topic_id,
                    speaker_id=spk_id,
                    ai_speaker_id=ai_speaker_id,
                    acoustic_profile=prof_name,
                    seed=sess_seed,
                    license_provenance=provenance,
                    turns=[t0],
                )
            )
            seq_idx += 1

        elif cat == "minimal_pair":
            topic_id, spk_txt, lis_prefix, lis_full, sl_ratio, ai_reply = _sample_minimal_pair_item(
                is_eval, rng, ext_cycler, builtin_mp_cycler
            )
            ac_shared = sample_symmetric_acoustics(prof_name, profiles_cfg, rng)
            pair_counter += 1
            pid = f"mp_{split.value}_{pair_counter:05d}"
            # Shared overlap-band silence in [80, 250]ms so duration alone cannot separate the pair
            shared_ms = next_speak_ms()
            t_listen = DialogueTurn(
                turn_index=0,
                event_type=EventType.EVT_LISTENING,
                action=ActionType.ACT_LISTEN,
                user_text=lis_prefix,
                ai_text="",
                user_style_caption="少し考え込みながら、言い淀む自然な会話調",
                user_full_text_for_slice=lis_full,
                slice_ratio=sl_ratio,
                timing=_make_timing(ac_shared, pause_ms=shared_ms),
                is_minimal_pair=True,
                pair_id=pid,
                pair_variant="listen_hesitation",
            )
            t_speak = DialogueTurn(
                turn_index=0,
                event_type=EventType.EVT_LISTENING,
                action=ActionType.ACT_SPEAK,
                user_text=spk_txt,
                ai_text=ai_reply,
                user_style_caption="文末をはっきり下げて言い切る自然な会話調",
                timing=_make_timing(ac_shared, decision_offset_ms=shared_ms),
                is_minimal_pair=True,
                pair_id=pid,
                pair_variant="speak_completed",
            )
            sessions.append(
                DialogueSession(
                    session_id=f"v08_{split.value}_{seq_idx:05d}_mp_listen",
                    split=split,
                    category="minimal_pair_listen",
                    topic_id=topic_id,
                    speaker_id=spk_id,
                    ai_speaker_id=ai_speaker_id,
                    acoustic_profile=prof_name,
                    seed=sess_seed,
                    license_provenance=provenance,
                    turns=[t_listen],
                    metadata={"pair_id": pid},
                )
            )
            seq_idx += 1
            sessions.append(
                DialogueSession(
                    session_id=f"v08_{split.value}_{seq_idx:05d}_mp_speak",
                    split=split,
                    category="minimal_pair_speak",
                    topic_id=topic_id,
                    speaker_id=spk_id,
                    ai_speaker_id=ai_speaker_id,
                    acoustic_profile=prof_name,
                    seed=sess_seed + 1,
                    license_provenance=provenance,
                    turns=[t_speak],
                    metadata={"pair_id": pid},
                )
            )
            seq_idx += 1

        elif cat == "hesitation_listen":
            topic_id, prefix_txt, full_txt, sl_ratio = _sample_hesitation_item(
                is_eval, rng, ext_cycler, builtin_hes_cycler
            )
            ac = sample_symmetric_acoustics(prof_name, profiles_cfg, rng)
            t_listen = DialogueTurn(
                turn_index=0,
                event_type=EventType.EVT_LISTENING,
                action=ActionType.ACT_LISTEN,
                user_text=prefix_txt,
                ai_text="",
                user_style_caption="少し考え込みながら、言い淀む自然な会話調",
                user_full_text_for_slice=full_txt,
                slice_ratio=sl_ratio,
                timing=_make_timing(ac, pause_ms=next_listen_ms()),
            )
            sessions.append(
                DialogueSession(
                    session_id=f"v08_{split.value}_{seq_idx:05d}",
                    split=split,
                    category=cat,
                    topic_id=topic_id,
                    speaker_id=spk_id,
                    ai_speaker_id=ai_speaker_id,
                    acoustic_profile=prof_name,
                    seed=sess_seed,
                    license_provenance=provenance,
                    turns=[t_listen],
                )
            )
            seq_idx += 1

        elif cat == "playing_yield":
            topic_id, u0, a0, u_barge, a_recover = _sample_bargein_item(
                is_eval, rng, ext_cycler, builtin_barge_cycler
            )
            ac0 = sample_symmetric_acoustics(prof_name, profiles_cfg, rng)
            ac1 = sample_symmetric_acoustics(prof_name, profiles_cfg, rng)
            ac1["trim_threshold_db"] = yield_th_queue[yield_idx]
            ac1["edge_margin_ms"] = yield_mg_queue[yield_idx]
            ac2 = sample_symmetric_acoustics(prof_name, profiles_cfg, rng)
            echo_on = bool(rng.random() < 0.70)
            echo_snr = round(float(rng.uniform(6.0, 18.0)), 1) if echo_on else None
            yield_ms = yield_ms_queue[yield_idx]
            yield_idx += 1
            t0 = DialogueTurn(
                turn_index=0,
                event_type=EventType.EVT_LISTENING,
                action=ActionType.ACT_SPEAK,
                user_text=u0,
                ai_text=a0,
                timing=_make_timing(ac0, decision_offset_ms=next_speak_ms()),
            )
            t1 = DialogueTurn(
                turn_index=1,
                event_type=EventType.EVT_PLAYING,
                action=ActionType.ACT_YIELD,
                user_text=u_barge,
                ai_text="",
                user_style_caption="少し慌てて相手の話を遮るように話す",
                ai_prev_playing_text=a0,
                echo_enabled=echo_on,
                echo_snr_db=echo_snr,
                timing=_make_timing(
                    ac1,
                    decision_offset_ms=yield_ms,
                    overlap_ms=yield_ms,
                ),
            )
            t2 = DialogueTurn(
                turn_index=2,
                event_type=EventType.EVT_LISTENING,
                action=ActionType.ACT_SPEAK,
                user_text=u_barge,
                ai_text=a_recover,
                ai_style_caption="テンポよく親切に訂正へ応じる口調",
                timing=_make_timing(ac2, decision_offset_ms=next_speak_ms()),
            )
            sessions.append(
                DialogueSession(
                    session_id=f"v08_{split.value}_{seq_idx:05d}",
                    split=split,
                    category=cat,
                    topic_id=topic_id,
                    speaker_id=spk_id,
                    ai_speaker_id=ai_speaker_id,
                    acoustic_profile=prof_name,
                    seed=sess_seed,
                    license_provenance=provenance,
                    turns=[t0, t1, t2],
                )
            )
            seq_idx += 1

        elif cat == "playing_continue":
            topic_id, u0, a0 = _sample_speak_item(
                is_eval, rng, ext_cycler, builtin_speak_cycler
            )
            bc_txt = _sample_backchannel_text(
                is_eval, rng, ext_cycler, builtin_bc_cycler
            )
            ac0 = sample_symmetric_acoustics(prof_name, profiles_cfg, rng)
            ac1 = sample_symmetric_acoustics(prof_name, profiles_cfg, rng)
            ac1["trim_threshold_db"] = continue_th_queue[continue_idx]
            ac1["edge_margin_ms"] = continue_mg_queue[continue_idx]
            echo_on = bool(rng.random() < 0.70)
            echo_snr = round(float(rng.uniform(6.0, 18.0)), 1) if echo_on else None
            continue_overlap_ms = continue_ms_queue[continue_idx]
            continue_idx += 1
            t0 = DialogueTurn(
                turn_index=0,
                event_type=EventType.EVT_LISTENING,
                action=ActionType.ACT_SPEAK,
                user_text=u0,
                ai_text=a0,
                timing=_make_timing(ac0, decision_offset_ms=next_speak_ms()),
            )
            t1 = DialogueTurn(
                turn_index=1,
                event_type=EventType.EVT_PLAYING,
                action=ActionType.ACT_CONTINUE,
                user_text=bc_txt,
                ai_text="",
                user_style_caption="相手の話を聞きながら短く軽く相槌を打つ",
                ai_prev_playing_text=a0,
                echo_enabled=echo_on,
                echo_snr_db=echo_snr,
                timing=_make_timing(ac1, overlap_ms=continue_overlap_ms),
            )
            sessions.append(
                DialogueSession(
                    session_id=f"v08_{split.value}_{seq_idx:05d}",
                    split=split,
                    category=cat,
                    topic_id=topic_id,
                    speaker_id=spk_id,
                    ai_speaker_id=ai_speaker_id,
                    acoustic_profile=prof_name,
                    seed=sess_seed,
                    license_provenance=provenance,
                    turns=[t0, t1],
                )
            )
            seq_idx += 1

        elif cat == "idle_ambient":
            topic_id, idle_txt = _sample_idle_item(
                is_eval, rng, ext_cycler, builtin_idle_cycler
            )
            ac = sample_symmetric_acoustics(prof_name, profiles_cfg, rng)
            t0 = DialogueTurn(
                turn_index=0,
                event_type=EventType.EVT_IDLE,
                action=ActionType.ACT_IDLE,
                user_text=idle_txt,
                ai_text="",
                user_style_caption="独り言のように小さくぼそっと話す",
                timing=_make_timing(ac, pause_ms=round(float(rng.uniform(300.0, 800.0)), 1)),
            )
            sessions.append(
                DialogueSession(
                    session_id=f"v08_{split.value}_{seq_idx:05d}",
                    split=split,
                    category=cat,
                    topic_id=topic_id,
                    speaker_id=spk_id,
                    ai_speaker_id=ai_speaker_id,
                    acoustic_profile=prof_name,
                    seed=sess_seed,
                    license_provenance=provenance,
                    turns=[t0],
                )
            )
            seq_idx += 1

        elif cat == "tool_call":
            item = _sample_tool_call_item(is_eval, rng, ext_cycler, builtin_tool_cyclers)
            ac = sample_symmetric_acoustics(prof_name, profiles_cfg, rng)
            t0 = DialogueTurn(
                turn_index=0,
                event_type=EventType.EVT_LISTENING,
                action=ActionType.ACT_SPEAK,
                user_text=item["user_text"],
                ai_text=item["ai_text"],
                user_style_caption="自然な日常会話の口調",
                ai_style_caption="明るくテキパキと応じる自然な口調",
                timing=_make_timing(ac, decision_offset_ms=next_speak_ms()),
                available_tags=list(item["available_tags"]),
                available_tools=list(item["available_tools"]),
                tags=list(item["tags"]),
                tool_calls=list(item["tool_calls"]),
            )
            sessions.append(
                DialogueSession(
                    session_id=f"v08_{split.value}_{seq_idx:05d}",
                    split=split,
                    category=cat,
                    topic_id=str(item["topic_id"]),
                    speaker_id=spk_id,
                    ai_speaker_id=ai_speaker_id,
                    acoustic_profile=prof_name,
                    seed=sess_seed,
                    license_provenance=provenance,
                    turns=[t0],
                    metadata={"tool_subtype": str(item["tool_subtype"])},
                )
            )
            seq_idx += 1

    if is_eval:
        train_8grams = _collect_train_bank_8grams(external_corpus_path=external_corpus_path)
        _verify_eval_disjoint_8grams(sessions, train_8grams)

    return sessions


class _TrackExplicitFloatAction(argparse.Action):
    """Argparse action that records explicitly passed float options for preset overrides."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, float(values))
        explicit = getattr(namespace, "_explicit_ratios", None)
        if explicit is None:
            explicit = set()
            setattr(namespace, "_explicit_ratios", explicit)
        explicit.add(self.dest)


def resolve_category_ratios(args: argparse.Namespace) -> dict[str, float]:
    """Resolve category ratios from --preset and explicit --ratio-* overrides."""
    explicit: set[str] = getattr(args, "_explicit_ratios", set()) or set()
    if getattr(args, "preset", "default") == "prod":
        ratios = dict(PROD_CATEGORY_RATIOS)
        override_map = {
            "ratio_speak": "short_gap_speak",
            "ratio_listen": "hesitation_listen",
            "ratio_yield": "playing_yield",
            "ratio_continue": "playing_continue",
            "ratio_tool": "tool_call",
            "ratio_idle": "idle_ambient",
        }
        for attr, cat_key in override_map.items():
            if attr in explicit:
                ratios[cat_key] = float(getattr(args, attr))
        return ratios

    ratios = {
        "short_gap_speak": float(args.ratio_speak),
        "hesitation_listen": float(args.ratio_listen),
        "playing_yield": float(args.ratio_yield),
        "playing_continue": float(args.ratio_continue),
        "idle_ambient": float(args.ratio_idle),
    }
    if float(getattr(args, "ratio_tool", 0.0)) > 0.0 or "ratio_tool" in explicit:
        ratios["tool_call"] = float(args.ratio_tool)
    return ratios


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate v0.8 commercial-clean full-duplex dialogue scripts (JSONL).")
    p.add_argument("--split", type=str, default="train", choices=[s.value for s in SplitType])
    p.add_argument("--num-sessions", type=int, default=200, help="Exact target session count.")
    p.add_argument("--seed", type=int, default=20261210, help="Deterministic RNG seed.")
    p.add_argument(
        "--speaker-pool",
        type=Path,
        default=_V08_ROOT / "configs" / "speaker_pool_v08.yaml",
        help="Path to speaker_pool_v08.yaml",
    )
    p.add_argument(
        "--external-corpus-jsonl",
        type=Path,
        default=None,
        help="Optional external clean-room corpus JSONL to enrich dialogue diversity.",
    )
    p.add_argument("--output", type=Path, required=True, help="Output JSONL path.")
    p.add_argument(
        "--preset",
        type=str,
        default="default",
        choices=["default", "prod"],
        help="Category ratio preset ('default' preserves legacy ratios; 'prod' enables blueprint v0.8 ratios including tool_call=0.16).",
    )
    p.add_argument("--ratio-speak", type=float, default=0.30, action=_TrackExplicitFloatAction)
    p.add_argument("--ratio-listen", type=float, default=0.25, action=_TrackExplicitFloatAction)
    p.add_argument("--ratio-yield", type=float, default=0.20, action=_TrackExplicitFloatAction)
    p.add_argument("--ratio-continue", type=float, default=0.15, action=_TrackExplicitFloatAction)
    p.add_argument("--ratio-tool", type=float, default=0.0, action=_TrackExplicitFloatAction)
    p.add_argument("--ratio-idle", type=float, default=0.10, action=_TrackExplicitFloatAction)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    pool_cfg = load_speaker_pool(args.speaker_pool)
    ratios = resolve_category_ratios(args)
    sessions = generate_sessions(
        split=SplitType(args.split),
        num_sessions=args.num_sessions,
        seed=args.seed,
        pool_cfg=pool_cfg,
        category_ratios=ratios,
        external_corpus_path=args.external_corpus_jsonl,
    )
    written = write_sessions_jsonl(args.output, sessions, validate=True)
    print(f"[gen_v08_scripts] split={args.split} wrote {written} sessions -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
