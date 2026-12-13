"""Synthesize Irodori-TTS v5 extra utterances (`v09/work/v5_synth/`) with split isolation.

Generates four clean categories using `irodori-tts-v5` (`steps=16`, same RF family as
the existing 15,521-clip pool) so acoustic distribution stays unified:
  1. `v5_gap_breath`: `｜` turns re-synthesized with `[pause]` / `[brief pause]` / `[soft inhalation]`.
  2. `v5_speak_breath`: complete `SPEAK` turns with `[brief pause]` / `[soft exhalation]` (anti-leak).
  3. `v5_bc_stop`: long backchannels / laughter (400-900 ms) and confirmed stop words (250-400 ms).
  4. `v5_tofu_partner`: Tofulive partner utterances for Audio-IN persona SFT.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import wave
import zlib

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
V09_ROOT = REPO_ROOT / "v09"
V09_SRC = V09_ROOT / "src"
if str(V09_SRC) not in sys.path:
    sys.path.insert(0, str(V09_SRC))

from tofu_duplex import audio_dsp as dsp  # noqa: E402

SPEECH_EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "speech.cpp" / "current" / "speech.exe"
SCRIPTS_PATH = REPO_ROOT / "v08_1" / "data" / "scripts_v11.jsonl"
VOICES_DIR = REPO_ROOT / "v08_1" / "work" / "voices"
OUT_ROOT = V09_ROOT / "work" / "v5_synth"
INDEX_PATH = OUT_ROOT / "index.json"

VAL_TRAIN_SPEAKERS = frozenset(
    {"spk_tr_008", "spk_tr_016", "spk_tr_024", "spk_tr_032", "spk_tr_040", "spk_tr_048"}
)
_TAG_RE = re.compile(r"\[[^\]]+\]")


def _strip_tags(text: str) -> str:
    return _TAG_RE.sub("", text).replace("｜", "").strip()


def _key_for(category: str, voice: str, synth_text: str) -> str:
    return hashlib.sha1(f"{category}|{voice}|{synth_text}".encode("utf-8")).hexdigest()[:16]


def _seed_for(voice: str, synth_text: str, attempt: int = 0) -> int:
    return (zlib.crc32(f"{voice}|{synth_text}|{attempt}".encode("utf-8")) % 900_000) + 100


def _read_wav_bytes_to_16k(raw_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        ch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(frames, dtype="<f4").astype(np.float32)
    else:
        raise ValueError(f"Unsupported sample width {sw}")
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return dsp.resample_to_16k(arr, sr)


def _split_scripts() -> tuple[list[dict], list[dict], list[dict]]:
    rows = [
        json.loads(line)
        for line in SCRIPTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_rows = [r for r in rows if r["split"] == "eval"]
    eval_domains = {r["domain"] for r in eval_rows}

    val_rows = [
        r
        for r in rows
        if r["split"] == "train"
        and r["user_speaker"] in VAL_TRAIN_SPEAKERS
        and r["domain"] not in eval_domains
    ]
    val_domains = {r["domain"] for r in val_rows}
    blocked_domains = eval_domains | val_domains

    train_rows = [
        r
        for r in rows
        if r["split"] == "train"
        and r["user_speaker"] not in VAL_TRAIN_SPEAKERS
        and r["domain"] not in blocked_domains
    ]
    return train_rows, val_rows, eval_rows


def _build_tofu_partner_pool() -> dict[str, list[str]]:
    """Curate disjoint Tofulive partner/listener prompts per split (zero 8-gram overlap)."""
    train_lines = [
        "トウフちゃんって普段何食べて生きてるの？",
        "昨日の夜遅くまでレポート書いてて寝不足だよ",
        "ゼミの発表資料がまだ半分しか終わってないんだよね",
        "図書館で参考書探してたのに全部貸出中だった",
        "学食のカレーが最近値上がりしてちょっとつらい",
        "先週の模擬講義、出席したけど全然わからなかった",
        "大学の学園祭って今年どのサークルが出るんだろ",
        "統計の課題でコードがエラー吐いて進まない",
        "パソコンのファンが急にうるさくなって怖いんだけど",
        "研究論文って最初から最後まで全部読むタイプ？",
        "教授に質問しに行ったら逆に課題が増えたんだが",
        "今週末に地元から友達が遊びに来るんだよね",
        "夜食にカップ麺食べようか迷ってる",
        "今日ちょっと寒すぎて布団から出られなかった",
        "トウフちゃんって理系の何専攻なんですか？",
        "英語の論文読むの大変すぎて毎回翻訳に頼ってる",
        "さっき電車で一駅乗り過ごして走って帰ってきた",
        "実験レポートの考察っていつも何書けばいいか迷う",
        "テスト前になると急に部屋の掃除始めたくなっちゃう",
        "友達にトウフちゃんの配信おすすめしておいたよ",
        "コンビニの新作スイーツ買ってきたから一緒に食べよ",
        "ねえ、布団が吹っ飛んだって知ってる？",
        "アルミ缶の上にあるみかんってやつ思い出した",
        "ネコが寝転んだ、なんちゃって",
        "さっきまで雨が降ってたのに急に晴れてきたね",
        "プログラミングのバグが三時間直らなくて泣きそう",
        "朝ごはん食べる派？それともコーヒーだけ？",
        "カフェイン取りすぎて逆に頭がぼーっとしてる",
        "スマホの充電が残り五パーセントでピンチ",
        "新しいノートパソコン買うならどのスペックがいいかな",
        "トウフちゃん今日なんか声の調子よくない？",
        "画面の立ち絵、髪の黄緑がめっちゃ映えてるよね",
        "その赤い星のヘアピンってこだわりあるの？",
        "今日の雑談配信は何時までやる予定？",
        "大学のテスト期間っていつもいつ頃だっけ",
        "サークルの新歓イベントの手伝い頼まれちゃった",
        "単位落としかけてて今学期マジで正念場なんだよね",
        "今度みんなでタコパしようって話になってる",
        "最近夜更かししすぎて昼夜逆転してる気がする",
        "雨の日に傘忘れるのこれで今年三回目なんだけど",
        "トウフちゃんも甘いもの食べられればいいのにね",
        "今読んでる本が面白すぎて止まらなくなってる",
        "電車の中でイヤホン片方落として焦った",
        "バイト先のシフトが急に増えて休みが消えた",
        "学園祭の模擬店、焼きそばとクレープどっちがいいかな",
        "数学のレポート、計算が途中で合わなくなった",
        "昨日見かけた野良猫がすごく人懐っこかった",
        "動画編集してたら書き出しに一時間もかかった",
        "今日だけでコーヒー三杯も飲んじゃった",
        "キーボード新しくしたら打鍵感が最高すぎる",
        "TOEICの勉強始めようと思って単語帳だけ買った",
        "研究室の先輩が差し入れでお菓子くれたよ",
        "夜中の二時に食べるラーメンってなんであんなにおいしいんだろ",
        "オンライン授業のマイク切り忘れて焦ったことある？",
        "明日一限から授業なのにまだ起きてるんだよね",
        "天気予報外れて洗濯物ぜんぶ濡れちゃった",
        "休日は一日中寝てるかゲームしてるかどっちか",
        "トウフちゃんって記憶リセットされても寂しくないの？",
        "外の世界で一番行ってみたい場所ってどこ？",
        "もし人間の体があったら最初に何してみたい？",
        "開発者の湯葉あれまさんって普段どんな感じなの？",
        "論文のPDF読みすぎて目がしょぼしょぼする",
        "課題の提出期限あと一時間しかないのに終わらない",
        "今日の夕飯、唐揚げとハンバーグどっちにしよう",
        "最近ハマってるゲームとか音楽ってある？",
        "通学に片道一時間半かかるから本ばっか読んでる",
        "冬の朝の冷たい空気ってちょっと好きかも",
        "図書館の静かな場所だと逆に眠くなっちゃうよね",
        "パソコンの前でストレッチするの忘れて肩バキバキ",
        "昨日見た夢の内容が変すぎて笑っちゃった",
        "メモ帳に書いたメモの意味が自分で読めなくなってる",
        "お気に入りのマグカップ割っちゃってショック",
        "今日は一日ずっと部屋で作業してたから一歩も出てない",
        "そろそろ夏休み計画立てたいけどお金がない",
        "友達と待ち合わせしてるのに相手が三十分遅刻してる",
        "講義のスライド百枚もあって読むだけで疲れそう",
        "久しぶりに運動したら次の日筋肉痛で動けなくなった",
        "焼肉の食べ放題行くなら何から焼くのが正解？",
        "自動販売機で温かいお茶押したのに冷たいの出てきた",
        "目覚まし五個かけたのに全部止めて寝てた",
        "電車が遅延してて今日の予定が総崩れだよ",
        "最近見つけた喫茶店のプリンが固めで最高だった",
        "USBメモリどこに置いたか忘れて家探ししてる",
        "発表の練習すればするほど緊張してきたかも",
        "トウフちゃん、褒められたら素直に喜ぶタイプ？",
        "パソコンのデスクトップがファイルだらけでやばい",
        "今日めちゃくちゃ暑くてアイス二本食べちゃった",
        "商店街のコロッケってなんであんなに安いんだろ",
        "レポートの表紙だけ綺麗に作って満足しちゃった",
        "夜風に当たりながら散歩するの気持ちいいよね",
        "週末の予定全部キャンセルになったから暇してる",
        "冷蔵庫開けたら賞味期限切れの牛乳しか残ってなかった",
        "実験が失敗して最初からやり直しになっちゃった",
        "久しぶりに実家帰ったら猫が懐いてくれなかった",
        "新刊の漫画まとめて買ってきたから今夜徹夜する",
        "耳コピで曲覚えようとしてるけど難しすぎる",
        "自転車の鍵なくして歩いて帰る羽目になった",
        "今日なんか集中力切れて同じ行ばっかり読んでる",
        "文化祭のポスター描くことになったけど配色センスがない",
        "トウフちゃんのコートって季節問わずずっと同じなの？",
        "ラーメン屋さんのチャーハンって家で作るのと何が違うのかな",
        "明日の天気が晴れなら公園まで散歩しに行こうかな",
        "推しのグッズ買いすぎて今月の食費削るしかない",
        "パソコン二台並べて作業してるとちょっと賢くなった気する",
        "課題で徹夜したあとって謎のテンションになるよね",
        "トウフちゃんも人間の睡眠時間って無駄だと思う？",
        "商店街のくじ引きでティッシュ一箱だけ当たった",
        "メガネ拭くクロスが見つからなくて袖で拭いちゃった",
        "洗濯機回したまま寝落ちして朝しわくちゃになってた",
        "同じ講義取ってる友達が一人もいなくてぼっち確定",
        "授業中の教授の雑談が一番テストに出たりするよね",
        "冬服出したら防虫剤のにおいがすごくて換気中",
        "駅前のイルミネーションもう点き始めてて綺麗だったよ",
        "ノートPCのバッテリーが膨張してないか心配になる",
        "数学の公式、覚えたそばから抜けていくんだけど",
        "お茶淹れようとしてお湯沸かしたまま忘れてた",
        "雨宿りで入った本屋でつい二冊買っちゃった",
        "昨日より今日の方がだいぶ過ごしやすい気温だね",
        "カレー作りすぎて三日連続カレー生活が始まった",
        "深夜のコンビニってなぜかおでん買いたくなるよね",
        "新しいスニーカーおろした日に限って雨降るのなんなの",
        "発表で噛まないように早口言葉で練習してる",
        "ノートパソコンの画面拭きすぎて逆に跡残った",
        "今日はいつもより配信のコメント欄がにぎやかだね",
        "冷蔵庫の奥から去年のジャム発掘して驚いた",
        "大学構内の自販機、ラインナップが微妙にマニアックだよね",
        "イヤホン絡まってほどくだけで五分使った",
        "寒い日は鍋が一番だけど片付けがちょっと面倒",
        "プログラミング入門書、三ページ目で環境構築に詰まった",
        "隣の席の人がすごく良い匂いの柔軟剤使ってる",
        "今夜は星がよく見えそうだからベランダ出てみようかな",
        "バイトの面接明日なんだけど何を聞かれるか緊張する",
        "パソコンの文字変換が変な漢字ばっか出してくる",
        "朝起きたら寝癖が爆発してて直すのに時間かかった",
        "講義ノート字が汚すぎて試験前に解読不能になるやつ",
        "最近お気に入りのBGM見つけてずっとループしてる",
        "駅のホームで反対方向の電車に乗りそうになった",
        "小銭入れが百円玉だけでパンパンになって重い",
        "冬になるとみかん箱買いしたくなるの分かる？",
        "図書館で寝落ちして閉館チャイムで飛び起きた",
        "さっきまで話そうとしてたこと急にど忘れした",
        "トウフちゃんに相談したらバッサリ斬られそうで楽しみ",
        "コーヒーに牛乳入れようとして出しすぎちゃった",
        "新しいペン買っただけで勉強できそうな気分になる",
        "コンビニのおにぎり温めるかどうか聞かれて迷う",
        "今学期のシラバス見たら出席点なくて震えてる",
        "帰り道に猫カフェの前通って危うく入りそうになった",
        "デスクトップPC掃除したらホコリがすごかった",
        "日曜日の夕方になると急に現実に戻される感覚ある",
        "傘さしてたら突風で裏返って恥ずかしかった",
        "実験データ保存し忘れてソフト閉じちゃって絶望してる",
        "朝一番に飲む白湯って意外と体あったまるよね",
        "古本屋で探してた絶版本見つけてテンション上がった",
        "トウフちゃんってコメントのボケどこまで拾ってくれるの？",
        "最近コンビニのチキンばっかり食べてて野菜不足",
        "駅前で配ってたチラシ受け取ったらティッシュも付いてきた",
        "レポートの文字数稼ぎに苦戦して表現引き伸ばしてる",
        "眠気覚ましにミントタブレット食べすぎてスースーする",
        "定期券更新するの忘れて改札で引っかかっちゃった",
        "部屋の間接照明変えたら一気に雰囲気良くなったよ",
        "夏祭り行ったら屋台がどれも高くてびっくりした",
        "ファイル名に最終版って付けたのにまた修正が出た",
        "昨日の夜食べた辛いラーメンのせいでまだ喉渇く",
        "学校のWi-Fi今日めちゃくちゃ遅くてページ開かない",
        "友達とお揃いのキーホルダー買っちゃった",
        "深夜にふと将来のこと考え始めて寝られなくなる",
        "冷蔵庫に冷やしてたプリン誰かに食べられてた",
        "電卓叩いて計算してたのに単位見間違えてた",
        "今日の夕焼け、紫っぽくてちょっと幻想的だったよ",
        "ノートPCのキーボードにパンくず入って取れない",
        "講義で先生が言ったジョーク誰にもウケてなかった",
        "トウフちゃんのツッコミってキレ味いいよね",
        "自転車のタイヤ空気抜けててペダル重すぎた",
        "今度資格試験受けるんだけど参考書厚すぎて心が折れそう",
        "冬休みの予定まだ真っ白なんだけど何かおすすめある？",
        "夜食作るの面倒でチーズだけかじってる",
        "駅の階段駆け上がったら息切れが止まらない",
        "スマホの画面保護フィルム貼るの下手すぎて気泡だらけ",
        "大学の食堂でいつも同じメニュー頼んじゃう",
        "図書館のエアコン効きすぎて夏でもパーカー必須なんだよね",
        "最近肩こりひどいから椅子買い替えようか検討中",
        "メールの最後に何書けばいいか毎回悩む",
        "昨日買ったばかりの傘もう電車に置き忘れたかも",
        "勉強の合間に食べるチョコレートが一番うまい",
        "教授のスライドの文字が小さすぎて後ろの席から見えない",
        "靴ひも結んでもすぐほどけるのなんでだろう",
        "夜中の散歩で自動販売機の明かり見つけると安心する",
        "ファイル整理してたら一年前の黒歴史メモ出てきた",
        "トウフちゃんは自分が二年生ループしてるの気に入ってるの？",
        "今週バイト五連勤で体力が限界に近づいてる",
    ]
    val_lines = [
        "大学キャンパスの猫がベンチ占領してて座れなかった",
        "期末試験の日程重なりすぎてスケジュール表が真っ赤",
        "昨日買った参考書開いたらもう二版新しいのが出てた",
        "コンビニでアイス選んでる時間って幸せだよね",
        "部屋の加湿器水入れ忘れてずっと空回りしてた",
        "講義でグループワーク始まって人見知り発動してる",
        "朝の電車で立ち寝して駅着いた瞬間ハッとした",
        "パソコンの音量最大だったの忘れて動画再生しちゃった",
        "トウフって難しい数式とか解けるのかな？",
        "バイト終わりの夜風が涼しくて生き返る感じする",
        "冷蔵庫に豆腐一丁だけ余ってるんだけど何にしよう",
        "イヤホン充電切れて無音で通学するのつらかった",
        "レポート提出ボタン押す瞬間の緊張感すごいよね",
        "雨の日の室内干しってなんか部屋ジメジメする",
        "学祭の実行委員の人たち準備すごく大変そうだった",
        "最近夜眠れなくて羊数えてたけど普通に寝落ちしない",
        "ノートの最後の一ページまで使い切ると気持ちいいよね",
        "自販機でお釣り取り忘れて駅員さんに届けられたことある",
        "週末ずっと家から出ないとお天道様に申し訳なくなる",
        "トウフちゃんから見て今の大学生ってどう見えてるの？",
    ]
    eval_lines = [
        "ゼミ合宿のしおり作る係になっちゃったけど案が浮かばない",
        "朝の目覚めが悪くてコーヒー三口飲んでも眠いまま",
        "大学図書館の新着コーナー眺めるの結構好きなんですよね",
        "課題のグラフ作ってるのに軸の目盛りがうまく揃わない",
        "電車で隣のお客さんがすごい勢いで読書してた",
        "駅構内で方向音痴発揮して同じ改札二回通っちゃった",
        "今日ちょっと奮発して高めのケーキ買ってきたんだ",
        "ノート機の冷却ファン掃除したら静かになって感動してる",
        "トウフは人間の名前どうやって覚えてるの？",
        "冬の寒い日におでんの大根食べるとホッとするよね",
        "授業の録音聞き返してたら自分の咳だけクリアに入ってた",
        "バイト先のレジ打ちミスして店長に平謝りした",
        "サークルの部屋が荷物であふれて足の踏み場もない",
        "夜中に急に部屋の模様替えしたくなって机動かしてる",
        "友達とテスト範囲のヤマ張り合ったら見事に外れた",
        "スマホのアルバム整理してたらスクショだけで千枚あった",
        "学食の限定メニューいつも昼休み後半には売り切れてる",
        "傘立てに同じビニール傘並みすぎて自分の分からなくなる",
        "発表スライドのアニメーション凝りすぎて時間なくなった",
        "トウフって配信終わったらほんとに記憶全部消えるの？",
        "雨上がりのアスファルトの匂いってちょっと懐かしいよね",
        "キーボードのキー一個だけ反応鈍くなって掃除しようと思ってる",
        "深夜にラジオ聴きながら作業するの落ち着くんだよね",
        "教授にメール送るとき宛先の敬称合ってるか三回確認する",
        "昨日コンビニで見かけた新作パンがすごくおいしかった",
        "研究室のホワイトボードが謎の数式と落書きで埋まってる",
        "休日の午前中まるごと寝過ごすと一日損した気分になる",
        "パソコンの文字サイズ変えたら見やすくなって作業はかどる",
        "トウフちゃんの毒舌、実はけっこう楽しみにしてるんだよね",
        "来週から寒波来るらしいからコート出しとかないと",
    ]
    return {"train": train_lines, "val": val_lines, "eval": eval_lines}


def _build_jobs(
    gap_target: int = 400,
    speak_target: int = 140,
    bc_target: int = 360,
    tofu_target: int = 240,
) -> list[dict]:
    train_rows, val_rows, eval_rows = _split_scripts()
    split_rows = {"train": train_rows, "val": val_rows, "eval": eval_rows}

    all_voices = {
        p.stem.replace(".voice", ""): p
        for p in sorted(VOICES_DIR.glob("*.voice.gguf"))
    }
    spk_tr = sorted(k for k in all_voices if k.startswith("spk_tr_") and k not in VAL_TRAIN_SPEAKERS)
    spk_va = sorted(k for k in all_voices if k in VAL_TRAIN_SPEAKERS)
    spk_ev = sorted(k for k in all_voices if k.startswith("spk_ev_"))
    split_voices = {"train": spk_tr, "val": spk_va, "eval": spk_ev}

    jobs: list[dict] = []
    used_clean_texts: set[str] = set()

    # 1. v5_gap_breath (proportional split ~ 300 / 40 / 60)
    gap_quotas = {
        "train": int(round(gap_target * 0.75)),
        "val": int(round(gap_target * 0.10)),
        "eval": gap_target - int(round(gap_target * 0.75)) - int(round(gap_target * 0.10)),
    }
    gap_tags = ["[pause]", "[pause]", "[brief pause]", "[brief pause]", "[soft inhalation]"]
    for sp in ("eval", "val", "train"):
        picked = 0
        cands = []
        for conv in split_rows[sp]:
            us = conv["user_speaker"]
            if us not in all_voices:
                continue
            for t in conv["turns"]:
                raw = t.get("user") or ""
                if "｜" not in raw:
                    continue
                prefix = raw.split("｜")[0].strip()
                clean = raw.replace("｜", "")
                if len(prefix) < 4 or clean in used_clean_texts:
                    continue
                cands.append((conv, us, raw, clean, prefix))
        for idx, (conv, us, raw, clean, prefix) in enumerate(cands):
            if picked >= gap_quotas[sp]:
                break
            if clean in used_clean_texts:
                continue
            tag = gap_tags[idx % len(gap_tags)]
            synth_text = raw.replace("｜", tag, 1)
            used_clean_texts.add(clean)
            jobs.append(
                {
                    "key": _key_for("v5_gap_breath", us, synth_text),
                    "category": "v5_gap_breath",
                    "split": sp,
                    "voice": us,
                    "domain": conv["domain"],
                    "raw_text": raw,
                    "clean_text": clean,
                    "bar_prefix": prefix,
                    "synth_text": synth_text,
                    "tag_used": tag,
                }
            )
            picked += 1

    # 2. v5_speak_breath (~ 100 / 15 / 25)
    speak_quotas = {
        "train": int(round(speak_target * 0.71)),
        "val": int(round(speak_target * 0.11)),
        "eval": speak_target - int(round(speak_target * 0.71)) - int(round(speak_target * 0.11)),
    }
    for sp in ("eval", "val", "train"):
        picked = 0
        for conv in split_rows[sp]:
            if picked >= speak_quotas[sp]:
                break
            us = conv["user_speaker"]
            if us not in all_voices:
                continue
            for t in conv["turns"]:
                if picked >= speak_quotas[sp]:
                    break
                raw = t.get("user") or ""
                if not raw or "｜" in raw or t.get("barge") is not None or len(raw) < 12 or raw in used_clean_texts:
                    continue
                if "、" in raw and raw.index("、") >= 4 and picked % 2 == 0:
                    pos = raw.index("、") + 1
                    synth_text = raw[:pos] + "[brief pause]" + raw[pos:]
                    tag = "[brief pause]"
                else:
                    synth_text = f"{raw}[soft exhalation]"
                    tag = "[soft exhalation]"
                used_clean_texts.add(raw)
                jobs.append(
                    {
                        "key": _key_for("v5_speak_breath", us, synth_text),
                        "category": "v5_speak_breath",
                        "split": sp,
                        "voice": us,
                        "domain": conv["domain"],
                        "raw_text": raw,
                        "clean_text": raw,
                        "bar_prefix": None,
                        "synth_text": synth_text,
                        "tag_used": tag,
                    }
                )
                picked += 1

    # 3. v5_bc_stop (~ 260 / 40 / 60): mix long backchannels (~56%) and confirmed stop words (~44%)
    long_bc_phrases = [
        "なるほどなるほど",
        "あははは、たしかに",
        "うんうん、わかるわかる",
        "へー、そうなんだ",
        "あー、それはすごいね",
        "[soft breathy chuckle]たしかにね",
        "ほんとそれな",
        "うわあ、まじかあ",
        "そうそう、それなんだよね",
        "おおー、いいねそれ",
        "[soft breathy chuckle]あーね",
        "えー、ほんとに",
        "んー、たしかにね",
        "なるほどね、そっか",
        "あー、わかるわかる",
    ]
    stop_phrases = [
        "待って",
        "ちょっと待って",
        "違う",
        "あ、待って",
        "ストップ",
        "いや、待って",
        "あ、違う",
        "ねえ、待って",
        "やめて",
        "ちょ、待って",
    ]
    bc_quotas = {
        "train": int(round(bc_target * 0.72)),
        "val": int(round(bc_target * 0.11)),
        "eval": bc_target - int(round(bc_target * 0.72)) - int(round(bc_target * 0.11)),
    }
    seen_bc_keys: set[str] = set()
    for sp in ("eval", "val", "train"):
        vs = split_voices[sp]
        total_sp = bc_quotas[sp]
        n_bc = int(round(total_sp * 0.56))
        for i in range(total_sp):
            voice = vs[i % len(vs)]
            is_stop = i >= n_bc
            pool = stop_phrases if is_stop else long_bc_phrases
            synth_text = pool[(i + (i // len(vs))) % len(pool)]
            clean = _strip_tags(synth_text)
            subtype = "stop" if is_stop else "long_bc"
            salt = 0
            key = _key_for(f"v5_bc_stop_{subtype}_{salt}", voice, synth_text)
            while key in seen_bc_keys:
                salt += 1
                key = _key_for(f"v5_bc_stop_{subtype}_{salt}", voice, synth_text)
            seen_bc_keys.add(key)
            jobs.append(
                {
                    "key": key,
                    "category": "v5_bc_stop",
                    "subtype": subtype,
                    "split": sp,
                    "voice": voice,
                    "domain": "backchannel_stop",
                    "raw_text": synth_text,
                    "clean_text": clean,
                    "bar_prefix": None,
                    "synth_text": synth_text,
                    "attempt_salt": salt,
                }
            )

    # 4. v5_tofu_partner (~ 190 / 20 / 30)
    tofu_pool = _build_tofu_partner_pool()
    tofu_quotas = {
        "train": min(len(tofu_pool["train"]), int(round(tofu_target * 0.79))),
        "val": min(len(tofu_pool["val"]), int(round(tofu_target * 0.085))),
        "eval": min(len(tofu_pool["eval"]), int(round(tofu_target * 0.125))),
    }
    for sp in ("eval", "val", "train"):
        vs = split_voices[sp]
        for i, line in enumerate(tofu_pool[sp][: tofu_quotas[sp]]):
            voice = vs[i % len(vs)]
            jobs.append(
                {
                    "key": _key_for("v5_tofu_partner", voice, line),
                    "category": "v5_tofu_partner",
                    "split": sp,
                    "voice": voice,
                    "domain": "tofulive",
                    "raw_text": line,
                    "clean_text": line,
                    "bar_prefix": None,
                    "synth_text": line,
                }
            )

    return jobs


def _start_tts_server(voices: dict[str, Path], port: int) -> tuple[subprocess.Popen, str, Path]:
    cmd = [str(SPEECH_EXE), "serve", "irodori-tts-v5", "--device", "gpu", "--port", str(port)]
    for name, vp in voices.items():
        rel = vp.relative_to(REPO_ROOT).as_posix()
        cmd.extend(["--add-voice", f"{name}={rel}"])
    log_path = OUT_ROOT / f"speech_serve_{port}.log"
    log_file = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=log_file,
    )
    log_file.close()
    base = f"http://127.0.0.1:{port}"
    for _ in range(240):
        if proc.poll() is not None:
            err = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            raise RuntimeError(f"speech.exe serve exited ({proc.returncode}): {err[-500:]}")
        try:
            if httpx.get(f"{base}/health", timeout=2.0).status_code == 200:
                break
        except Exception:
            time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError(f"Timed out waiting for TTS server on port {port}")
    model_id = httpx.get(f"{base}/v1/models", timeout=5.0).json()["data"][0]["id"]
    return proc, model_id, log_path


def _passes_quality(y16: np.ndarray, job: dict) -> tuple[bool, str]:
    dur = float(y16.size) / dsp.SAMPLE_RATE
    if dur < 0.15 or dur > 12.0:
        return False, f"dur_out_of_range({dur:.2f}s)"
    rms = dsp.active_rms(y16)
    if rms < 1e-3:
        return False, f"silent({rms:.5f})"
    trimmed = dsp.trim_to_speech(y16, margin_ms=15.0, rel_db=-26.0)
    sp_dur = float(trimmed.size) / dsp.SAMPLE_RATE
    cat = job["category"]
    if cat == "v5_bc_stop":
        if job.get("subtype") == "stop" and not (0.15 <= sp_dur <= 1.05):
            return False, f"stop_dur({sp_dur:.2f}s)"
        if job.get("subtype") == "long_bc" and not (0.20 <= sp_dur <= 1.35):
            return False, f"bc_dur({sp_dur:.2f}s)"
    else:
        chars = max(1, len(job["clean_text"]))
        cps = chars / max(0.1, sp_dur)
        if cps < 2.0 or cps > 11.0:
            return False, f"cps_out_of_range({cps:.2f})"
    return True, "ok"


def _run_batch(jobs: list[dict], voices: dict[str, Path], index: dict[str, dict], port: int) -> tuple[int, int, int, int]:
    proc, model_id, _log_path = _start_tts_server(voices, port=port)
    base = f"http://127.0.0.1:{port}"
    done = 0
    failed = 0
    core_ok = 0
    core_failed = 0
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=120.0) as client:
            for idx, job in enumerate(jobs, 1):
                accepted_wav: np.ndarray | None = None
                used_seed = 0
                last_reason = ""
                for attempt in range(3):
                    seed = _seed_for(job["voice"], job["synth_text"], attempt + int(job.get("attempt_salt", 0)) * 7)
                    try:
                        resp = client.post(
                            f"{base}/v1/audio/speech",
                            json={
                                "model": model_id,
                                "input": job["synth_text"],
                                "voice": job["voice"],
                                "seed": seed,
                                "steps": 16,
                                "response_format": "wav",
                            },
                        )
                    except httpx.HTTPError as exc:
                        last_reason = f"http_exc:{type(exc).__name__}"
                        continue
                    if resp.status_code != 200:
                        last_reason = f"http_{resp.status_code}"
                        continue
                    y16 = _read_wav_bytes_to_16k(resp.content)
                    ok, reason = _passes_quality(y16, job)
                    if ok:
                        accepted_wav = y16
                        used_seed = seed
                        break
                    last_reason = reason

                if accepted_wav is None:
                    failed += 1
                    if job["category"] != "v5_bc_stop":
                        core_failed += 1
                    print(f"  [skip] {job['key']} ({job['category']}/{job['voice']}): {last_reason}", flush=True)
                    continue

                rel = f"{job['category']}/{job['split']}/{job['key']}.wav"
                dsp.save_wav_f32(OUT_ROOT / rel, accepted_wav)
                index[job["key"]] = {
                    **job,
                    "seed": used_seed,
                    "file": rel,
                    "sec": round(float(accepted_wav.size) / dsp.SAMPLE_RATE, 3),
                }
                done += 1
                if job["category"] != "v5_bc_stop":
                    core_ok += 1
                if idx % 20 == 0 or idx == len(jobs):
                    INDEX_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
                    elapsed = time.perf_counter() - t0
                    print(f"Progress {idx}/{len(jobs)} | ok={done} skip={failed} | {elapsed:.1f}s", flush=True)
    finally:
        INDEX_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    return done, failed, core_ok, core_failed


def main() -> int:
    ap = argparse.ArgumentParser(description="Synthesize v09 extra v5 RF utterances.")
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on new jobs for smoke runs")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict] = json.loads(INDEX_PATH.read_text(encoding="utf-8")) if INDEX_PATH.exists() else {}

    all_jobs = _build_jobs()
    todo = [j for j in all_jobs if j["key"] not in index or not (OUT_ROOT / index[j["key"]]["file"]).exists()]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(f"Total planned jobs: {len(all_jobs)} | todo: {len(todo)} | cached: {len(all_jobs) - len(todo)}", flush=True)
    if not todo:
        return 0

    needed_voices = {j["voice"] for j in todo}
    voices = {
        v: VOICES_DIR / f"{v}.voice.gguf"
        for v in sorted(needed_voices)
        if (VOICES_DIR / f"{v}.voice.gguf").exists()
    }
    try:
        ok, skip, core_ok, core_skip = _run_batch(todo, voices, index, port=args.port)
    except RuntimeError:
        # Fallback: split into 16-voice server batches if single CLI voice list exceeds startup limits.
        v_list = sorted(voices)
        ok, skip, core_ok, core_skip = 0, 0, 0, 0
        for i in range(0, len(v_list), 16):
            batch_v = {k: voices[k] for k in v_list[i : i + 16]}
            batch_jobs = [j for j in todo if j["voice"] in batch_v]
            if batch_jobs:
                b_ok, b_skip, b_cok, b_cskip = _run_batch(batch_jobs, batch_v, index, port=args.port + 1 + (i // 16))
                ok += b_ok
                skip += b_skip
                core_ok += b_cok
                core_skip += b_cskip

    INDEX_PATH.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    core_total = core_ok + core_skip
    core_fail_rate = (core_skip / core_total) if core_total else 0.0
    print(
        f"Finished v5 extras: total_index={len(index)} ok={ok} skip_total={skip} "
        f"(core_ok={core_ok}, core_skip={core_skip}, core_fail_rate={core_fail_rate:.2%}, "
        f"bc_stop_filtered={skip - core_skip})"
    )
    if core_fail_rate > 0.05:
        print("ERROR: Core TTS categories (gap_breath/speak_breath/tofu_partner) exceeded 5% failure rate!", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
