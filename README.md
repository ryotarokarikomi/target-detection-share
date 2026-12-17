# target-detection

的あての的を画像から検出する Python のパッケージ．
カメラの画像から，的の位置と，どこが何点の区画かを求める．OpenCV だけを使い，深層学習は使わない．

## 対象の的
中心の円(100点)と，その外側の3つの輪からなる布の的．輪は白線で8つの区画に分かれている．
- 内側の輪:90, 60, 70, 80 点(真上の白線から時計回りに，2回繰り返す)
- 真ん中の輪:30, 40, 20, 50 点(同上)
- 外側の輪:すべて 10 点

## ファイル
```
src/target_detection/
├── detector.py   # 的の検出(detect_target，Target)
├── layout.py     # 点数の配置
├── tracker.py    # 動画で的を追い続ける(TargetTracker)
├── draw.py       # 検出結果の描画
├── pose.py       # 的に対するカメラの位置と向き
├── partial.py    # 的の一部しか写っていないときに場所を推定する
├── virtual_board.py  # 仮想の的(点を付けたボールを，正面から見た的の上にためる)
├── background.py # 付いたボールの検出(NovelBallTracker)
├── attachment.py # ボールが付いたかの確認
├── scoring.py    # 点数の記録(ScoreKeeper)
├── balls.py      # ボールの候補
├── scoreboard.py # 得点パネル
├── game.py       # ボールの得点のアプリ(camera.py --balls)
├── camera.py     # カメラや動画からリアルタイムで検出するアプリ
└── __main__.py   # 画像1枚から検出するコマンド
calibration/camera.json  # カメラ(Anker PowerConf C200，1280×720)の内部パラメータ．pose.py で使う
```

## セットアップ
Python 3.12 で確かめている．
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
以下のコマンドはリポジトリの直下で，`PYTHONPATH=src` を付けて実行する．

## 実行
### カメラからリアルタイムで
```
PYTHONPATH=src python -m target_detection.camera                   # カメラ 0 番
PYTHONPATH=src python -m target_detection.camera --source 1        # カメラ 1 番
PYTHONPATH=src python -m target_detection.camera --source video.mp4 --output out.mp4   # 動画から
PYTHONPATH=src python -m target_detection.camera --no-window --print   # 画面を出さず，結果を表示する
```
- 画面の上の帯が緑の `TARGET` なら的が見つかった，赤の `NO TARGET` なら見つからない．q か Esc で終わる．
- 映像上は外縁・輪・白線だけを重ね，区画の得点文字は重ねない．ボール検出の得点パネルと仮想の的には点数を表示する．
- 映像が 1280×720 なら，左下に的に対するカメラの位置と向きも出す(`--no-pose` で切る)．
- 的が見つからなくても一部が写っていれば，的の場所を推定し，橙の帯 `PARTIAL` と，推定した外縁の円・画像の中心から的へ向かう矢印・
  向き(カメラの正面から左右・上下に何度)と距離を出す(`--no-partial` で切る)．ロボットを的の全体が写る所へ動かすため．
- `--help` でほかの指定を見られる．

### 画像1枚から
```
PYTHONPATH=src python -m target_detection image.png -o result.png
```

## Python から使う
```python
import cv2
from target_detection import TargetTracker, detect_target, draw_target

# 画像1枚
image = cv2.imread("image.png")
target = detect_target(image)  # 見つからなければ None
if target is not None:
    print(target.center)                  # 的の中心 (x, y)
    print(target.region_at(640, 360))     # 画素 (640, 360) の (輪, 区画, 点数)．的の外なら None
    cv2.imwrite("result.png", draw_target(image, target))

# 動画やカメラ(前のフレームの結果を使い，速く，揺れを抑える)
tracker = TargetTracker()
capture = cv2.VideoCapture(0)
while True:
    ok, frame = capture.read()
    if not ok:
        break
    target = tracker.update(frame)  # 見つからなければ None
```

### Target でできること
座標はすべて，渡した画像の画素座標(x が右，y が下)．中で縮小して処理しても，元の画像の座標に戻して返す．

| | 内容 |
|---|---|
| `center` | 的の中心 (x, y) |
| `region_at(x, y)` | 画素 (x, y) が属する区画を `(輪, 区画, 点数)` で返す．的の外なら `None`．輪は 0 が中心の円(100点)で，外へ 1, 2, 3．中心の円では区画は `None` |
| `score_map(shape)` | 画像と同じ大きさの配列に，各画素の点数を入れて返す(的の外は 0) |
| `bounding_box()` | 外縁を囲む長方形 (x, y, 幅, 高さ) |
| `outline(num)` | 外縁の点列 |
| `outer_radius(angle)` | 角度(度)の方向の，中心から外縁までの距離 |
| `line_angles` | 8本の白線の角度(度)．0° が右，90° が下で，時計回りに増える |
| `center_ellipse` | 中心の円(100点)の楕円(`cv2.fitEllipse` の形) |

ボールの点数を求めるときは，ボールの中心の画素座標を `region_at` に渡す．

### None が返るとき
崩れた結果を返すより，`None` を返す(的が全部ちゃんと写っているか，写っていないかの2択)．
- 的が画像に入りきっていない(外縁やすぐ外の黒い縁が画像の端にかかる)
- 白線が隠れて8本そろわない，手や腕で白線を取り違えた
- 人が的の前にいて，外縁が隠れている

`TargetTracker` も，見失ったときは前の結果を返さずに `None` を返す．

### カメラの位置と向き
```python
from target_detection.pose import estimate_pose, load_camera

camera_matrix, distortion, size = load_camera()  # 1280×720 の画像に使う
pose = estimate_pose(target, camera_matrix, distortion)
pose.position       # 的の中心を原点に，正面から見て右が x，上が y，的から手前が z のカメラの位置(cm)
pose.distance       # カメラから的の中心までの距離(cm)
pose.viewing_angle  # 正面からのずれ(度)．pose.azimuth は左右，pose.elevation は上下(度)
```
`calibration/camera.json` は上のカメラを 1280×720 で使うときの値．別のカメラや解像度では測り直しが要る．

### 的の一部しか写っていないとき
的が画像からはみ出しているときに，ロボットを動かす向きと距離をおおまかに求める．見える部分が増えるほど正確になる．
```python
from target_detection.partial import estimate_partial
from target_detection.pose import load_camera

camera_matrix, _, _ = load_camera()
estimate = estimate_partial(frame)  # 見つからなければ None
estimate.center                     # 的の中心 (x, y)(画像の外に出ることもある)
estimate.method                     # whole(全部写っている)，center(中心が写っている)，arc(外縁の弧と白線から)
estimate.seen                       # 外縁が見えている角度の割合．大きいほど確か
estimate.direction(camera_matrix)   # 的の中心の向き (右, 上)(度)
estimate.distance(camera_matrix)    # 的までのおおよその距離(cm)
```
- 中心が写っていれば，白線の交点を中心にし，見えている外縁を当てはめる．中心が画像の外なら，外縁の弧と白線に円を当てる．
- 切り抜いた画像で測った結果:外縁が半分以上見えれば中心のずれは半径の 1% ほど．0.15〜0.5 なら中央値で 1〜12%．0.15 未満は外れやすい．
  大きさ(距離)のずれは 5〜20% ほど．

## 速さ
1280×720 のカメラで，検出だけなら約 20 fps(1枚約 40ms)．長い辺が 800px より大きい画像は縮小して処理する．

## 気を付けること
- 的全体が，余裕を持って画面に入るように置く．
- カメラを立ち上げた直後の約3秒は，ピントが合わずぼやけて見つからないことがある．
- 中心にボールが集まって中心の円が隠れても，白線から中心を求めるのでずれにくい．

## ボールの得点の説明書
### アプリで使う
```
PYTHONPATH=src python -m target_detection.camera --balls --source 0
```
1. 起動したら，的全体が写り，ピントが合うまで待つ．
2. 発射の前に D キー(または「ボール検出」ボタン)を押す．約 0.6 秒で背景を記録し，「発射してください」と出る．
3. ボールを発射する．付いてから約 1 秒で確定し，点数が足される．
4. 次のボールも，発射の前に D を押す．

| キー | 働き |
|---|---|
| D | 検出を始める(1回で1つ数える) |
| R | 得点と履歴を 0 に戻す |
| Q / Esc | 終わる |

- 検出中に人や手が入ると，その検出は取り消され，「D を押し直してください」と出る．その間に付いたボールは数えない．
- 検出中はカメラと的を動かさない．
- 画面の左上の fps が，検出中に 8 以上あればよい．低い PC では，確定まで時間がかかる．

### ロボットのプログラムから使う
カメラのフレームを読むたびに，的とボールを調べる．発射の前に `arm()` を呼ぶ(D キーと同じ)．
```python
import time
import cv2
from target_detection import TargetTracker
from target_detection.background import NovelBallTracker
from target_detection.scoring import ScoreKeeper
from target_detection.virtual_board import VirtualBoard

capture = cv2.VideoCapture(0)
target_tracker = TargetTracker()
board = VirtualBoard()
balls = NovelBallTracker(virtual=board, gated=True)
keeper = ScoreKeeper()

balls.arm()  # 発射の前に呼ぶ
while True:
    ok, frame = capture.read()
    if not ok:
        break
    target = target_tracker.update(frame)
    for ball in balls.update(frame, target, time.perf_counter()):
        event = keeper.add(ball, target, time.perf_counter())
        if event is not None:
            board.add(event, target, ball.radius)
            print(event.score, event.total)  # このボールの点数と合計
    if balls.status == 'cancelled':
        balls.arm()  # 人や手が入って取り消された．検出し直す
```
`balls.status` の値:

| 値 | 意味 |
|---|---|
| `idle` | 検出していない(`arm()` を待っている) |
| `initializing` | 背景を記録している |
| `tracking` | ボールを探している |
| `cancelled` | 人や手が入って取り消した(`arm()` を呼び直す) |
| `no_target` | 的が見つからない，または人や手が前にいる |
| `unaligned` | 背景と重ね合わせられない |

- `balls.armed` が `False` に戻ったら，ボールを1つ数え終わった(または取り消された)．
- 検出中に，ロボットや人がカメラと的の間に 0.3 秒以上入ると，その検出は取り消される(`status` が `cancelled`)．ロボットが的の前を通るときは，通り終わってから `arm()` を呼ぶか，取り消されたら `arm()` を呼び直す．
- 得点を 0 に戻すときは `keeper.reset()` と `balls.reset_scores(frame, target)`．
- 画面の表示は要らない．アプリの全体の流れは `game.py` を見る．

### まだできること
今の検出は，カメラと的が動かず，的がしっかり写っている前提で強くしている．次は必要になったら入れる(上ほど手軽)．
1. 確定に要る回数を速さに合わせる:今は「0.6 秒続けて 8 回以上見える」で確定するので，遅い PC ほど確定が遅れる．
   0.6 秒の間に調べた回数で決めれば遅い PC でも約 0.6 秒で確定するが，見る回数が減るぶん間違えやすくなる．fps が足りないときに入れる．
2. 露出・ホワイトバランスを固定する:明るさの変化に強くなる．カメラによって効き方が違うので，本番のカメラで試してから入れる．
   (ピントは，自動を切るとレンズが決まった位置へ動くカメラがあったので，固定せずに落ち着くまで待っている．)
3. 解析する画像を小さくする(`NovelBallTracker(analysis_max_side=...)`，今は 640):速くなるが，遠くのボールを見逃しやすくなる．遅い PC のときだけ使う．
4. まだ調べていない弱点:中心のボールのすぐ隣で確定が遅れること，模様のない同じ色のボール，本番の照明での影の扱い．

検出中ずっと的が隠れている場面や，照明が大きく変わる場面は，学習を使わない今の方法では大きく良くする余地が少ない．

## 付着ボールの認識・累積得点（追加機能）

`--balls` を付けると、学習済みモデル不要の画像処理で新しく付着した球を認識し、日本語の得点パネルを表示します。開始時に映っている球は背景に含め、再加算しません。

的が見つかり，映像の解像度が `calibration/camera.json` と同じなら，左下に的の中心までの距離(cm)とカメラの位置・向きを表示する．D を押す前も表示し，的を見失ったら消す．`--no-pose` で無効にでき，`--print` でも距離を出す．

```powershell
$env:PYTHONPATH = "src"
python -m target_detection.camera --balls --continuous --source "..\的にボール当ててる動画.mp4" --initial-score 20 --realtime
```

「得点リセット」ボタンまたはRキーで得点・履歴を0にし、映っている球の再加算を防ぎます。動画終了後は最終画面を保持します。Q / Escで終了します。

新しいボールは，検出を始めた間だけ探す(ロボットが「的を検出→狙う→検出を始める→発射→ボールを検出」と進むため)．
「ボール検出」ボタンか D キー(ロボットからは `NovelBallTracker.arm()`)で始めると，約 0.6 秒で背景を記録し，「発射してください」と出す．
新しいボールを1つ確定するまで待つ(外れたときは，次に検出を始めると背景を記録し直してやり直す)．待つ秒数に上限を付けるときは `--detect-seconds`．背景にボールが入らないよう，検出は発射の前に始める．
検出中に人や手が入る・的が見えない状態が 0.3 秒続くと，その検出を取り消し，「人や手が入ったので D を押し直してください」と出す(その間に付いたボールは数えない)．
ピントは自動のままにし，背景を記録している間に的の写りのくっきり具合が 10% を超えて変わったら(ピントが合い直している途中)，落ち着くまで記録をやり直す．1回の検出では，同時に確定しても最もボールらしい1つだけを数える．
一度見つけた球は，丸い形の候補が途切れても，同じ場所に背景との差が残り，画像が安定していれば確認を続ける．
検出していない間はカメラが動いても数えず，数えたボールは仮想の的から今の的の位置に描く．いつも探すときは `--continuous`(動画で測るときなど)．

点を付けたボールは，仮想の的(`virtual_board.VirtualBoard`)に，正面から見た的の上の位置(外縁を 1 とした半径と，真上の白線から時計回りの角度)でためる．
真上の白線は，区画 0 が始まる白線(点数の並びは 180° ごとに同じなので2本ある)のうち，画像の上を向いているもの．
画面の右上に正面図を出す(最新のボールは橙で，何投目かを書く)．得点リセットで一緒に消える．ファイルには残さない．
的やカメラが動いたり，的が画面の外に出て別の所に戻ったりして，位置合わせの失敗が 0.5 秒続いたら，今の位置で背景を記録し直す(約 0.6 秒)．
仮想の的のボールを今の画像に戻して，数えたボールとして引き継ぐので，重複して数えない．
前の背景を仮想の的の座標を通して今の見え方に直して比べ，見えていない間に増えたボールの大きさの丸いものは，そのときに付いたボールとして数える．
斜めから見た的では，ボールも同じようにつぶれて写るので，的の外形の楕円を円に直してからボールの形を判断する(横長の 1 つのボールを 2 つに分けない)．
数えたボールの半径の中央値の半分より小さい変化は，ボールとみなさない．
画面の上に，的が見つかったか(`TARGET` / `NO TARGET`)の帯と，検出した的の線を描く．
得点リセットのあとは，起動したときと同じように約 0.6 秒で背景を記録し直す(的の前で何かが動いたら記録をやり直す)．
背景にあったボールを外した跡は数えない(変わった所の中の色が周りの色で説明できるかを，背景と今の画像で比べる．球は区画と同じ色でも陰があるので説明できない)．
ボールを確定したら，つながった変化の塊ごと背景に取り込み，同じ色のボールの残りの部分を別のボールとして数えない．
頭や手は的の外から入ってくるので，的の外にも大きな変化がつながっている所はボールとして数えない．止まったら背景に取り込み，どいたあとの跡も数えない．
カメラは動く前提なので，ボールの検出で思わぬエラーが出ても止まらない．エラーを出して，今の位置で背景を記録し直す(数えたボールは仮想の的から引き継ぐ)．

[起動方法・保存・認識手法・ノートPCでの速度確認・対応範囲](docs/ball-scoring.md)を参照してください。既存の的認識と区画判定は変更していません。
