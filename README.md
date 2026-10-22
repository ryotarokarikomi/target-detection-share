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
- 映像が 1280×720 なら，左下に的に対するカメラの位置と向きも出す(`--no-pose` で切る)．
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

## 速さ
1280×720 のカメラで，検出だけなら約 20 fps(1枚約 40ms)．長い辺が 800px より大きい画像は縮小して処理する．

## 気を付けること
- 的全体が，余裕を持って画面に入るように置く．
- カメラを立ち上げた直後の約3秒は，ピントが合わずぼやけて見つからないことがある．
- 中心にボールが集まって中心の円が隠れても，白線から中心を求めるのでずれにくい．

## 付着ボールの認識・累積得点（追加機能）

既存の的認識・追跡・得点区画のアルゴリズムはそのまま利用する．
`--balls` を付けたときだけ，ボールの付着確認と日本語の得点画面を追加する．
学習済みモデルや空の的の参照画像は不要．依存ライブラリに Pillow を追加している．

### Windows / PowerShell で動画を再生

リポジトリ直下で実行する．入力動画はリポジトリの外に置く．

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m target_detection.camera --balls --source "..\的にボール当ててる動画.mp4" --realtime
```

画面右に「今回の得点」「累積得点」「確定投数」「投ごとの記録」を表示する．
球の輪郭は確認中が黄，確定済みが緑．Q / Esc で終了する．
新しいプレーの前に的のボールを取り除き，R で得点と認識状態をリセットする．
R は動画を巻き戻す操作ではない．同じ動画を最初から評価するにはアプリを起動し直す．

### 結果と計測値を保存

```powershell
python -m target_detection.camera --balls --source "..\的にボール当ててる動画.mp4" --no-window --output "..\結果.mp4" --events "..\得点.csv" --metrics "..\処理時間.json"
```

- `--realtime`: 動画の元のフレームレートに合わせて待つ．指定しなければ可能な速度で全フレームを処理する．処理が遅い場合も動画のフレームは飛ばさない．
- `--events`: UTF-8 BOM付きCSV．`session, throw, ball_id, timestamp, x, y, score, total` を記録する．時刻は動画開始からの秒，座標は元画像の画素座標．リセット前のプレーもCSVには残る．
- `--metrics`: 全フレームの処理・描画保存・デコード込み所要時間と平均・95パーセンタイル・最大値をJSONに保存する．`--realtime` の待ち時間は `work_ms` に含めず，`wall_fps` には含める．
- `--confirm-seconds`: 付着確認の最短時間（既定0.6秒）．検出が途切れたり球が動いたりすると確定は遅くなる．
- `--font`: 日本語対応TTF/TTC/OTF．Windowsでは游ゴシック／メイリオ，LinuxではNoto CJKを自動探索する．
- 動画・CSV・JSONの出力先を入力動画と同じパスにはできない．出力ファイルが存在する場合は上書きする．

実カメラは `--source 0` などで指定する．追加モードはWindowsではDirectShowを利用する．
Linuxでは従来のV4L2入力を利用する．実カメラでの精度は別途確認が必要．
`--balls` ではカメラ姿勢の表示は行わない．従来の実行例は `--balls` を付けずそのまま利用できる．

### 付着の判定方法

1. 元画像の的周辺から円候補を検出する．球の内部と周囲の明るさ・色差を調べ，数字の白い輪郭だけを球としない．
2. 初めて検出した的を基準に映像を位置合わせする．初期画像との差分から新しく増えた物体の証拠を得る．数字や白線の細い位置ずれは除去する．
3. 的に対する位置と大きさが約0.6秒安定した候補を付着球として確定する．8回以上の観測も必要．短時間の通過・跳ね返りは加算しない．的や位置合わせを見失った間は確認を中断する．
4. ならした球の中心を既存の `Target.region_at` に渡して採点する．同じ球のIDや，確定した球と重なる候補は再加算しない．確定後に隠れても得点は減らない．

開始時に球が写っていても合計は0から始まり，付着確認後に加算する．
的の認識と画面更新は各フレームで行い，追加の円検出と画像の位置合わせは最短75ms間隔で実行する．
約25fpsの動画では2フレームに1回の追加分析になり，処理負荷を抑える．確認時間は動画内の秒数で判定する．
採点は画像上の球中心を使い，白線上の特別ルールや接触位置の3次元補正は追加していない．
単眼映像の位置安定を付着の代理条件にしており，物理的な接着そのものを測定しているわけではない．
球の重なり，強い遮蔽，大きなカメラ移動，別の照明・球サイズ・的での精度は未検証．

### 追加APIとテスト

- `balls.detect_balls(frame, target)`: 円候補（元画像の中心・半径・外観特徴）．付着判定や採点はしない．
- `attachment.BallTracker.update(frame, target, timestamp)`: 新しく付着確定した `AttachedBall` のリスト．`confirmed` と `pending` で表示用の現在位置を取得できる．
- `attachment.AttachmentTracker`: 画像処理と独立した位置安定・ID管理．
- `scoring.ScoreKeeper.add(ball, target, timestamp)`: 1球1回だけ `ScoreEvent` を生成して加算する．

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

既存の採点，短時間の候補，移動球，検出中断，二重加算，リセットを検証する．
指定の336フレームの動画では単発20・10・80・60点，累積20・30・110・170点を確認した．
この動画の時刻・位置・正解得点は認識処理に埋め込んでいない．動画と実験資料はリポジトリに含めない．
