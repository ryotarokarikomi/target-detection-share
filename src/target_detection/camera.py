"""カメラや動画から，リアルタイムで的を検出する．

例) python -m target_detection.camera              # カメラ 0 番
    python -m target_detection.camera --source video.mp4 --output results/video.mp4
    python -m target_detection.camera --no-window --print   # 画面を出さず，結果を表示する

ウィンドウでは q か Esc で終わる．画面の上の帯で，的が全部ちゃんと写って見つかったか(緑)，
見つからないか(赤．画面を暗くして縁を赤く囲み，見つからない時間を出す)を示す．
カメラの内部パラメータ(calibration/camera.json)を測ったときと同じ解像度なら，的に対するカメラの位置と向きも出す．
的が見つからなくても一部が写っていれば，的の場所を推定し(partial.estimate_partial)，橙の帯 PARTIAL と，
推定した外縁の円・的へ向かう矢印・向きと距離を出す(ロボットを的の全体が写る所へ動かすため)．
"""

import argparse
import sys
import threading
import time

import cv2
import numpy as np

from .detector import MAX_SIDE
from .draw import draw_partial, draw_pose, draw_target
from .partial import estimate_partial
from .pose import CALIBRATION, estimate_pose, load_camera
from .tracker import TargetTracker


def open_source(source, width=None, height=None):
    """数字ならカメラの番号，それ以外は動画のパスや URL として開く．

    カメラは MJPG(圧縮した形式)で開く．usbip で WSL につないだカメラは，圧縮しない形式だと転送が重く遅くなるため．
    """
    if not source.isdigit():
        capture = cv2.VideoCapture(source)
    else:
        capture = cv2.VideoCapture(int(source), cv2.CAP_V4L2)
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not capture.isOpened():
        raise SystemExit(f"開けません: {source}")
    return capture


class LatestFrameReader:
    """別のスレッドでカメラを読み続け，いつも最新のフレームだけを渡す．

    処理がカメラより遅いと，読まずにたまったフレームのぶんだけ映像が遅れていく．
    古いフレームは捨てて，遅れないようにする．
    """

    def __init__(self, capture):
        self.capture = capture
        self.frame = None
        self.ok = True
        self.condition = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.ok:
            ok, frame = self.capture.read()
            with self.condition:
                self.ok, self.frame = ok, frame
                self.condition.notify()

    def read(self):
        with self.condition:
            while self.ok and self.frame is None:
                self.condition.wait()
            frame, self.frame = self.frame, None
            return frame is not None, frame

    def release(self):
        self.ok = False
        self.thread.join(timeout=1)
        self.capture.release()


# 画面の上の帯に出す状態．(文字, 色)．OpenCV の文字は日本語を描けないので英語にする
STATUS = {
    "found": ("TARGET", (60, 170, 40)),  # このフレームで的が見つかった
    "partial": ("PARTIAL", (0, 140, 255)),  # 的の一部しか写っていないが，場所を推定できた
    "none": ("NO TARGET", (40, 40, 220)),  # 的が見つからない
}


def draw_status(image, state, fps, lost_seconds=0.0):
    """画面の上に状態の帯を描く．見つからないときは画面を暗くし，縁を赤く囲む．"""
    h, w = image.shape[:2]
    scale = max(h, w) / 1280
    text, color = STATUS[state]
    if state in ("none", "partial"):
        image[:] = (image * 0.6).astype(np.uint8)
        cv2.rectangle(image, (0, 0), (w - 1, h - 1), color, max(4, int(12 * scale)))
        if lost_seconds > 0:
            text += f"  {lost_seconds:.1f} s"
    bar = int(48 * scale)
    image[:bar] = (0.35 * image[:bar] + 0.65 * np.array(color)).astype(np.uint8)
    font, size, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.1 * scale, max(1, int(2 * scale))
    cv2.putText(image, text, (int(14 * scale), int(36 * scale)), font, size, (255, 255, 255), thick, cv2.LINE_AA)
    label = f"{fps:.1f} fps"
    (tw, _), _ = cv2.getTextSize(label, font, 0.8 * scale, thick)
    cv2.putText(image, label, (w - tw - int(14 * scale), int(34 * scale)), font, 0.8 * scale, (255, 255, 255), thick, cv2.LINE_AA)
    return image


def main():
    parser = argparse.ArgumentParser(description="カメラや動画からリアルタイムで的を検出する")
    parser.add_argument("--source", default="0", help="カメラの番号，または動画のパスや URL(既定: 0)")
    parser.add_argument("--width", type=int, default=1280, help="カメラの横の画素数(既定: 1280)")
    parser.add_argument("--height", type=int, default=720, help="カメラの縦の画素数(既定: 720)")
    parser.add_argument("--max-side", type=int, default=MAX_SIDE, help=f"処理するときの長い辺の上限(既定: {MAX_SIDE})")
    parser.add_argument("--no-track", action="store_true", help="前のフレームの結果を使わず，毎回画像全体から探す")
    parser.add_argument("--no-smooth", action="store_true", help="結果を時間の方向にならさない(フレームごとの結果をそのまま使う)")
    parser.add_argument("--output", help="検出結果を描いた動画の保存先")
    parser.add_argument("--no-window", action="store_true", help="ウィンドウを出さない")
    parser.add_argument("--print", action="store_true", help="フレームごとに中心と外接矩形(とカメラの位置)を表示する")
    parser.add_argument("--no-pose", action="store_true", help="カメラの位置と向きを求めない")
    parser.add_argument("--balls", action="store_true", help="付着したボールを認識して累積得点を表示する")
    parser.add_argument("--realtime", action="store_true", help="--balls 時に動画を元のフレームレートで再生する")
    parser.add_argument("--events", help="--balls の得点イベントCSV保存先")
    parser.add_argument("--metrics", help="--balls の処理時間JSON保存先")
    parser.add_argument("--font", help="得点画面の日本語フォント(TTF/TTC/OTF)")
    parser.add_argument("--confirm-seconds", type=float, default=0.6, help="付着確認の最短秒数(既定: 0.6)")
    parser.add_argument("--initial-score", type=int, default=0, help="--balls の開始時の得点(既定: 0)")
    parser.add_argument("--ball-max-side", type=int, default=640, help="球の背景解析画像の上限。小さくすると軽くなる(既定: 640、最小: 256)")
    parser.add_argument("--continuous", action="store_true",
                        help="--balls 時に，いつも新しいボールを探す(既定は D キーなどで検出を始めた間だけ)")
    parser.add_argument("--detect-seconds", type=float, default=0.0,
                        help="--balls 時に，検出を始めて背景を記録したあと，ボールを待つ秒数．"
                             "0 なら，ボールを見つけるか次に検出を始めるまで待つ(既定: 0)")
    parser.add_argument("--no-partial", action="store_true", help="的が見つからないときに，一部から場所を推定しない")
    args = parser.parse_args()
    if args.balls:
        from .game import run_ball_game
        run_ball_game(args, open_source, LatestFrameReader)
        return
    if (args.realtime or args.events or args.metrics or args.font or args.initial_score or args.ball_max_side != 640
            or args.continuous or args.detect_seconds != 0.0):
        parser.error("--realtime / --events / --metrics / --font / --initial-score / --ball-max-side / --continuous / "
                     "--detect-seconds には --balls が必要です")

    capture = open_source(args.source, args.width, args.height)
    # 動画ファイルはすべてのフレームを順に処理し，カメラや配信は最新のフレームだけを処理する
    is_file = not args.source.isdigit() and "://" not in args.source
    if not is_file:
        capture = LatestFrameReader(capture)
    tracker = TargetTracker(args.max_side, smooth=not args.no_smooth)
    camera = None  # (カメラ行列, ゆがみの係数)．最初のフレームの大きさが測ったときと同じなら使う
    if not args.no_pose and CALIBRATION.exists():
        camera = load_camera()
    writer = None
    frames, found, start = 0, 0, time.perf_counter()
    fps = 0.0
    # 見つからない時間を出すための時計．動画ファイルは処理が追いつかなくても全フレームを処理するので，動画の中の時刻で数える
    rate = (capture.get(cv2.CAP_PROP_FPS) if is_file else 0) or 30
    clock = (lambda: frames / rate) if is_file else time.perf_counter
    last_seen = clock()  # 最後に的が見つかった時刻
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if args.no_track:
                tracker.last = None
            t0 = time.perf_counter()
            try:
                target = tracker.update(frame)
            except cv2.error as error:  # 1フレームのエラーで止めず，見つからなかったものとして続ける
                print(f"{frames + 1}: 検出中のエラー: {error}", file=sys.stderr)
                tracker.last = target = None
            elapsed = time.perf_counter() - t0
            fps = 0.9 * fps + 0.1 / max(elapsed, 1e-6) if frames else 1 / max(elapsed, 1e-6)
            frames += 1
            found += target is not None

            if camera is not None and len(camera) == 3:
                # 内部パラメータは解像度ごとに違うので，違う大きさの映像では求めない
                if tuple(frame.shape[1::-1]) != camera[2]:
                    print(f"映像の大きさ {frame.shape[1]}×{frame.shape[0]} がカメラの内部パラメータ({camera[2][0]}×{camera[2][1]})と違うので，"
                          "カメラの位置は求めない", file=sys.stderr)
                    camera = None
                else:
                    camera = camera[:2]
            pose = estimate_pose(target, *camera) if camera is not None and target is not None else None
            partial = None
            if target is None and not args.no_partial:
                try:
                    partial = estimate_partial(frame, try_whole=False)
                except cv2.error as error:
                    print(f"{frames}: 推定中のエラー: {error}", file=sys.stderr)

            if args.print:
                if target is None and partial is not None:
                    x, y = partial.center
                    text = f"{frames}: 一部だけ({partial.method}) 中心 ({x:.1f}, {y:.1f}) 半径 {partial.radius:.1f} 外縁が見えている割合 {partial.seen:.0%}"
                    if camera is not None:
                        horizontal, vertical = partial.direction(camera[0])
                        text += f" 向き 右 {horizontal:.1f}° 上 {vertical:.1f}° 距離 約 {partial.distance(camera[0]):.0f}cm"
                    print(text)
                elif target is None:
                    print(f"{frames}: 見つからない")
                else:
                    cx, cy = target.center
                    text = f"{frames}: 中心 ({cx:.1f}, {cy:.1f}) 外接矩形 {target.bounding_box()}"
                    if pose is not None:
                        x, y, z = pose.position
                        text += f" カメラ ({x:.1f}, {y:.1f}, {z:.1f})cm 距離 {pose.distance:.1f}cm 左右 {pose.azimuth:.1f}° 上下 {pose.elevation:.1f}°"
                    print(text)

            if args.no_window and not args.output:
                continue
            shown = draw_target(frame, target) if target is not None else frame.copy()
            if pose is not None:
                draw_pose(shown, pose, *camera)
            if target is None:
                state = "none" if partial is None else "partial"
            else:
                last_seen = clock()
                state = "found"
            draw_status(shown, state, fps, clock() - last_seen)
            if partial is not None:
                draw_partial(shown, partial, None if camera is None else camera[0])
            if args.output:
                if writer is None:
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), rate, shown.shape[1::-1])
                writer.write(shown)
            if not args.no_window:
                cv2.imshow("target", shown)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:  # Ctrl+C で止めても，最後のまとめは表示する
        pass
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    total = time.perf_counter() - start
    if frames:
        print(f"{frames} フレーム，的が見つかったのは {found} フレーム，平均 {frames / total:.1f} fps")


if __name__ == "__main__":
    main()
