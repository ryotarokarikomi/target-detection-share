"""Optional scored-ball application; the original camera mode is unchanged."""

import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from .background import NovelBallTracker
from .camera import draw_status
from .draw import draw_pose, draw_target
from .pose import CALIBRATION, estimate_pose, load_camera
from .scoring import EventWriter, ScoreKeeper
from .tracker import TargetTracker
from .virtual_board import VirtualBoard

# D を押して背景を記録したあと，ボールを探している間は，的の検出をこのフレーム数に1回にする．
# 検出中はカメラを動かさない前提で，的の検出が1フレームの処理の大半(約 80ms)を占め，
# 1 秒に 5 フレームほどしか調べられず，ボールの確定(8回見える)に時間がかかっていた
TARGET_EVERY = 5


def run_ball_game(args, open_source, latest_reader):
    cv2.setNumThreads(2)
    if args.confirm_seconds <= 0:
        raise ValueError('--confirm-seconds must be positive')
    is_file = not args.source.isdigit() and '://' not in args.source
    paths = [Path(p).resolve() for p in (args.output, args.events, args.metrics) if p]
    if len(paths) != len(set(paths)) or is_file and Path(args.source).resolve() in paths:
        raise ValueError('入力動画と各出力ファイルは別のパスにしてください')
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)

    capture = writer = event_writer = None
    times = []
    keeper = ScoreKeeper(args.initial_score)
    board = VirtualBoard()  # where scored balls are, on a front view of the target
    # New balls are looked for only while detecting (D key, the button, or tracker.arm() from the robot),
    # unless --continuous.
    tracker = NovelBallTracker(args.confirm_seconds, analysis_max_side=getattr(args, 'ball_max_side', 640),
                               virtual=board, gated=not getattr(args, 'continuous', False),
                               detect_seconds=getattr(args, 'detect_seconds', 0.))
    target_tracker = TargetTracker(args.max_side, smooth=not args.no_smooth)
    frames, found = 0, 0
    held = None  # 最後に的の検出をしたときの結果
    fps = 0.
    last_seen = 0.  # when the target was last found, to show how long it has been missing
    started = time.perf_counter()
    try:
        camera = load_camera() if not getattr(args, 'no_pose', False) and CALIBRATION.exists() else None
        # The original V4L2-only camera opener remains untouched. This added
        # mode also supports Windows cameras using the native backend.
        if sys.platform == 'win32' and args.source.isdigit():
            capture = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            if not capture.isOpened():
                raise ValueError(f'開けません: {args.source}')
        else:
            capture = open_source(args.source, args.width, args.height)
        rate = (capture.get(cv2.CAP_PROP_FPS) if is_file else 0) or 30
        raw_capture, focus_locked = capture, is_file
        if not is_file:
            raw_capture.set(cv2.CAP_PROP_AUTOFOCUS, 1)  # 前に固定したピントはカメラに残るので，いったん自動に戻す
        if not is_file:
            capture = latest_reader(capture)
        if args.events:
            event_writer = EventWriter(args.events)
        panel = None
        if not args.no_window or args.output:
            from .scoreboard import Scoreboard
            panel = Scoreboard(args.font)
        window = 'Darts - Ball Scoring'
        if not args.no_window:
            # Keep the score panel/button inside a typical laptop display.
            # HighGUI maps mouse positions back into the displayed image.
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1280, 562)
            cv2.setMouseCallback(window, panel.on_mouse)
        started = time.perf_counter()
        final_frame = None
        final_view = None
        playback_elapsed = 0.
        while True:
            frame_started = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                playback_elapsed = time.perf_counter() - started
                # End-of-file is an interactive still image, never new evidence
                # of attachment. Recording/metrics contain decoded frames only.
                if is_file and not args.no_window and final_frame is not None:
                    tracker.status = 'finished'
                    cv2.imshow(window, panel.draw(final_view, tracker, keeper, board))
                while is_file and not args.no_window and final_frame is not None:
                    key = cv2.waitKey(30) & 0xff
                    if key in (ord('q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if key in (ord('r'), ord('R')) or panel.consume_reset():
                        tracker.reset_scores(final_frame, target)
                        keeper.reset()
                        board.clear()
                        cv2.imshow(window, panel.draw(final_view, tracker, keeper, board))
                break
            final_frame = frame
            timestamp = frames / rate if is_file else time.perf_counter() - started
            # 最初に検出を始めたとき(D・ボタン・ロボットの arm())に，自動ピントを切って，そのときの位置で止める．
            # 検出を始めるときは的がしっかり写っている前提なので，それまでに的に合っている．人が入るとピントが合い直し，
            # ぼやけた画面を背景にしたあとピントが合うと，的の数字や線をボールとして3つ数えた．
            # 起動して3秒で止める案は，まだぼやけているうちに止まった
            if not focus_locked and tracker.armed:
                focus_locked = True
                if raw_capture.set(cv2.CAP_PROP_AUTOFOCUS, 0):
                    print('ピントを固定した', flush=True)
                else:
                    print('このカメラではピントを固定できない', file=sys.stderr)
            t0 = time.perf_counter()
            if args.no_track:
                target_tracker.last = None
            try:
                if tracker.armed and tracker.status == 'tracking' and held is not None and frames % TARGET_EVERY:
                    target = held  # 検出中は前の的を使う(人が入って重ね合わせられなければ毎フレームに戻る)
                else:
                    target = held = target_tracker.update(frame)
            except cv2.error as error:
                print(f'{frames + 1}: 的検出エラー: {error}', file=sys.stderr)
                target = target_tracker.last = held = None
            if camera is not None and len(camera) == 3:
                if tuple(frame.shape[1::-1]) != camera[2]:
                    print(f'映像の大きさ {frame.shape[1]}×{frame.shape[0]} がカメラの内部パラメータ'
                          f'({camera[2][0]}×{camera[2][1]})と違うので，カメラの位置は求めない', file=sys.stderr)
                    camera = None
                else:
                    camera = camera[:2]
            pose = None
            if camera is not None and target is not None:
                try:
                    pose = estimate_pose(target, *camera)
                except cv2.error as error:
                    print(f'{frames + 1}: 距離推定エラー: {error}', file=sys.stderr)
            try:
                new_balls = tracker.update(frame, target, timestamp)
            except Exception as error:  # the camera moves; one error must not stop the game
                print(f'{frames + 1}: ボール検出エラー: {type(error).__name__}: {error}', file=sys.stderr)
                tracker.recover(frame, target, timestamp)
                new_balls = []
            if tracker.occluded:  # 人や手が的の前にいる間は，前の版と同じく的なしとして出す
                target = pose = None
            for ball in new_balls:
                event = keeper.add(ball, target, timestamp)
                if event is not None:
                    board.add(event, target, ball.radius)
                    if event_writer:
                        event_writer.write(event)
                    print(f'{event.timestamp:.2f}s  {event.throw}投目: +{event.score}点  合計 {event.total}点', flush=True)
            process_ms = (time.perf_counter() - t0) * 1000
            fps = .9 * fps + 100 / max(process_ms, 1e-3) if frames else 1000 / max(process_ms, 1e-3)
            frames += 1
            found += target is not None
            if target is not None:
                last_seen = timestamp
            if args.print:
                distance = f' 距離 {pose.distance:.1f}cm' if pose is not None else ''
                print(f'{frames}: {tracker.status} 確定 {len(keeper.events)}球 合計 {keeper.total}点{distance}')
            render_started = time.perf_counter()
            key = -1
            if panel is not None:
                # Same as the plain camera mode: the target lines and the TARGET / NO TARGET band.
                view = draw_target(frame, target) if target is not None else frame.copy()
                if pose is not None:
                    draw_pose(view, pose, *camera)
                draw_status(view, 'found' if target is not None else 'none', fps, timestamp - last_seen)
                final_view = view
                shown = panel.draw(view, tracker, keeper, board)
                if args.output:
                    if writer is None:
                        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'mp4v'),
                                                 rate, shown.shape[1::-1])
                        if not writer.isOpened():
                            raise ValueError(f'動画を書き込めません: {args.output}')
                    writer.write(shown)
                if not args.no_window:
                    cv2.imshow(window, shown)
                    key = cv2.waitKey(1) & 0xff
            render_ms = (time.perf_counter() - render_started) * 1000
            work_ms = (time.perf_counter() - frame_started) * 1000
            times.append({'frame': frames - 1, 'timestamp': timestamp,
                          'processing_ms': process_ms, 'render_ms': render_ms, 'work_ms': work_ms,
                          'target_found': target is not None, 'status': tracker.status,
                          'total': keeper.total})
            if key in (ord('q'), 27):
                break
            if key in (ord('d'), ord('D')) or panel is not None and panel.consume_detect():
                tracker.arm()
            if key in (ord('r'), ord('R')) or panel is not None and panel.consume_reset():
                tracker.reset_scores(frame, target)
                keeper.reset()
                board.clear()
            if not args.no_window and cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if args.realtime and is_file:
                delay = frames / rate - (time.perf_counter() - started)
                if delay > 0:
                    time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if event_writer is not None:
            event_writer.close()
        if not args.no_window:
            cv2.destroyAllWindows()
    elapsed = playback_elapsed or time.perf_counter() - started
    if frames:
        work = [t['work_ms'] for t in times]
        summary = {'frames': frames, 'source_fps': rate, 'elapsed_seconds': elapsed,
                   'target_max_side': args.max_side, 'ball_max_side': getattr(args, 'ball_max_side', 640),
                   'confirm_seconds': args.confirm_seconds, 'initial_score': args.initial_score,
                   'wall_fps': frames / elapsed, 'processing_capacity_fps': 1000 / np.mean(work),
                   'mean_work_ms': float(np.mean(work)), 'p95_work_ms': float(np.percentile(work, 95)),
                   'max_work_ms': float(np.max(work)), 'target_found_frames': found,
                   'throws': len(keeper.events), 'total': keeper.total,
                   'realtime_pacing': args.realtime}
        print(f'{frames} フレーム / {frames / elapsed:.1f} fps / {len(keeper.events)}投 / 合計 {keeper.total}点')
        if args.metrics:
            Path(args.metrics).write_text(json.dumps({'summary': summary, 'frames': times},
                                                    ensure_ascii=False, indent=2), encoding='utf-8')
