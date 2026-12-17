"""Japanese score panel and lightweight ball overlays."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .draw import draw_virtual_board


class Scoreboard:
    DETECT_RECT = (1300, 668, 1455, 712)
    RESET_RECT = (1465, 668, 1620, 712)
    BOARD_VIEW_SIZE = 240

    def __init__(self, font=None):
        choices = [font] if font else [
            'C:/Windows/Fonts/YuGothM.ttc', 'C:/Windows/Fonts/meiryo.ttc',
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
            '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
            '/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc']
        self.font_path = next((str(p) for p in choices if p and Path(p).is_file()), None)
        if self.font_path is None:
            raise ValueError('日本語フォントがありません。--font で日本語対応TTF/TTC/OTFを指定してください')
        self.fonts = {size: ImageFont.truetype(self.font_path, size) for size in (16, 20, 24, 32, 64, 80)}
        self._key = None
        self._panel = None
        self._board_key = None
        self._board_view = None
        self._reset_requested = False
        self._detect_requested = False

    def on_mouse(self, event, x, y, flags=None, userdata=None):
        if event != cv2.EVENT_LBUTTONUP:
            return
        x0, y0, x1, y1 = self.RESET_RECT
        if x0 <= x <= x1 and y0 <= y <= y1:
            self._reset_requested = True
        x0, y0, x1, y1 = self.DETECT_RECT
        if x0 <= x <= x1 and y0 <= y <= y1:
            self._detect_requested = True

    def consume_reset(self):
        requested = self._reset_requested
        self._reset_requested = False
        return requested

    def consume_detect(self):
        requested = self._detect_requested
        self._detect_requested = False
        return requested

    def _make_panel(self, keeper, status, pending, armed=False):
        image = Image.new('RGB', (360, 720), '#101b2d')
        d = ImageDraw.Draw(image)

        def text(x, y, value, size=20, color='#e7edf5'):
            d.text((x, y), str(value), font=self.fonts[size], fill=color)

        text(28, 22, 'ダーツ スコア', 24)
        text(28, 60, f'プレー {keeper.session}  /  確定 {len(keeper.events)}投', 16, '#a9b8ca')
        text(28, 82, f'開始時の得点 {keeper.initial_score} 点  /  Q: 終了', 16, '#a9b8ca')
        d.rounded_rectangle((20, 104, 340, 263), radius=16, fill='#1b3048')
        text(40, 116, '今回の得点', 20, '#a9b8ca')
        text(38, 145, f'+{keeper.events[-1].score}' if keeper.events else '+0', 64, '#65e0bd')
        text(276, 206, '点', 20)
        d.rounded_rectangle((20, 282, 340, 467), radius=16, fill='#203f52')
        text(40, 296, '累積得点', 20, '#bcd7de')
        text(34, 325, keeper.total, 80)
        text(276, 409, '点', 20)
        text(28, 488, '投ごとの記録', 20)
        for row, event in enumerate(keeper.events[-4:]):
            y = 524 + row * 31
            text(28, y, f'{event.throw}投目', 16, '#a9b8ca')
            text(109, y, f'+{event.score}', 20, '#65e0bd')
            text(222, y, f'計 {event.total}', 20)
        message = {'no_target': '的を確認できません', 'unaligned': '位置合わせを確認中',
                   'waiting': '的を探しています', 'finished': '動画終了：リセット / Qで終了',
                   'idle': 'D で検出を始める（発射の前に）',
                   'cancelled': '人や手が入ったので D を押し直してください'}.get(status,
                    '付着を確認中' if pending else '発射してください' if armed else '次のボールを待っています')
        if status == 'initializing':
            message = '背景を記録中（的の前を空けてください）'
        elif status == 'relocating':
            message = '的が動いたので背景を記録し直し中'
        text(28, 645, message, 16, '#f2c76d' if pending or status != 'tracking' else '#65e0bd')
        for (x0, y0, x1, y1), label in ((self.DETECT_RECT, 'ボール検出 [D]'), (self.RESET_RECT, '得点リセット [R]')):
            d.rounded_rectangle((x0 - 1280, y0, x1 - 1280, y1), radius=10, fill='#355772', outline='#82a8bc')
            text(x0 - 1280 + 10, 678, label, 16)
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

    def draw(self, frame, tracker, keeper, board=None):
        # A standard 1280x720 video area plus a separate, unobscured score panel.
        scale = min(1280 / frame.shape[1], 720 / frame.shape[0])
        width, height = round(frame.shape[1] * scale), round(frame.shape[0] * scale)
        view = np.zeros((720, 1280, 3), np.uint8)
        left, top = (1280 - width) // 2, (720 - height) // 2
        view[top:top + height, left:left + width] = cv2.resize(frame, (width, height))
        scores = {e.ball_id: e for e in keeper.events}
        if tracker.status in ('tracking', 'finished', 'idle', 'cancelled'):
            visible_pending = [b for b in tracker.pending if tracker.timestamp - b.first_seen >= 0.2]
            for ball, confirmed in [(b, False) for b in visible_pending] + [(b, True) for b in tracker.confirmed]:
                center = tuple(np.rint(np.array(ball.center) * scale + [left, top]).astype(int))
                radius = max(5, round(ball.radius * scale) + 3)
                color = (189, 224, 101) if confirmed else (109, 199, 242)
                cv2.circle(view, center, radius, color, 2, cv2.LINE_AA)
                event = scores.get(ball.ball_id)
                label = f'#{event.throw} +{event.score}' if event else ('SAVED' if confirmed else 'CHECK')
                label_x = min(max(4, center[0] + radius + 5), 1150)
                label_y = max(30, center[1] - radius - 3)
                cv2.putText(view, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (12, 21, 32), 4, cv2.LINE_AA)
                cv2.putText(view, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, color, 2, cv2.LINE_AA)
        if board is not None:
            # Front view of the virtual target in the top-right corner of the video area.
            board_key = tuple(h.ball_id for h in board.hits)
            if board_key != self._board_key:
                self._board_view = draw_virtual_board(board.hits, self.BOARD_VIEW_SIZE)
                self._board_key = board_key
            size = self.BOARD_VIEW_SIZE
            x0, y0 = 1280 - size - 12, 60  # below the TARGET / NO TARGET band
            view[y0:y0 + size, x0:x0 + size] = self._board_view
            cv2.rectangle(view, (x0, y0), (x0 + size - 1, y0 + size - 1), (130, 168, 188), 1)
            cv2.putText(view, 'FRONT VIEW', (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (200, 200, 200), 1, cv2.LINE_AA)
        armed = bool(getattr(tracker, 'armed', False))
        key = (keeper.session, keeper.total, len(keeper.events), tracker.status, bool(tracker.pending), armed)
        if key != self._key:
            self._panel = self._make_panel(keeper, tracker.status, bool(tracker.pending), armed)
            self._key = key
        return np.hstack((view, self._panel))
