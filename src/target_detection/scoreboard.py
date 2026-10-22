"""Japanese score panel and lightweight ball overlays."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class Scoreboard:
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

    def _make_panel(self, keeper, status, pending):
        image = Image.new('RGB', (360, 720), '#101b2d')
        d = ImageDraw.Draw(image)

        def text(x, y, value, size=20, color='#e7edf5'):
            d.text((x, y), str(value), font=self.fonts[size], fill=color)

        text(28, 22, 'ダーツ スコア', 24)
        text(28, 60, f'プレー {keeper.session}  /  確定 {len(keeper.events)}投', 16, '#a9b8ca')
        d.rounded_rectangle((20, 104, 340, 263), radius=16, fill='#1b3048')
        text(40, 116, '今回の得点', 20, '#a9b8ca')
        text(38, 145, f'+{keeper.events[-1].score}' if keeper.events else '--', 64, '#65e0bd')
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
                   'waiting': '的を探しています'}.get(status,
                    '付着を確認中' if pending else '次のボールを待っています')
        text(28, 657, message, 16, '#f2c76d' if pending or status != 'tracking' else '#65e0bd')
        text(28, 687, 'R: 新しいプレー   Q / Esc: 終了', 16, '#a9b8ca')
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

    def draw(self, frame, tracker, keeper):
        # A standard 1280x720 video area plus a separate, unobscured score panel.
        scale = min(1280 / frame.shape[1], 720 / frame.shape[0])
        width, height = round(frame.shape[1] * scale), round(frame.shape[0] * scale)
        view = np.zeros((720, 1280, 3), np.uint8)
        left, top = (1280 - width) // 2, (720 - height) // 2
        view[top:top + height, left:left + width] = cv2.resize(frame, (width, height))
        scores = {e.ball_id: e for e in keeper.events}
        if tracker.status == 'tracking':
            visible_pending = [b for b in tracker.pending if tracker.timestamp - b.first_seen >= 0.2]
            for ball, confirmed in [(b, False) for b in visible_pending] + [(b, True) for b in tracker.confirmed]:
                center = tuple(np.rint(np.array(ball.center) * scale + [left, top]).astype(int))
                radius = max(5, round(ball.radius * scale) + 3)
                color = (189, 224, 101) if confirmed else (109, 199, 242)
                cv2.circle(view, center, radius, color, 2, cv2.LINE_AA)
                event = scores.get(ball.ball_id)
                label = f'#{event.throw} +{event.score}' if event else 'CHECK'
                label_x = min(max(4, center[0] + radius + 5), 1150)
                label_y = max(30, center[1] - radius - 3)
                cv2.putText(view, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (12, 21, 32), 4, cv2.LINE_AA)
                cv2.putText(view, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, color, 2, cv2.LINE_AA)
        key = (keeper.session, len(keeper.events), tracker.status, bool(tracker.pending))
        if key != self._key:
            self._panel = self._make_panel(keeper, tracker.status, bool(tracker.pending))
            self._key = key
        return np.hstack((view, self._panel))
