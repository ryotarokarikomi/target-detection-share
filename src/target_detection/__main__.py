"""画像から的を検出し，結果を表示・保存する．

例) python -m target_detection data/sample.png -o results/sample.png
"""

import argparse
import sys

import cv2

from .detector import detect_target
from .draw import draw_target


def main():
    parser = argparse.ArgumentParser(description="画像から的あての的を検出する")
    parser.add_argument("image", help="入力画像のパス")
    parser.add_argument("-o", "--output", help="検出結果を描いた画像の保存先")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        sys.exit(f"画像を読み込めません: {args.image}")

    target = detect_target(image)
    if target is None:
        sys.exit("的が見つかりませんでした")

    cx, cy = target.center
    print(f"中心: ({cx:.1f}, {cy:.1f})")
    print(f"外接矩形 (x, y, 幅, 高さ): {target.bounding_box()}")
    print("白線の角度(度): " + ", ".join(f"{a:.1f}" for a in target.line_angles))

    if args.output:
        cv2.imwrite(args.output, draw_target(image, target))
        print(f"保存しました: {args.output}")


if __name__ == "__main__":
    main()
