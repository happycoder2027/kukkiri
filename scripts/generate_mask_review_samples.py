"""Generate two SFW geometric clips and exact editable mask projects."""
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from kukkiri.mask_review import add_region, inspect_source, save, set_keyframe, load, region_at
from kukkiri.tools import tool


def encode(path, frames):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen([tool('ffmpeg'), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                          '-s', f'{w}x{h}', '-r', '8', '-i', '-', '-an', '-c:v', 'libx264',
                          '-pix_fmt', 'yuv420p', str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError('Sample encoding failed')


def rect(box):
    x, y, x1, y1 = box
    return [[x / 320, y / 192], [x1 / 320, y / 192], [x1 / 320, y1 / 192], [x / 320, y1 / 192]]


def main():
    dest = Path(__file__).resolve().parents[1] / 'test-videos'
    dest.mkdir(exist_ok=True)
    for case in (1, 2):
        clean, pixelated, boxes_by_frame = [], [], []
        for fi in range(24):
            yy, xx = np.indices((192, 320))
            f = np.stack([(xx + fi * 2) % 256, (yy * 2) % 256, (xx // 2 + yy) % 256], -1).astype(np.uint8)
            if case == 2 and fi >= 12:
                f = 255 - f
            x = 24 + fi * 5 if case == 1 else (40 + fi * 3 if fi < 12 else 160 - (fi - 12) * 4)
            box = (x, 65, x + 64, 121)
            cv2.rectangle(f, (x, 65), (x + 64, 121), (40, 160, 240), -1)
            cv2.circle(f, (x + 32, 93), 23, (250, 50, 40), -1)
            cv2.line(f, (x + 10, 80), (x + 54, 108), (255, 255, 255), 3)
            cv2.putText(f, 'SFW SHAPES - MASK REVIEW', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
            out = f.copy()
            x0, y0, x1, y1 = box
            tiny = cv2.resize(out[y0:y1, x0:x1], (6, 5), interpolation=cv2.INTER_AREA)
            out[y0:y1, x0:x1] = cv2.resize(tiny, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
            clean.append(f)
            pixelated.append(out)
            boxes_by_frame.append(box)
        src = dest / f'shapes-{case}-pixelated.mp4'
        encode(dest / f'shapes-{case}-clean.mp4', clean)
        encode(src, pixelated)
        project = inspect_source(src)
        spans = [(0, 23)] if case == 1 else [(0, 11), (12, 23)]
        project['cuts'] = [] if case == 1 else [12]
        for a, b in spans:
            region = add_region(project, a, rect(boxes_by_frame[a]), a, b)
            set_keyframe(region, b, rect(boxes_by_frame[b]))
        save(project, dest / f'shapes-{case}-ground-truth.masks.json')
        print(src, flush=True)


def overlays():
    dest = Path(__file__).resolve().parents[1] / 'test-videos'
    for case in (1, 2):
        src = dest / f'shapes-{case}-pixelated.mp4'
        project = load(dest / f'shapes-{case}-detected.masks.json', src)
        cap, output, fi = cv2.VideoCapture(str(src)), [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            for region in project['regions']:
                detection = region_at(region, fi, frame.shape[:2])
                if detection is None:
                    continue
                color = (60, 220, 60) if region['enabled'] else (60, 60, 240)
                if detection.mask is not None:
                    mask = cv2.resize(detection.mask.astype(np.uint8), (320, 192), interpolation=cv2.INTER_NEAREST).astype(bool)
                    frame[mask] = (frame[mask] * .6 + np.array(color) * .4).astype(np.uint8)
                x0, y0, x1, y1 = detection.box
                cv2.rectangle(frame, (x0, y0), (x1, y1), color, 1)
                cv2.putText(frame, region['label'], (x0, max(35, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
            output.append(frame)
            fi += 1
        cap.release()
        path = dest / f'shapes-{case}-detection-overlay.mp4'
        encode(path, output)
        print(path, flush=True)


if __name__ == '__main__':
    overlays() if '--overlays' in sys.argv else main()
