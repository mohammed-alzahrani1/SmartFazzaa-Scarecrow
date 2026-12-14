"""اختبار سريع للكاميرا: يجرّب الأرقام 0 و1 و2 ويطبع أبعاد أول إطار يقرأه."""
import sys

import cv2

working = None
for index in (0, 1, 2):
    cap = cv2.VideoCapture(index)
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    cap.release()
    if ok:
        h, w = frame.shape[:2]
        print(f"الكاميرا {index} تعمل. أبعاد الإطار: {w}x{h}")
        working = index
        break
    print(f"الكاميرا {index} لم تعمل.")

if working is None:
    print("لم تعمل أي كاميرا (0 و1 و2).")
    sys.exit(1)

print(f"WORKING_INDEX={working}")
