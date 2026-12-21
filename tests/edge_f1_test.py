import sys
import numpy as np
sys.path.insert(0, r'G:\NUST Projects\ML')
import evaluate_runs as ev
from PIL import Image, ImageDraw

base = Image.new('L', (128, 128), 255)
d = ImageDraw.Draw(base); d.line([(10, 20), (110, 20)], fill=0, width=1)
off1 = Image.new('L', (128, 128), 255)
d2 = ImageDraw.Draw(off1); d2.line([(11, 21), (111, 21)], fill=0, width=1)
far = Image.new('L', (128, 128), 255)
d3 = ImageDraw.Draw(far); d3.line([(10, 60), (110, 60)], fill=0, width=1)

e = ev.canny_map(base)
print('F1 shifted-by-1, tol=2 (expect 1.0):', round(ev.edge_f1(base.convert('RGB'), ev.canny_map(off1), tol=2), 3))
print('F1 identical, tol=2 (expect 1.0):', round(ev.edge_f1(base.convert('RGB'), e, tol=2), 3))
print('F1 shifted-by-1, tol=0 (expect ~0):', round(ev.edge_f1(base.convert('RGB'), ev.canny_map(off1), tol=0), 3))
print('F1 far apart, tol=2 (expect 0):', round(ev.edge_f1(base.convert('RGB'), ev.canny_map(far), tol=2), 3))
