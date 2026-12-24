"""Minimal line-chart PNG writer for the layer-2 reports (numpy + zlib; report only).

The pinned flow-cause environment has no matplotlib or Pillow, so the report
draws its own: one panel per row, coloured polylines, a zero line, and a 3x5
pixel font for the panel title and the axis range. Colours are listed in the
report text (``report_learning`` writes the legend beside the file name).
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

COLORS = ((31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75))

_GLYPHS = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
    "8": "111101111101111", "9": "111101111001111", ".": "000000000000010", "-": "000000111000000",
    "+": "000010111010000", " ": "000000000000000", ":": "000010000010000", "/": "001001010100100",
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011", "D": "110101101101110",
    "E": "111100110100111", "F": "111100110100100", "G": "011100101101011", "H": "101101111101101",
    "I": "111010010010111", "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010", "P": "110101110100100",
    "Q": "010101101110011", "R": "110101110101101", "S": "011100010001110", "T": "111010010010010",
    "U": "101101101101111", "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111", "_": "000000000000111", "|": "010010010010010",
}


def _text(img, x, y, s, color=(0, 0, 0), scale=2):
    for ch in str(s).upper():
        g = _GLYPHS.get(ch, _GLYPHS[" "])
        for r in range(5):
            for c in range(3):
                if g[r * 3 + c] == "1":
                    img[y + r * scale:y + (r + 1) * scale, x + c * scale:x + (c + 1) * scale] = color
        x += 4 * scale
    return x


def _line(img, x0, y0, x1, y1, color, width):
    n = int(max(abs(x1 - x0), abs(y1 - y0), 1)) * 2
    xs = np.linspace(x0, x1, n).round().astype(int)
    ys = np.linspace(y0, y1, n).round().astype(int)
    h, w = img.shape[:2]
    for dx in range(-(width // 2), width - width // 2):
        for dy in range(-(width // 2), width - width // 2):
            xx, yy = np.clip(xs + dx, 0, w - 1), np.clip(ys + dy, 0, h - 1)
            img[yy, xx] = color


def encode_png(img: np.ndarray) -> bytes:
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[r].astype(np.uint8).tobytes() for r in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def write_line_png(path: Path, panels: list, *, width: int = 900, panel_height: int = 260) -> Path:
    """``panels``: [{"title", "series": [{"x", "y", "color", "width"}], "hline"}], one per row."""
    pad_l, pad_r, pad_t, pad_b = 90, 20, 28, 26
    img = np.full((panel_height * len(panels), width, 3), 255, np.uint8)
    for p, panel in enumerate(panels):
        top = p * panel_height
        x0, x1, y0, y1 = pad_l, width - pad_r, top + pad_t, top + panel_height - pad_b
        xs = np.concatenate([np.asarray(s["x"], float) for s in panel["series"]] or [np.zeros(1)])
        ys = np.concatenate([np.asarray(s["y"], float) for s in panel["series"]] or [np.zeros(1)])
        if panel.get("hline") is not None:
            ys = np.append(ys, panel["hline"])
        xs, ys = xs[np.isfinite(xs)], ys[np.isfinite(ys)]
        xlo, xhi = (xs.min(), xs.max()) if len(xs) else (0.0, 1.0)
        ylo, yhi = (ys.min(), ys.max()) if len(ys) else (0.0, 1.0)
        if xhi == xlo:
            xhi = xlo + 1
        if yhi == ylo:
            yhi = ylo + 1
        px = lambda v: x0 + (v - xlo) / (xhi - xlo) * (x1 - x0)
        py = lambda v: y1 - (v - ylo) / (yhi - ylo) * (y1 - y0)
        img[y0:y1 + 1, [x0, x1]] = 160
        img[[y0, y1], x0:x1 + 1] = 160
        if panel.get("hline") is not None:
            _line(img, x0, py(panel["hline"]), x1, py(panel["hline"]), (200, 200, 200), 1)
        for s in panel["series"]:
            x, y = np.asarray(s["x"], float), np.asarray(s["y"], float)
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            for k in range(len(x) - 1):
                _line(img, px(x[k]), py(y[k]), px(x[k + 1]), py(y[k + 1]), s["color"], s.get("width", 2))
            for k in range(len(x)):
                _line(img, px(x[k]), py(y[k]), px(x[k]), py(y[k]), s["color"], s.get("width", 2) + 2)
        _text(img, x0, top + 6, panel.get("title", "")[:100])
        _text(img, 4, y0, f"{yhi:.3g}")
        _text(img, 4, y1 - 10, f"{ylo:.3g}")
        _text(img, x0, y1 + 8, f"{xlo:.3g}")
        _text(img, x1 - 60, y1 + 8, f"{xhi:.3g}")
    path = Path(path)
    path.write_bytes(encode_png(img))
    return path
