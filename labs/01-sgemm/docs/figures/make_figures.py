#!/usr/bin/env python3
"""生成教材里的 SVG 图。只用标准库：python3 make_figures.py"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK, MUTED, LINE = "#1f2933", "#52606d", "#9aa5b1"
BLUE, ORANGE, PALE = "#2f6fb0", "#c8641b", "#eef2f6"


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h, self.title, self.body = w, h, title, []

    def rect(self, x, y, w, h, fill=PALE, stroke=LINE, sw=1):
        self.body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def text(self, x, y, s, size=14, fill=INK, anchor="start", bold=False):
        w = ' font-weight="600"' if bold else ""
        self.body.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}>{s}</text>')

    def line(self, x1, y1, x2, y2, color=LINE, sw=1.5, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.body.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d}/>')

    def save(self, name):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" role="img" '
                f'font-family="system-ui, \'PingFang SC\', \'Noto Sans CJK SC\', \'Microsoft YaHei\', sans-serif">'
                f'<title>{self.title}</title><rect width="{self.w}" height="{self.h}" fill="#ffffff"/>')
        (HERE / name).write_text(head + "\n" + "\n".join(self.body) + "\n</svg>\n", encoding="utf-8")


def coalescing():
    s = Svg(760, 330, "K1 与 K2 中一个 warp 读取的全局内存位置")
    for x0, name, note, hit in (
        (40, "K1 读 A：每个线程换一行", "32 个线程碰到 32 个段", lambda r, c: c == 0),
        (420, "K2 读 B：每个线程换一列", "32 个线程碰到 4 个段（对齐时）", lambda r, c: r == 0),
    ):
        s.text(x0, 30, name, 16, bold=True)
        for r in range(8):
            for c in range(16):
                s.rect(x0 + c * 18, 50 + r * 24, 18, 24, ORANGE if hit(r, c) else PALE)
            for seg in (0, 8, 16):
                s.line(x0 + seg * 18, 50 + r * 24, x0 + seg * 18, 74 + r * 24, INK, 2)
        s.text(x0, 270, note, 14)
    s.text(40, 306, "橙色：同一时刻读取的 float。粗竖线：32 字节段的边界。只画出前 8 行、16 列。", 13, MUTED)
    s.save("coalescing.svg")


def sync():
    s = Svg(760, 290, "共享内存一轮中的两次同步")
    s.text(40, 30, "一轮循环，快线程和慢线程", 16, bold=True)
    rows = ((70, "快线程", 90, 150), (140, "慢线程", 150, 210))
    for y, name, load, calc in rows:
        s.text(40, y + 26, name, 14)
        s.rect(110, y, load, 40, "#d6e6f5", BLUE); s.text(110 + load / 2, y + 26, "搬入", 14, anchor="middle")
        s.rect(270, y, calc, 40, "#fbe3d2", ORANGE); s.text(270 + calc / 2, y + 26, "计算", 14, anchor="middle")
        s.rect(490, y, 100, 40, "#d6e6f5", BLUE); s.text(540, y + 26, "搬下一片", 14, anchor="middle")
    for x, n in ((265, "①"), (485, "②")):
        s.line(x, 50, x, 200, INK, 3); s.text(x, 222, n, 16, anchor="middle", bold=True)
    s.text(40, 250, "① 等所有人搬完再读。少了它，会读到还没写入的位置。", 13, MUTED)
    s.text(40, 272, "② 等所有人算完再写。少了它，快线程会覆盖慢线程还要用的数据。", 13, MUTED)
    s.save("sync.svg")


def register_tiles():
    s = Svg(760, 300, "每个线程负责的 C 元素")
    for x0, name, tm, tn, note in ((40, "K3：1×1", 1, 1, "读 2，乘加 1"),
                                   (280, "K4：8×1", 8, 1, "读 9，乘加 8"),
                                   (520, "K5：8×8", 8, 8, "读 16，乘加 64")):
        s.text(x0, 30, name, 16, bold=True)
        for r in range(8):
            for c in range(8):
                s.rect(x0 + 24 + c * 20, 66 + r * 20, 20, 20, ORANGE if r < tm and c < tn else PALE)
        for r in range(tm):
            s.rect(x0, 66 + r * 20, 16, 20, "#d6e6f5", BLUE)
        for c in range(tn):
            s.rect(x0 + 24 + c * 20, 44, 20, 16, "#d6e6f5", BLUE)
        s.text(x0, 250, note, 14)
    s.text(40, 282, "蓝色：对一个 d 从共享内存读取的 A（左）和 B（上）。橙色：用这些值更新的 C 元素。", 13, MUTED)
    s.save("register-tiles.svg")


def banks():
    s = Svg(760, 330, "K6、K7、K8 读取 Bs 时的 bank 占用")
    s.text(40, 30, "一个 warp 读一次 Bs：每个 bank 上有几个不同地址", 16, bold=True)
    layouts = (("K6", lambda c: c * 8, "冲突度 4"), ("K7", lambda c: c, "冲突度 1"),
               ("K8，d=1", lambda c: 133 + c * 8, "冲突度 4"))
    for k, (name, f, note) in enumerate(layouts):
        base = 120 + k * 75
        count = [0] * 32
        for c in range(16):
            count[f(c) % 32] += 1
        s.text(40, base - 8, name, 14, bold=True)
        for b in range(32):
            for n in range(4):
                s.rect(120 + b * 16, base - (n + 1) * 12, 16, 12, ORANGE if n < count[b] else PALE)
        s.text(645, base - 8, note, 14)
    for b in (0, 8, 16, 24, 31):
        s.text(128 + b * 16, 290, str(b), 12, MUTED, "middle")
    s.text(40, 290, "bank 编号", 12, MUTED)
    s.text(40, 316, "K8 的补列把整行平移，柱子换了位置，高度没有变。", 13, MUTED)
    s.save("banks.svg")


def warp_tile():
    s = Svg(760, 340, "K10 的分块层级")
    s.text(30, 30, "线程块 128×128", 15, bold=True)
    for r in range(2):
        for c in range(2):
            on = r == 0 and c == 1
            s.rect(30 + c * 100, 50 + r * 100, 100, 100, "#d6e6f5" if on else PALE, INK, 1.5)
            s.text(80 + c * 100, 105 + r * 100, f"warp {r * 2 + c}", 14, anchor="middle")
    s.text(290, 30, "一个 warp 64×64", 15, bold=True)
    for c in range(4):
        s.rect(290 + c * 50, 50, 50, 200, "#fbe3d2" if c == 0 else PALE, INK, 1.5)
        s.text(315 + c * 50, 155, f"子块{c}", 13, anchor="middle")
    s.text(550, 30, "一个子块 64×16", 15, bold=True)
    for r in range(8):
        for c in range(4):
            lane = r * 4 + c
            s.rect(550 + c * 45, 50 + r * 25, 45, 25, ORANGE if lane == 5 else PALE, INK)
            s.text(572 + c * 45, 67 + r * 25, str(lane), 12, "#ffffff" if lane == 5 else INK, "middle")
    s.line(230, 50, 290, 50, BLUE, 1.5, "4 4"); s.line(230, 150, 290, 250, BLUE, 1.5, "4 4")
    s.line(340, 250, 550, 250, ORANGE, 1.5, "4 4"); s.line(340, 50, 550, 50, ORANGE, 1.5, "4 4")
    s.text(30, 288, "数字是 laneId，每格是一个线程负责的 8×4 个 C 元素。lane 5 在第 1 行第 1 列。", 13, MUTED)
    s.text(30, 312, "warp 依次完成 4 个子块。子块之间复用已经读进寄存器的 A。", 13, MUTED)
    s.save("warp-tile.svg")


if __name__ == "__main__":
    for draw in (coalescing, sync, register_tiles, banks, warp_tile):
        draw()
