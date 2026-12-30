"""Mirrored prompts for user-defined left-hand input and two opt-in bimanual takes."""
from functools import lru_cache
from math import ceil

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PREP = 5
DURATION = 20
MODES = {
    "free": ("L", "左手自由动作", "右手照常用鼠标。动作由你编排，不需要先命名。"),
    "spread": ("B", "双手从中间向两侧摊开", "双手放在画面中央，准备好后向左右两边展开。"),
    "fists": ("B", "双手同时握拳", "两只手都放进画面，按自己的节奏同时握拳。"),
}
KEYS = {ord(str(i)): name for i, name in enumerate(MODES, 1)}
STREAM = ("L", "连续动作 · 自由编排", "20 秒内自然做 5 个或更多动作。顺序自定，间隔可长可短。")


def prompt(mode, elapsed):
    _, name, setup = STREAM if mode == "stream" else MODES[mode]
    if elapsed is None:
        return "等待确认", name, setup
    if elapsed < 0:
        return f"准备 {ceil(-elapsed)} 秒", name, setup
    return f"录制 {ceil(DURATION-elapsed)} 秒", name, "按平时的节奏做动作，可以连做、变向或停顿，不需要刻意等一秒。"


@lru_cache(maxsize=8)
def font(size):
    for filename in ("msyh.ttc", "simhei.ttf", "NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(filename, size)
        except OSError:
            pass
    raise RuntimeError("Install Microsoft YaHei, SimHei or Noto Sans CJK.")


@lru_cache(maxsize=64)
def banner(title, phase, instruction, detail, hint, active):
    panel = Image.new("RGB", (900, 164), "#101d2b")
    draw = ImageDraw.Draw(panel)
    accent = "#5ff2b3" if active else "#ffd274"
    draw.text((18, 7), title, "#d6e5f5", font=font(20))
    draw.text((18, 38), phase, accent, font=font(32))
    draw.text((210, 38), instruction, "#ffffff", font=font(32))
    draw.text((18, 86), detail, accent, font=font(23))
    draw.text((18, 127), hint, "#b5cadd", font=font(19))
    return cv.cvtColor(np.asarray(panel), cv.COLOR_RGB2BGR)


def preview(image, mode, elapsed, previous=None):
    h, w = image.shape[:2]
    mirror = cv.flip(cv.resize(image, (900, round(900*h/w))), 1)
    phase, instruction, detail = prompt(mode, elapsed)
    title = "镜像预览    1  左手自由    2  双手摊开    3  双手握拳"
    if mode == "stream":
        title = "S04   连续识别测试   镜像预览   录完离线分析"
    if elapsed is None:
        if previous:
            title += "    已保存 " + previous
        hint = "空格  开始 5 秒倒计时     M  校正镜像（左手应在左侧）     Esc  结束并分段"
    elif elapsed < 0:
        hint = "倒计时不写入视频    Esc  取消本段并退出"
    else:
        hint = "Enter  提前保存     Esc  放弃本段并退出     保存后暂停，不会自动连录"
    panel = banner(title, phase, instruction, detail, hint, elapsed is not None and elapsed >= 0)
    return np.vstack((panel, mirror))
