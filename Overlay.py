from functools import lru_cache
import math
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# The overlay is drawn on an enlarged video frame, to keep the text sharp
SCALE = 2.25

# Colors are BGR, like the video
PANEL = (34, 24, 18)
WHITE = (255, 255, 255)
GRAY = (150, 140, 135)
GOLD = (70, 200, 255)
RED = (90, 90, 255)
GREEN = (110, 210, 90)
LIGHTS = (RED, GOLD, GREEN, (255, 170, 80))

# Arms, torso and legs, as pairs of pose landmarks
BONES = ((11, 12), (11, 13), (13, 15), (15, 19), (12, 14), (14, 16), (16, 20), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32))

def px(value):
    return round(value * SCALE)

# Windows, Mac and Linux
CODE_FONTS = ('consolab.ttf', 'Menlo.ttc', 'DejaVuSansMono-Bold.ttf', 'LiberationMono-Bold.ttf')
TEXT_FONTS = ('seguisb.ttf', 'Arial Bold.ttf', 'DejaVuSans-Bold.ttf', 'LiberationSans-Bold.ttf')

@lru_cache
def font(names, size):
    for name in names:
        try:
            return ImageFont.truetype(name, px(size))
        except OSError:
            pass
    return ImageFont.load_default(px(size))

@lru_cache(maxsize=256)
def rounded_mask(width, height, radius, opacity):
    # Drawn large and shrunk, for smooth corners
    mask = Image.new('L', (width * 4, height * 4))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, width * 4 - 1, height * 4 - 1), radius * 4, round(255 * opacity))
    return mask.resize((width, height), Image.LANCZOS)

@lru_cache
def emoji(symbol, size):
    try:
        emoji_font = ImageFont.truetype('seguiemj.ttf', px(size * 0.72))
    except OSError:
        return None
    image = Image.new('RGBA', (px(size), px(size)))
    ImageDraw.Draw(image).text((px(size) / 2, px(size) / 2), symbol, font=emoji_font, anchor='mm', embedded_color=True)
    r, g, b, a = image.split()
    return Image.merge('RGBA', (b, g, r, a))

class Overlay:
    shown_pointer = 0.0
    christmas_started = None

    def draw(self, frame, skeleton, code_view, badges, bubble, run_view, stopwatch, live_mode):
        size = (px(frame.shape[1]), px(frame.shape[0]))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        self.draw_skeleton(frame, skeleton)
        self.image = Image.fromarray(frame)
        self.canvas = ImageDraw.Draw(self.image)
        if not run_view or 'god jul!' not in run_view[2].lower():
            self.christmas_started = None
        elif self.christmas_started is None:
            self.christmas_started = time.perf_counter()
        if self.christmas_started is not None:
            self.draw_snow(time.perf_counter() - self.christmas_started)
        if code_view:
            self.draw_code(*code_view)
        if bubble:
            self.draw_bubble(*bubble)
        for text, center_x in badges:
            self.draw_badge(text, center_x)
        if run_view:
            cells, cell_pointer, output, output_color = run_view
            self.draw_output(output, output_color)
            self.draw_cells(cells, cell_pointer)
        if stopwatch:
            self.panel(550.5, 421, 74, 44, 10, opacity=1)
            self.text(587.5, 443, stopwatch, font(CODE_FONTS, 26), GREEN)
        if live_mode:
            self.draw_live()
        return np.asarray(self.image)

    def panel(self, x, y, width, height, radius, color=PANEL, opacity=0.78):
        mask = rounded_mask(px(width), px(height), px(radius), opacity)
        self.image.paste(color, (px(x), px(y)), mask)

    def text(self, x, y, text, text_font, color):
        self.canvas.text((px(x), px(y)), text, color, text_font, anchor='mm')

    def draw_skeleton(self, image, points):
        points = {i: (px(x), px(y)) for i, (x, y) in points.items()}
        bones = [(points[a], points[b]) for a, b in BONES if a in points and b in points]
        joints = {joint for bone in bones for joint in bone}
        for color, border in ((PANEL, 3), (WHITE, 0)):
            for start, end in bones:
                cv2.line(image, start, end, color, px(2.5 + border), cv2.LINE_AA)
        for joint in joints:
            cv2.circle(image, joint, px(6), PANEL, -1, cv2.LINE_AA)
            cv2.circle(image, joint, px(4), GOLD, -1, cv2.LINE_AA)

    def draw_bubble(self, mouth_x, mouth_y, tail):
        width, height = 150, 52
        size = (px(width), px(height + tail))
        # Drawn large and shrunk, for smooth edges
        mask = Image.new('L', (size[0] * 4, size[1] * 4))
        shape = ImageDraw.Draw(mask)
        unit = SCALE * 4
        shape.rounded_rectangle((0, 0, width * unit - 1, height * unit - 1), 18 * unit, 255)
        shape.polygon([(x * unit, y * unit) for x, y in ((100, height - 1), (122, height - 1), (width, height + tail))], 255)
        left, top = mouth_x - width, mouth_y - height - tail
        self.image.paste(PANEL, (px(left), px(top)), mask.resize(size, Image.LANCZOS))
        self.text(left + width / 2, top + height / 2, 'Whoops!', font(TEXT_FONTS, 30), GOLD)

    def draw_code(self, code, formatted, offsets, focus, executed, error, show_caret):
        self.panel(10, 10, 620, 50, 14)
        code_font = font(CODE_FONTS, 34)
        char_width = code_font.getlength('+') / SCALE
        visible = int(596 / char_width)
        first = max(0, min(offsets[focus] - visible // 2, len(formatted) - visible))

        for i, offset in enumerate(offsets[:-1]):
            if first <= offset < first + visible:
                if i == error:
                    color = RED
                elif executed is None:
                    color = WHITE
                else:
                    color = GOLD if i == executed - 1 else WHITE if i < executed else GRAY
                self.text(22 + (offset - first + 0.5) * char_width, 35, code[i], code_font, color)

        if show_caret:
            self.panel(21 + (offsets[focus] - first) * char_width, 18, 2, 34, 1, GOLD, 1)

    def draw_live(self):
        self.panel(556, 68, 74, 26, 13)
        self.dot(571, 81, 10, RED, 0.7 + 0.3 * math.sin(time.perf_counter() * 4))
        self.text(601, 81, 'LIVE', font(TEXT_FONTS, 16), WHITE)

    def draw_badge(self, text, center_x):
        badge_font = font(CODE_FONTS, 100) if len(text) == 1 else font(TEXT_FONTS, 44)
        offset_y = badge_font.getbbox(text)[1]
        left, top, right, bottom = badge_font.getmask(text).getbbox()
        width = max(110, (right - left) / SCALE + 50)
        self.panel(center_x - width / 2, 95, width, 110, 26)
        position = (px(center_x) - (left + right) / 2, px(150) - offset_y - (top + bottom) / 2)
        self.canvas.text(position, text, GOLD, badge_font)

    def draw_output(self, output, color):
        output = ''.join(c if c.isprintable() else ' ' for c in output)
        if not output.strip():
            return
        size = 48
        while size > 8 and font(TEXT_FONTS, size).getlength(output) > px(580):
            size -= 2
        width = min(620, font(TEXT_FONTS, size).getlength(output) / SCALE + 48)
        self.panel(320 - width / 2, 338, width, 68, 20)
        self.text(320, 370, output, font(TEXT_FONTS, size), color)

        if self.christmas_started is not None:
            self.draw_decorations(320 - width / 2, 338, width, 68, time.perf_counter() - self.christmas_started)

    def dot(self, x, y, size, color, opacity=1):
        self.panel(x - size / 2, y - size / 2, size, size, size / 2, color, opacity)

    def draw_snow(self, elapsed):
        for i in range(60):
            fallen = elapsed * (35 + i * 17 % 40) - i * 83 % 480
            if fallen > 0:
                x = i * 197 % 640 + 12 * math.sin(elapsed + i)
                self.dot(x, fallen % 480, 3 + i % 4, WHITE, 0.8)

    def draw_decorations(self, x, y, width, height, elapsed):
        # Blinking lights around the box
        count = round(width / 22)
        rows = round(height / 22)
        points = [(x + width * i / count, y) for i in range(count)]
        points += [(x + width, y + height * i / rows) for i in range(rows)]
        points += [(x + width * i / count, y + height) for i in range(count, 0, -1)]
        points += [(x, y + height * i / rows) for i in range(rows, 0, -1)]
        for i, (light_x, light_y) in enumerate(points):
            color = LIGHTS[i % len(LIGHTS)]
            lit = int(elapsed * 2 + i) % 2
            self.dot(light_x, light_y, 18, color, 0.35 if lit else 0.1)
            self.dot(light_x, light_y, 8, color, 1 if lit else 0.55)

        tree = emoji('🎄', 80)
        for tree_x in (x - 92, x + width + 12) if tree else ():
            self.image.paste(tree, (px(tree_x), px(y - 10)), tree)

    def draw_cells(self, cells, cell_pointer):
        # The highlight glides to the active cell
        self.shown_pointer += (cell_pointer - self.shown_pointer) * 0.4
        self.panel(10, 416, 620, 54, 14)
        self.panel(15 + self.shown_pointer * 76.5, 421, 74, 44, 10, GOLD, 1)
        for i in range(8):
            cell = cells[i] if i < len(cells) else 0
            active = abs(i - self.shown_pointer) < 0.5
            self.text(52 + i * 76.5, 443, str(cell), font(CODE_FONTS, 26), PANEL if active else WHITE if cell else GRAY)
