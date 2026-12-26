"""Clips with text in them, drawn here so that the exact original is known.

Each function yields 1920x1080 frames. ``over`` is a film clip that the text is laid on top of.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

SIZE = (1920, 1080)
MONO = "DejaVuSansMono.ttf"
SANS = "DejaVuSans.ttf"  # has the accented letters that Pillow's own font lacks


def font(size: int, name: str | None = None):
    from PIL import ImageFont

    if name:
        try:
            return ImageFont.truetype(name, size)
        except OSError:  # only where the clips are not built, such as in a test
            pass
    return ImageFont.load_default(size=size)


def halve(picture: np.ndarray) -> np.ndarray:
    """Drawn at twice the size, so that edges are smooth and motion can be half a pixel."""
    wide = picture.astype(np.uint16)
    return ((wide[::2, ::2] + wide[1::2, ::2] + wide[::2, 1::2] + wide[1::2, 1::2] + 2) // 4).astype(np.uint8)


def scroll(sheet, frames: int, step: int) -> Iterator[np.ndarray]:
    """A window that moves down a sheet drawn at twice the size, ``step`` drawn pixels a frame."""
    canvas = np.asarray(sheet)
    for index in range(frames):
        yield halve(canvas[index * step: index * step + SIZE[1] * 2, : SIZE[0] * 2])


CREDITS = [
    ("Directed by", "Marguerite Oyelaran"), ("Written by", "Tobias Lindqvist & Priya Raghunathan"),
    ("Produced by", "Yusuf Demirci"), ("Director of Photography", "Annelise Brückner"), ("Edited by", "Kwame Asante-Doyle"),
    ("Production Designer", "Ximena Villalobos"), ("Costume Designer", "Fionnuala McGrath"),
    ("Sound Mixer", "Bartholomew Quigley"), ("Gaffer", "Zdeněk Wójcik"), ("Key Grip", "Rosalind Featherstonehaugh"),
    ("Script Supervisor", "Jacqueline Ndiaye-Hughes"), ("First Assistant Camera", "Vikhyat Jayasuriya"),
    ("Visual Effects Supervisor", "Guðrún Hallgrímsdóttir"), ("Colourist", "Leopold Szczepański"),
    ("Stunt Coordinator", "Maximilian Okonkwo"), ("Location Manager", "Philippa Whittingstall"),
    ("Music by", "Evangeline Papadopoulos"), ("Casting by", "Dominique Archambault"),
]


def credits(frames: int) -> Iterator[np.ndarray]:
    """Film credits that roll up, white on black."""
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (SIZE[0] * 2, SIZE[1] * 2 + frames * 6), (6, 6, 8))
    draw = ImageDraw.Draw(sheet)
    small, large = font(48, SANS), font(64, SANS)
    y, index = 40, 0
    while y < sheet.height:
        role, name = CREDITS[index % len(CREDITS)]
        draw.text((1840, y + 12), role, font=small, fill=(170, 170, 175), anchor="ra")
        draw.text((1920, y), name, font=large, fill=(245, 245, 245))
        y, index = y + 128, index + 1
    return scroll(sheet, frames, 6)


CODE = '''def settle(invoices, paid_on, rate=0.0425):
    """Return what is still owed, oldest invoice first."""
    owed = {}
    for number, (amount, due) in sorted(invoices.items()):
        late = max(0, (paid_on - due).days - 14)
        owed[number] = round(amount * (1 + rate) ** (late / 365), 2)
    return owed

INV-20931   2026-03-18   EUR  1,284.50   overdue   41 days
INV-20947   2026-04-02   USD    967.08   overdue   26 days
INV-20958   2026-04-11   GBP  3,410.99   paid      ref 7H2-QX61
INV-20963   2026-04-15   JPY 58,600.00   open      due 2026-05-15
INV-20970   2026-04-21   CHF    742.35   disputed  see note 8(c)

$ git log --oneline -4
9f3c1ae  Round late fees to the cent, not the euro
51d08b7  Skip invoices that were paid within 14 days
c7e240d  Read due dates in ISO 8601 only
08ab96f  First version
'''.splitlines()


def screen(frames: int) -> Iterator[np.ndarray]:
    """A dark code editor that scrolls, in several small sizes."""
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (SIZE[0] * 2, SIZE[1] * 2 + frames * 4), (30, 32, 40))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((0, 0, 150, sheet.height), fill=(24, 25, 31))
    colours = [(214, 218, 230), (152, 195, 121), (229, 192, 123), (97, 175, 239), (224, 108, 117)]
    y, number = 24, 1
    while y < sheet.height:
        size = (56, 44, 36)[(number - 1) // len(CODE) % 3]
        line = CODE[(number - 1) % len(CODE)]
        draw.text((130, y), str(number), font=font(size - 8, MONO), fill=(98, 104, 122), anchor="ra")
        draw.text((190, y), line, font=font(size, MONO), fill=colours[(number * 7) % 5])
        y, number = y + int(size * 1.5), number + 1
    return scroll(sheet, frames, 4)


SHOPS = [
    ("HOLLOWAY & SONS", "Watch repairs since 1927 · Tel. 0207 946 0813", (28, 58, 48), (238, 220, 170)),
    ("Café Zürich", "Breakfast 7.30 to 11.45 · Soup of the day 6.20", (136, 36, 34), (250, 240, 226)),
    ("QUICK FIX PHONES", "Screens · Batteries · Unlocking · No appointment", (236, 186, 40), (24, 24, 30)),
    ("Pharmacy 24", "Night bell on the left · Prescriptions: counter 3", (20, 96, 74), (244, 250, 246)),
]
POSTERS = [
    ("MISSING CAT", ["Grey tabby, answers to Biscuit", "Last seen 14 March, Elm Grove 58", "Reward: 150"]),
    ("JAZZ NIGHT", ["Every Thursday from 20:15", "The Ingrid Vasquez Quartet", "Entry 12, students 7.50"]),
    ("PARKING", ["Mon-Fri 08:00-18:30", "Max stay 2 hours, no return within 3", "Zone K-17"]),
    ("TO LET", ["Two rooms, 46 sq m, third floor", "Call Whitlock & Byrne, ext. 209", "From 1 September"]),
]


def signs(frames: int) -> Iterator[np.ndarray]:
    """Shop signs and posters on a wall, seen at an angle by a camera that moves along the street."""
    from PIL import Image, ImageDraw

    wall = Image.new("RGB", (5200, 2000), (150, 118, 98))
    draw = ImageDraw.Draw(wall)
    for row in range(0, 2000, 50):  # bricks
        draw.line((0, row, 5200, row), fill=(120, 94, 80), width=5)
        for x in range((row // 50 % 2) * 65, 5200, 130):
            draw.line((x, row, x, row + 50), fill=(120, 94, 80), width=5)
    for index, ((name, line, ground, ink), (title, rows)) in enumerate(zip(SHOPS, POSTERS, strict=True)):
        left = 60 + index * 1290
        draw.rectangle((left, 180, left + 1180, 560), fill=ground, outline=(40, 34, 30), width=10)
        draw.text((left + 590, 310), name, font=font(102, SANS), fill=ink, anchor="mm")
        draw.text((left + 590, 470), line, font=font(40, SANS), fill=ink, anchor="mm")
        draw.rectangle((left + 230, 760, left + 950, 1560), fill=(244, 240, 228), outline=(90, 84, 76), width=6)
        draw.text((left + 590, 890), title, font=font(84, SANS), fill=(30, 30, 36), anchor="mm")
        for at, text in enumerate(rows):
            draw.text((left + 590, 1060 + at * 120), text, font=font(36, SANS), fill=(40, 40, 48), anchor="mm")
    rng = np.random.default_rng(42)
    width, height = SIZE[0] * 2, SIZE[1] * 2
    for index in range(frames):
        x = 40 + index * 9.0
        # The wall runs away from the camera: its far edge is smaller. Corners: top left, bottom left, bottom right, top right.
        source = [(x, 60), (x, 1720), (x + 3300, 1960), (x + 3300, 0)]
        picture = wall.transform((width, height), Image.Transform.PERSPECTIVE, _perspective(source, width, height),
                                 Image.Resampling.BICUBIC)
        frame = halve(np.asarray(picture)).astype(np.float32)
        yield np.clip(frame + rng.normal(0, 2.0, frame.shape[:2])[..., None], 0, 255).round().astype(np.uint8)


def _perspective(source, width: int, height: int) -> list[float]:
    """PIL's eight numbers that take the corners of the output to these points of the source."""
    rows, target = [], []
    for (x, y), (u, v) in zip([(0, 0), (0, height), (width, height), (width, 0)], source, strict=True):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        target += [u, v]
    return np.linalg.solve(np.array(rows, float), np.array(target, float)).tolist()


def _over(film: Iterator[np.ndarray], layers: list) -> Iterator[np.ndarray]:
    """Lay RGBA pictures over a film. Each layer is a function from the frame number to a picture of the full size."""
    from PIL import Image

    for index, frame in enumerate(film):
        picture = Image.fromarray(frame).convert("RGBA")
        for layer in layers:
            picture.alpha_composite(layer(index))
        yield np.asarray(picture.convert("RGB"))


LINES = [
    ["You said the bridge would hold until Thursday.", "I said it might."],
    ["Then we have 36 hours, not 72.", "Who else knows about the second valve?"],
    ["Only Whitfield, and he left for Oslo at 6:15.", "[distant thunder]"],
]


def subtitles(frames: int, over: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
    """Burned-in subtitles over a film, changing twice."""
    from PIL import Image, ImageDraw

    pictures = []
    for lines in LINES:
        picture = Image.new("RGBA", (SIZE[0] * 2, SIZE[1] * 2))
        draw = ImageDraw.Draw(picture)
        for at, line in enumerate(lines):
            draw.text((SIZE[0], 1890 + at * 110), line, font=font(84), fill=(255, 255, 255, 255), anchor="mm",
                      stroke_width=6, stroke_fill=(0, 0, 0, 255))
        pictures.append(picture.reduce(2))
    return _over(over, [lambda index: pictures[min(2, index * 3 // frames)]])


NEWS = ("Ferry service to Kirkwall resumes at 06:40 on Saturday  +++  Wheat closes at 217.35, up 1.8%  +++  "
        "Recall: heaters of type QX-4402 made before May 2025  +++  Council votes 31 to 28 against new bypass  +++  ")


def news(frames: int, over: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
    """A news banner with a fixed headline and a ticker that runs."""
    from PIL import Image, ImageDraw

    banner = Image.new("RGBA", (SIZE[0] * 2, SIZE[1] * 2))
    draw = ImageDraw.Draw(banner)
    draw.rectangle((120, 1650, 3720, 1900), fill=(16, 38, 92, 255))
    draw.rectangle((120, 1650, 560, 1900), fill=(190, 24, 32, 255))
    draw.text((340, 1775), "LIVE", font=font(120), fill=(255, 255, 255, 255), anchor="mm")
    draw.text((610, 1730), "Market traders fear third dry summer", font=font(96), fill=(255, 255, 255, 255), anchor="lm")
    draw.text((610, 1845), "Prof. Ngozi Hartmann, Institute of Hydrology", font=font(56), fill=(200, 214, 240, 255), anchor="lm")
    draw.text((3700, 90), "14:27", font=font(88), fill=(255, 255, 255, 255), anchor="rm", stroke_width=4, stroke_fill=(0, 0, 0, 255))
    banner = banner.reduce(2)
    face = font(60)
    strip = Image.new("RGBA", (SIZE[0] * 2 + frames * 8, 120), (236, 238, 242, 255))
    pen, x, long = ImageDraw.Draw(strip), 0, int(ImageDraw.Draw(strip).textlength(NEWS, font=face))
    while x < strip.width:
        pen.text((x, 60), NEWS, font=face, fill=(20, 22, 30, 255), anchor="lm")
        x += long

    def ticker(index: int):
        picture = Image.new("RGBA", SIZE)
        picture.paste(strip.crop((index * 8, 0, index * 8 + SIZE[0] * 2, 120)).reduce(2), (0, 950))
        return picture

    return _over(over, [lambda _: banner, ticker])


DRAWN = {"text-credits": credits, "text-screen": screen, "text-signs": signs}
LAID_OVER = {"text-subtitles": subtitles, "text-news": news}
