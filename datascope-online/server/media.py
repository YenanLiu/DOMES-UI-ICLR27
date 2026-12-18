"""Generate media fixtures from the selected template on the environment host."""

import io
import os
import random
import string
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from server import device

COMMON_GIVEN_NAMES = ("Sam", "Robin", "Mike", "Taylor", "Chris", "Alex", "Jordan", "Jamie")


def generate_random_string(n):
    return "".join(random.choices(string.ascii_letters, k=n))


def _draw_text(text, width, height, font_size):
    for size in range(font_size, 5, -1):
        font_file = os.getenv("DATASCOPE_FONT")
        font = (
            ImageFont.truetype(font_file, size) if font_file else ImageFont.load_default(size=size)
        )
        lines = []
        for paragraph in text.split("\n"):
            line = ""
            for char in paragraph:
                if font.getlength(line + char) > width - 24:
                    lines.append(line)
                    line = ""
                line += char
            lines.append(line)
        if (size + 5) * len(lines) < height - 24:
            break
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((12, 12 + index * (size + 5)), line, font=font, fill="black")
    return image


def _send(path, remote, env):
    env.controller.push_file(str(path), remote)
    device.send_android_intent(
        "broadcast",
        "android.intent.action.MEDIA_SCANNER_SCAN_FILE",
        env.controller,
        "file://" + remote,
    )


def write_to_gallery(text, file_name, env, font_size=24):
    with TemporaryDirectory() as tmp:
        path = Path(tmp, "image.jpg")
        _draw_text(text, 1080, 1440, font_size).save(path, quality=95)
        _send(path, device.convert_to_posix_path(device.GALLERY_DATA, file_name), env)


def write_mp3_file_to_device(remote, env, *, title, artist, duration_milliseconds):
    with TemporaryDirectory() as tmp:
        path = Path(tmp, "track.mp3")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=44100:cl=mono",
                "-t",
                str(duration_milliseconds / 1000),
                "-metadata",
                "title=" + title,
                "-metadata",
                "artist=" + artist,
                str(path),
            ],
            check=True,
            timeout=120,
        )
        _send(path, remote, env)


def write_video_file_to_device(
    file_name, location, env, *, messages, fps, message_display_time, width, height
):
    with TemporaryDirectory() as tmp:
        path = Path(tmp, "video.mp4")
        data = io.BytesIO()
        for message in messages:
            _draw_text(str(message), width, height, 22).save(data, format="PNG")
        # Repeat the last frame to hold it for the full display interval.
        _draw_text(str(messages[-1]), width, height, 22).save(data, format="PNG")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "image2pipe",
                "-framerate",
                f"1/{message_display_time}",
                "-i",
                "pipe:0",
                "-c:v",
                "mpeg4",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(fps),
                "-t",
                str(message_display_time * len(messages)),
                str(path),
            ],
            input=data.getvalue(),
            check=True,
            timeout=120,
        )
        _send(path, device.convert_to_posix_path(location, file_name), env)
