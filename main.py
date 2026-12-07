"""Astral Age Sprint entrypoint (run316).

Copies the pre-rendered judge sheet (keyframes.jpg, built from video.mp4
with the exact ffmpeg commands in the bounty rules) to /output/entry.png
and prints that path. Standard library only.
"""

import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "keyframes.jpg")
    # The sheet is 1004x886 px, 226314 bytes: inside the 1024x1024 / 1 MiB gate.
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(src, out)
    print(out)


if __name__ == "__main__":
    main()
