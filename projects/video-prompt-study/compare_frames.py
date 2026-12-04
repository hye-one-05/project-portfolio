"""Export a side-by-side view of the GIF frames at selected times."""
import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw


def compare_frames(gif_path, times):
    with Image.open(gif_path) as animation:
        if animation.format != "GIF":
            raise ValueError("Choose an animated GIF.")
        width, height = animation.size
        canvas = Image.new("RGB", (width * len(times), height + 30), "white")
        captions = ImageDraw.Draw(canvas)
        requested = sorted((seconds * 1000, i) for i, seconds in enumerate(times))
        next_request = 0
        start_ms = 0
        for frame_number in range(animation.n_frames):
            animation.seek(frame_number)
            end_ms = start_ms + animation.info.get("duration", 0)
            while next_request < len(requested) and requested[next_request][0] < end_ms:
                _, column = requested[next_request]
                canvas.paste(animation.convert("RGB"), (column * width, 0))
                captions.text((column * width + 8, height + 8),
                              f"{times[column]:g} s  |  frame {frame_number + 1}", fill="black")
                next_request += 1
            if next_request == len(requested):
                return canvas
            start_ms = end_ms
    raise ValueError(f"Choose times before the end of the GIF ({start_ms / 1000:g} s).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gif", type=Path)
    parser.add_argument("seconds", type=float, nargs="+", help="Times from the start, in display order")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Destination PNG")
    args = parser.parse_args()
    if len(args.seconds) > 8 or any(not math.isfinite(t) or t < 0 for t in args.seconds):
        parser.error("Choose one to eight finite, non-negative times.")
    if args.output.suffix.lower() != ".png":
        parser.error("Use a .png output filename.")
    try:
        compare_frames(args.gif, args.seconds).save(args.output, format="PNG")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
