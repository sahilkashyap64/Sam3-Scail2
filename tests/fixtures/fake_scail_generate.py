import argparse
import json
import subprocess


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--save-file", required=True)
    args, _ = parser.parse_known_args()
    for step in range(1, 3):
        print(f"sampling step {step}/2", flush=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
            "color=c=blue:s=64x32:r=8:d=0.25", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", args.save_file,
        ],
        check=True,
    )
    print(json.dumps({"saved": args.save_file}), flush=True)


if __name__ == "__main__":
    main()
