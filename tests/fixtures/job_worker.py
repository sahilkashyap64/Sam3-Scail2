import argparse
import json
import time


parser = argparse.ArgumentParser()
parser.add_argument("--delay", type=float, default=0.0)
parser.add_argument("--message", default="done")
parser.add_argument("--request")
args = parser.parse_args()
print(json.dumps({"type": "progress", "progress": 0.25, "message": "started"}), flush=True)
time.sleep(args.delay)
print(json.dumps({"type": "result", "progress": 1.0, "message": args.message}), flush=True)
