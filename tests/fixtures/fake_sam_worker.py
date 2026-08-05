import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    request = json.loads(Path(args.request).read_text())
    output = Path(request["output_dir"])
    masks = output / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    count = request["expected_frames"]
    scores = {}
    for index in range(count):
        array = np.zeros((32, 64), dtype=np.uint8)
        array[4:28, 8 + index % 3 : 28 + index % 3] = 255
        Image.fromarray(array).save(masks / f"{index:06d}.png")
        scores[str(index)] = 0.9
        print(json.dumps({"type": "progress", "progress": (index + 1) / count, "message": f"frame {index}"}), flush=True)
    result = {"frames": list(range(count)), "mask_dir": str(masks), "scores": scores}
    (output / "result.json").write_text(json.dumps(result))
    print(json.dumps({"type": "result", "path": str(output / "result.json")}), flush=True)


if __name__ == "__main__":
    main()
