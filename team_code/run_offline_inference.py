"""
CLI for offline SimLingo inference.

Runs the SimLingo agent on RGB images without a CARLA server and writes out
the predicted controls (steer, throttle, brake) and the planned trajectory
(per frame), as JSON. Optionally overlays the predicted trajectory on the
input images.

Examples
--------
# Single image, command mode (natural-language navigation):
python -m team_code.run_offline_inference \
    --checkpoint outputs/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt \
    --images assets/scene/frame_000.png \
    --speed 8.4 --command "follow the road" \
    --out offline_out --visualize

# Sequence of images with per-frame metadata:
#   meta.json: [ {"speed": 8.4, "heading": 0.1, "position": [12.3, -4.1], "route": [[15, -4.1], [20, -4.2]]}, ... ]
python -m team_code.run_offline_inference \
    --checkpoint ... \
    --images data/sequence/images \
    --meta data/sequence/meta.json \
    --out offline_out --visualize
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Make the repo root importable when run as a script (python team_code/run_offline_inference.py)
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Offline SimLingo inference (no CARLA required)")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to the model weights (weights file, .ckpt, or deepspeed dir)")
    parser.add_argument("--images", required=True,
                        help="Single image file or a directory of images (processed in sorted order)")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--meta", default=None,
                        help="Optional JSON with per-frame data (list aligned to the sorted image order, "
                             "or dict keyed by image filename). Keys: speed, heading, position, route, command, target_point")
    parser.add_argument("--route", default=None,
                        help="Optional JSON route: list of [x, y] or [x, y, command] world waypoints "
                             "(applied to all frames)")
    parser.add_argument("--command", default=None, help="Natural-language command for all frames (command mode)")
    parser.add_argument("--speed", type=float, default=0.0, help="Ego speed in m/s (default for all frames)")
    parser.add_argument("--heading", type=float, default=0.0, help="Ego heading in radians (default for all frames)")
    parser.add_argument("--position", default=None, help="Ego position 'x,y' in world coords (default for all frames)")
    parser.add_argument("--route-as", default=None, choices=["target_point", "command"],
                        help="How to feed navigation context (default: from the checkpoint config)")
    parser.add_argument("--no-cot", action="store_true", help="Disable the chain-of-thought prompt")
    parser.add_argument("--bgr", action="store_true", help="Treat input images as BGR instead of RGB")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--pretrained-cache-dir", default="pretrained",
                        help="Root of the InternVL2 cache dir (default: pretrained)")
    parser.add_argument("--model-eval", action="store_true",
                        help="Put the model in eval mode (default off, matching the closed-loop agent which never calls model.eval())")
    parser.add_argument("--visualize", action="store_true",
                        help="Save the input image with the predicted trajectory overlaid")
    return parser.parse_args()


def load_images(images_arg):
    p = Path(images_arg)
    if p.is_file():
        return [p]
    if p.is_dir():
        files = [f for f in sorted(p.iterdir()) if f.suffix.lower() in IMAGE_EXTS]
        if not files:
            raise FileNotFoundError(f"No images found in {p} (supported: {sorted(IMAGE_EXTS)})")
        return files
    raise FileNotFoundError(f"--images path does not exist: {p}")


def load_meta(meta_arg):
    if meta_arg is None:
        return {}
    with open(meta_arg) as f:
        meta = json.load(f)
    if isinstance(meta, list):
        return {str(i): entry for i, entry in enumerate(meta)}
    if isinstance(meta, dict):
        return meta
    raise ValueError(f"Meta file must contain a list or a dict, got {type(meta)}")


def resolve_entry(meta, index, filename, args):
    """Merges global CLI defaults with per-frame metadata into one frame dict."""
    entry = {}
    if isinstance(meta, dict):
        entry = meta.get(str(index)) or meta.get(filename) or meta.get(index) or {}

    def pick(key, default=None):
        return entry.get(key, default)

    route = entry.get("route", None)
    if route is None and args.route is not None:
        with open(args.route) as f:
            route = json.load(f)

    return {
        "image": filename,
        "speed": float(pick("speed", args.speed)),
        "heading": float(pick("heading", args.heading)),
        "position": pick("position", None if args.position is None else [float(v) for v in args.position.split(",")]),
        "route": route,
        "command": pick("command", args.command),
        "target_point": pick("target_point", None),
    }


def visualize(frame, image_path, out_dir, arial_ttf):
    """Overlays the predicted trajectory on the image (same projection as LingoAgent DEBUG viz)."""
    from PIL import Image
    image = Image.open(image_path).convert("RGB")
    out_file = Path(out_dir) / Path(image_path).name
    _draw_prediction_on_image(frame, np.asarray(image), out_file, arial_ttf)


def visualize_array(frame, image_rgb, out_file, arial_ttf):
    """Like visualize(), but takes an in-memory RGB array (e.g. a decoded video frame)."""
    _draw_prediction_on_image(frame, np.asarray(image_rgb), Path(out_file), arial_ttf)


def _draw_prediction_on_image(frame, image_rgb, out_file, arial_ttf):
    """Core overlay renderer: trajectory dots + prompt/answer text panel."""
    from PIL import Image, ImageDraw, ImageFont
    import textwrap
    from team_code.simlingo_utils import get_camera_intrinsics, project_points

    image = Image.fromarray(image_rgb)
    W, H = image.size
    draw = ImageDraw.Draw(image)

    intrinsics = np.asarray(get_camera_intrinsics(W, H, 110))

    target_point = frame.get("target_point")
    if target_point is not None:
        tp_coords = project_points([target_point], intrinsics)
        for px, py in tp_coords:
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(0, 0, 255))

    pred_route = frame.get("pred_route")
    if pred_route is not None:
        route_coords = project_points([pt for pt in pred_route], intrinsics)
        for px, py in route_coords:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(255, 0, 0))

    pred_speed_wps = frame.get("pred_speed_wps")
    if pred_speed_wps is not None:
        wps_coords = project_points([pt for pt in pred_speed_wps], intrinsics)
        for px, py in wps_coords:
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(0, 255, 0))

    # Text panel with the prompt and the model's answer, like the agent's DEBUG viz
    language = frame.get("language") or ""
    prompt = frame.get("prompt") or ""
    font_size, y_dist = 20, 30
    if arial_ttf and Path(arial_ttf).exists():
        font = ImageFont.truetype(str(arial_ttf), font_size)
    else:
        font = ImageFont.load_default()

    lines = textwrap.wrap(f"Prompt: {prompt}", width=100) + textwrap.wrap(f"Answer: {language}", width=100)
    box_h = 20 + y_dist * len(lines)
    canvas = Image.new("RGB", (W, H + box_h), (0, 0, 0))
    canvas.paste(image, (0, 0))
    canvas_draw = ImageDraw.Draw(canvas)
    for idx, line in enumerate(lines):
        canvas_draw.text((10, 20 + y_dist * idx), line, font=font, fill=(255, 255, 255))

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_file))


def main():
    args = parse_args()

    image_files = load_images(args.images)
    meta = load_meta(args.meta)

    from team_code.offline_agent import OfflineLingoAgent

    print(f"Loading SimLingo agent from {args.checkpoint} ...")
    agent = OfflineLingoAgent(
        checkpoint_path=args.checkpoint,
        device=args.device,
        eval_route_as=args.route_as,
        use_cot=None if not args.no_cot else False,
        pretrained_cache_dir=args.pretrained_cache_dir,
        model_eval=args.model_eval,
    )
    print(f"Agent ready on {agent.device}. eval_route_as={agent.config.eval_route_as}, use_cot={agent.config.use_cot}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    arial_ttf = str(_REPO_ROOT / "arial.ttf")

    results = []
    for index, image_path in enumerate(image_files):
        frame = resolve_entry(meta, index, image_path.name, args)

        out = agent.predict(
            image=str(image_path),
            speed=frame["speed"],
            position=frame["position"],
            heading=frame["heading"],
            route=frame["route"],
            command=frame["command"],
            target_point=frame["target_point"],
            bgr=args.bgr,
        )

        # Convert non-JSON-serializable values
        record = dict(frame)
        record.update(out)
        for key, value in record.items():
            if isinstance(value, np.ndarray):
                record[key] = value.tolist()
            elif isinstance(value, (np.floating, np.integer)):
                record[key] = value.item()

        results.append(record)
        print(f"[{index + 1}/{len(image_files)}] {image_path.name}: "
              f"steer={out['steer']:+.3f} throttle={out['throttle']:.2f} brake={out['brake']:.0f} | "
              f"route={out['pred_route'].shape[0]} pts")

        if args.visualize:
            visualize(record, str(image_path), out_dir / "viz", arial_ttf)

    out_file = out_dir / "predictions.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} predictions to {out_file}")
    if args.visualize:
        print(f"Saved visualizations to {out_dir / 'viz'}")


if __name__ == "__main__":
    main()
