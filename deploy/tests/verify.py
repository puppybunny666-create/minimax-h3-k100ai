#!/usr/bin/env python3
"""Run one fixed H3 request from the Docker host and record reproducible evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.request


def api_request(base_url, method, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        base_url + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def file_hash(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("t2va", "fl2va", "ref2va"), required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:30010")
    parser.add_argument("--container", default="minimax-h3")
    parser.add_argument("--model", help="Container-visible model path; defaults by mode")
    parser.add_argument("--image", help="Container-visible image path for fl2va/ref2va")
    parser.add_argument("--reference-video", help="Container-visible video path for ref2va")
    parser.add_argument("--prompt", default="A calm ocean beach at sunset, gentle waves rolling in, warm golden light, cinematic slow motion")
    parser.add_argument("--aspect", default="16:9")
    parser.add_argument("--short-edge", type=int, default=768)
    parser.add_argument("--duration", type=int, default=5)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--expect-md5")
    parser.add_argument("--log", default="/models/sglang-30010.log", help="Container-visible server log; empty disables stage parsing")
    parser.add_argument("--output-dir", default="verification")
    args = parser.parse_args()

    model = args.model or ("Ref2VA" if args.mode == "ref2va" else "FL2VA")
    if not model.startswith("/"):
        model = "/models/MiniMax-H3/" + model
    target = {"duration_seconds": args.duration, "short_edge": args.short_edge, "aspect_ratio": args.aspect}
    if args.mode == "ref2va":
        # Ref2VA follows the reference video duration in the tested configuration.
        target.pop("duration_seconds")
    payload = {
        "model": model,
        "task": args.mode,
        "prompt": args.prompt,
        "target": target,
        "num_inference_steps": args.steps,
        "seed": args.seed,
    }
    conditions = []
    if args.mode == "fl2va":
        if not args.image:
            parser.error("fl2va requires --image")
        conditions.append({"role": "keyframe", "type": "image", "uri": args.image, "frame_index": 0})
    elif args.mode == "ref2va":
        if not args.image or not args.reference_video:
            parser.error("ref2va requires --image and --reference-video")
        conditions.extend((
            {"role": "reference", "type": "image", "uri": args.image},
            {"role": "reference", "type": "video_audio", "uri": args.reference_video},
        ))
    if conditions:
        payload["conditions"] = conditions

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    offset = 0
    if args.log:
        offset_text = subprocess.run(
            ["docker", "exec", args.container, "wc", "-c", args.log],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        offset = int(offset_text.split()[0])
    created = api_request(args.base_url, "POST", "/v1/videos", payload)
    video_id = created["id"]
    print(f"H3_REQUEST_STARTED id={video_id}", flush=True)
    started = time.monotonic()
    while True:
        result = api_request(args.base_url, "GET", "/v1/videos/" + video_id)
        if result.get("status") == "completed":
            break
        if result.get("status") == "failed":
            raise RuntimeError(json.dumps(result, ensure_ascii=False))
        if time.monotonic() - started > args.timeout:
            raise TimeoutError(json.dumps(result, ensure_ascii=False))
        time.sleep(10)
    wall_seconds = time.monotonic() - started

    destination = output_dir / f"{args.mode}_{video_id}.mp4"
    subprocess.run(["docker", "cp", f"{args.container}:{result['file_path']}", str(destination)], check=True)
    md5 = file_hash(destination, "md5")
    sha256 = file_hash(destination, "sha256")
    evidence = {
        "id": video_id,
        "request": payload,
        "inference_time_s": result.get("inference_time_s"),
        "wall_seconds_with_polling": wall_seconds,
        "peak_memory_mb": result.get("peak_memory_mb"),
        "md5": md5,
        "sha256": sha256,
        "file": str(destination),
    }
    if args.log:
        log_bytes = subprocess.run(
            ["docker", "exec", args.container, "tail", "-c", f"+{offset + 1}", args.log],
            check=True, capture_output=True,
        ).stdout
        log_text = log_bytes.decode("utf-8", "replace")
        for key, pattern in {
            "denoising_stage_s": "MiniMaxH3DenoisingStage",
            "visual_encoding_s": "MiniMaxH3VisualEncodingStage",
            "text_encoding_s": "MiniMaxH3TextEncodingStage",
            "decoding_stage_s": "MiniMaxH3DecodingStage",
        }.items():
            matches = re.findall(re.escape(pattern) + r"\] finished in ([0-9.]+) seconds", log_text)
            evidence[key] = float(matches[-1]) if matches else None
    if args.expect_md5:
        evidence["expected_md5"] = args.expect_md5
        evidence["md5_match"] = md5 == args.expect_md5
    result_file = output_dir / f"{args.mode}_{video_id}.json"
    result_file.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("H3_VERIFICATION " + json.dumps(evidence, ensure_ascii=False), flush=True)
    if args.expect_md5 and md5 != args.expect_md5:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
