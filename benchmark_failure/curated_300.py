"""Read the curated 300 index and optionally fetch its original scene pairs."""

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "benchmark_failure/index/selection_300.jsonl"
LEVELS = ("L1", "L2", "L3", "L4")
DATASET = "ataier/LIBERO_Recovery_FailureScenes"
REVISION = "95acf98dd41a4965018069e7e4f27aac1fc69328"
# BDDL then state for each record in index order, without any conversions.
PAIRS_SHA256 = "436c3e553c85dc56673c70a81f8300210ae82602f71e6f096faefa2c04abfcf8"


def read_selection(level="", suite=""):
    """Keep the supplied IDs and order, including the distinct injected L4 IDs."""
    with INDEX.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if Counter(r["level"] for r in rows) != {key: 75 for key in LEVELS}:
        raise ValueError(f"Expected exactly 75 scenes per level in {INDEX}")
    for key in ("scene_id", "bddl_file", "sim_state_file"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate {key} in {INDEX}")
    for row in rows:
        path = Path(row["bddl_file"])
        if (
            not re.fullmatch(r"[A-Za-z0-9_]+", row["scene_id"])
            or len(path.parts) != 6
            or path.parts[:3] != ("benchmark_failure", "scenes", row["source"])
            or ".." in path.parts
            or path.suffix != ".bddl"
            or path.parent != Path(row["scene_dir"])
            or path.with_name(path.stem + "_sim_state.npy") != Path(row["sim_state_file"])
        ):
            raise ValueError(f"Invalid scene pair for {row['scene_id']}")
    selected = [
        r for r in rows if (not level or r["level"] == level) and (not suite or r["source"] == suite)
    ]
    if not selected:
        raise ValueError(f"No curated scenes for level={level!r}, suite={suite!r}")
    return selected


def _signature(path):
    return b"(define" if path.suffix == ".bddl" else b"\x93NUMPY"


def _fetch(path):
    remote_path = path.relative_to(ROOT / "benchmark_failure").as_posix()
    query = urlencode({"Revision": REVISION, "FilePath": remote_path})
    url = f"https://www.modelscope.cn/api/v1/datasets/{DATASET}/repo?{query}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                data = response.read()
            if not data.startswith(_signature(path)):
                raise OSError(f"Unexpected download for {path}")
            break
        except OSError:
            if attempt == 2:
                raise
            sleep(2 ** attempt)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def check_files(rows, download=False):
    """Fail before starting a model if a requested pair is missing."""
    files = [ROOT / row[key] for row in rows for key in ("bddl_file", "sim_state_file")]
    missing = [path for path in files if not path.is_file()]
    if missing:
        if not download:
            raise FileNotFoundError(
                f"{len(missing)} missing files, first: {missing[0]}. "
                "Run python benchmark_failure/curated_300.py --download"
            )
        print(f"Fetching {len(missing)} missing files from {DATASET}", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_fetch, missing))
    digest = hashlib.sha256()
    for path in files:
        content = path.read_bytes()
        if not content.startswith(_signature(path)):
            raise ValueError(f"Unexpected file format in {path}")
        digest.update(content)
    if len(rows) == 300 and digest.hexdigest() != PAIRS_SHA256:
        raise ValueError("The scene pairs differ from the curated 300 release. Check your local files.")


def task_bddl(row):
    """Use the task's original joint order and placement regions at reset."""
    task = Path(row["scene_dir"]).parent.name
    return ROOT / "LIBERO/libero/libero/bddl_files" / row["source"] / f"{task}.bddl"


def restore_fixtures(env, snapshot):
    """Restore fixed bodies after each reset, before loading the flattened state."""
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    if not env.fixtures_dict:
        return
    regions = robosuite_parse_problem(str(snapshot))["regions"]
    model = env.sim.model
    for name in env.fixtures_dict:
        region = regions[f"{env.workspace_name}_{name}_init_region"]
        x0, y0, x1, y1 = region["ranges"][0]
        body = env.obj_body_id[name]
        model.body_pos[body, :2] = ((x0 + x1) / 2, (y0 + y1) / 2)
        # Injected snapshots store table-relative bounds. Others use world XY.
        if snapshot.name.startswith("l4i_"):
            model.body_pos[body, :2] += env.workspace_offset[:2]
        yaw = region["yaw_rotation"][0]
        model.body_quat[body] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=LEVELS, default="")
    parser.add_argument("--suite", default="", help="One suite, e.g. libero_10")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="Show counts using only the index")
    mode.add_argument("--download", action="store_true", help="Fetch missing pairs from ModelScope")
    args = parser.parse_args()
    try:
        rows = read_selection(args.level, args.suite)
        print(f"LIBERO-Recovery-300 | {len(rows)} scenes | {dict(Counter(r['level'] for r in rows))}")
        if not args.list:
            check_files(rows, args.download)
            print(f"Verified {len(rows)} scene pairs")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
