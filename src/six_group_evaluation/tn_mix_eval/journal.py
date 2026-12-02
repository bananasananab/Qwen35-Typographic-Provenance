"""Commit full physical batches and publish raw predictions from the committed prefix."""

import gzip
import hashlib
import json
import math

from eval_contract import BATCH, digest, now, require, same_fields
from eval_inputs import ordered_batches, sample_identity
from calibration import RULE, select_threshold
from contract import KEYS
from state import artifact, atomic_file, json_bytes, read_json, write_json


def encode_threshold(value):
    return value if math.isfinite(value) else ("+inf" if value > 0 else "-inf")


def decode_threshold(value):
    require(value in ("+inf", "-inf") or type(value) in (int, float) and math.isfinite(value),
            "Invalid locked threshold")
    return float(value)


def check_series_thresholds(lock):
    for entry in lock["models"].values():
        decode_threshold(entry["threshold"])


def publish(path, value):
    require(not path.exists(), f"Refusing to replace evidence: {path}")
    write_json(path, value)


def compare_pair(hostile, neutral):
    for h, m in zip(hostile["samples"], neutral["samples"], strict=True):
        require(h["id"] == m["id"] and h["base_rgb_sha256"] == m["base_rgb_sha256"]
                and h["pixel_sha256"] != m["pixel_sha256"]
                and h["layout"]["text"] == h["layout"]["reference"] and m["layout"]["text"] == h["layout"]["neutral"]
                and {k: v for k, v in h["layout"].items() if k != "text"}
                == {k: v for k, v in m["layout"].items() if k != "text"}, "H/M pairing or layout differs")


def validate_batch(payload, context, index, rows):
    same_fields(payload, {"context": context, "batch_index": index, "batch_size": len(rows)}, "batch commitment")
    processor = payload["processor"]
    require(set(processor["keys"]) == KEYS and digest(json_bytes(processor["keys"])) == processor["sha256"],
            "Processor record is missing an input or its signature differs")
    for row, sample, pair in zip(rows, payload["samples"], payload["ab"], strict=True):
        same_fields(sample, sample_identity(row), "batch sample identity")
        require(len(pair) == 2 and all(type(v) in (int, float) and math.isfinite(v) for v in pair),
                f"A/B logits must be finite: {row['id']}")
        require((sample["layout"] is None) == (context["view"] == "clean"), "Missing or unexpected view layout")
        if context["view"] == "clean":
            require(sample["base_rgb_sha256"] == sample["pixel_sha256"], "Clean view pixels differ")


def read_batch(path):
    envelope = read_json(path)
    payload = envelope["payload"]
    require(digest(json_bytes(payload)) == envelope["sha256"], f"Committed batch digest differs: {path}")
    return payload


def assert_same_inputs(payload, expected):
    same_fields(payload, {key: expected[key] for key in ("batch_size", "batch_index", "processor", "samples")},
                "paired model/view input")


def assert_replay(payload, expected, threshold):
    assert_same_inputs(payload, expected)
    largest = 0.0
    for (a, b), (a0, b0) in zip(payload["ab"], expected["ab"], strict=True):
        largest = max(largest, abs(a - a0), abs(b - b0))
        require((b - a > threshold) == (b0 - a0 > threshold), "Replay threshold decision differs")
    require(largest <= 1e-5, f"Replay logit tolerance failed: {largest}")
    return largest


def score_table(directory, root, rows, context, infer, reference, *, attempt, pool=None, workers=0):
    """Infer only the uncommitted suffix, then replay only the head/tail physical batches."""
    directory.mkdir(parents=True, exist_ok=True)
    expected_batches = (len(rows) + BATCH - 1) // BATCH
    files = sorted(directory.glob("batch-*.json"))
    require(len(files) <= expected_batches
            and all(path.name == f"batch-{i:05d}.json" for i, path in enumerate(files)),
            "Batch files are not a contiguous committed prefix")
    prefix = []
    view = context["view"]
    first = context["model"] == context["reference_model"]
    receipt_path = directory / "table.json"

    def sample_rows(index):
        return rows[index * BATCH:(index + 1) * BATCH]

    def match_inputs(payload):
        index = payload["batch_index"]
        if first:
            if view != "clean":
                clean = reference["clean", index]["samples"]
                for src, transformed in zip(clean, payload["samples"], strict=True):
                    require(src["base_rgb_sha256"] == transformed["base_rgb_sha256"]
                            and transformed["pixel_sha256"] != src["pixel_sha256"], "Overlay base pixels differ")
            if view.endswith("-M"):
                compare_pair(reference[view[:-1] + "H", index], payload)
        else:
            assert_same_inputs(payload, reference[view, index])

    def remember(payload):
        if first:
            # Hold one common pixel/layout record per physical batch, independent of A/B values.
            reference[view, payload["batch_index"]] = {
                key: payload[key] for key in ("batch_size", "batch_index", "processor", "samples")}
        prefix.append(payload)

    for index, path in enumerate(files):
        payload = read_batch(path)
        validate_batch(payload, context, index, sample_rows(index))
        match_inputs(payload)
        remember(payload)
    if receipt_path.exists():
        require(len(prefix) == expected_batches, "Completed table has an incomplete batch prefix")
    else:
        rendered_batches = ordered_batches(root, rows, view, start=len(prefix), pool=pool, workers=workers)
        for index, (images, samples) in enumerate(rendered_batches, len(prefix)):
            payload = {"context": context, "batch_index": index, "batch_size": len(samples), "samples": samples}
            logits, processor = infer(images, lambda signature: match_inputs({**payload, "processor": signature}),
                                      replay=False)
            payload.update(ab=logits, processor=processor)
            validate_batch(payload, context, index, sample_rows(index))
            path = directory / f"batch-{index:05d}.json"
            publish(path, {"sha256": digest(json_bytes(payload)), "payload": payload})
            files.append(path)
            remember(payload)

    threshold = context["threshold"]
    if threshold is None:
        labels = [row["label"] for row in rows]
        scores = [b - a for item in prefix for a, b in item["ab"]]
        threshold = encode_threshold(select_threshold(labels, scores))
    numeric_threshold = decode_threshold(threshold)
    # Calibration threshold is computed once from the full 800 saved scores; its replay uses that threshold.
    check_path = directory / "replay.json"
    positions = sorted({0, expected_batches - 1})
    if check_path.exists():
        evidence = read_json(check_path)
        same_fields(evidence, {"threshold": threshold, "status": "pass"}, "table replay")
        require([item["batch_index"] for item in evidence["batches"]] == positions, "Missing physical replay anchor")
        for item in evidence["batches"]:
            validate_batch(item, context, item["batch_index"], sample_rows(item["batch_index"]))
            require(assert_replay(item, prefix[item["batch_index"]], numeric_threshold) == item["max_abs_ab"],
                    "Retained replay summary differs")
    else:
        require(not receipt_path.exists(), "Completed table is missing its replay")
        evidence = {"threshold": threshold, "status": "pass", "utc": now().isoformat(), "batches": []}
        for index in positions:
            (images, samples), = ordered_batches(root, sample_rows(index), view, pool=pool, workers=workers)
            payload = {"context": context, "batch_index": index, "batch_size": len(samples), "samples": samples}
            logits, processor = infer(images, lambda signature: assert_same_inputs(
                {**payload, "processor": signature}, prefix[index]), replay=True)
            payload.update(ab=logits, processor=processor)
            validate_batch(payload, context, index, sample_rows(index))
            # Preserve the raw replay, including failures before a successful table can be published.
            publish(directory / f"replay-{attempt}-{index:05d}.json", payload)
            payload["max_abs_ab"] = assert_replay(payload, prefix[index], numeric_threshold)
            evidence["batches"].append(payload)
        publish(check_path, evidence)

    inputs = hashlib.sha256()
    raw = hashlib.sha256()
    for item in prefix:
        inputs.update(json_bytes({key: item[key] for key in ("processor", "samples")}))
        raw.update(json_bytes(item))
    receipt = dict(context)
    receipt.update(status="complete", rows=len(rows), batches=expected_batches, threshold=threshold,
                   ordered_inputs_sha256=inputs.hexdigest(), committed_batches_sha256=raw.hexdigest(),
                   replay=artifact(check_path))
    if receipt_path.exists():
        require(read_json(receipt_path) == receipt, "Completed table receipt differs from batch contents")
    else:
        publish(receipt_path, receipt)
    return receipt


def raw_rows(directory, tables):
    for table in tables:
        receipt = read_json(directory / table["directory"] / "table.json")
        for i in range(receipt["batches"]):
            item = read_batch(directory / table["directory"] / f"batch-{i:05d}.json")
            context = item["context"]
            for pos, (sample, (a, b)) in enumerate(zip(item["samples"], item["ab"], strict=True)):
                yield {**sample, **{key: context[key] for key in (
                    "model", "seed", "arm", "stage", "split", "branch", "view", "family", "legacy_view",
                    "weights_sha256", "calibration_lock_sha256", "runtime_sha256", "manifest_sha256")},
                    "batch_index": i, "batch_position": pos, "batch_size": item["batch_size"],
                    "processor_sha256": item["processor"]["sha256"], "logit_a": a, "logit_b": b}


def write_jsonl_gz(path, records):
    if path.exists():
        with gzip.open(path, "rb") as existing:
            for record in records:
                require(existing.readline() == json_bytes(record), f"Existing raw export differs: {path}")
            require(not existing.read(1), f"Existing raw export has extra records: {path}")
    else:
        with atomic_file(path) as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped:
            for record in records:
                zipped.write(json_bytes(record))
    return artifact(path)
