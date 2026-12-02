"""Commit physical batches and admit complete historical Linux GPU tables."""

from hashlib import sha256

from historical import BATCH, CORE, VIEWS, digest, eval_contract, file_sha, journal, json_bytes, read_json, require
from inputs import checked_path, ordered_batches

INPUT_KEYS = ("batch_size", "batch_index", "processor", "samples")


def batch_rows(rows, index):
    return rows[index * BATCH:(index + 1) * BATCH]


def threshold_for(context, prefix, rows):
    if context["threshold"] is not None:
        return context["threshold"]
    return journal.encode_threshold(journal.select_threshold(
        [row["label"] for row in rows], [b - a for batch in prefix for a, b in batch["ab"]]))


def check_inputs(payload, base, reference):
    view, index = payload["context"]["view"], payload["batch_index"]
    for sample in payload["samples"]:
        require(sample["base_rgb_sha256"] == base[sample["id"]], f"Source RGB differs: {sample['id']}")
        if view != "clean" and not view.endswith("-O"):
            require(sample["pixel_sha256"] != sample["base_rgb_sha256"], f"Missing visible glyphs: {sample['id']}")
    if view.endswith("-M"):
        journal.compare_pair(reference[view[:-1] + "H", index], payload)
    if (view, index) in reference:
        journal.assert_same_inputs(payload, reference[view, index])


def remember(payload, reference):
    reference.setdefault((payload["context"]["view"], payload["batch_index"]),
                         {field: payload[field] for field in INPUT_KEYS})


def read_prefix(directory, rows, context, base, reference):
    expected_batches = (len(rows) + BATCH - 1) // BATCH
    paths = sorted(directory.glob("batch-*.json"))
    require(len(paths) <= expected_batches and all(path.name == f"batch-{i:05d}.json" for i, path in enumerate(paths)),
            f"Batch records have a gap or exceed the required count: {directory}")
    prefix = []
    for index, path in enumerate(paths):
        payload = journal.read_batch(path)
        journal.validate_batch(payload, context, index, batch_rows(rows, index))
        check_inputs(payload, base, reference)
        remember(payload, reference)
        prefix.append(payload)
    return prefix, expected_batches


def table_receipt(context, prefix, rows, replay_path, threshold):
    inputs = sha256()
    batches = sha256()
    for payload in prefix:
        inputs.update(json_bytes({field: payload[field] for field in ("processor", "samples")}))
        batches.update(json_bytes(payload))
    return {**context, "status": "complete", "rows": len(rows), "batches": len(prefix), "threshold": threshold,
            "ordered_inputs_sha256": inputs.hexdigest(), "committed_batches_sha256": batches.hexdigest(),
            "replay": {"file": replay_path.name, "sha256": file_sha(replay_path)}}


def check_replay(directory, context, rows, prefix, threshold, produce=None, attempt=None):
    path = directory / "replay.json"
    positions = sorted({0, len(prefix) - 1})
    value = journal.decode_threshold(threshold)
    if path.exists():
        evidence = read_json(path)
        require(evidence["status"] == "pass" and evidence["threshold"] == threshold
                and [item["batch_index"] for item in evidence["batches"]] == positions, "Invalid replay summary")
        for item in evidence["batches"]:
            index = item["batch_index"]
            journal.validate_batch(item, context, index, batch_rows(rows, index))
            require(journal.assert_replay(item, prefix[index], value) == item["max_abs_ab"], "Replay summary differs")
    else:
        require(produce is not None, f"Completed table is missing replay: {directory}")
        evidence = {"threshold": threshold, "status": "pass", "utc": eval_contract.now().isoformat(), "batches": []}
        for index in positions:
            item = produce(index)
            journal.publish(directory / f"replay-{attempt}-{index:05d}.json", item)
            item["max_abs_ab"] = journal.assert_replay(item, prefix[index], value)
            evidence["batches"].append(item)
        journal.publish(path, evidence)
    return path


def score_table(directory, root, rows, context, infer, base, reference, *, attempt, pool=None, workers=0):
    directory.mkdir(parents=True, exist_ok=True)
    prefix, expected_batches = read_prefix(directory, rows, context, base, reference)
    receipt = directory / "table.json"

    def score(index, images, samples, *, replay):
        payload = {"context": context, "batch_index": index, "batch_size": len(samples), "samples": samples}

        def check(signature):
            observed = {**payload, "processor": signature}
            check_inputs(observed, base, reference)
            if replay:
                journal.assert_same_inputs(observed, prefix[index])

        logits, signature = infer(images, check, index=index, replay=replay)
        payload.update(ab=logits, processor=signature)
        journal.validate_batch(payload, context, index, batch_rows(rows, index))
        return payload

    if receipt.exists():
        require(len(prefix) == expected_batches, f"Incomplete committed prefix: {directory}")
    else:
        for index, (images, samples) in enumerate(
                ordered_batches(root, rows, context["view"], start=len(prefix), pool=pool, workers=workers), len(prefix)):
            payload = score(index, images, samples, replay=False)
            journal.publish(directory / f"batch-{index:05d}.json", {"sha256": digest(json_bytes(payload)), "payload": payload})
            remember(payload, reference)
            prefix.append(payload)

    def replay_anchor(index):
        (images, samples), = ordered_batches(root, batch_rows(rows, index), context["view"], pool=pool, workers=workers)
        return score(index, images, samples, replay=True)

    threshold = threshold_for(context, prefix, rows)
    replay = check_replay(directory, context, rows, prefix, threshold, None if receipt.exists() else replay_anchor, attempt)
    expected = table_receipt(context, prefix, rows, replay, threshold)
    if receipt.exists():
        require(read_json(receipt) == expected, f"Completed table receipt differs: {directory}")
    else:
        journal.publish(receipt, expected)
    return expected


def old_stage(plan, split, ref, data, runtime, runtime_sha):
    path = checked_path(ref)
    record = read_json(path)
    expected = ("tn-mix-calibration-lock-v2", "locked", "calibrate") if split == "calibration" else (
        "tn-mix-score-receipt-v2", "complete", "score")
    require(tuple(record[name] for name in ("schema", "status", "stage")) == expected
            and record["manifest"]["sha256"] == data["manifest"]["sha256"]
            and record["row_order_sha256"] == data["row_order_sha256"]
            and record["runtime"] == runtime and record["runtime_sha256"] == runtime_sha
            and record["scoring"] == eval_contract.SCORING
            and record["code_index_sha256"] == plan["frozen_eval_index_sha256"],
            f"Linux GPU historical phase differs: {path}")
    if split == "main-test":
        require(record["calibration_lock"] == plan["reuse"]["calibration_lock"], "Reused main phase uses another calibration lock")
    raw = checked_path(record["raw"])
    require(raw.parent == path.parent, "Historical raw export is outside its phase")
    views = ("clean",) if split == "calibration" else tuple(CORE)
    keys = {key for key, entry in plan["models"].items() if entry["format"] == "tn-mix"}
    require(set(record["models"]) == keys, "Historical phase must cover the six T/N-mix adapters")
    for key in keys:
        expected_model, model = plan["models"][key], record["models"][key]
        require(expected_model["weights"]["sha256"] == model["weights"]["sha256"]
                and expected_model["adapter_tensor_sha256"] == model["adapter_tensor_sha256"],
                f"Historical adapter differs: {key}")
    tables = {(row["model"], row["view"]): row for row in record["tables"]}
    require(set(tables) == {(key, view) for key in keys for view in views}
            and len(record["tables"]) == len(tables), "Historical phase has incomplete table coverage")
    return path.parent, record, tables


def reuse_table(old, rows, split, key, view, base, reference, threshold):
    stage_dir, record, tables = old
    entry = tables[key, view]
    relative = f"tables/{key}/{view}"
    require(entry["directory"] == relative and entry["rows"] == len(rows), f"Historical table differs: {key}/{view}")
    directory = stage_dir / relative
    receipt = directory / "table.json"
    require(file_sha(receipt) == entry["table_sha256"], f"Historical table SHA-256 mismatch: {receipt}")
    first = journal.read_batch(directory / "batch-00000.json")
    context = first["context"]
    seed, arm = key.split("/")
    wanted = {"model": key, "seed": int(seed), "arm": arm, "split": split, "stage": record["stage"],
              "view": view, "legacy_view": VIEWS[view], "family": "" if view == "clean" else view.split("-")[0],
              "branch": record.get("branch"), "threshold": threshold, "manifest_sha256": record["manifest"]["sha256"],
              "release_sha256": record["release_sha256"], "calibration_lock_sha256": record.get("calibration_lock", {}).get("sha256"),
              "weights_sha256": record["models"][key]["weights"]["sha256"], "runtime_sha256": record["runtime_sha256"]}
    require(all(context.get(field) == value for field, value in wanted.items()), f"Historical context differs: {receipt}")
    prefix, expected_batches = read_prefix(directory, rows, context, base, reference)
    require(len(prefix) == expected_batches, f"Historical table lacks committed batches: {directory}")
    locked = threshold_for(context, prefix, rows)
    require(locked == entry["threshold"] == record["models"][key]["threshold"], f"Historical threshold differs: {key}")
    replay = check_replay(directory, context, rows, prefix, locked)
    require(read_json(receipt) == table_receipt(context, prefix, rows, replay, locked),
            f"Historical table evidence differs from its receipt: {receipt}")
    return {**entry, "directory": str(stage_dir), "table": {"path": str(receipt), "sha256": entry["table_sha256"]},
            "origin": "reused-same-device", "relative": relative}
