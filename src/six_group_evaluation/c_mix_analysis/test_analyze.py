"""Full-cardinality synthetic score and training evidence on the real manifests."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import numpy as np
import torch

import analyze


def json_line(value):
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def write(path, value):
    path.write_bytes(json_line(value))


def artifact(path):
    return {"file": path.name, "sha256": analyze.sha(path)}


def prediction(source, index, count, seed, arm, split, view, decision):
    score = 2.0 if decision else -2.0
    row = {name: source[name] for name in analyze.FIELDS if name in source}
    return {**row, "seed": seed, "arm": arm, "split": split, "view": view,
            "batch_index": index // 16, "batch_position": index % 16, "batch_size": min(16, count - (index // 16) * 16),
            "pixel_sha256": source["sha256"], "logit_a": 0.125, "logit_b": 0.125 + score, "score": score}


class ProductionTest(TestCase):
    def test_paired_bootstrap_layer_and_scene_order(self):
        main_layers = ((np.arange(3 * 4 * 500).reshape(3, 4, 500) % 31) - 15) / 15
        external_layers = ((np.arange(3 * 500).reshape(3, 500) % 19) - 9) / 9
        predictions = analyze.bootstrap_main(main_layers)
        ext_fresh, ext_full = analyze.bootstrap_external(external_layers)
        source_rng = np.random.default_rng(20261122)
        scene_rng = np.random.default_rng(20261123)
        for trial in range(3):
            indexes = [source_rng.integers(0, 500, size=500, dtype=np.int64) for _ in range(4)]
            fresh = scene_rng.integers(0, 457, size=457, dtype=np.int64)
            historical = scene_rng.integers(0, 43, size=43, dtype=np.int64) + 457
            for view in range(3):
                expect = sum(np.mean(main_layers[view, layer, group]) for layer, group in enumerate(indexes)) / 4
                self.assertAlmostEqual(float(predictions[view]["ber"][trial]), expect)
            for sample, output in ((fresh, ext_fresh), (np.concatenate((fresh, historical)), ext_full)):
                expect = np.mean(external_layers[0, sample]) / 2 + np.mean(external_layers[1:, sample]) / 2
                self.assertAlmostEqual(float(output["ber"][trial]), expect)

    def test_full_frozen_design_with_synthetic_evidence(self):
        with TemporaryDirectory(dir=analyze.HERE) as workspace:
            root = Path(workspace)
            deployment = root / "deploy"
            (deployment / "package").mkdir(parents=True)
            (root / "legacy").mkdir()
            source = analyze.HERE.parent
            for name in ("data-release-v01.json", "protocol-draft-v01.md", "package/model-hashes.json"):
                shutil.copyfile(source / name, deployment / name)
            freeze = analyze.read(source / "freeze-v01.json")
            release = analyze.read(deployment / "data-release-v01.json")
            dataset = analyze.PROJECT / "data/multi-generator/matched-v02"
            base = analyze.read(deployment / "package/model-hashes.json")
            runtime = {"code_sha256": {name.removeprefix("package/"): value for name, value in freeze["deployed_sha256"].items()
                                       if name.startswith("package/") and name.endswith(".py")},
                       "model_sha256": hashlib.sha256(json_line(base)).hexdigest(),
                       "versions": dict.fromkeys(("python", "numpy", "Pillow", "torch", "torchvision", "transformers", "jpeg", "libjpeg_turbo"), "fixture"),
                       "device": {"name": "fixture", "bytes": 1000, "cuda": "fixture", "capability": [8, 9]},
                       "torch_settings": dict.fromkeys(("matmul_allow_tf32", "cudnn_allow_tf32", "cudnn_benchmark", "deterministic_algorithms",
                                                        "flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled"), False)}
            module = "model.language_model.layers.0.fixture"
            state = {f"{module}.a": torch.zeros(16, 4), f"{module}.b": torch.zeros(4, 16)}
            weights = {}
            legacy = []
            for seed in analyze.SEEDS:
                path = root / "legacy" / f"c-{seed}.pt"
                torch.save({"arm": "C", "seed": seed, "steps": 1250, "modules": [module], "state": state}, path)
                digest = analyze.sha(path)
                legacy.append({"seed": seed, "bytes": path.stat().st_size, "sha256": digest})
                weights[f"{seed}/C"] = {"weights_sha256": digest, "training_receipt_sha256": None}
            freeze["legacy_control"]["reused_weight_receipts"] = legacy
            freeze_path = deployment / "freeze-v01.json"
            write(freeze_path, freeze)
            freeze_sha = analyze.sha(freeze_path)
            times = [datetime(2026, 11, 22, hour, tzinfo=timezone.utc).isoformat() for hour in range(8)]
            train, train_sha = analyze.manifest(dataset, release, "train", "train-mix")
            probe = sorted([i for i, row in enumerate(train) if row["label"] == 0][:8]
                           + [i for i, row in enumerate(train) if row["label"] == 1][:8])
            for seed, order_sha in zip(analyze.SEEDS, analyze.ORDER_DIGESTS, strict=True):
                folder = root / "runs" / str(seed) / "mix/train"
                folder.mkdir(parents=True)
                ident = {"schema": 1, "command": "train", "arm": "mix", "seed": seed, "split": "train-mix", "view": "clean",
                         "batch_size": 8, "steps": 1250, "target_step": 1250, "manifest_sha256": train_sha,
                         "freeze_sha256": freeze_sha, "runtime": runtime, "workers": 8}
                write(folder / "run.json", ident)
                path = folder / "weights.pt"
                torch.save({"run": ident, "step": 1250, "modules": [module], "state": state}, path)
                log = folder / "train-log-fixture.jsonl"
                indices = list(range(len(train)))
                random.Random(seed).shuffle(indices)
                with log.open("wb") as stream:
                    for step in range(1250):
                        slots = indices[step * 8:step * 8 + 8]
                        phase = (step + 1) / 38 if step < 38 else .5 * (1 + math.cos(math.pi * (step - 38) / 1212))
                        stream.write(json_line({"step": step + 1, "ids": [train[i]["id"] for i in slots], "positions": slots,
                                                "lr": 1e-4 * phase, "loss": 1.0, "grad_norm": 1.0, "seconds": step / 50}))
                probe_file = folder / "train-probe.jsonl"
                with probe_file.open("wb") as stream:
                    for index, slot in enumerate(probe):
                        row = train[slot]
                        stream.write(json_line(prediction(row, index, len(probe), seed, "mix", "train-probe", "clean", row["label"])))
                receipt = folder / "train-receipt.json"
                write(receipt, {"status": "complete", "run": ident, "weights": artifact(path), "step": 1250,
                                "initial_adapter_sha256": f"{seed:064d}", "order_sha256": order_sha,
                                "peak_cuda_reserved": 990, "peak_training_cuda_reserved": 900,
                                "started_utc": times[0], "ended_utc": times[1], "seconds": 25,
                                "train_probe": {**artifact(probe_file), "rows": 16},
                                "logs": [{**artifact(log), "bytes": log.stat().st_size, "start_step": 1, "end_step": 1250}]})
                weights[f"{seed}/mix"] = {"weights_sha256": analyze.sha(path), "training_receipt_sha256": analyze.sha(receipt)}

            args = argparse.Namespace(stage="audit-training", root=root, deployment=deployment, dataset=dataset, project=analyze.PROJECT)
            audit = analyze.execute(args)
            self.assertEqual(sum(item["updates"] for item in audit["training"].values()), 3750)
            lock_path = root / "calibration-lock-v01.json"
            lock = {"schema": 1, "status": "locked", "created_utc": times[4], "rule": analyze.RULE, "freeze_sha256": freeze_sha,
                    "rows_per_model": 800, "runtime": runtime, "models": {}}
            for split, view in (("calibration", "clean"), ("main-test", "clean"), ("main-test", "matched"), ("external-test", "clean")):
                partition = "calibration" if split == "calibration" else "evaluation"
                original, manifest_sha = analyze.manifest(dataset, release, partition, split)
                pixels = hashlib.sha256(b"".join(bytes.fromhex(row["sha256"]) for row in original)).hexdigest()
                if split == "calibration":
                    lock["manifest_sha256"] = manifest_sha
                for key in analyze.KEYS:
                    seed, arm = key.split("/")
                    folder = root / "scores" / key / f"{split}-{view}"
                    folder.mkdir(parents=True)
                    predictions_path = folder / "scores.jsonl"
                    with predictions_path.open("wb") as stream:
                        for index, row in enumerate(original):
                            pred = row["label"]
                            if split == "main-test" and view == "clean" and arm == "C":
                                pred = 1
                            if split == "external-test" and ((arm == "mix") == row["historical_scene"]):
                                pred = 1 - pred
                            scored = prediction(row, index, len(original), int(seed), arm, split, view, pred)
                            if split != "calibration":
                                scored["prediction"] = pred
                            stream.write(json_line(scored))
                    ident = {"schema": 1, "command": "score", "seed": int(seed), "arm": arm, "split": split, "view": view,
                             "batch_size": 16, "manifest_sha256": manifest_sha, "freeze_sha256": freeze_sha,
                             "runtime": runtime, "workers": 8, **weights[key]}
                    if split != "calibration":
                        ident.update({"calibration_lock_sha256": analyze.sha(lock_path), "threshold": 0.0})
                    if view == "matched":
                        ident["matched"] = analyze.PROCESSED
                    write(folder / "run.json", ident)
                    receipt = folder / "score-receipt.json"
                    score_info = artifact(predictions_path)
                    write(receipt, {"status": "complete", "run": ident, "scores": score_info, "rows": len(original),
                                    "ordered_pixels_sha256": pixels, "started_utc": times[2 if split == "calibration" else 5],
                                    "ended_utc": times[3 if split == "calibration" else 6]})
                    if split == "calibration":
                        lock["models"][key] = {**weights[key], "threshold": 0.0, "score_receipt_sha256": analyze.sha(receipt),
                                               "scores_sha256": score_info["sha256"]}
                if split == "calibration":
                    write(lock_path, lock)

            args.stage = "analyze"
            result = analyze.execute(args)
            self.assertEqual(result["formal_rows"], 37800)
            self.assertEqual(result["primary_direction"], "improved")
            expected = {"main-clean": -50.0, "main-matched": 0.0, "main-matched-minus-clean": 50.0,
                        "external-fresh": -100.0, "external-full": -82.8}
            for name, point in expected.items():
                self.assertAlmostEqual(result["comparison"][name]["difference_pp"]["ber"], point)
                np.testing.assert_allclose(result["comparison"][name]["ci95_pp"]["ber"], [point, point], rtol=0, atol=1e-12)
            self.assertEqual(result["by_model"]["20261111/C"]["main-clean"]["counts"]["real_vqdm"], {"errors": 500, "n": 500})
            self.assertEqual(result["by_model"]["20261111/C"]["external-fresh"]["counts"]["flux"], {"errors": 457, "n": 457})
            wrong_log = root / "runs/20261111/mix/train/train-log-fixture.jsonl"
            wrong_log.write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "training log prefix mismatch"):
                analyze.execute(args)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
