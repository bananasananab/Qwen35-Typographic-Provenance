"""Local checks against the staged manifests and a small CPU-only model fixture."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from unittest import TestCase, main, mock

import torch

import calibration
from images import load_manifest, ordered_batches
import run
from state import artifact, read_json, seed_all, sha256, write_json


HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent
PROJECT = RELEASE.parents[1]
EVIDENCE = PROJECT / "runs/single_generator/runs/c-v05-attempt-01"


class Batch(dict):
    def to(self, device):
        return Batch({name: tensor.to(device) for name, tensor in self.items()})


def processor(*, text, images, return_tensors):
    return Batch(x=torch.tensor([[v / 255 for v in image.getpixel((17, 17))] for image in images]))


class TinyDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Module()
        self.projection.a = torch.nn.Parameter(torch.randn(2, 3))
        self.projection.b = torch.nn.Parameter(torch.zeros(2, 2))

    def gradient_checkpointing_enable(self, *, gradient_checkpointing_kwargs):
        assert gradient_checkpointing_kwargs == {"use_reentrant": False}

    def forward(self, x, *, use_cache, logits_to_keep):
        assert not use_cache and logits_to_keep == 1
        x = torch.nn.functional.dropout(x, p=0.05, training=self.training)
        ab = x @ self.projection.a.T @ self.projection.b.T
        logits = torch.cat((x.new_zeros((len(x), 32)), ab), dim=-1).unsqueeze(1)
        return argparse.Namespace(logits=logits)


def stage_release(folder, release, *, train_images=False):
    description = read_json(RELEASE / "data-release-v01.json")[release]
    with tarfile.open(RELEASE / description["file"]) as archive:
        for name, spec in description["manifests"].items():
            (folder / name).write_bytes(archive.extractfile(name).read())
            rows = load_manifest(folder, name.removesuffix(".jsonl"), spec["release_sha256"])
        if train_images:
            members = {rows[index]["image_path"] for index in run.probe_positions(rows)}
            (folder / "images").mkdir()
            for name in members:
                (folder / name).write_bytes(archive.extractfile(name).read())
        if release == "evaluation":
            external = (folder / "external-test.jsonl").read_bytes().splitlines()
            fresh_path = PROJECT / "data/multi-generator/matched-v02/external-test-fresh.jsonl"
            fresh = [json.loads(line) for line in fresh_path.read_bytes().splitlines()]
            for row in fresh:
                row["image_path"] = f"images/{row['id']}.png"
            actual = [json.loads(line) for line in external]
            assert [row for row in actual if not row["historical_scene"]] == fresh
    return rows


class RunnerTests(TestCase):
    def test_original_slots_and_portable_weights(self):
        original = PROJECT / "src/core"
        package_receipt = read_json(EVIDENCE / "fingerprint.json")
        self.assertEqual(sha256(original / "package-manifest.json"), package_receipt["stable"]["package_manifest_sha256"])
        self.assertEqual(sha256(original / "model.py"), sha256(HERE / "model.py"))
        old = [json.loads(row) for row in (original / "manifest-train.jsonl").read_bytes().splitlines()]
        with TemporaryDirectory(dir=HERE) as temp:
            new = stage_release(Path(temp), "train")
        unchanged = []
        for position, (before, after) in enumerate(zip(old, new, strict=True)):
            self.assertEqual((position, before["label"]), (after["position"], after["label"]))
            if after["id"] == before["id"]:
                self.assertEqual(before["processed_sha256"], after["sha256"])
                unchanged.append(before["label"])
        self.assertEqual((unchanged.count(0), unchanged.count(1)), (5000, 1000))
        models = []
        for seed in run.SEEDS:
            receipt = read_json(EVIDENCE / f"stages/c-{seed}-train.receipt.json")
            log_path = EVIDENCE / f"c-{seed}-train/train-log.jsonl"
            self.assertEqual(sha256(log_path), receipt["outputs"][1]["sha256"])
            events = [json.loads(row) for row in log_path.read_bytes().splitlines()]
            self.assertEqual([row["step"] for row in events], list(range(1, 1251)))
            schedule = [item for row in events for item in row["schedule"]]
            self.assertEqual([item["index"] for item in schedule], run.training_order(seed))
            for item in schedule:
                self.assertEqual(item["geometry"], {})
                self.assertEqual((item["id"], item["label"]), (old[item["index"]]["id"], old[item["index"]]["label"]))
            weight = PROJECT / f"outputs/typo-defense-c-{seed}-v01.pt"
            self.assertEqual(sha256(weight), receipt["outputs"][0]["sha256"])
            saved = run.legacy_weights(weight, seed, sha256(weight))
            models.append((saved["modules"], {key: (value.shape, value.dtype) for key, value in saved["state"].items()}))
        self.assertEqual(models[0], models[1])
        self.assertEqual(models[1], models[2])
        self.assertEqual(run.learning_rate(0), 1e-4 * (1 / 38))
        self.assertEqual(run.learning_rate(37), 1e-4)
        self.assertEqual(run.learning_rate(1249), 1e-4 * (.5 * (1 + math.cos(math.pi * 1211 / 1212))))

    def test_ordered_parallel_pixels_and_scoring_tail(self):
        with TemporaryDirectory(dir=HERE) as temp:
            folder = Path(temp)
            rows = stage_release(folder, "train", train_images=True)
            selected = [rows[index] for index in run.probe_positions(rows)][:9]
            for view in ("clean", "matched"):
                serial = ordered_batches(folder, selected, view, 0, run.SEEDS[0], 8)
                parallel = ordered_batches(folder, selected, view, 2, run.SEEDS[0], 8)
                for index, ((rows1, images1), (rows2, images2)) in enumerate(zip(serial, parallel, strict=True)):
                    self.assertEqual(rows1, rows2)
                    self.assertEqual([im.tobytes() for im in images1], [im.tobytes() for im in images2])
                    logits = torch.tensor([[1., 1.] for _ in rows2])
                    results = list(run.prediction_rows(rows2, images2, logits, {}, index, threshold=0.))
                    self.assertTrue(all(row["prediction"] == 0 for row in results))
                    self.assertTrue(all(row["batch_size"] == (8 if index == 0 else 1) for row in results))

    def test_interrupted_training_can_resume_with_identical_tensor_state(self):
        with TemporaryDirectory(dir=HERE) as temp:
            root = Path(temp)
            rows = stage_release(root, "train", train_images=True)
            seed = run.SEEDS[0]
            identity = {"target_step": run.SMOKE_STEPS}
            device = torch.device("cpu")

            def fresh():
                return TinyDetector(), ["projection"], processor, "test prompt"

            def execute(path):
                seed_all(seed)
                args = argparse.Namespace(dataset=root, out=path, arm="mix", seed=seed, command="smoke", workers=0)
                run.train(args, rows, identity, path / "smoke-receipt.json", *fresh(), device, fresh)

            clean, interrupted = root / "clean", root / "interrupted"
            clean.mkdir()
            interrupted.mkdir()
            rate = run.learning_rate

            def interrupt(step):
                if step == 1:
                    raise RuntimeError("fixture interruption")
                return rate(step)

            with mock.patch.object(run, "CHECKPOINT_INTERVAL", 1):
                execute(clean)
                with mock.patch.object(run, "learning_rate", side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
                        execute(interrupted)
                self.assertEqual(read_json(interrupted / "progress.json")["step"], 1)
                execute(interrupted)
            clean_state = torch.load(clean / "smoke-weights.pt", map_location="cpu", weights_only=True)["state"]
            resumed_state = torch.load(interrupted / "smoke-weights.pt", map_location="cpu", weights_only=True)["state"]
            self.assertTrue(all(torch.equal(clean_state[name], resumed_state[name]) for name in clean_state))
            self.assertEqual(sha256(clean / "train-probe.jsonl"), sha256(interrupted / "train-probe.jsonl"))
            self.assertEqual([log["end_step"] for log in read_json(interrupted / "smoke-receipt.json")["logs"]], [1, 2])

    def test_calibration_locks_six_weights_and_requires_expected_digest(self):
        self.assertEqual(calibration.select_threshold([0, 1], [1., 1.]), float("-inf"))
        self.assertEqual(calibration.select_threshold([0, 1, 0], [-1., 0., 1.]), -.5)
        self.assertEqual(calibration.select_threshold([0, 0, 1, 1], [-2., -1., 1., 2.]), 0.)
        with TemporaryDirectory(dir=HERE) as temp:
            root = Path(temp)
            release = read_json(RELEASE / "data-release-v01.json")
            stage_release(root, "evaluation")
            rows = stage_release(root, "calibration")
            manifest_sha = release["calibration"]["manifests"]["calibration.jsonl"]["release_sha256"]
            freeze = "b" * 64
            for key in calibration.MODELS:
                seed, arm = key.split("/")
                folder = root / key / "calibration-clean"
                folder.mkdir(parents=True)
                predictions = folder / "scores.jsonl"
                pixel = "a" * 64
                with predictions.open("wb") as stream:
                    for index, row in enumerate(rows):
                        value = float(2 * row["label"] - 1)
                        stream.write(run.json_bytes({**row, "seed": int(seed), "arm": arm, "split": "calibration",
                                                     "view": "clean", "batch_size": 16, "batch_index": index // 16,
                                                     "batch_position": index % 16, "pixel_sha256": pixel,
                                                     "logit_a": 0., "logit_b": value, "score": value}))
                receipt = {"status": "complete", "rows": len(rows), "scores": artifact(predictions),
                           "ordered_pixels_sha256": hashlib.sha256(bytes.fromhex(pixel) * len(rows)).hexdigest(),
                           "run": {"command": "score", "split": "calibration", "view": "clean",
                                   "seed": int(seed), "arm": arm, "batch_size": 16,
                                   "freeze_sha256": freeze, "manifest_sha256": manifest_sha,
                                   "runtime": {"fixture": "CPU"}, "weights_sha256": "c" * 64}}
                write_json(folder / "score-receipt.json", receipt)
            lock = root / "lock.json"
            args = argparse.Namespace(dataset=root, manifest_sha256=manifest_sha, out=lock,
                                      freeze_sha256=freeze, scores_root=root, calibration_lock=lock)
            calibration.lock_calibration(args)
            args.calibration_lock_sha256 = sha256(lock)
            self.assertEqual({item["threshold"] for item in calibration.load_lock(args)["models"].values()}, {0.})
            args.calibration_lock_sha256 = "0" * 64
            with self.assertRaisesRegex(ValueError, "Calibration lock SHA-256 differs"):
                calibration.load_lock(args)


if __name__ == "__main__":
    main()
