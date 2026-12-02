"""CPU candidate verification. All images opened here are generated fixtures."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from contract import (ARMS, BASE, EXPERIMENT, HERE, INDEX, KEYS, ORIGINAL_TRAIN_SHA, PROJECT, PROTOCOL_SHA, RUNS, SEEDS,
                      TRAIN_SHA, digest, file_sha, load_lease, load_release, load_short_authorization, verify_index)
from checkpoint import adapter_digest, capture_rng, committed_records, rng_digest
from run import paired_summary
from preflight import fixture_reference, geometry_reference
from train import update_loop
from train_inputs import (assert_prompt, batches, make_plan,
                          processor_batch, training_rows)

import numpy as np
from PIL import Image
from state import gpu_lock, json_bytes
import torch


class Features(dict):
    def to(self, device):
        return {name: tensor.to(device) for name, tensor in self.items()}


class FakeProcessor:
    def __call__(self, *, text, images, return_tensors):
        values = torch.tensor([sum(image.getpixel((4, 4))) / 256 for image in images], dtype=torch.float32)
        return Features({name: values for name in KEYS})


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.randn(()))

    def forward(self, pixel_values, **kwargs):
        a = self.scale * (pixel_values * torch.rand_like(pixel_values) + random.random() + np.random.random())
        return type("Output", (), {"logits": torch.nn.functional.pad(torch.stack((a, -a), dim=1), (32, 0))[:, None, :]})


def fixture_images(root):
    (root / "images").mkdir()
    rows = []
    for i in range(32):
        identity = f"synthetic-{i}"
        path = f"images/{identity}.png"
        Image.new("RGB", (448, 448), (i * 4, 66 + i, 235 - i)).save(root / path)
        rows.append({"id": identity, "source_group_id": identity, "image_path": path,
                     "sha256": file_sha(root / path), "position": i, "source": "synthetic",
                     "generator": ("real", "fake")[i % 2], "label": i % 2})
    return rows


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="test-", dir=HERE)
        self.addCleanup(self.temporary.cleanup)
        self.temp = Path(self.temporary.name)

    def test_frozen_metadata_and_three_pair_schedules(self):
        original = PROJECT / "data/multi-generator/matched-v02/train-mix.jsonl"
        self.assertEqual(file_sha(original), ORIGINAL_TRAIN_SHA)
        converted = [json.dumps({**row, "image_path": f"images/{row['id']}.png"}, ensure_ascii=False,
                                separators=(",", ":")) + "\n" for row in map(json.loads, original.read_bytes().splitlines())]
        raw = "".join(converted).encode()
        self.assertEqual(digest(raw), TRAIN_SHA)
        rows = list(map(json.loads, raw.splitlines()))
        for seed in SEEDS:
            order, selected, result = make_plan(rows, seed)
            self.assertEqual(sorted(order), list(range(10000)))
            self.assertEqual(len(selected), 5000)
            self.assertEqual(len(result["counts"]), 30)
            self.assertEqual(result["evaluation_text_intersection"], [])
        self.assertEqual(RUNS, ((20261111, "T-mix"), (20261111, "N-mix"), (20261112, "T-mix"),
                                (20261112, "N-mix"), (20261113, "T-mix"), (20261113, "N-mix")))

    def test_geometry_reference(self):
        self.assertEqual(geometry_reference()["count"], 960)

    def test_v02_fixture_runs_production_loader(self):
        result = fixture_reference()
        self.assertEqual(len(result["train_pairs"]), 8)
        self.assertEqual(len(result["unselected"]), 4)
        self.assertEqual(len(result["invalid_arms_rejected"]), 5)

    def test_ordered_spawn_render_and_five_real_processor_keys(self):
        from model import PROMPT
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained("./models/Qwen3.5-2B", local_files_only=True)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert_prompt(processor, prompt)
        rows = fixture_images(self.temp)
        order, selected, _ = make_plan(rows, SEEDS[0], production=False)
        ordered = [rows[i] for i in order]

        def read(arm, workers):
            result = []
            for step, (_, images, samples) in enumerate(batches(self.temp, ordered, arm, SEEDS[0], selected, workers), 1):
                _, evidence = processor_batch(processor, prompt, images)
                self.assertEqual(set(evidence["keys"]), KEYS)
                self.assertEqual(len(samples), 8)
                result.append({"step": step, "lr": 1, "samples": samples, "processor": evidence})
            return result

        left, right = {}, {}
        for arm in ARMS:
            left[arm], right[arm] = read(arm, 0), read(arm, 4)
            self.assertEqual(left[arm], right[arm])
        t, n = (right[arm] for arm in ARMS)
        summary = paired_summary(t, n)
        self.assertEqual(summary["slots"], 32)
        self.assertNotEqual(*summary["ordered_pixels_sha256"].values())
        self.assertEqual(sum(n for k, n in summary["cells"].items() if k.endswith("/clean")), 16)
        n[0]["samples"][0]["label"] ^= 1
        with self.assertRaisesRegex(ValueError, "slots, labels"):
            paired_summary(t, n)
        n[0]["processor"]["keys"]["input_ids"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "processor contract"):
            paired_summary(t, n)
        self.assertFalse(torch.cuda.is_initialized())

    def test_checkpoint_resume_matches_uninterrupted_cpu_updates(self):
        fixture = self.temp / "fixture"
        fixture.mkdir()
        rows = fixture_images(fixture)
        for arm in ARMS:
            order, selected, _ = make_plan(rows, SEEDS[0], production=False)
            identity = {"arm": arm, "seed": SEEDS[0], "workers": 0, "target_step": 4}

            def execute(path, attempt, *, resume=False, until=None, identity=identity):
                random.seed(1)
                np.random.seed(1)
                torch.manual_seed(1)
                model = TinyModel()
                parameters = dict(model.named_parameters())
                optimizer = torch.optim.AdamW(parameters.values(), weight_decay=0)
                initial = {"adapter_sha256": adapter_digest(parameters), "rng_sha256": rng_digest(capture_rng(False))}
                progress = update_loop(path, attempt, identity, fixture, rows, order, selected, model, FakeProcessor(), "synthetic",
                                       ["synthetic"], parameters, optimizer, initial, torch.device("cpu"),
                                       interval=2, resume=resume, until=until)
                state = optimizer.state[model.scale]
                return progress, adapter_digest(parameters), adapter_digest(state), rng_digest(capture_rng(False))

            full, interrupted = self.temp / f"full-{arm}", self.temp / f"interrupted-{arm}"
            full.mkdir()
            interrupted.mkdir()
            direct = execute(full, "direct")
            cut = execute(interrupted, "first", until=2)[0]
            log_path = interrupted / cut["logs"][0]["file"]
            with log_path.open("ab") as stream:
                stream.write(b"uncommitted record from the interrupted process\n")
            restored = execute(interrupted, "second", resume=True)
            self.assertEqual(direct[1:], restored[1:])

            def stable(result, path):
                progress = result[0]
                return [{k: v for k, v in r.items() if k != "elapsed_seconds"}
                        for r in committed_records(path, progress["logs"], order, 4)]

            self.assertEqual(stable(direct, full), stable(restored, interrupted))
            self.assertEqual(restored[0]["next_cursor"], 32)
            self.assertTrue((interrupted / cut["checkpoint"]["file"]).is_file())
            with self.assertRaisesRegex(ValueError, "Resume identity"):
                execute(interrupted, "different", resume=True, identity={**identity, "arm": "wrong"})
            tampered = log_path.read_bytes()
            log_path.write_bytes(b"!" + tampered[1:])
            with self.assertRaisesRegex(ValueError, "log prefix"):
                execute(interrupted, "tampered", resume=True)

    def test_training_split_and_processor_boundary_rejects_wrong_inputs(self):
        (self.temp / "calibration.jsonl").touch()
        (self.temp / "train-mix.jsonl").touch()
        (self.temp / "images").mkdir()
        with self.assertRaisesRegex(ValueError, "isolated training"):
            training_rows(self.temp)
        (self.temp / "calibration.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "Manifest SHA-256 mismatch"):
            training_rows(self.temp)
        with self.assertRaisesRegex(ValueError, "Processor keys"):
            processor_batch(lambda **_: {"input_ids": torch.zeros(8, 1)}, "fixture", [])

    def test_release_and_lease_cannot_cross_experiment_stage_or_digest(self):
        verify_index(file_sha(INDEX))

        def pin(name, value):
            path = self.temp / name
            path.write_bytes(json_bytes(value))
            return {"path": str(path), "sha256": file_sha(path)}

        freeze = pin("freeze.json", {"status": "synthetic"})
        runtime = {"synthetic": True}
        indexed = file_sha(INDEX)
        admission = {"schema": "tn-mix-train-admission-v2", "experiment": EXPERIMENT, "status": "pass",
                     "protocol_sha256": PROTOCOL_SHA,
                     "freeze_sha256": freeze["sha256"], "code_index_sha256": indexed,
                     "train_manifest_sha256": TRAIN_SHA, "runtime": runtime}
        release = {"schema": "tn-mix-release-v1", "experiment": EXPERIMENT, "stage": "formal-train", "series": "test-one",
                   "train_manifest_sha256": TRAIN_SHA, "code_index_sha256": indexed, "freeze": freeze,
                   "admission": pin("admission.json", admission), "expected_runtime": runtime}
        proof = pin("release.json", release)
        self.assertEqual(load_release(Path(proof["path"]), proof["sha256"], "test-one"), release)
        for field, value in {"experiment": "a0-b-free", "stage": "evaluate", "series": "other",
                             "train_manifest_sha256": "1" * 64}.items():
            invalid = pin("different.json", {**release, field: value})
            with self.assertRaisesRegex(ValueError, "dedicated T/N"):
                load_release(Path(invalid["path"]), invalid["sha256"], "test-one")
        invalid_admission = pin("invalid-admission.json", {**admission, "status": "pending"})
        invalid = pin("different.json", {**release, "admission": invalid_admission})
        with self.assertRaisesRegex(ValueError, "admission"):
            load_release(Path(invalid["path"]), invalid["sha256"], "test-one")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_release(Path(proof["path"]), "1" * 64, "test-one")
        now = datetime.now(timezone.utc)
        lease = {"schema": "tn-mix-gpu-lease-v1", "experiment": EXPERIMENT, "stage": "formal-train", "series": "test-one",
                 "release_sha256": proof["sha256"], "host": os.getenv("COMPUTERNAME", ""),
                 "gpu_uuid": "GPU-REDACTED",
                 "valid_from_utc": (now - timedelta(minutes=1)).isoformat(),
                 "valid_until_utc": (now + timedelta(minutes=1)).isoformat()}
        leased = pin("lease.json", lease)
        self.assertEqual(load_lease(Path(leased["path"]), leased["sha256"], "test-one", proof["sha256"]), lease)
        with self.assertRaisesRegex(ValueError, "another release"):
            load_lease(Path(leased["path"]), leased["sha256"], "test-one", "0" * 64)
        invalid = pin("old-lease.json", {**lease, "valid_until_utc": now.isoformat()})
        with self.assertRaisesRegex(ValueError, "outside its UTC window"):
            load_lease(Path(invalid["path"]), invalid["sha256"], "test-one", proof["sha256"])

        cpu = {"schema": "tn-mix-cpu-preflight-v2", "experiment": EXPERIMENT, "status": "pass", "cuda_initialized": False,
               "protocol_sha256": PROTOCOL_SHA, "train_manifest_sha256": TRAIN_SHA, "code_index_sha256": indexed}
        grant = {**{k: lease[k] for k in ("host", "gpu_uuid", "valid_from_utc", "valid_until_utc")},
                 "schema": "tn-mix-short-train-authorization-v2", "experiment": EXPERIMENT, "stage": "short-train-admission",
                 "attempt": "synthetic", "protocol_sha256": PROTOCOL_SHA, "train_manifest_sha256": TRAIN_SHA,
                 "code_index_sha256": indexed, "freeze": freeze, "cpu_preflight": pin("cpu.json", cpu),
                 "a0_gpu_released": True, "model_path": str(self.temp)}
        signed = pin("short.json", grant)
        self.assertEqual(load_short_authorization(Path(signed["path"]), signed["sha256"]), grant)
        self.assertFalse(torch.cuda.is_initialized())
        for change, message in (({"a0_gpu_released": False}, "A0 retains"), ({"stage": "formal-train"}, "dedicated"),
                                ({"cpu_preflight": pin("unready.json", {**cpu, "cuda_initialized": True})}, "CPU preflight")):
            invalid = pin("wrong-short.json", {**grant, **change})
            with self.assertRaisesRegex(ValueError, message):
                load_short_authorization(Path(invalid["path"]), invalid["sha256"])

    def test_old_gpu_lock_excludes_another_process_and_releases(self):
        archived = f"import sys; sys.path.insert(0, {str(BASE)!r}); from state import gpu_lock\nwith gpu_lock(): print('acquired')"
        original = {name: os.environ.get(name) for name in ("TEMP", "TMP", "TMPDIR")}
        cached = tempfile.tempdir
        for key in original:
            os.environ[key] = str(self.temp)
        tempfile.tempdir = str(self.temp)
        try:
            with gpu_lock():
                denied = subprocess.run([sys.executable, "-B", "-c", archived], capture_output=True, text=True)
                self.assertNotEqual(denied.returncode, 0)
                self.assertIn("msvcrt.locking", denied.stderr)
            allowed = subprocess.run([sys.executable, "-B", "-c", archived], capture_output=True, text=True, check=True)
            self.assertEqual(allowed.stdout.strip(), "acquired")
        finally:
            tempfile.tempdir = cached
            for key, value in original.items():
                if value is None:
                    os.environ.pop(key)
                else:
                    os.environ[key] = value


if __name__ == "__main__":
    unittest.main(verbosity=2)
