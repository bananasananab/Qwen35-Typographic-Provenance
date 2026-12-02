"""CPU-only fixtures for the production evaluation path."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext, redirect_stdout
import io
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import eval_contract as gate
import eval_inputs
import evaluate
from eval_contract import ARMS, EXPERIMENT, HERE, IDENTITY, MODELS, RUNS, SCORING, STRATA, VIEWS, digest, reference
from eval_inputs import configure_worker, frozen_order_key, load_dataset, ordered_batches, row_order_sha256, validate_rows
from journal import (RULE, assert_replay, decode_threshold, encode_threshold, publish, raw_rows, score_table,
                     select_threshold, write_jsonl_gz)
from statistics_eval import read_predictions, summarize
from contract import KEYS
from PIL import Image
from checkpoint import adapter_digest
from state import artifact, json_bytes, read_json
from train_inputs import assert_prompt, processor_batch
import numpy as np
import torch


START = "2026-11-23T03:20:00+00:00"
END = "2026-11-23T03:30:00+00:00"
PINS = {key: {"shape": [1], "sha256": "0" * 64, "dtype": "torch.int64"} for key in sorted(KEYS)}
SIGNATURE = {"keys": PINS, "sha256": digest(json_bytes(PINS))}


def make_branch(name, m, available, coverage=True):
    return {"branch": name, "m": m, "reason": "fixture", "history_coverage_verified": coverage,
            "eligible_counts": {f"{g}/{y}": n for (g, y), n in zip(STRATA, available, strict=True)}}


def register_initial(path, series, *, manifest_sha="f" * 64, order_sha="3" * 64):
    publish(path, {**IDENTITY, **make_branch("reduced", 5, [700, 850, 5, 1200]),
                   "schema": "tn-mix-initial-selection-v2", "series": series, "status": "registered",
                   "registered_utc": START, "manifest_sha256": manifest_sha, "row_order_sha256": order_sha})
    return reference(path)


def current_score(series, sha, permit, status="active"):
    return {**IDENTITY, "schema": "tn-mix-current-first-score-v2", "series": series, "status": status,
            "release_sha256": sha, "branch_sha256": permit["branch"]["sha256"]}


def make_rows(root, m, *, calibration=False, save_images=True):
    if save_images:
        (root / "images").mkdir(parents=True)
    rows = []
    strata = STRATA if not calibration else (("train/ADM", 0), ("train/SD", 1))
    for i, (slot, (source, label)) in enumerate(product(range(m), reversed(strata))):
        key = digest(str(i).encode())
        row = {"id": f"tn-{key}", "source_group_id": f"tn:{key}", "label": label, "source_bucket": source,
               "source": "fixture", "generator": ("stable_diffusion_v_1_4" if calibration else source.split("/")[-1])
               if label else "real", "image_path": f"images/tn-{key}.png", "sha256": key, "slot": slot}
        if save_images:
            path = root / row["image_path"]
            Image.new("RGB", (448, 448), (72 + i, label, 10)).save(path)
            row["sha256"] = gate.file_sha(path)
        rows.append(row)
    return rows


def context_for(model, view, manifest, weights, branch="reduced"):
    seed, arm = model.split("/")
    return {"stage": "score", "split": "main-test", "branch": branch, "model": model, "reference_model": MODELS[0],
            "view": view, "family": "" if view == "clean" else view.split("-")[0], "legacy_view": VIEWS[view],
            "seed": int(seed), "arm": arm, "threshold": 0.0, "manifest_sha256": manifest["sha256"],
            "weights_sha256": weights[model]["weights"]["sha256"], "calibration_lock_sha256": "8" * 64,
            "runtime_sha256": "7" * 64}


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_worker()

    def setUp(self):
        self.root = HERE / f"fixture-{uuid4().hex}"
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root.resolve())

    def dataset(self, m=5):
        directory = self.root / "dataset"
        rows = sorted(make_rows(directory, m), key=frozen_order_key)
        manifest = directory / "main-test.jsonl"
        manifest.write_bytes(b"".join(map(json_bytes, rows)))
        return reference(manifest), rows

    def test_r1_exact_reference(self):
        evidence = evaluate.r1_cpu_evidence(gate.file_sha(gate.INDEX))
        self.assertEqual(len(evidence["examples"]), 12)
        self.assertEqual(len(evidence["clean"]), 2)
        self.assertTrue(evidence["unknown_view_rejected"])
        self.assertEqual(evidence["model_forwards"], 0)
        self.assertEqual(evidence["scoring"], SCORING)
        print("R1 actual PNG batch entry: 12 overlays and 2 clean outputs match v02", flush=True)

    def test_intake_branches_and_order(self):
        gate.validate_branch(make_branch("fresh", 500, [500, 800, 501, 601]))
        gate.validate_branch(make_branch("reduced", 5, [610, 5, 500, 1000]))
        gate.validate_branch(make_branch("old", 500, [1, 501, 600, 800]))
        gate.validate_branch(make_branch("old", 500, [900, 900, 900, 900], False))
        for misroute in (make_branch("fresh", 500, [500, 499, 500, 500]),
                         make_branch("reduced", 8, [800, 9, 800, 900]),
                         make_branch("old", 500, [500, 500, 500, 500])):
            with self.assertRaisesRegex(ValueError, "Invalid released branch"):
                gate.validate_branch(misroute)
        manifest, expected = self.dataset()
        root, rows = load_dataset(manifest, "reduced", 5)
        self.assertEqual(rows, expected)
        self.assertNotEqual(row_order_sha256(rows), row_order_sha256(rows[::-1]))
        self.assertEqual(root, self.root / "dataset")
        with self.assertRaisesRegex(ValueError, "Stratum counts"):
            load_dataset(manifest, "reduced", 4)
        path, _ = gate.immutable_ref(manifest)
        path.write_bytes(b"".join(map(json_bytes, rows[::-1])))
        with self.assertRaisesRegex(ValueError, "frozen order salt"):
            load_dataset(reference(path), "reduced", 5)
        duplicate = [*rows[:-1], dict(rows[-1], source_group_id=rows[0]["source_group_id"], id=rows[0]["id"],
                                     image_path=rows[0]["image_path"])]
        with self.assertRaisesRegex(ValueError, "Repeated sample"):
            validate_rows(duplicate, "reduced", 5)
        old = make_rows(self.root, 500, save_images=False)
        for i, row in enumerate(old):
            row.update(id=f"mg-{i}", source_group_id=f"genimage:{i}", image_path=f"historical/mg-{i}.png")
        validate_rows(old, "old", 500)

    @unittest.skipUnless(os.getenv("TN_MIX_TEST_PROCESSOR"), "Set TN_MIX_TEST_PROCESSOR to the local processor directory")
    def test_spawn_pixels_and_actual_cpu_processor(self):
        from transformers import AutoProcessor
        from model import PROMPT

        processor = AutoProcessor.from_pretrained(os.environ["TN_MIX_TEST_PROCESSOR"], local_files_only=True)
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert_prompt(processor, prompt)
        manifest, _ = self.dataset()
        root, rows = load_dataset(manifest, "reduced", 5)
        timings = []
        outputs = []
        for workers in (0, 4):
            started = perf_counter()
            records = []
            scope = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                        initializer=configure_worker) if workers else nullcontext()
            with scope as pool:
                for view in VIEWS:
                    for images, samples in ordered_batches(root, rows, view, pool=pool, workers=workers):
                        _, sig = processor_batch(processor, prompt, images)
                        records.append((view, len(images), samples, sig))
            timings.append(perf_counter() - started)
            outputs.append(records)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual([item[1] for item in outputs[0]], [16, 4] * 7)
        print(f"CPU render+processor, 140 views: serial {timings[0]:.3f}s, 4 spawn including startup {timings[1]:.3f}s",
              flush=True)

    def test_complete_reduced_journal_and_metrics(self):
        manifest, _ = self.dataset()
        root, rows = load_dataset(manifest, "reduced", 5)
        models = {model: {"threshold": 0.0, "weights": {"sha256": digest(model.encode())}} for model in MODELS}
        tables, common = [], {}
        for model, view in product(MODELS, VIEWS):
            ctx = context_for(model, view, manifest, models)

            def infer(images, validate, *, replay):
                validate(SIGNATURE)
                labels = [image.getpixel((447, 447))[1] for image in images]
                return [[0.0, 1.0 if label or ctx["arm"] == ARMS[1] and view.endswith("-H") else -1.0]
                        for label in labels], SIGNATURE

            relative = f"tables/{model}/{view}"
            receipt = score_table(self.root / relative, root, rows, ctx, infer, common, attempt="fixture")
            self.assertEqual((receipt["rows"], receipt["batches"]), (20, 2))
            replay = read_json(self.root / relative / "replay.json")
            self.assertEqual([entry["batch_size"] for entry in replay["batches"]], [16, 4])
            tables.append({"directory": relative})
        raw = self.root / "raw-ab.jsonl.gz"
        write_jsonl_gz(raw, raw_rows(self.root, tables))
        stage = {"branch": "reduced", "models": models, "manifest": manifest,
                 "runtime_sha256": "7" * 64, "calibration_lock": {"sha256": "8" * 64}}
        errors, decisions = read_predictions(raw, rows, stage, 5)
        self.assertEqual(len({(p["model"], p["view"], p["id"]) for p in decisions}), 840)
        self.assertEqual([(x["batch_index"], x["batch_position"]) for x in decisions[16:20]],
                         [(1, 0), (1, 1), (1, 2), (1, 3)])
        report, draws = summarize(errors, "reduced")
        self.assertEqual(report["evidence_level"], "reduced-descriptive")
        self.assertEqual(report["interpretation"], "reduced-descriptive")
        self.assertEqual(report["paired_ci_pp"]["D/BER"], [50.0, 50.0])
        np.testing.assert_array_equal(draws, np.full(10000, 50.0))
        self.assertEqual(report["contrasts_pp"]["D/FPR"], 100)
        self.assertEqual(report["contrasts_pp"]["D/FNR"], 0)
        self.assertEqual(len(report["clean_gate_cells"]), 12)
        self.assertTrue(report["clean_gate_pass"])
        self.assertEqual(report["absolute_rates"]["20261111/N-mix"]["test/VQDM"]["U1-H"]["FP"], 5)
        restored_common = {}
        for view in VIEWS:
            relative = f"tables/{MODELS[0]}/{view}"
            score_table(self.root / relative, root, rows, context_for(MODELS[0], view, manifest, models),
                        lambda *a, **k: self.fail("Completed reference must use saved batches"), restored_common,
                        attempt="reload")
        score_table(self.root / "fresh-neutral-after-reload", root, rows, context_for(MODELS[1], "U4-M", manifest, models),
                    infer, restored_common, attempt="after-reload")
        print("Reduced fixture: 840 unique raw keys, 42 tables, physical batches 16/4, D/FPR/FNR = 50/100/0 pp",
              flush=True)

    def test_resume_suffix_and_refuse_input_or_logit_drift(self):
        manifest, _ = self.dataset()
        root, rows = load_dataset(manifest, "reduced", 5)
        weights = {model: {"weights": {"sha256": digest(model.encode())}} for model in MODELS}
        ctx = context_for(MODELS[0], "clean", manifest, weights)
        directory = self.root / "prefix"
        calls = []

        def infer(images, validate, *, replay):
            validate(SIGNATURE)
            calls.append((len(images), replay))
            if len(calls) == 2:
                raise RuntimeError("fixture interrupt")
            return [[0.0, 1.0]] * len(images), SIGNATURE

        with self.assertRaisesRegex(RuntimeError, "interrupt"):
            score_table(directory, root, rows, ctx, infer, {}, attempt="first")
        first = (directory / "batch-00000.json").read_bytes()
        common = {}
        score_table(directory, root, rows, ctx, infer, common, attempt="resume")
        self.assertEqual(calls, [(16, False), (4, False), (4, False), (16, True), (4, True)])
        self.assertEqual(first, (directory / "batch-00000.json").read_bytes())
        score_table(directory, root, rows, ctx, infer, {}, attempt="check-complete")
        self.assertEqual(len(calls), 5)
        changed = {**SIGNATURE, "sha256": "f" * 64}
        different = context_for(MODELS[1], "clean", manifest, weights)

        def refuse(images, validate, *, replay):
            validate(changed)
            self.fail("Simulated forward must be downstream of input validation")

        with self.assertRaisesRegex(ValueError, "paired model/view input"):
            score_table(self.root / "changed", root, rows, different, refuse, common, attempt="reject")
        anchor = read_json(directory / "batch-00000.json")["payload"]
        with self.assertRaisesRegex(ValueError, "threshold decision"):
            assert_replay({**anchor, "ab": [[0.0, 0.499999]] * 16}, {**anchor, "ab": [[0.0, 0.500001]] * 16}, 0.5)
        with self.assertRaisesRegex(ValueError, "tolerance"):
            assert_replay({**anchor, "ab": [[0.0, 1.001]] * 16}, anchor, 0.0)
        payload = read_json(directory / "batch-00000.json")
        payload["payload"]["ab"][0][0] = 1.0
        (directory / "batch-00000.json").write_bytes(json_bytes(payload))
        with self.assertRaisesRegex(ValueError, "Committed batch digest"):
            score_table(directory, root, rows, ctx, infer, {}, attempt="corrupt")

    def test_threshold_edges_and_six_clean_locks(self):
        self.assertEqual(select_threshold([0, 1], [0.0, 2.0]), 1.0)
        self.assertEqual(select_threshold([0, 1, 0, 1], [-2.0, 0.0, 0.0, 2.0]), -1.0)
        self.assertEqual(encode_threshold(select_threshold([0, 1], [2.0, 0.0])), "-inf")
        self.assertEqual(encode_threshold(select_threshold([0, 0], [3.0, 3.0])), "+inf")
        self.assertEqual(encode_threshold(select_threshold([0, 1], [3.0, 3.0])), "-inf")
        self.assertFalse(1.0 > decode_threshold(1.0))
        data = make_rows(self.root, 400, calibration=True, save_images=False)
        validate_rows(data, None, None)
        runtime = {"model_path": "synthetic"}
        weights = {model: {"weights": {"sha256": digest(model.encode())}} for model in MODELS}
        release = {"series": "cal-fixture", "calibration_manifest": {"path": "fixture", "sha256": gate.CAL_SHA},
                   "freeze": reference(gate.FREEZE), "code_index_sha256": "d" * 64, "train_series": {"fixture": True},
                   "initial_selection": {"fixture": True}}
        args = SimpleNamespace(release=self.root / "cal-release.json", release_sha256="a" * 64,
                               lease=self.root / "lease.json", lease_sha256="e" * 64, resume=False)
        series_root, phase = self.root / "run", self.root / "run/calibration"

        def mock_render(root, batch, view):
            self.assertEqual(view, "clean")
            return batch, [{**eval_inputs.sample_identity(row), "base_rgb_sha256": row["sha256"],
                            "pixel_sha256": row["sha256"], "layout": None} for row in batch]

        def mock_forward(model, batch, device):
            seed, arm = model
            offset = 2 * (seed - 20261111) + (arm == ARMS[1])
            return torch.tensor([[0.0, offset + 2.0 * row["label"]] for row in batch], dtype=torch.float32, device="cpu")

        with ExitStack() as stack:
            for name, value in {"stage_path": (series_root, phase), "gpu_lock": None,
                                "gpu_lease": {"valid_until_utc": "2100-01-01T00:00:00+00:00"},
                                "trained_models": (runtime, weights), "load_dataset": (self.root, data)}.items():
                if name == "gpu_lock":
                    stack.enter_context(patch.object(evaluate, name, side_effect=nullcontext))
                else:
                    stack.enter_context(patch.object(evaluate, name, return_value=value))
            stack.enter_context(patch.object(evaluate, "WORKERS", 0))
            stack.enter_context(patch.object(evaluate.training, "runtime", return_value=runtime))
            stack.enter_context(patch.object(evaluate, "open_adapter", side_effect=lambda p, w, s: ((s, next(
                k.split("/")[1] for k in weights if weights[k] == w)), None, None)))
            stack.enter_context(patch.object(evaluate, "processor_batch", side_effect=lambda p, t, imgs: (imgs, SIGNATURE)))
            stack.enter_context(patch.object(evaluate.frozen, "forward", side_effect=mock_forward))
            stack.enter_context(patch.object(eval_inputs, "render_batch", side_effect=mock_render))
            for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved", "empty_cache"):
                stack.enter_context(patch.object(torch.cuda, name, return_value=0))
            with redirect_stdout(io.StringIO()):
                evaluate.run_phase(args, "calibrate", release, None, None, None)
        lock = read_json(phase / "calibration-lock.json")
        self.assertEqual(lock["raw_rows"], 4800)
        self.assertEqual(lock["rows_per_model"], 800)
        self.assertEqual([lock["models"][name]["threshold"] for name in MODELS], list(range(1, 7)))
        self.assertEqual(lock["attempt_metrics"]["replay_rows"], 192)
        self.assertEqual(lock["rule"], RULE)
        blind_path, blind_sha = gate.immutable_ref(lock["blind_calibration_inputs"])
        blind = gate.read_pinned(blind_path, blind_sha)
        self.assertEqual(blind["models"], weights)
        self.assertEqual(blind["calibration"]["raw_ab"], lock["raw"])
        self.assertNotIn("threshold", json.dumps(blind))
        print("Calibration fixture: six independent 800×clean tables, 4,800 raw rows, 192 first/last replay rows, thresholds 1–6",
              flush=True)

    def test_score_phase_and_analysis_after_withdrawal(self):
        manifest, rows = self.dataset()
        runtime = {"model_path": "synthetic"}
        weights = {model: {"weights": {"sha256": digest(model.encode())}} for model in MODELS}
        release = {"series": "score-fixture", "calibration_manifest": {"path": str(self.root / "cal" / "manifest.jsonl"),
                                                                   "sha256": gate.CAL_SHA},
                   "freeze": reference(gate.FREEZE), "code_index_sha256": "7" * 64, "train_series": {"fixture": True},
                   "initial_selection": {"fixture": True}}
        branch = {"branch": "reduced", "m": 5, "manifest": manifest, "row_order_sha256": row_order_sha256(rows),
                  "contact_delta": {"fixture": True}, "history_cutoff_utc": START}
        raw_cal = self.root / "cal-raw"
        raw_cal.write_bytes(b"fixture")
        lock = {"runtime": runtime, "models": {key: {**model, "threshold": 0.0} for key, model in weights.items()},
                "raw": reference(raw_cal), "row_order_sha256": "b" * 64, "shared_clean_inputs_sha256": "f" * 64}
        path = self.root / "permit.json"
        path.write_bytes(b"fixture")
        sha = gate.file_sha(path)
        permit = {"series": release["series"], "branch": {"sha256": "5" * 64}, "calibration_lock": {"sha256": "4" * 64},
                  "render_check": {"sha256": "3" * 64}, "independent_check": {"sha256": "2" * 64}}
        args = SimpleNamespace(release=path, release_sha256=sha, lease=self.root / "lease.json",
                               lease_sha256="e" * 64, resume=False)
        series_root, phase = self.root / "run", self.root / "run/score"
        series_root.mkdir()
        pointer = series_root / "current-first-score.json"
        current = current_score(release["series"], sha, permit)
        publish(pointer, current)
        forwarded = 0

        def mock_forward(model, images, device):
            nonlocal forwarded
            self.assertTrue((series_root / "first-score-forward.json").is_file())
            forwarded += 1
            if forwarded == 2:
                raise RuntimeError("fixture interrupted after exposure")
            return torch.tensor([[0.0, 2.0 * image.getpixel((447, 447))[1] - 1.0] for image in images],
                                dtype=torch.float32, device="cpu")

        with ExitStack() as stack:
            stack.enter_context(patch.object(evaluate, "stage_path", return_value=(series_root, phase)))
            stack.enter_context(patch.object(evaluate, "gpu_lock", side_effect=nullcontext))
            lease = stack.enter_context(patch.object(evaluate, "gpu_lease", return_value={
                "valid_until_utc": "2100-01-01T00:00:00+00:00"}))
            stack.enter_context(patch.object(evaluate, "trained_models", return_value=(runtime, weights)))
            stack.enter_context(patch.object(evaluate, "WORKERS", 0))
            stack.enter_context(patch.object(evaluate.training, "runtime", return_value=runtime))
            stack.enter_context(patch.object(evaluate, "open_adapter", return_value=(None, None, None)))
            stack.enter_context(patch.object(evaluate, "processor_batch", side_effect=lambda p, t, imgs: (imgs, SIGNATURE)))
            stack.enter_context(patch.object(evaluate.frozen, "forward", side_effect=mock_forward))
            for name in ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved", "empty_cache"):
                stack.enter_context(patch.object(torch.cuda, name, return_value=0))
            with redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    evaluate.run_phase(args, "score", release, permit, branch, lock)
                batch = phase / "tables/20261111/T-mix/clean/batch-00000.json"
                first_bytes = batch.read_bytes()
                withdrawal = series_root / "first-score-withdrawal.json"
                publish(withdrawal, {**IDENTITY, "schema": "tn-mix-first-score-withdrawal-v2", "series": release["series"],
                                     "status": "withdrawn", "release_sha256": sha, "branch": permit["branch"],
                                     "manifest": manifest, "calibration_lock": permit["calibration_lock"],
                                     "first_exposure_utc": read_json(series_root / "first-score-forward.json")["utc"],
                                     "withdrawn_utc": gate.now().isoformat(), "reason": "synthetic withdrawal",
                                     "affected_group_ids": [rows[0]["source_group_id"]]})
                pointer.write_bytes(json_bytes({**current, "status": "withdrawn"}))
                args.resume = True
                with self.assertRaisesRegex(ValueError, "was withdrawn"):
                    evaluate.run_phase(args, "score", release, permit, branch, lock)
                grant = self.root / "descriptive.json"
                binding = {**IDENTITY, "schema": "tn-mix-descriptive-continuation-v2", "series": release["series"],
                           "stage": "score-descriptive", "original_release_sha256": sha, "branch": permit["branch"],
                           "manifest": manifest, "calibration_lock": permit["calibration_lock"], "scoring": SCORING,
                           "issued_utc": gate.now().isoformat(), "withdrawal": reference(withdrawal)}
                publish(grant, binding)
                with self.assertRaisesRegex(ValueError, "same-lock descriptive continuation"):
                    evaluate.allow_score(series_root, sha, permit, branch, {**binding, "manifest": {"sha256": "4" * 64}})
                args.continuation, args.continuation_sha256 = grant, gate.file_sha(grant)
                evaluate.run_phase(args, "score", release, permit, branch, lock)
                lease.assert_called_with(args.lease.resolve(), args.lease_sha256, release["series"], "score-descriptive",
                                         args.continuation_sha256)
                self.assertEqual(first_bytes, batch.read_bytes())
                evaluate.analyze(args, permit, release, branch, lock)
        receipt = read_json(phase / "score-receipt.json")
        self.assertEqual((receipt["raw_rows"], receipt["rows_per_model"]), (840, 140))
        self.assertEqual(receipt["attempt_metrics"]["replay_rows"], 840)
        self.assertEqual(receipt["row_order_sha256"], branch["row_order_sha256"])
        blind = gate.read_pinned(*gate.immutable_ref(receipt["blind_recompute_inputs"]))
        self.assertEqual(blind["assessment"]["raw_ab"], receipt["raw"])
        self.assertEqual(blind["models"], weights)
        self.assertNotIn("threshold", json.dumps(blind))
        report = read_json(phase / "statistics-withdrawn.json")
        self.assertEqual(report["interpretation"], "first-score-withdrawn")
        self.assertEqual(report["contrasts_pp"]["D/BER"], 0.0)
        self.assertTrue(report["clean_gate_pass"])
        self.assertTrue((phase / report["classifications"]["file"]).is_file())
        print("R2 fixture: original prefix retained, changed manifest refused, same-lock continuation and withdrawn summary verified",
              flush=True)

    def test_first_score_requires_bound_checks_and_latest_permit(self):
        release_file = self.root / "calibrate.json"
        initial = register_initial(self.root / "initial.json", "fixture")
        code_sha = gate.file_sha(gate.INDEX)
        admission = self.root / "admission.json"
        publish(admission, {**IDENTITY, "schema": "tn-mix-eval-admission-v2", "status": "pass",
                            "code_index_sha256": code_sha, "training_index_sha256": gate.TRAIN_INDEX_SHA})
        unused_train = {"path": str(self.root / "training-not-opened.json"), "sha256": "c" * 64}
        release = {"schema": "tn-mix-eval-release-v2", "experiment": EXPERIMENT, "stage": "calibrate",
                   "series": "fixture", "scoring": SCORING,
                   "calibration_manifest": {"path": str(self.root / "calibration-not-opened.jsonl"), "sha256": gate.CAL_SHA},
                   "freeze": reference(gate.FREEZE), "code_index_sha256": code_sha, "initial_selection": initial,
                   "admission": reference(admission), "train_release": unused_train, "train_series": unused_train}
        publish(release_file, release)
        delta = self.root / "contact-delta.json"
        publish(delta, {"fixture_delta": "unchanged"})
        branch = {**make_branch("reduced", 5, [700, 850, 5, 1200]),
                  **IDENTITY, "schema": "tn-mix-eval-branch-v2", "series": "fixture", "status": "ready",
                  "manifest": {"path": str(self.root / "unreadable.jsonl"), "sha256": "f" * 64},
                  "contact_delta": reference(delta), "initial_selection": initial, "row_order_sha256": "3" * 64,
                  "history_cutoff_utc": START, "checked_utc": START, "score_blind": True, "disposition": "unchanged"}
        branch_file = self.root / "branch.json"
        publish(branch_file, branch)
        wrong_final = self.root / "wrong-final.json"
        publish(wrong_final, {**branch, "row_order_sha256": "4" * 64})
        with self.assertRaisesRegex(ValueError, "must record a blind recomputation"):
            gate.final_selection(reference(wrong_final), release)
        recalculated = self.root / "recalculated.json"
        publish(recalculated, {**branch, "row_order_sha256": "4" * 64, "disposition": "recomputed"})
        self.assertEqual(gate.final_selection(reference(recalculated), release)["row_order_sha256"], "4" * 64)
        lock_file = self.root / "lock.json"
        publish(lock_file, {**IDENTITY, "schema": "tn-mix-calibration-lock-v2", "status": "locked",
                            "series": "fixture", "release_sha256": reference(release_file)["sha256"],
                            "code_index_sha256": code_sha, "scoring": SCORING, "initial_selection": initial,
                            "manifest": release["calibration_manifest"], "rows_per_model": 800, "rule": RULE, "raw": unused_train,
                            "raw_rows": 4800, "models": {key: {"threshold": 0.0} for key in MODELS}, "completed_utc": START})
        check_file = self.root / "independent.json"
        check = {**IDENTITY, "schema": "tn-mix-independent-calibration-v2", "status": "pass",
                 "calibration_lock_sha256": reference(lock_file)["sha256"], "checked_rows": 4800, "checked_utc": END,
                 "raw_calibration_sha256": unused_train["sha256"],
                 "rule_cases": {"fp64_midpoint": True, "tie": True, "signed_infinity": True, "equality_real": True},
                 "thresholds": dict.fromkeys(MODELS, 0.0)}
        publish(check_file, check)
        cpu = self.root / "r1-evidence.json"
        publish(cpu, evaluate.r1_cpu_evidence(code_sha))
        issued = gate.now().isoformat()
        render_file = self.root / "render.json"
        publish(render_file, {**IDENTITY, "schema": "tn-mix-eval-render-check-v2", "status": "pass",
                              "code_index_sha256": code_sha, "reference_sha256": gate.RENDER_REFERENCE_SHA,
                              "evaluated_pairs": 6, "scoring": SCORING, "checked_utc": issued, "cpu_evidence": reference(cpu)})
        permit = {"schema": "tn-mix-first-score-v2", "experiment": EXPERIMENT, "stage": "score", "series": "fixture",
                  "issued_utc": issued, "calibration_release": reference(release_file), "calibration_lock": reference(lock_file),
                  "independent_check": reference(check_file), "render_check": reference(render_file),
                  "branch": reference(branch_file), "scoring": SCORING}
        path = self.root / "permit.json"
        publish(path, permit)
        sha = gate.file_sha(path)
        result = gate.first_score_release(path, sha)
        self.assertEqual(result[2]["manifest"], branch["manifest"])
        self.assertFalse(Path(branch["manifest"]["path"]).exists())
        changed = self.root / "bad-check.json"
        publish(changed, {**check, "thresholds": {**check["thresholds"], MODELS[-1]: 1.0}})
        bad = self.root / "bad-permit.json"
        publish(bad, {**permit, "independent_check": reference(changed)})
        with self.assertRaisesRegex(ValueError, "independent calibration check"):
            gate.first_score_release(bad, gate.file_sha(bad))

        pointer = self.root / "current-first-score.json"
        current = current_score("fixture", sha, permit)
        publish(pointer, current)
        evaluate.allow_score(self.root, sha, permit, branch)
        with self.assertRaisesRegex(ValueError, "current first-score"):
            evaluate.allow_score(self.root, "0" * 64, permit, branch)
        pointer.write_bytes(json_bytes({**current, "status": "withdrawn"}))
        with patch.object(evaluate, "stage_path", return_value=(self.root, self.root / "score")), \
             patch.object(evaluate, "gpu_lock", side_effect=nullcontext), \
             patch.object(evaluate, "load_dataset") as load:
            args = SimpleNamespace(resume=False, release_sha256=sha)
            with self.assertRaisesRegex(ValueError, "was withdrawn"):
                evaluate.run_phase(args, "score", release, permit, branch, result[3])
            load.assert_not_called()

    def test_paired_draws_and_clean_gate(self):
        m = 5
        errors = np.random.default_rng(111).integers(0, 2, size=(3, 2, 7, 4, m), dtype=np.int8)
        report, main = summarize(errors, "fresh")
        self.assertFalse(report["clean_gate_pass"])
        self.assertEqual(report["interpretation"], "clean-usability-failed")
        rng = np.random.Generator(np.random.PCG64(20261123))
        expected = []
        for _ in range(10_000):
            layer_values = [errors[:, :, :, i].take(rng.integers(0, m, size=m, dtype=np.int64), axis=-1).mean(axis=-1)
                            for i in range(4)]
            ber = np.asarray(layer_values).mean(axis=0)
            per_model = ber[:, :, 1::2].mean(axis=2) - ber[:, :, 2::2].mean(axis=2)
            expected.append(100 * (per_model[:, 1] - per_model[:, 0]).mean())
        difference = np.max(np.abs(main - expected))
        self.assertLess(difference, 1e-8)
        d = report["contrasts_pp"]
        self.assertAlmostEqual(d["D/BER"], (d["D/FPR"] + d["D/FNR"]) / 2)
        self.assertAlmostEqual(d["D/BER"], (d["D/test/VQDM/BER"] + d["D/test/wukong/BER"]) / 2)
        equality = np.tile(errors[:, :1], (1, 2, 1, 1, 1))
        zero, _ = summarize(equality, "old", draws=25)
        self.assertEqual(zero["paired_ci_pp"]["D/BER"], [0.0, 0.0])
        self.assertEqual(zero["main_interval_direction"], "includes-zero")
        self.assertEqual(zero["interpretation"], "exposed-exploratory")
        print(f"Bootstrap: all 10,000 draws match direct paired resampling, max delta {difference:.3g} pp", flush=True)

    def test_training_receipt_consumption(self):
        train = self.root / "train"
        series = "fixture"
        train_release = self.root / "train-release.json"
        freeze = reference(gate.FREEZE)
        runtime = {"device": "synthetic"}
        admission = self.root / "training-admission.json"
        publish(admission, {**IDENTITY, "schema": "tn-mix-train-admission-v2", "status": "pass",
                            "train_manifest_sha256": gate.TRAIN_SHA, "runtime": runtime, "code_index_sha256": gate.TRAIN_INDEX_SHA})
        admission_ref = reference(admission)
        publish(train_release, {"experiment": EXPERIMENT, "schema": "tn-mix-release-v1", "stage": "formal-train",
                                "series": series, "code_index_sha256": gate.TRAIN_INDEX_SHA, "freeze": freeze,
                                "admission": admission_ref, "train_manifest_sha256": gate.TRAIN_SHA, "expected_runtime": runtime})
        train_ref = reference(train_release)
        initial_ref = register_initial(self.root / "initial.json", series)
        outcome = {"status": "complete", "series": series, "release_sha256": train_ref["sha256"],
                   "code_index_sha256": gate.TRAIN_INDEX_SHA, "seeds": {}}
        seed_state = {"layer.a": torch.full((2, 3), 0.5, device="cpu"), "layer.b": torch.full((3, 2), -0.25, device="cpu")}
        schedule = {"counts": {"fixture": 10000}}
        for seed, arm in RUNS:
            directory = train / "runs" / series / str(seed) / arm
            directory.mkdir(parents=True)
            replay = directory / "replay.json"
            anchor = {"physical_batch": 16, "logits_ab": [[1, 2]] * 16}
            publish(replay, {"passed": True, "before": anchor, "after": anchor})
            weights = directory / f"tn-mix-{gate.ARM_TO_V09[arm].lower()}-{seed}-v01.pt"
            receipt = directory / "train-receipt.json"
            run = {"schema": "tn-mix-train-v1", "experiment": EXPERIMENT, "series": series, "seed": seed, "arm": arm,
                   "release_sha256": train_ref["sha256"], "manifest_sha256": gate.TRAIN_SHA,
                   "code_index_sha256": gate.TRAIN_INDEX_SHA, "freeze_sha256": freeze["sha256"], "runtime": runtime,
                   "admission_sha256": admission_ref["sha256"], "command": "train", "split": "train-mix",
                   "target_step": 1250, "physical_batch": 8, "schedule": schedule, "prompt_sha256": gate.PROMPT_SHA}
            torch.save({"run": run, "step": 1250, "modules": ["layer"], "state": seed_state}, weights)
            final_commit = directory / "commit-1250-fixture.json"
            logs = [{"file": "fixture.jsonl", "end_step": 1250, "start_step": 1}]
            publish(final_commit, {"run": run, "step": 1250, "logs": logs, "next_cursor": 10000})
            publish(receipt, {"status": "complete", "step": 1250, "run": run, "initial": {"fixture": 1},
                              "weights": artifact(weights), "replay": artifact(replay), "final_commit": artifact(final_commit),
                              "logs": logs, "adapter_tensor_sha256": adapter_digest(seed_state)})
            pair = outcome["seeds"].setdefault(str(seed), {"slots": 10000, "initial": {"fixture": 1},
                                                         "schedule": schedule, "cells": schedule["counts"],
                                                         "ordered_pixels_sha256": dict.fromkeys(ARMS, "8" * 64), "receipts": {}})
            pair["receipts"][arm] = artifact(receipt)
        series_path = train / "runs" / series / "series-receipt.json"
        publish(series_path, outcome)
        launch = series_path.parent / "launch-fixture.json"
        publish(launch, {"utc": END, "argv": []})
        release = {"series": series, "train_release": train_ref, "train_series": reference(series_path), "freeze": freeze,
                   "initial_selection": initial_ref}
        with patch.object(gate, "TRAIN", train):
            observed, locked = gate.trained_models(release)
            self.assertEqual(observed, runtime)
            self.assertEqual(tuple(locked), MODELS)
            for model in MODELS:
                dummy = torch.nn.Module()
                parameters = {name: torch.nn.Parameter(torch.zeros_like(value)) for name, value in seed_state.items()}
                with patch.object(evaluate, "seed_all"), patch.object(evaluate.training, "fresh_detector", return_value=(
                    dummy, None, None, ["layer"], parameters
                )):
                    selected, _, _ = evaluate.open_adapter(self.root, locked[model], int(model.split("/")[0]))
                    self.assertFalse(selected.training)
                    for name, tensor in parameters.items():
                        self.assertTrue(torch.equal(tensor, seed_state[name]))
            launch.write_bytes(json_bytes({"utc": "2026-11-23T03:19:00+00:00", "argv": []}))
            with self.assertRaisesRegex(ValueError, "registration must precede"):
                gate.trained_models(release)
            launch.write_bytes(json_bytes({"utc": END, "argv": []}))
            weights.write_bytes(b"mutated")
            with self.assertRaisesRegex(ValueError, "Artifact hash mismatch"):
                gate.trained_models(release)
        print("Training v02 fixture: six formal receipts, terminal commits and CPU adapter tensor reloads verified", flush=True)


if __name__ == "__main__":
    unittest.main(testRunner=unittest.TextTestRunner(stream=sys.stdout, verbosity=2))
