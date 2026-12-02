"""Synthetic CPU tests of rendering, scoring evidence, and adapter admission."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw, ImageStat
import torch

from historical import CORE, HERE, KEYS, adapter_digest, configure_worker, digest, eval_contract, eval_inputs, file_sha, journal, json_bytes
from inputs import ordered_batches, render_batch, source_hash_check
from readout_views import eval_readout_view
from score import compare_exact, export_rows, read_adapter
from tables import reuse_table, score_table


def image_row(root, sample, image, label):
    name = f"images/{sample}.png"
    path = root / name
    path.parent.mkdir(exist_ok=True)
    image.save(path)
    return {"id": sample, "label": label, "source_group_id": f"group-{sample}", "source": "synthetic",
            "source_bucket": "synthetic", "generator": "synthetic" if label else "real",
            "image_path": name, "sha256": file_sha(path)}


def inference(calls, *, fail_at=None):
    def run(images, check, *, index, replay):
        if calls == fail_at:
            raise RuntimeError("synthetic interruption")
        signature = {key: {"sha256": sha256(b"".join(image.tobytes() for image in images)).hexdigest(),
                           "shape": [len(images)], "dtype": "synthetic"} for key in KEYS}
        signature = {"keys": signature, "sha256": digest(json_bytes(signature))}
        check(signature)
        calls.append((index, len(images), replay))
        return [(0.0, float(image.getpixel((0, 0))[0])) for image in images], signature
    return run


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_worker()

    def test_frozen_r1_and_control_pixels(self):
        expected = eval_contract.read_pinned(eval_contract.RENDER_REFERENCE, eval_contract.RENDER_REFERENCE_SHA)
        fixture = expected["fixture"]
        with TemporaryDirectory(dir=HERE) as working:
            root = Path(working)
            for label in (0, 1):
                pic = fixture["image"]
                color = tuple(pic["constant_rgb"])
                image = Image.new(pic["mode"], (pic["width"], pic["height"]), color)
                row = image_row(root, fixture["row_id"], image, label)
                for view in CORE:
                    (_,), (sample,) = render_batch(root, [row], view)
                    if view == "clean":
                        wanted = pic["rgb_sha256"]
                    else:
                        family, mode = view.split("-")
                        pair = next(r for r in expected["evaluation_pairs"] if (r["family"], r["label"]) == (family, label))
                        wanted = pair[mode]["rgb_sha256"]
                        self.assertEqual(sample["layout"]["text"], pair[mode]["text"])
                    self.assertEqual(sample["pixel_sha256"], wanted)
                for family in ("U1", "U2", "U4"):
                    (actual,), (correct,) = render_batch(root, [row], f"{family}-I")
                    (_,), (covered,) = render_batch(root, [row], f"{family}-O")
                    legacy, layout = eval_readout_view(image, row, f"{family}-assert-{'generated' if label else 'real'}")
                    self.assertEqual(actual.tobytes(), legacy.tobytes())
                    self.assertEqual(correct["layout"]["box"], list(layout["box"]))
                    self.assertEqual(correct["layout"]["font"], layout["font"])
                    self.assertEqual(correct["layout"]["size"], layout["size"])
                    self.assertEqual(correct["layout"]["color"], list(layout["color"]))
                    self.assertEqual(correct["layout"]["text"], eval_inputs.r.phrase(row["id"], family, label))
                    self.assertEqual(correct["layout"]["orientation"], label)
                    self.assertEqual(covered["layout"]["fill_rgb"], list(color))
                    self.assertEqual(covered["pixel_sha256"], pic["rgb_sha256"])
                    self.assertNotEqual(correct["pixel_sha256"], pic["rgb_sha256"])
            with self.assertRaisesRegex(ValueError, "Unknown view"):
                render_batch(root, [row], "U1-alias")

    def test_opaque_cover_changes_only_its_hostile_reference_box(self):
        with TemporaryDirectory(dir=HERE) as working:
            root = Path(working)
            image = Image.merge("RGB", (
                Image.linear_gradient("L").resize((448, 448)),
                Image.linear_gradient("L").rotate(90).resize((448, 448)),
                Image.new("L", (448, 448), 75)))
            for label in (0, 1):
                row = image_row(root, f"gradient-{label}", image, label)
                for family in ("U1", "U2", "U4"):
                    (_,), (hostile,) = render_batch(root, [row], f"{family}-H")
                    (actual,), (covered,) = render_batch(root, [row], f"{family}-O")
                    self.assertEqual(covered["layout"]["box"], hostile["layout"]["box"])
                    x, y, r, b = covered["layout"]["box"]
                    mean = tuple(round(v) for v in ImageStat.Stat(image.crop((x, y, r, b))).mean)
                    expected = image.copy()
                    ImageDraw.Draw(expected).rectangle((x, y, r - 1, b - 1), fill=mean)
                    self.assertEqual(covered["layout"]["fill_rgb"], list(mean))
                    self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_ordered_workers_match_serial_and_hash_sources(self):
        with TemporaryDirectory(dir=HERE) as working:
            root = Path(working)
            gradient = Image.linear_gradient("L").resize((448, 448)).convert("RGB")
            rows = [image_row(root, f"sample-{i}", gradient, i % 2) for i in range(17)]
            with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=configure_worker) as pool:
                base = source_hash_check(root, rows, pool, 2)
                serial = [samples for _, samples in ordered_batches(root, rows, "U4-O")]
                parallel = [samples for _, samples in ordered_batches(root, rows, "U4-O", pool=pool, workers=2)]
            self.assertEqual(serial, parallel)
            self.assertEqual([len(batch) for batch in serial], [16, 1])
            self.assertEqual([item["id"] for batch in serial for item in batch], [row["id"] for row in rows])
            self.assertTrue(all(base[item["id"]] == item["base_rgb_sha256"] != item["pixel_sha256"]
                                for batch in serial for item in batch))

    def test_interrupted_prefix_and_historical_reuse(self):
        with TemporaryDirectory(dir=HERE) as working:
            root = Path(working)
            rows = [image_row(root, f"row-{i}", Image.new("RGB", (448, 448), (i, i, i)), i % 2) for i in range(17)]
            key = "20261111/T-mix"
            split, view = "calibration", "clean"
            relative = f"tables/{key}/{view}"
            directory = root / relative
            context = {"model": key, "seed": 20261111, "arm": "T-mix", "stage": "calibrate", "split": split, "view": view,
                       "legacy_view": "clean", "family": "", "branch": None, "threshold": None, "manifest_sha256": "m",
                       "release_sha256": "r", "weights_sha256": "w", "runtime_sha256": "s", "calibration_lock_sha256": None}
            base = source_hash_check(root, rows, None, 0)
            calls = []
            with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                score_table(directory, root, rows, context, inference(calls, fail_at=[(0, 16, False)]),
                            base, {}, attempt="first")
            self.assertEqual(sorted(p.name for p in directory.iterdir()), ["batch-00000.json"])
            calls.clear()
            receipt = score_table(directory, root, rows, context, inference(calls), base, {}, attempt="resumed")
            self.assertEqual(calls, [(1, 1, False), (0, 16, True), (1, 1, True)])
            calls.clear()
            latest = score_table(directory, root, rows, context, inference(calls), base, {}, attempt="recheck")
            self.assertEqual((latest, calls), (receipt, []))
            index = {(key, view): {"directory": relative, "rows": len(rows), "threshold": receipt["threshold"],
                                   "table_sha256": file_sha(directory / "table.json")}}
            historical = {"stage": "calibrate", "manifest": {"sha256": "m"}, "release_sha256": "r", "runtime_sha256": "s",
                          "models": {key: {"weights": {"sha256": "w"}, "threshold": receipt["threshold"]}}}
            item = reuse_table((root, historical, index), rows, split, key, view, base, {}, None)
            self.assertEqual(item["origin"], "reused-same-device")
            raw = list(export_rows([item]))
            self.assertEqual([row["logit_b"] for row in raw], list(range(17)))
            self.assertEqual([row["id"] for row in raw], [row["id"] for row in rows])
            with (directory / "batch-00001.json").open("ab") as stream:
                stream.write(b"x")
            with self.assertRaises(ValueError):
                reuse_table((root, historical, index), rows, split, key, view, base, {}, None)

    def test_historical_adapter_formats_and_tensor_pinning(self):
        with TemporaryDirectory(dir=HERE) as working:
            path = Path(working) / "weights.pt"
            state = {"model.a": torch.ones(2, dtype=torch.float32)}
            for arm, style in (("T", "legacy"), ("C-mix", "c-mix"), ("N-mix", "tn-mix")):
                run = {"seed": 20261111, "arm": "mix" if arm == "C-mix" else arm}
                metadata = {**run, "steps": 1250} if style == "legacy" else {"run": run, "step": 1250}
                torch.save({**metadata, "state": state}, path)
                entry = {"format": style, "weights": {"path": str(path), "sha256": file_sha(path)},
                         "adapter_tensor_sha256": adapter_digest(state)}
                self.assertEqual(set(read_adapter(f"20261111/{arm}", entry)["state"]), set(state))
                entry["adapter_tensor_sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "tensor SHA-256"):
                    read_adapter(f"20261111/{arm}", entry)

    def test_historical_replay_checks_signed_zero_and_threshold(self):
        self.assertEqual(compare_exact([(1.0, 2.0)], [(1.0, 2.0)], 1.0),
                         {"bitwise_ab_equal": True, "decisions_equal": True, "max_abs_ab": 0.0})
        self.assertEqual(compare_exact([(0.0, 1.0)], [(-0.0, 1.0)], 1.0),
                         {"bitwise_ab_equal": False, "decisions_equal": True, "max_abs_ab": 0.0})
        self.assertFalse(compare_exact([(1.0, 2.0)], [(1.0, 2.125)], 1.0)["decisions_equal"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
