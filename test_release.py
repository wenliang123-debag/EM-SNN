"""Self-contained tests for EM-SNN training, inference and evaluation."""

from argparse import ArgumentParser, Namespace
from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from data import TrainingPairs, add_data_args, data_path, pairs, read_image
from inference import checkpoint_alpha, load_model, restore, save_image
from evaluate import evaluate
from model import EMSNN, SpikeCount, expand_tensor_cumulative


def parse_path(task, *options):
    parser = ArgumentParser()
    add_data_args(parser, task)
    return data_path(parser, parser.parse_args(options))


class PathTests(unittest.TestCase):
    def test_dataset_layouts(self):
        with TemporaryDirectory(prefix="image data ") as tmp:
            for name, folder, pattern, source in (
                ("SateHaze1K", "Haze1k", "Haze1k_{}", "input"),
                ("rrshid", "RRSSHID", "{}_fog", "hazy"),
                ("haze1k", "SateHaze1K", "{}", "input"),
                ("RRSSHID", "RRSHID", "{}", "hazy"),
            ):
                parent = Path(tmp) / folder
                for haze in ("thin", "moderate", "thick"):
                    density = parent / folder / pattern.format(haze)
                    inputs = density / "test" / source
                    inputs.mkdir(parents=True)
                    args = (
                        "--dataset",
                        name,
                        "--haze",
                        haze,
                        "--data-root",
                        str(parent),
                    )
                    self.assertEqual(parse_path("train", *args), density)
                    self.assertEqual(parse_path("evaluate", *args), density / "test")
                    self.assertEqual(parse_path("inference", *args), inputs)

    def test_data_root_precedence(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"EMSNN_DATA_ROOT": tmp}),
        ):
            root = Path(tmp)
            args = ("--dataset", "RRSHID", "--haze", "thin")
            for parent in (root, root / "alternate"):
                (parent / "RRSHID/thin_fog").mkdir(parents=True)
            self.assertEqual(parse_path("train", *args), root / "RRSHID/thin_fog")
            other = root / "alternate"
            self.assertEqual(
                parse_path("train", *args, "--data-root", str(other)),
                other / "RRSHID/thin_fog",
            )
            self.assertEqual(parse_path("evaluate", "--data", tmp), root)
            image = root / "one.png"
            image.touch()
            self.assertEqual(parse_path("inference", "--input", str(image)), image)
            with (
                patch.dict(os.environ, {"EMSNN_DATA_ROOT": ""}),
                patch("data.DEFAULT_DATA_ROOT", other),
            ):
                self.assertEqual(parse_path("train", *args), other / "RRSHID/thin_fog")

    def test_ambiguous_or_missing_paths(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()) as errors:
            root = Path(tmp)
            args = ("--dataset", "RRSHID", "--data-root", tmp)
            for invalid in (
                args,
                (*args, "--haze", "thin"),
                ("--data", tmp, "--haze", "thin"),
            ):
                with self.assertRaises(SystemExit):
                    parse_path("train", *invalid)
            self.assertIn("Tried:", errors.getvalue())
            for alias in ("RRSHID", "RRSSHID"):
                (root / alias / "thin_fog").mkdir(parents=True)
            with self.assertRaises(SystemExit):
                parse_path("train", *args, "--haze", "thin")
            self.assertIn("Multiple dataset directories", errors.getvalue())


class ReleaseTests(unittest.TestCase):
    def test_inference(self):
        model = EMSNN().eval()
        image = torch.linspace(0, 1, 3 * 27 * 33).view(3, 27, 33)
        buffers = {key: value.clone() for key, value in model.named_buffers()}
        actual = restore(model, image)
        self.assertEqual(actual.shape, image.shape)
        self.assertTrue(torch.isfinite(actual).all())
        for key, value in model.named_buffers():
            self.assertTrue(torch.equal(value, buffers[key]), key)

    def test_training_and_checkpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder, value in (("input", 150), ("target", 110)):
                (root / folder).mkdir()
                Image.new("RGB", (28, 24), (value,) * 3).save(root / folder / "7.png")
            x, target = TrainingPairs(root, 16)[0]
            self.assertEqual(x.shape, (3, 16, 16))
            model = EMSNN(spatial_alpha=0.6)
            loss = (model(x[None])[0] - target).abs().mean()
            loss.backward()
            grad = model.output_block.output.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            checkpoint = root / "best.pth"
            torch.save(model.state_dict(), checkpoint)
            (root / "spatial_alpha.txt").write_text("0.6")
            args = Namespace(checkpoint=checkpoint, device="cpu", spatial_alpha=None)
            loaded = load_model(args)
            self.assertEqual(
                loaded.encoder_level1[0].attn.spatial_conv.spike.alpha, 0.6
            )
            image = read_image(root / "input/7.png")
            prediction = restore(loaded, image)
            torch.testing.assert_close(prediction, restore(model.eval(), image))
            save_image(prediction, root / "out.png")
            self.assertEqual(read_image(root / "out.png").shape, image.shape)

    def test_alpha_selection(self):
        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.pth"
            self.assertAlmostEqual(checkpoint_alpha(ckpt), 2**-0.5)
            (ckpt.parent / "spatial_alpha.txt").write_text("nan")
            with self.assertRaises(ValueError):
                checkpoint_alpha(ckpt)
            self.assertEqual(checkpoint_alpha(ckpt, 0.6), 0.6)

    def test_score_saved_predictions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for target, filename in (("target", "7-targets.png"), ("GT", "7.png")):
                split = root / target
                (split / target).mkdir(parents=True)
                (split / "predictions").mkdir()
                Image.new("RGB", (32, 32), (100,) * 3).save(split / target / filename)
                Image.new("RGB", (32, 32), (90,) * 3).save(split / "predictions/7.png")
                samples = pairs(split, predictions=split / "predictions")
                name, psnr, ssim = evaluate(None, samples, "cpu")[0]
                self.assertEqual(name, "7.png")
                self.assertAlmostEqual(psnr, 28.1308, places=4)
                self.assertTrue(0.99 < ssim < 1)

    def test_counts_and_binary_expansion(self):
        x = torch.tensor([-0.2, 0.5, 1.0, 1.9, 2.7, 3.9, 4.0, 5.1], requires_grad=True)
        counts = SpikeCount.apply(x, 4)
        self.assertEqual(counts.tolist(), [0, 0, 1, 1, 2, 3, 4, 4])
        binary = expand_tensor_cumulative(counts.view(2, 1, 1, 2, 2), 4)
        self.assertTrue(torch.equal(binary.view(2, 4, -1).sum(1).flatten(), counts))
        counts.sum().backward()
        self.assertEqual(x.grad.tolist(), [0, 0, 1, 1, 1, 1, 1, 0])

    def test_pairing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder, names in (
                ("input", ["1-inputs.png", "2.png"]),
                ("target", ["1-targets.png", "2.png"]),
            ):
                (root / folder).mkdir()
                for name in names:
                    (root / folder / name).touch()
            self.assertEqual(len(pairs(root)), 2)
            (root / "target/2.png").rename(root / "target/3.png")
            with self.assertRaises(ValueError):
                pairs(root)


if __name__ == "__main__":
    unittest.main()
