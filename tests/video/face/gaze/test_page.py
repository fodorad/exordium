"""Tests for the PaGE gaze-target wrapper."""

import unittest

import numpy as np
import torch

from exordium.video.face.gaze.gazelle import GazelleWrapper
from exordium.video.face.gaze.page import (
    DEFAULT_VARIANT,
    PAGE_VARIANTS,
    PageModel,
    PageWrapper,
    _grid_coords,
    _rope,
    _rotate,
    pixel_box,
)
from exordium.video.face.gaze.target import GazeTargetOutput, GazeTargetWrapper
from tests.fixtures import (
    IMAGE_MULTISPEAKER,
    PRETRAINED,
    VIDEO_MULTISPEAKER_SHORT,
    ModelTestCase,
    hf_file_exists,
)

BOX_A = (0.1, 0.1, 0.3, 0.4)
BOX_B = (0.6, 0.2, 0.8, 0.5)
NAN = float("nan")


def _frames(batch: int = 2, h: int = 90, w: int = 160) -> torch.Tensor:
    return torch.randint(0, 255, (batch, 3, h, w), dtype=torch.uint8)


class TestPixelBox(unittest.TestCase):
    def test_rounded_and_clamped_to_the_image(self):
        self.assertEqual(pixel_box((0.104, 0.206, 0.995, 0.5), 100, 100), (10, 21, 100, 50))
        self.assertEqual(pixel_box((-0.5, -0.1, 0.5, 1.5), 100, 200), (0, 0, 50, 200))

    def test_unusable_boxes(self):
        for box in (
            None,
            (0.5, 0.5, 0.501, 0.9),  # less than a pixel wide
            (-0.5, 0.0, -0.1, 0.4),  # outside the image
            (0.8, 0.1, 0.2, 0.4),  # inverted
            (NAN, NAN, NAN, NAN),
        ):
            self.assertIsNone(pixel_box(box, 100, 100), box)


class TestRotaryPositions(unittest.TestCase):
    def test_whole_grid_gives_cell_indices(self):
        coords = _grid_coords(torch.tensor([[0.0, 0.0, 4.0, 4.0]]), 4)
        self.assertEqual(coords.shape, (1, 16, 2))
        self.assertTrue(torch.allclose(coords[0, 6], torch.tensor([1.0, 2.0])))  # row 1, col 2

    def test_box_coordinates_are_y_then_x(self):
        coords = _grid_coords(torch.tensor([[10.0, 2.0, 14.0, 4.0]]), 2)
        self.assertTrue(torch.allclose(coords[0, 0], torch.tensor([2.0, 10.5])))
        self.assertTrue(torch.allclose(coords[0, -1], torch.tensor([3.0, 12.5])))

    def test_rotation_keeps_norms_and_front_tokens(self):
        rope = _rope(torch.rand(2, 9, 2) * 32)
        x = torch.rand(2, 8, 5 + 9, 32)
        out = _rotate(x, rope)
        self.assertTrue(torch.equal(out[:, :, :5], x[:, :, :5]))
        self.assertFalse(torch.allclose(out[:, :, 5:], x[:, :, 5:]))
        self.assertTrue(torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-4))


class TestPageWrapper(ModelTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = PageWrapper("vits", device_id=None, pretrained=PRETRAINED)

    def test_output_shapes_and_range(self):
        out = self.model(_frames(2), [[BOX_A, BOX_B], [BOX_A, BOX_B]])
        self.assertIsInstance(out, GazeTargetOutput)
        self.assertEqual(out.heatmap.shape, (2, 2, 64, 64))
        self.assertEqual(out.inout.shape, (2, 2))
        self.assertTrue(out.valid.all())
        self.assertEqual(out.gaze_point().shape, (2, 2, 2))
        for values in (out.heatmap, out.inout):
            self.assertGreaterEqual(float(values.min()), 0.0)
            self.assertLessEqual(float(values.max()), 1.0)

    def test_people_without_a_usable_box_are_not_valid(self):
        out = self.model(_frames(3), [[None, BOX_A], [], [BOX_B]])
        self.assertEqual(out.valid.tolist(), [[False, True], [False, False], [True, False]])
        self.assertEqual(float(out.heatmap[~out.valid].abs().sum()), 0.0)
        self.assertEqual(float(out.inout[~out.valid].abs().sum()), 0.0)

    def test_no_people_at_all(self):
        self.assertEqual(self.model(_frames(1), [[]]).heatmap.shape, (1, 0, 64, 64))
        self.assertEqual(self.model(_frames(1), [[None]]).valid.tolist(), [[False]])

    def test_accepts_numpy_and_path(self):
        arr = np.random.randint(0, 255, (80, 120, 3), dtype=np.uint8)
        self.assertEqual(self.model(arr, [[BOX_A]]).heatmap.shape, (1, 1, 64, 64))
        self.assertEqual(self.model(IMAGE_MULTISPEAKER, [[BOX_A]]).heatmap.shape, (1, 1, 64, 64))

    def test_box_count_must_match_frames(self):
        with self.assertRaises(ValueError):
            self.model(_frames(2), [[BOX_A]])

    def test_batching_does_not_change_predictions(self):
        frames = _frames(2)
        both = self.model(frames, [[BOX_A], [BOX_B, BOX_A]])
        alone = self.model(frames[1:], [[BOX_A]])
        self.assertTrue(torch.allclose(both.heatmap[1, 1], alone.heatmap[0, 0], atol=1e-4))
        self.assertTrue(torch.allclose(both.inout[1, 1], alone.inout[0, 0], atol=1e-4))

    def test_head_box_changes_prediction(self):
        frames = _frames(1)
        out = self.model(frames, [[BOX_A, BOX_B]])
        self.assertFalse(torch.equal(out.heatmap[0, 0], out.heatmap[0, 1]))

    def test_autocast(self):
        self.model.autocast = True
        self.addCleanup(setattr, self.model, "autocast", False)
        out = self.model(_frames(1), [[BOX_A]])
        self.assertEqual(out.heatmap.dtype, torch.float32)

    def test_non_finite_output_is_refused(self):
        inputs = self.model.preprocess(_frames(1), [[BOX_A]])
        inputs.scenes[0, 0, 0, 0] = NAN
        with torch.inference_mode(), self.assertRaises(FloatingPointError):
            self.model.inference(inputs)

    def test_errors_are_not_hidden_off_mps(self):
        inputs = self.model.preprocess(_frames(1), [[BOX_A]])
        inputs.heads = inputs.heads[:, :2]  # wrong channel count
        with torch.inference_mode(), self.assertRaises((RuntimeError, ValueError)):
            self.model.inference(inputs)

    def test_unknown_variant(self):
        with self.assertRaises(ValueError):
            PageWrapper("vitx", pretrained=False)

    def test_interchangeable_with_gazelle(self):
        self.assertTrue(issubclass(PageWrapper, GazeTargetWrapper))
        self.assertTrue(issubclass(GazelleWrapper, GazeTargetWrapper))


class TestPagePreprocess(ModelTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = PageWrapper("vits", device_id=None, pretrained=False)

    def test_crop_is_the_box_without_its_surroundings(self):
        frame = torch.zeros(1, 3, 100, 200, dtype=torch.uint8)
        frame[0, :, 20:40, 50:90] = torch.tensor([255, 0, 51], dtype=torch.uint8).view(3, 1, 1)
        inputs = self.model.preprocess(frame, [[(0.25, 0.2, 0.45, 0.4)]])
        self.assertEqual(inputs.scenes.shape, (1, 3, 512, 512))
        self.assertEqual(inputs.heads.shape, (1, 3, 256, 256))
        self.assertTrue(torch.allclose(inputs.boxes, torch.tensor([[0.25, 0.2, 0.45, 0.4]])))
        color = (inputs.heads * self.model._std + self.model._mean)[0]
        expected = torch.tensor([1.0, 0.0, 0.2]).view(3, 1, 1).expand_as(color)
        self.assertTrue(torch.allclose(color, expected, atol=1e-5))

    def test_resize_matches_pil(self):
        """The upstream image processor resizes with PIL (bilinear)."""
        from PIL import Image

        image = np.random.randint(0, 255, (270, 480, 3), dtype=np.uint8)
        pil = Image.fromarray(image).resize((512, 512), Image.Resampling.BILINEAR)
        scenes = self.model.preprocess(image, [[]]).scenes * self.model._std + self.model._mean
        difference = scenes[0].permute(1, 2, 0) * 255 - torch.from_numpy(np.array(pil)).float()
        self.assertLessEqual(float(difference.abs().max()), 1.01)


class TestPageCheckpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = PageModel(PAGE_VARIANTS["vits"])
        cls.state = {k: torch.rand_like(v) for k, v in cls.model.state_dict().items()}

    def test_loads_both_dinov3_layer_namings(self):
        flat = {k.replace(".model.model.layer.", ".model.layer."): v for k, v in self.state.items()}
        nested = {
            k.replace("_backbone.model.layer.", "_backbone.model.model.layer."): v
            for k, v in flat.items()
        }
        self.assertNotEqual(set(flat), set(nested))
        for state in (flat, nested):
            model = PageModel(PAGE_VARIANTS["vits"])
            model.load_checkpoint(state)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, self.state[key]), key)

    def test_missing_or_unexpected_weights_are_refused(self):
        missing = dict(self.state)
        missing.popitem()
        for state in (missing, self.state | {"extra": torch.zeros(1)}):
            with self.assertRaises(RuntimeError):
                PageModel(PAGE_VARIANTS["vits"]).load_checkpoint(state)


class TestPageVideo(ModelTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = PageWrapper("vits", device_id=None, pretrained=PRETRAINED)

    def test_rows_per_frame_and_person(self):
        boxes = {f: {0: BOX_A, 7: BOX_B} for f in range(3)}
        out = self.model.video_to_gaze(VIDEO_MULTISPEAKER_SHORT, boxes, batch_size=2)
        self.assertEqual(out["frame_ids"].tolist(), [0, 0, 1, 1, 2, 2])
        self.assertEqual(out["person_ids"].tolist(), [0, 7] * 3)
        self.assertEqual(out["gaze_points"].shape, (6, 2))
        self.assertEqual(out["inout"].shape, (6,))

    def test_unusable_boxes_give_no_row(self):
        outside = (1.2, 0.1, 1.4, 0.4)
        boxes = {0: {3: outside, 4: BOX_A}, 1: {3: outside}, 2: {3: BOX_B, 4: outside}}
        for batch_size in (1, 3):
            out = self.model.video_to_gaze(VIDEO_MULTISPEAKER_SHORT, boxes, batch_size=batch_size)
            self.assertEqual(out["frame_ids"].tolist(), [0, 2])
            self.assertEqual(out["person_ids"].tolist(), [4, 3])
            self.assertEqual(out["inout"].shape, (2,))

    def test_empty_boxes_give_empty_result(self):
        out = self.model.video_to_gaze(VIDEO_MULTISPEAKER_SHORT, {}, store_heatmaps=True)
        self.assertEqual(out["inout"].shape, (0,))
        self.assertEqual(out["heatmaps"].shape, (0, 64, 64))


class TestPageWeightAvailability(unittest.TestCase):
    def test_all_checkpoints_exist(self):
        self.assertIn(DEFAULT_VARIANT, PAGE_VARIANTS)
        for spec in PAGE_VARIANTS.values():
            self.assertTrue(hf_file_exists(spec.repo_id, "model.safetensors"), spec.repo_id)


if __name__ == "__main__":
    unittest.main()
