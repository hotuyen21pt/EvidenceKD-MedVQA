"""Matched-control occlusion for KD-R (README "Che vùng có đối chứng").

r_i = max(0, drop(mask region i) - mean_k drop(mask control k)), where every
control has region i's size, lies in the thorax and avoids every lesion box.
"""
from __future__ import annotations

import pytest

from evidencekd.data.boxes import Box
from evidencekd.kd.kd_r import KDRError, control_boxes, kd_r_signals, matched_relevance


def _overlap(a: Box, b: Box) -> float:
    w = min(a.x_max, b.x_max) - max(a.x_min, b.x_min)
    h = min(a.y_max, b.y_max) - max(a.y_min, b.y_min)
    return max(0.0, w) * max(0.0, h)


REGION = Box(100, 100, 200, 160, "Nodule/Mass")
OTHER = Box(600, 500, 760, 700, "Pleural thickening")
THORAX = Box(50, 50, 950, 950, "thorax")


class TestControlBoxes:
    def test_same_size_inside_thorax_and_off_every_lesion(self):
        out = control_boxes(REGION, avoid=[REGION, OTHER], area=THORAX, width=1000, height=1000, k=3, seed="s0:R01")
        assert len(out) == 3
        for b, ov in out:
            assert b.width == pytest.approx(REGION.width) and b.height == pytest.approx(REGION.height)
            assert THORAX.x_min <= b.x_min and b.x_max <= THORAX.x_max
            assert THORAX.y_min <= b.y_min and b.y_max <= THORAX.y_max
            assert _overlap(b, REGION) == 0 and _overlap(b, OTHER) == 0
            assert ov == 0.0

    def test_same_seed_same_boxes_other_seed_other_boxes(self):
        kw = dict(avoid=[REGION], area=THORAX, width=1000, height=1000, k=2)
        a = control_boxes(REGION, seed="img_1:R01", **kw)
        assert a == control_boxes(REGION, seed="img_1:R01", **kw)
        assert a != control_boxes(REGION, seed="img_2:R01", **kw)

    def test_no_free_space_falls_back_to_least_overlap_and_reports_it(self):
        full = Box(0, 0, 1000, 1000, "big")
        out = control_boxes(REGION, avoid=[full], area=THORAX, width=1000, height=1000, k=2, seed="x")
        assert len(out) == 2
        assert all(ov == pytest.approx(1.0) for _, ov in out)

    def test_region_wider_than_thorax_uses_the_whole_image(self):
        wide = Box(0, 400, 960, 450, "Cardiomegaly")
        out = control_boxes(wide, avoid=[wide], area=Box(100, 100, 900, 900, "t"), width=1000, height=1000, k=1, seed="w")
        b, _ = out[0]
        assert b.width == pytest.approx(960) and 0 <= b.x_min and b.x_max <= 1000

    def test_region_larger_than_image_is_clamped_to_it(self):
        huge = Box(-10, -10, 1200, 1100, "x")
        b, _ = control_boxes(huge, avoid=[], area=None, width=1000, height=1000, k=1, seed="h")[0]
        assert (b.x_min, b.y_min, b.x_max, b.y_max) == (0, 0, 1000, 1000)

    def test_k_zero_gives_nothing(self):
        assert control_boxes(REGION, avoid=[], area=THORAX, width=1000, height=1000, k=0, seed="z") == []


class TestMatchedRelevance:
    def test_subtracts_the_mean_control_drop(self):
        # drop 1.27, control drops 0.20 and 0.40 -> 1.27 - 0.30
        assert matched_relevance(-0.35, -1.62, [-0.55, -0.75]) == pytest.approx(0.97)

    def test_clipped_at_zero_when_the_control_drops_more(self):
        assert matched_relevance(-0.35, -0.80, [-1.50]) == 0.0

    def test_non_finite_controls_are_skipped(self):
        assert matched_relevance(-0.35, -1.62, [float("nan"), -0.65]) == pytest.approx(1.27 - 0.30)

    def test_no_usable_control_raises(self):
        with pytest.raises(KDRError):
            matched_relevance(-0.35, -1.62, [])
        with pytest.raises(KDRError):
            matched_relevance(-0.35, -1.62, [float("-inf")])


class TestSignals:
    def test_without_controls_only_the_occlusion_signal(self):
        s = kd_r_signals(-0.35, [-1.62, -0.80], None, r_null=0.0, tau=1.0)
        assert s["relevance"] == pytest.approx([1.27, 0.45])
        assert len(s["pi_t"]) == 3 and "pi_t_matched" not in s

    def test_matched_signal_removes_the_artifact_of_a_large_region(self):
        # README example: R02 (lesion) drop 1.27 / control 0.30; R04 (large, unrelated) drop 0.45 / control 0.40
        s = kd_r_signals(-0.35, [-1.62, -0.80], [[-0.65], [-0.75]], r_null=0.0, tau=1.0)
        assert s["relevance_matched"] == pytest.approx([0.97, 0.05])
        assert s["control_drop"] == pytest.approx([0.30, 0.40])
        old_ratio = s["pi_t"][1] / s["pi_t"][0]
        new_ratio = s["pi_t_matched"][1] / s["pi_t_matched"][0]
        assert new_ratio < old_ratio
        assert sum(s["pi_t_matched"]) == pytest.approx(1.0)

    def test_non_finite_masked_logprob_gives_zero_in_both_signals(self):
        s = kd_r_signals(-0.35, [float("nan")], [[-0.5]], r_null=0.0, tau=1.0)
        assert s["relevance"] == [0.0] and s["relevance_matched"] == [0.0]
