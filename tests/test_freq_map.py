"""Per-chunk pixel frequency maps (compute_freq_map_arrays) are position-resolved within a chunk.

Before 2026-12 every frame of a chunk got the whole-chunk power, so a chunk's map was the path
painted in one value (edge and centre identical) - the same defect the binned maps had.
"""
import numpy as np

from test_spatial_mapper import _import_spatial
from test_ssm_spatial_power import _session, FS, THETA

FM = _import_spatial("initialize_fMap")
compute_freq_map_arrays = FM.compute_freq_map_arrays


def _pixel(maps, chunk, x, y, extent, res=100):
    # maps are rot90'd: display row = (res-1) - y index, column = x index
    xi = int(round((x - extent[0]) / (extent[1] - extent[0]) * (res - 1)))
    yi = int(round((y - extent[2]) / (extent[3] - extent[2]) * (res - 1)))
    return maps[chunk][res - 1 - yi, xi]


def test_edge_and_centre_differ_within_one_chunk():
    pos_t, x, y, lfp = _session(["C", 0, "C", 0, 90, 180, 270, "C"])      # one 80-s chunk
    seg_t, pows = FM.segment_band_powers(lfp, FS, THETA)
    ext = (x.min(), x.max(), y.min(), y.max())
    maps = compute_freq_map_arrays("Theta", x, y, pos_t, 1, 80.0, seg_t, pows, extent=ext)
    centre = _pixel(maps, 0, 0.0, 0.0, ext)
    edge = _pixel(maps, 0, 30.0, 0.0, ext)                                # angle 0 at radius 30
    assert edge > 3 * centre > 0


def test_frames_outside_the_speed_gate_contribute_nothing():
    pos_t, x, y, lfp = _session(["C", 0, 90, 180, 270])
    seg_t, pows = FM.segment_band_powers(lfp, FS, THETA)
    maps = compute_freq_map_arrays("Theta", x, y, pos_t, 1, 50.0, seg_t, pows,
                                   seg_valid=np.zeros(len(seg_t), bool))
    assert np.all(maps[0] == 0)
