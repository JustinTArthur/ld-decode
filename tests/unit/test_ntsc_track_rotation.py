"""Track rotation decision and burst comb for NTSC color under formats.

On LP/EP recordings the chroma of the neighboring tracks leaks into the track
being read. It is recorded with the other phase rotation, and on LP it is not
line aligned, so saturated picture content of the neighbor lands on the burst of
this track and can be stronger than the burst itself.
"""

import numpy as np
import pytest
import scipy.signal as sps

from vhsdecode.chroma import (
    TRACK_PRIOR_MAX,
    _comb_bursts,
    _decide_track_rotation,
    _get_phase_sequence,
    _track_rotation_evidence,
)

OUTWIDTH = 910
LINESOUT = 80
LINEOFFSET = 1
FSC = 315e6 / 88
ROTATION = [-1, 1]  # NTSC VHS
BURSTAREA = (72, 120)
WINDOW = 46

SAMPLES = np.arange(LINESOUT * OUTWIDTH)
W_SC = np.pi / 2  # 4fsc sampling
W_UNDER = 2 * np.pi * 40 / OUTWIDTH  # 40 fH color under carrier
BURST_COS = np.cos(W_SC * SAMPLES)
BURST_SIN = np.sin(W_SC * SAMPLES)
HETERODYNE = np.array(
    [np.cos((W_SC + W_UNDER) * SAMPLES + k * np.pi / 2) for k in range(4)]
)
CHROMA_FILTER = sps.butter(
    2, [FSC - 0.6e6, FSC + 0.6e6], btype="bandpass", fs=4 * FSC, output="sos"
)


def _recorded(rotation, phase_deg, first, last, amplitude=1.0):
    """Color under signal of a constant subcarrier phase, recorded with the given rotation
    per line, present on samples first..last of every line."""
    out = np.zeros(LINESOUT * OUTWIDTH)
    for row in range(LINESOUT):
        k = ((row + 1) * rotation) % 4
        n = SAMPLES[row * OUTWIDTH + first : row * OUTWIDTH + last]
        out[row * OUTWIDTH + first : row * OUTWIDTH + last] = amplitude * np.cos(
            W_UNDER * n + k * np.pi / 2 - np.radians(phase_deg)
        )
    return out


def _lp_field(track_index):
    """Burst and picture of the track being read, plus crosstalk from the neighbor that is
    stronger than the burst inside the burst window but weaker than the picture."""
    own = ROTATION[track_index]
    neighbor = ROTATION[(track_index + 1) % 2]
    chroma = _recorded(own, 180.0, BURSTAREA[0], BURSTAREA[1], amplitude=1.0)
    chroma += _recorded(own, 60.0, 150, 880, amplitude=3.0)
    chroma += _recorded(neighbor, 250.0, 40, 880, amplitude=1.5)
    return chroma


def _evidence(chroma):
    return _track_rotation_evidence(
        chroma, HETERODYNE[0], BURST_SIN, BURST_COS, LINESOUT, OUTWIDTH, BURSTAREA[0], WINDOW, 16
    )


def _sequence(chroma, track_index, burst_samples=None):
    _, sequence = _get_phase_sequence(
        chroma,
        HETERODYNE,
        CHROMA_FILTER,
        ROTATION,
        track_index,
        BURSTAREA,
        BURST_SIN,
        BURST_COS,
        FSC,
        LINEOFFSET,
        OUTWIDTH,
        LINEOFFSET + LINESOUT,
        False,
        LINEOFFSET + LINESOUT - 16,
        90,
        "NTSC",
        burst_samples,
    )
    return sequence


def _phase_spread(sequence):
    phases = np.radians([burst.phase_deg for burst in sequence[16:-16]])
    return np.degrees(np.std(np.angle(np.exp(1j * (phases - phases[0])))))


@pytest.mark.parametrize("track_index", [0, 1])
@pytest.mark.parametrize("predicted_index", [0, 1])
def test_track_is_found_without_a_prior(track_index, predicted_index):
    correlation, magnitude = _evidence(_lp_field(track_index))

    index, confidence = _decide_track_rotation(
        correlation, magnitude, ROTATION, predicted_index, 0.0
    )

    assert index == track_index
    assert confidence > 0.3


@pytest.mark.parametrize("track_index", [0, 1])
def test_clear_evidence_overrides_the_prior(track_index):
    """A decoder that starts in the middle of a tape with the wrong expectation has to
    agree with one that has been running after a single field."""
    correlation, magnitude = _evidence(_lp_field(track_index))
    wrong_index = (track_index + 1) % 2

    index, _ = _decide_track_rotation(
        correlation, magnitude, ROTATION, wrong_index, TRACK_PRIOR_MAX
    )

    assert index == track_index


def test_prior_decides_without_chroma():
    index, confidence = _decide_track_rotation(0j, 0.0, ROTATION, 1, 0.1)
    assert (index, confidence) == (1, 0.1)

    # weak contrary evidence does not flip an established track
    weak = 0.05 * np.exp(0.5j * np.pi * ROTATION[0])
    index, confidence = _decide_track_rotation(weak, 1.0, ROTATION, 1, 0.1)
    assert index == 1
    assert confidence == pytest.approx(0.05)

    # the same evidence without a prior does
    index, _ = _decide_track_rotation(weak, 1.0, ROTATION, 1, 0.0)
    assert index == 0


@pytest.mark.parametrize("track_index", [0, 1])
def test_burst_comb_removes_neighbor_crosstalk(track_index):
    chroma = _lp_field(track_index)

    uncombed = _sequence(chroma, track_index)
    burst_samples = {}
    combed = _sequence(chroma, track_index, burst_samples)
    _comb_bursts(combed, burst_samples, BURST_SIN, BURST_COS, FSC)

    # the crosstalk swings the burst phase back and forth on alternate lines
    assert _phase_spread(uncombed) > 30
    assert _phase_spread(combed) < 1

    clean = _sequence(_recorded(ROTATION[track_index], 180.0, *BURSTAREA), track_index)
    for combed_burst, clean_burst in zip(combed[16:-16], clean[16:-16]):
        delta = (combed_burst.phase_deg - clean_burst.phase_deg + 180) % 360 - 180
        assert abs(delta) < 1
        assert combed_burst.amplitude == pytest.approx(clean_burst.amplitude, rel=0.02)


def test_burst_comb_leaves_a_clean_burst_alone():
    chroma = _recorded(ROTATION[0], 180.0, *BURSTAREA)

    uncombed = _sequence(chroma, 0)
    burst_samples = {}
    combed = _sequence(chroma, 0, burst_samples)
    _comb_bursts(combed, burst_samples, BURST_SIN, BURST_COS, FSC)

    # not exactly equal: what the test filter leaves of the upper mixing product also
    # alternates from line to line, so the comb removes that as well
    for combed_burst, uncombed_burst in zip(combed[2:-2], uncombed[2:-2]):
        assert combed_burst.phase_deg == pytest.approx(uncombed_burst.phase_deg, abs=0.5)
        assert combed_burst.amplitude == pytest.approx(uncombed_burst.amplitude, rel=0.01)
        assert combed_burst.phase_rotation == uncombed_burst.phase_rotation
