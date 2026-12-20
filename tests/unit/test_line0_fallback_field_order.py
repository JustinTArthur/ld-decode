"""get_line0_fallback tells the fields apart where the vertical interval is cut short.

A Type C capture loses most of its vertical interval: after the first
equalising pulses and a couple of broad pulses there is nothing until line
sync resumes some ten lines on. What is left to tell the fields apart is
the distance from the last line sync to the first equalising pulse, a whole
line in one field and half a line in the other.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from vhsdecode.field import get_line0_fallback

LINE = 2560.0
HSYNC_LEN = 0.074 * LINE
EQ_LEN = 0.036 * LINE
BROAD_LEN = 0.42 * LINE


def _pulses(gap_lines, num_eq, broad=2):
    out = []
    pos = 1000.0
    for _ in range(12):
        out.append((pos, HSYNC_LEN))
        pos += LINE
    pos += (gap_lines - 1) * LINE
    for _ in range(num_eq):
        out.append((pos, EQ_LEN))
        pos += LINE / 2
    for _ in range(broad):
        out.append((pos, BROAD_LEN))
        pos += LINE / 2
    pos += 10 * LINE
    for _ in range(60):
        out.append((pos, HSYNC_LEN))
        pos += LINE
    return [SimpleNamespace(start=int(start), len=int(length)) for start, length in out]


def _first_field(gap_lines, frame_lines):
    num_eq = 6 if frame_lines == 525 else 5
    pulses = _pulses(gap_lines, num_eq)
    demod = np.zeros(int(pulses[-1].start + LINE), dtype=np.float32)
    result = get_line0_fallback(
        pulses, pulses, demod, (BROAD_LEN * 0.8, BROAD_LEN * 1.2), LINE, num_eq, frame_lines
    )
    return result[3], result[4]


@pytest.mark.parametrize(
    "frame_lines, gap_lines, first",
    [
        # 525 lines: field 1 ends on a whole line, field 2 on half of one.
        (525, 1.0, 1),
        (525, 0.5, 0),
        # 625 lines: the other way round.
        (625, 0.5, 1),
        (625, 1.0, 0),
    ],
)
def test_gap_before_the_equalising_pulses_gives_the_field(frame_lines, gap_lines, first):
    is_first, confidence = _first_field(gap_lines, frame_lines)

    assert is_first == first
    assert confidence > 0
