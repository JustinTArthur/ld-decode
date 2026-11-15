import math
import os
import numpy as np
import lddecode.utils as lddu
import lddecode.core as ldd
import scipy.signal as sps
import scipy.fft as sps_fft
from vhsdecode.rust_utils import sosfiltfilt_rust

import numba
from numba import njit
from numba.experimental import jitclass
from functools import cache


@njit(cache=True, nogil=True, fastmath=True)
def chroma_to_u16(chroma):
    """
    Scale the chroma output array to a 16-bit value for output.
    """
    S16_ABS_MAX = 32767.0
    N = len(chroma)

    out = np.empty(N, dtype=np.uint16)

    for i in range(N):
        out[i] = np.uint16(chroma[i] + S16_ABS_MAX)
        
    return out

@njit(cache=False, nogil=True, fastmath=True)
def chroma_automatic_gain(
    chroma,
    burst_abs_ref,
    phase_sequence,
    burst_detected_line,
    sync_tip_len,
    lineoffset,
    outwidth,
    smoothing_window=8,
    k=2.0
):
    burst_count = len(phase_sequence)

    raw_gains = np.empty(burst_count, dtype=np.float64)
    valid_gains = np.empty(burst_count, dtype=np.float64)
    valid_amps = np.empty(burst_count, dtype=np.float64)
    valid_count = 0

    # extract gain values and track valid amplitudes
    for i in range(burst_count):
        current_burst = phase_sequence[i]
        current_amp = current_burst.amplitude if current_burst.amplitude != 0 else 1e-8

        raw_gain = burst_abs_ref / current_amp
        raw_gains[i] = raw_gain

        if current_burst.line_number >= burst_detected_line:
            valid_gains[valid_count] = raw_gain
            valid_amps[valid_count] = current_amp
            valid_count += 1

    # calculate MAD threshold for gain adjustment
    if valid_count > 0:
        active_gains = valid_gains[:valid_count]
        median_gain = np.median(active_gains)
        mad_gain = np.median(np.abs(active_gains - median_gain))
        max_allowable_gain = median_gain + (k * mad_gain)
    else:
        max_allowable_gain = 1.0

    # clamp gains
    clamped_gains = np.minimum(raw_gains, max_allowable_gain)

    # calculate smoothing
    smoothed_gains = np.empty(burst_count, dtype=np.float64)
    half_w = smoothing_window // 2
    for i in range(burst_count):
        start = max(0, i - half_w)
        end = min(burst_count, i + half_w + 1)
        smoothed_gains[i] = np.sum(clamped_gains[start:end]) / (end - start)

    # apply gain, calculate noise floor
    noise_sum = 0
    noise_samples = 0
    for i in range(burst_count):
        current_burst = phase_sequence[i]
        # Entries for lines above the first output line would index backwards
        # from the end of the field (see upconvert_chroma).
        if current_burst.line_number < lineoffset:
            continue

        current_burst_start = (current_burst.line_number - lineoffset) * outwidth

        if i < burst_count - 1:
            next_burst_start = (phase_sequence[i + 1].line_number - lineoffset) * outwidth
        else:
            next_burst_start = len(chroma)

        if current_burst.line_number < burst_detected_line:
            chroma[current_burst_start:next_burst_start] = 0.0
        else:
            gain_start = smoothed_gains[i]
            if i < burst_count - 1:
                gain_end = smoothed_gains[i + 1] 
            else:
                gain_end = smoothed_gains[i]

            length = next_burst_start - current_burst_start
            if length > 0:
                gain_increment = (gain_end - gain_start) / length
                gain = gain_start

                # apply gain
                for j in range(current_burst_start, next_burst_start):
                    chroma[j] = chroma[j] * gain
                    gain += gain_increment

                # get noise floor of sync tip area in the chroma channel
                sync_tip = chroma[next_burst_start + 4 - sync_tip_len : next_burst_start - 4]

                # MAD
                med = np.median(sync_tip)
                abs_dev = np.abs(sync_tip - med)
                mad = np.median(abs_dev)

                # Accumulate the noise floor
                noise_sum += mad * 1.4826
                noise_samples += 1
            
    # Calculate the average noise floor for the entire processed region
    noise_floor = noise_sum / noise_samples if noise_samples > 0 else 0.0

    # return mean of means
    if valid_count > 0:
        return np.mean(valid_amps[:valid_count]), noise_floor

    return 0.0, noise_floor


@njit(cache=True, nogil=True)
def comb_c_pal(data, line_len):
    """Very basic comb filter, adds the signal together with a signal delayed by 2H,
    and one advanced by 2H
    line by line. VCRs do this to reduce crosstalk.
    Helps chroma stability on LP tapes in particular.
    (VCRs only adds delayed by 1h instead)
    """

    # TODO: Compensate for PAL quarter cycle offset
    data2 = data.copy()
    numlines = len(data) // line_len
    for line_num in range(16, numlines - 2):
        adv2h = data2[(line_num + 2) * line_len : (line_num + 3) * line_len]
        delayed2h = data2[(line_num - 2) * line_len : (line_num - 1) * line_len]
        line_slice = data[line_num * line_len : (line_num + 1) * line_len]
        # Let the delayed signal contribute 1/4 and advanced 1/4.
        # Could probably make the filtering configurable later.
        data[line_num * line_len : (line_num + 1) * line_len] = (
            (line_slice * 2) - (delayed2h) - adv2h
        ) / 4
    return data


@njit(cache=True, nogil=True)
def comb_c_ntsc(data, line_len):
    """Very basic comb filter, adds the signal together with a signal delayed by 1H,
    and one advanced by 1h
    line by line. VCRs do this to reduce crosstalk.
    (VCRs only adds delayed by 1h instead)
    """

    data2 = data.copy()
    numlines = len(data) // line_len
    for line_num in range(16, numlines - 2):
        advanced1h = data2[(line_num + 1) * line_len : (line_num + 2) * line_len]
        delayed1h = data2[(line_num - 1) * line_len : (line_num) * line_len]
        line_slice = data[line_num * line_len : (line_num + 1) * line_len]
        # Let the delayed signal contribute 1/3.
        # Could probably make the filtering configurable later.
        data[line_num * line_len : (line_num + 1) * line_len] = (
            (line_slice * 2) - advanced1h - delayed1h
        ) / 4
    return data


@jitclass({
    'line_number': numba.int32,
    'start': numba.int32,
    'end': numba.int32,
    'phase_deg': numba.float64,
    'phase_offset_deg': numba.float64,
    'amplitude': numba.float64,
    'magnitude': numba.float64,
    'frequency': numba.float64,
    'dc': numba.float64,
    'I': numba.float64,
    'Q': numba.float64,
    'phase_rotation': numba.int8,
    'phase_correction': numba.float64,
})
class BurstInfo:
    line_number: int
    start: int
    end: int
    center: int
    phase_deg: float
    amplitude: float
    magnitude: float
    frequency: float
    dc: float
    I: float
    Q: float
    phase_rotation: int
    phase_correction: float

    def __init__(
        self,
        line_number,
        burst_start,
        burst_end,
        burst_center,
        burst_phase_deg,
        burst_amplitude,
        burst_magnitude,
        burst_dc,
        burst_frequency,
        I,
        Q
    ):
        self.line_number = line_number
        self.start = burst_start
        self.end = burst_end
        self.center = burst_center
        self.phase_deg = burst_phase_deg
        self.amplitude = burst_amplitude
        self.magnitude = burst_magnitude
        self.dc = burst_dc
        self.frequency = burst_frequency
        self.I = I
        self.Q = Q
        self.phase_rotation = -1 # this is set later
        self.phase_correction = 0.0 # radians, fine heterodyne phase shift on top of phase_rotation


@njit(nogil=True, inline='always')
def _solve_4x4(A, b):
    """
    Inlined 4x4 Gaussian elimination solver with partial pivoting.
    """
    M = np.empty((4, 5))
    for r in range(4):
        M[r, 0] = A[r, 0]
        M[r, 1] = A[r, 1]
        M[r, 2] = A[r, 2]
        M[r, 3] = A[r, 3]
        M[r, 4] = b[r]
        
    for i in range(4):
        # Find pivot row
        max_row = i
        max_val = abs(M[i, i])
        for r in range(i + 1, 4):
            val = abs(M[r, i])
            if val > max_val:
                max_val = val
                max_row = r
                
        # Swap rows if necessary
        if max_row != i:
            for c in range(i, 5):
                tmp = M[i, c]
                M[i, c] = M[max_row, c]
                M[max_row, c] = tmp
                
        if abs(M[i, i]) < 1e-12:
            return np.zeros(4), False  # Singular matrix protection
            
        # Eliminate below
        for r in range(i + 1, 4):
            factor = M[r, i] / M[i, i]
            for c in range(i, 5):
                M[r, c] -= factor * M[i, c]
                
    # Back substitution
    x = np.empty(4)
    for i in range(3, -1, -1):
        sum_ax = 0.0
        for j in range(i + 1, 4):
            sum_ax += M[i, j] * x[j]
        x[i] = (M[i, 4] - sum_ax) / M[i, i]
        
    return x, True


@njit(nogil=True, fastmath=False, cache=True, inline='always')
def _tune_burst_measurements(
    burst, burst_start, amp_guess, phi_guess, dc_guess, fsc, f_weight=1e4, max_iter=32, max_precision=1e-10
):
    """
    Gauss-Newton optimization for tuning color burst measurements.

    Fits an NTSC/PAL analytical subcarrier model to digitized video samples:
        Model(t) = A * cos(2 * pi * f * t - phi) + dc

    Utilizes an iterative least-squares (Gauss-Newton) algorithm to extract 
    four critical parameters from the color burst window:
        1. Amplitude (A)       -> Subcarrier strength / chroma saturation
        2. Phase (phi)         -> Subcarrier phase / chroma hue
        3. DC Offset (dc)      -> Local luma/black level offset
        4. Frequency (f)       -> Local subcarrier frequency drift

    Includes a Bayesian frequency prior (f_weight) acting as a regularizer 
    to prevent the frequency parameter from diverging on noisy lines.
    """
    A = amp_guess
    phi = phi_guess
    dc = dc_guess
    f = fsc
    f_target = fsc

    N = len(burst)
    
    # Precompute time array
    t = np.empty(N, dtype=np.float64)
    for k in range(N):
        t[k] = (k + burst_start) / (4.0 * fsc)

    theta = np.empty(N, dtype=np.float64)
    cos_theta = np.empty(N, dtype=np.float64)
    sin_theta = np.empty(N, dtype=np.float64)
    r = np.empty(N, dtype=np.float64)
    
    # Pre-allocate Jacobian components
    j0 = np.empty(N, dtype=np.float64)
    j1 = np.empty(N, dtype=np.float64)
    # Note: j2 is constant 1.0, so we do not need an array for it
    j3 = np.empty(N, dtype=np.float64)

    # Pre-allocate normal equation containers
    J_JT = np.empty((4, 4), dtype=np.float64)
    J_r = np.empty(4, dtype=np.float64)

    minus_two_pi = -2.0 * np.pi

    for _ in range(max_iter):
        two_pi_f = 2.0 * np.pi * f

        theta = (two_pi_f * t) - phi
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        
        # Compute residual vector
        r = burst - (A * cos_theta + dc)
        
        # Build Jacobian components
        j0 = cos_theta
        j1 = A * sin_theta
        j3 = (minus_two_pi * t) * j1

        # np.dot utilizes BLAS-like instruction sets (SSE, AVX, or AVX-512)
        J_JT[0, 0] = np.dot(j0, j0)
        J_JT[0, 1] = np.dot(j0, j1)
        J_JT[0, 2] = np.sum(j0)          # since j2 is 1.0
        J_JT[0, 3] = np.dot(j0, j3)
        
        J_JT[1, 1] = np.dot(j1, j1)
        J_JT[1, 2] = np.sum(j1)          # since j2 is 1.0
        J_JT[1, 3] = np.dot(j1, j3)
        
        J_JT[2, 2] = float(N)            # np.dot(1.0, 1.0) for N elements
        J_JT[2, 3] = np.sum(j3)          # since j2 is 1.0
        
        J_JT[3, 3] = np.dot(j3, j3)
        
        # Compute J_r vector elements using SIMD-accelerated dot products
        J_r[0] = np.dot(j0, r)
        J_r[1] = np.dot(j1, r)
        J_r[2] = np.sum(r)               # since j2 is 1.0
        J_r[3] = np.dot(j3, r)

        # Mirror the upper triangle to the lower triangle (Exploit Symmetry)
        J_JT[1, 0] = J_JT[0, 1]
        J_JT[2, 0] = J_JT[0, 2]
        J_JT[2, 1] = J_JT[1, 2]
        J_JT[3, 0] = J_JT[0, 3]
        J_JT[3, 1] = J_JT[1, 3]
        J_JT[3, 2] = J_JT[2, 3]

        # Apply Bayesian frequency centering prior/penalty
        J_JT[3, 3] += f_weight
        J_r[3] += f_weight * (f_target - f)

        # Diagonal regularization
        J_JT[0, 0] += 1e-6
        J_JT[1, 1] += 1e-6
        J_JT[2, 2] += 1e-6
        J_JT[3, 3] += 1e-6

        # Solve system
        delta, success = _solve_4x4(J_JT, J_r)
        if not success:
            break

        delta_A = delta[0]
        delta_phi = delta[1]
        delta_dc = delta[2]
        delta_f = delta[3]

        # Apply updates
        A += delta_A
        phi += delta_phi
        dc += delta_dc
        f += delta_f

        # Break early if updates converge to tiny changes
        if (abs(delta_A) < max_precision) and \
           (abs(delta_phi) < max_precision) and \
           (abs(delta_dc) < max_precision) and \
           (abs(delta_f) < max_precision):
            break

    phi = (phi + np.pi) % (2 * np.pi) - np.pi

    return A, phi, dc, f


@njit(cache=True, nogil=True, fastmath=False)
def _demod_burst(
    burst,
    burst_start,
    burst_len,
    burst_sin,
    burst_cos,
    fsc
):
    # get initial burst measurements
    I = 0.0
    Q = 0.0
    burst_sum = 0.0

    for i in range(burst_len):
        burst_sample = burst[i]
        burst_sum += burst_sample
        carrier_idx = i + burst_start
        I += burst_sample * burst_cos[carrier_idx]
        Q += burst_sample * burst_sin[carrier_idx]


    # build starting point for refinement
    phi_guess = (math.atan2(Q, I) + math.pi) % (2.0 * math.pi) - math.pi
    dc_guess = burst_sum / burst_len
    amp_guess = (2.0 * math.sqrt(I * I + Q * Q)) / burst_len

    # refine burst measurements
    burst_amplitude, fit_phi, burst_dc, burst_frequency = _tune_burst_measurements(
        burst, burst_start, amp_guess, phi_guess, dc_guess, fsc
    )

    # Convert the absolute fitted phase shift (radians) into a fractional sample offset
    phase_sample_offset = (fit_phi % (2.0 * math.pi)) * (2.0 / math.pi)

    # Combine the geometric window midpoint with the phase shift
    burst_center_relative = (burst_len - 1) / 2.0 + phase_sample_offset
    burst_center = burst_start + burst_center_relative
    burst_phase_deg = math.degrees(fit_phi) % 360.0
    burst_magnitude = burst_amplitude * (burst_len / 2.0)

    return burst_center, burst_phase_deg, burst_amplitude, burst_magnitude, burst_dc, burst_frequency, I, Q

def _get_upconverted_burst(
    chroma,
    chroma_heterodyne,
    chroma_filter,
    current_phase,
    burst_area,
    burst_sin,
    burst_cos,
    line_number,
    line_offset,
    outwidth,
    fsc
):
    burst_filter_padding = burst_area[0]
    line_start = (line_number - line_offset) * outwidth
    burst_start = max(0, line_start + burst_area[0] - burst_filter_padding)
    burst_end = min(len(chroma), line_start + burst_area[1] + burst_filter_padding)

    upconverted_burst = (
        chroma_heterodyne[current_phase][burst_start:burst_end]
        * chroma[burst_start:burst_end]
    )

    # filter out noise so only the color burst is present
    filtered_padded = sosfiltfilt_rust(chroma_filter, upconverted_burst)
    filtered = filtered_padded[burst_filter_padding:-burst_filter_padding]

    burst_len = len(filtered)
    burst_results = _demod_burst(
        filtered, burst_start + burst_filter_padding, burst_len, burst_sin, burst_cos, fsc
    )

    return BurstInfo(
        line_number,
        burst_start,
        burst_end,
        *burst_results
    )

def _fit_head_switch_rotation(
    phase_sequence,
    chroma,
    chroma_heterodyne,
    chroma_filter,
    chroma_rotation,
    chroma_rotation_index,
    burstarea,
    burst_sin,
    burst_cos,
    fsc,
    lineoffset,
    outwidth,
    rotation_check_start_line,
    reference_lines=24,
    switch_margin=0.5,
):
    """
    Finds the line where the next video track starts at the bottom of a PAL field and
    re-applies the heterodyne phase rotation of that track from there on.

    The lines after the head switch belong to the track of the next field. That track
    uses the other phase rotation, and its starting phase is not related to the phase
    of the current track, so all 4 heterodyne phases have to be considered.

    The burst phase of each line in the head switching area is compared against the phase
    expected from the lines above it (two separate trends for the PAL V-switch line parity).
    Every switch line and starting phase of the next track is scored over the whole area
    at once, so a single noisy burst (common on LP) can not flip the rotation on its own.

    Returns the rotation index of the track active at the end of the field.
    """
    line_count = len(phase_sequence)
    lines = np.array([b.line_number for b in phase_sequence])
    region_start = int(np.searchsorted(lines, rotation_check_start_line))
    region_len = line_count - region_start
    if region_len < 2 or region_start < reference_lines:
        return chroma_rotation_index

    phase = np.radians([b.phase_deg for b in phase_sequence])
    rotation = np.array([b.phase_rotation for b in phase_sequence])
    magnitude = np.array([b.magnitude for b in phase_sequence])

    reference = np.arange(region_start - reference_lines, region_start)
    magnitude_ref = np.median(magnitude[reference])
    if magnitude_ref <= 0:
        return chroma_rotation_index

    region_lines = lines[region_start:]
    expected = np.zeros(region_len)
    for parity in (0, 1):
        ref_parity = reference[lines[reference] % 2 == parity]
        if len(ref_parity) < 3:
            return chroma_rotation_index
        trend = np.polyfit(lines[ref_parity], np.unwrap(phase[ref_parity]), 1)
        region_parity = region_lines % 2 == parity
        expected[region_parity] = np.polyval(trend, region_lines[region_parity])

    # lines without a usable burst (vsync, dropouts) do not count
    weight = np.clip(magnitude[region_start:] / magnitude_ref, 0, 1.5)
    weight[weight < 0.3] = 0

    # burst phase measured with heterodyne phase k is the unrotated phase - k * 90 degrees
    unrotated = phase[region_start:] + rotation[region_start:] * (np.pi / 2)
    candidates = (
        np.cos(
            unrotated[:, None]
            - np.arange(4)[None, :] * (np.pi / 2)
            - expected[:, None]
        )
        * weight[:, None]
    )

    region_idx = np.arange(region_len)
    current_track = np.cumsum(
        np.concatenate(([0.0], candidates[region_idx, rotation[region_start:]]))
    )

    next_rotation_index = (chroma_rotation_index + 1) % 2
    next_track_rotation = chroma_rotation[next_rotation_index]

    best_score = current_track[-1] + switch_margin
    best = None
    for switch in range(region_len):
        following = region_idx[switch:]
        steps = np.arange(region_len - switch)
        for start_phase in range(4):
            next_phases = (start_phase + next_track_rotation * steps) % 4
            score = current_track[switch] + candidates[following, next_phases].sum()
            if score > best_score:
                best_score = score
                best = (switch, start_phase)

    if best is None:
        return chroma_rotation_index

    switch, start_phase = best
    phases = rotation[region_start:].copy()
    phases[switch:] = (start_phase + next_track_rotation * np.arange(region_len - switch)) % 4

    # Lines right at the switch do not always follow either track (mid-line switch,
    # transients of the new head), use their own burst there if it is clearly off.
    def phase_error(k):
        return np.abs((unrotated - k * (np.pi / 2) - expected + np.pi) % (2 * np.pi) - np.pi)

    strong = weight >= 0.5
    for j in range(max(0, switch - 2), region_len):
        if strong[j] and phase_error(phases[j])[j] > np.radians(67.5):
            errors = [phase_error(k)[j] for k in range(4)]
            if min(errors) < np.radians(45):
                phases[j] = int(np.argmin(errors))

    # The new head often has a fixed chroma phase offset to the old one (not a multiple
    # of 90 degrees), which shows as a hue change at the bottom of every other field.
    following = np.arange(switch, region_len)
    following = following[strong[following]]
    phase_correction = 0.0
    if len(following) >= 2:
        residual = unrotated[following] - phases[following] * (np.pi / 2) - expected[following]
        phase_correction = np.angle(np.sum(weight[following] * np.exp(1j * residual)))
        if abs(phase_correction) < np.radians(3):
            phase_correction = 0.0

    for j in range(max(0, switch - 2), region_len):
        idx = region_start + j
        next_phase = int(phases[j])
        if next_phase == rotation[idx] and j < switch:
            continue
        burst = _get_upconverted_burst(
            chroma,
            chroma_heterodyne,
            chroma_filter,
            next_phase,
            burstarea,
            burst_sin,
            burst_cos,
            lines[idx],
            lineoffset,
            outwidth,
            fsc,
        )
        burst.phase_rotation = next_phase
        if j >= switch:
            burst.phase_correction = phase_correction
        phase_sequence[idx] = burst

    return next_rotation_index


def _get_phase_sequence(
    chroma,
    chroma_heterodyne,
    chroma_filter,
    chroma_rotation,
    chroma_rotation_starting_index,
    burstarea,
    burst_sin,
    burst_cos,
    fsc,
    lineoffset,
    outwidth,
    last_line,
    detect_chroma_track_phase,
    rotation_check_start_line,
    track_change_threshold,
    color_system
):
    do_phase_rotation_check = (
        detect_chroma_track_phase
        and chroma_rotation is not None
        and chroma_heterodyne is not None
    )

    # PAL uses a model fit over the whole head switching area instead of the line by line check below
    fit_head_switch = do_phase_rotation_check and color_system == "PAL"
    if fit_head_switch:
        do_phase_rotation_check = False

    phase_sequence = []

    if chroma_rotation_starting_index is None:
        # first field
        chroma_rotation_starting_index = 0
        chroma_rotation_index = 0

    if chroma_rotation:
        # color under format that uses a phase rotated heterodyne to down convert the composite chroma
        chroma_rotation_index = chroma_rotation_starting_index
        track_rotation = chroma_rotation[chroma_rotation_index]
    else:
        # format that uses a fixed heterodyne phase, or does not rotate
        chroma_rotation_index = 0
        track_rotation = chroma_rotation_starting_index
    """
    "...a signal that represents phase zero with respect to the chroma signal phase 
    +90°, +180°, +270° etc. or a phase 0°, -90°. —180°. —270°. etc., 
    depending upon which head is on the tape at the particular time.

    The direction of phase rotation, being related to which head is on the tape at a given time,
    can be determined and preset by sensing whether the PG (pulse generator) pulse is positive-going or negative-going."
     - https://archive.org/details/rca-vcr-1-red-book-w-cover/page/n25/mode/2up?q=phase

    See also: https://archive.org/details/video-technical-guide/page/1-9/mode/2up?q=phase

    The phase rotation switch is determined at record time depending on which video head is on the tape.
    This rotation switch can occur in the middle of a line, causing a small phase artifact
    TODO: It may be possible to detect where this happens on the line and correct the phase issue mid-line
          Possibly a 2D aware detection could be used to determine where the color phase is rotated +-90 degrees relative to the lines above and below
    """

    current_phase = 0
    use_next_phase = False
    for linenumber in range(lineoffset, last_line):
        if use_next_phase:
            # reuse the calculated phase from the previous iteration
            current_phase = next_phase
            current_burst = next_burst

            use_next_phase = False
        else:
            current_phase = (current_phase + track_rotation) % 4
            current_burst = _get_upconverted_burst(
                chroma,
                chroma_heterodyne,
                chroma_filter,
                current_phase,
                burstarea,
                burst_sin,
                burst_cos,
                linenumber,
                lineoffset,
                outwidth,
                fsc
            )

        # check if the track has rotated around the head switching area
        if (
            do_phase_rotation_check
            and linenumber >= rotation_check_start_line
            and linenumber < last_line - 1
        ):
            # get the next burst using the phase rotation for the current track
            next_phase = (current_phase + track_rotation) % 4
            next_burst = _get_upconverted_burst(
                chroma,
                chroma_heterodyne,
                chroma_filter,
                next_phase,
                burstarea,
                burst_sin,
                burst_cos,
                linenumber + 1,
                lineoffset,
                outwidth,
                fsc
            )

            if color_system == "NTSC":
                # check one line back
                comparison_burst: BurstInfo = current_burst
            else: # color_system in ("PAL", "PAL_M", "NLINHA", "MESECAM")
                # check two lines back
                comparison_burst: BurstInfo = phase_sequence[-1]

            phase_delta_quadrant = abs(
                (next_burst.phase_deg - comparison_burst.phase_deg + 180) % 360 - 180
            )
            if phase_delta_quadrant > track_change_threshold:
                # burst is more in phase than out of phase, flip rotation so it remains out of phase
                chroma_rotation_index = (chroma_rotation_index + 1) % 2
                track_rotation = chroma_rotation[chroma_rotation_index]
            else:
                use_next_phase = True

        current_burst.phase_rotation = current_phase
        phase_sequence.append(current_burst)

    if fit_head_switch:
        chroma_rotation_index = _fit_head_switch_rotation(
            phase_sequence,
            chroma,
            chroma_heterodyne,
            chroma_filter,
            chroma_rotation,
            chroma_rotation_index,
            burstarea,
            burst_sin,
            burst_cos,
            fsc,
            lineoffset,
            outwidth,
            rotation_check_start_line,
        )

    if chroma_rotation and chroma_rotation_index == chroma_rotation_starting_index:
        # rotate the phase for the next field, if rotation was not detected
        chroma_rotation_index = (chroma_rotation_index + 1) % 2

    return chroma_rotation_index, phase_sequence


def get_phase_rotation_sequence(
    chroma,
    chroma_heterodyne,
    chroma_filter,
    chroma_rotation,
    chroma_rotation_index,
    lineoffset,
    linesout,
    outwidth,
    burstarea,
    burst_sin,
    burst_cos,
    fsc,
    detect_chroma_track_phase,
    rotation_check_start_line,
    enable_color_killer,
    prev_burst_detected_line,
    color_system,
):
    # Detects the correct color-under heterodyne starting phase and rotation direction
    # Additional for NTSC, this function calculates the color burst average for burst-locked TBC later on
    track_change_threshold = 90
    burst_check_skip_lines = 16

    # TODO Expose as option, possible this needs to be relative to the sync pulse and level detection
    burst_magnitude_threshold = 2.5e4

    end = linesout + lineoffset

    chroma_rotation_index, phase_sequence = _get_phase_sequence(
        chroma,
        chroma_heterodyne,
        chroma_filter,
        chroma_rotation,
        chroma_rotation_index,
        burstarea,
        burst_sin,
        burst_cos,
        fsc,
        lineoffset,
        outwidth,
        end,
        detect_chroma_track_phase,
        rotation_check_start_line,
        track_change_threshold,
        color_system
    )

    burst_check_start = burst_check_skip_lines
    burst_check_end = end - burst_check_skip_lines
    burst_detected_line = 0 # color enabled by default

    if chroma_rotation:
        # detect relative phase difference between lines
        delta_0 = 0
        delta_90 = 0
        delta_180 = 0
        delta_270 = 0

        for i in range(1, len(phase_sequence)):
            previous_burst = phase_sequence[i-1]
            current_burst = phase_sequence[i]

            if current_burst.line_number > burst_check_start and current_burst.line_number < burst_check_end:
                delta = (current_burst.phase_deg - previous_burst.phase_deg) % 360
                bucket = int((delta + 45) // 90) % 4

                if bucket == 0:
                    delta_0 += 1
                elif bucket == 1:
                    delta_90 += 1
                elif bucket == 2:
                    delta_180 += 1
                else:
                    delta_270 += 1

        if color_system == "NTSC":
            # if the bursts are out of phase with each other, the track was miss-detected, flip phase and recalculate sequence
            flip_track_phase = delta_0 < delta_180
        else:  # color_system in ("PAL", "PAL_M", "NLINHA", "MESECAM")
            # each line should alternate phase, if there are repeated sequences of phase, recalculate
            alt1 = delta_90 + delta_270
            alt2 = delta_0 + delta_180

            # choose whichever pattern dominates
            flip_track_phase = alt1 < alt2
    else:
        # no difference between track phases, do not flip
        flip_track_phase = False

    if flip_track_phase:
        # recalculate with the corrected track rotation
        chroma_rotation_index, phase_sequence = _get_phase_sequence(
            chroma,
            chroma_heterodyne,
            chroma_filter,
            chroma_rotation,
            chroma_rotation_index,
            burstarea,
            burst_sin,
            burst_cos,
            fsc,
            lineoffset,
            outwidth,
            end,
            detect_chroma_track_phase,
            rotation_check_start_line,
            track_change_threshold,
            color_system
        )

    # calculate the average color phase for even and odd lines
    even_I_total = 0
    even_Q_total = 0
    odd_I_total = 0
    odd_Q_total = 0

    avg_count = 0
    burst_magnitude_avg = 0

    for burst in phase_sequence:
        if burst.line_number > burst_check_start and burst.line_number < burst_check_end:
            I = burst.I
            Q = burst.Q

            if burst.magnitude != 0:
                I /= burst.magnitude
                Q /= burst.magnitude

                avg_count += 1
                burst_magnitude_avg += burst.magnitude

                if enable_color_killer:
                    # find the first line that might have a valid burst if the previous field had the burst disabled
                    # broadcasters would sometime turn on the burst mid-field, so attempt to detect that transition here
                    if (
                        prev_burst_detected_line == -1 # previous field had color killer activated
                        and burst_detected_line == 0 and burst.magnitude > burst_magnitude_threshold # first burst that exceeds threshold
                    ):
                        # first burst that exceeds threshold
                        # color killer will be active until this line, then it deactivates
                        # it is only reactivated after an entire field is without color (below)
                        burst_detected_line = burst.line_number
            
                if burst.line_number % 2:
                    odd_I_total += I
                    odd_Q_total += Q
                else:
                    even_I_total += I
                    even_Q_total += Q
    
    burst_magnitude_avg /= avg_count

    if enable_color_killer:
        if burst_magnitude_avg < burst_magnitude_threshold:
            # (re)activate color killer for the entire field
            burst_detected_line = -1

    burst_phase_avg = np.degrees(np.arctan2(even_Q_total + odd_Q_total, even_I_total + odd_I_total)) % 360
    even_burst_phase_avg = np.degrees(np.arctan2(even_Q_total, even_I_total)) % 360
    odd_burst_phase_avg = np.degrees(np.arctan2(odd_Q_total, odd_I_total)) % 360

    return chroma_rotation_index, phase_sequence, burst_detected_line, burst_magnitude_avg, burst_phase_avg, even_burst_phase_avg, odd_burst_phase_avg


@njit(cache=False, nogil=True, fastmath=False)
def upconvert_chroma(
    chroma,
    uphet,
    lineoffset,
    outwidth,
    phase_rotation_sequence,
    chroma_heterodyne,
):
    for burst in phase_rotation_sequence:
        # The burst lock runs before PAL fields get their lineoffset, so the
        # sequence starts with entries for lines above the first output line.
        # Those would index backwards from the end of the field.
        if burst.line_number < lineoffset:
            continue

        linestart = (burst.line_number - lineoffset) * outwidth
        lineend = linestart + outwidth

        heterodyne = chroma_heterodyne[burst.phase_rotation][linestart:lineend]
        c = chroma[linestart:lineend]
        if burst.phase_correction != 0.0:
            # the next heterodyne phase is 90 degrees further, mix both for the fractional step
            quadrature = chroma_heterodyne[(burst.phase_rotation + 1) % 4][linestart:lineend]
            uphet[linestart:lineend] = c * (
                heterodyne * math.cos(burst.phase_correction)
                + quadrature * math.sin(burst.phase_correction)
            )
        else:
            uphet[linestart:lineend] = c * heterodyne


@njit(nogil=True, cache=False, fastmath=False)
def upconvert_chroma_phase_comp(
    chroma,
    lineoffset,
    outwidth,
    phase_rotation_sequence,
    color_under_carrier_fs,
    fsc,
    target_phase_even,
    target_phase_odd
):
    deg2rad_scale = np.pi / 180.0
    pi_over_two = np.pi / 2.0

    # Initial nominal reference coefficient
    het_hz_nominal = color_under_carrier_fs
    het_coefficient = pi_over_two * (1.0 + het_hz_nominal / fsc)

    target_phase_even_rad = target_phase_even * deg2rad_scale
    target_phase_odd_rad = target_phase_odd * deg2rad_scale
    num_bursts = len(phase_rotation_sequence)

    coeff_step_factor = pi_over_two / (fsc * outwidth)

    # Pre-generate a local pixel coordinate array to help Numba vectorize
    # Computing on a local range [0, outwidth) helps the compiler reason about alignment
    local_idx = np.arange(outwidth, dtype=np.float64)

    for idx in range(num_bursts):
        current_burst = phase_rotation_sequence[idx]

        # Entries for lines above the first output line would index backwards
        # from the end of the field (see upconvert_chroma).
        if current_burst.line_number < lineoffset:
            continue

        # Solve for current line's active het_hz
        k_current = current_burst.frequency / fsc
        het_hz_current = k_current * color_under_carrier_fs

        # Solve for next line's active het_hz
        if idx < num_bursts - 1:
            next_burst = phase_rotation_sequence[idx + 1]
            k_next = next_burst.frequency / fsc
            het_hz_next = k_next * color_under_carrier_fs
        else:
            het_hz_next = het_hz_current

        linestart = (current_burst.line_number - lineoffset) * outwidth
        lineend = linestart + outwidth

        # Determine target phase
        if current_burst.line_number % 2 != 0:
            target_phase_rad = target_phase_odd_rad
        else:
            target_phase_rad = target_phase_even_rad

        # Initial starting phase
        theta_0 = het_coefficient * linestart + (
            current_burst.phase_rotation * pi_over_two
            + target_phase_rad 
            + current_burst.phase_deg * deg2rad_scale
        )

        # Coefficient step parameters
        alpha = pi_over_two * (1.0 + het_hz_current / fsc)
        delta_coeff = (het_hz_next - het_hz_current) * coeff_step_factor
        beta = 0.5 * delta_coeff
        dc_val = current_burst.dc

        # Slice target and source arrays to provide direct contiguous memory views
        chroma_slice = chroma[linestart:lineend]

        # No outer dependencies so LLVM can vectorize
        for k in range(outwidth):
            # Compute closed-form phase directly (no dependency on previous k)
            theta_k = theta_0 + alpha * local_idx[k] + beta * (local_idx[k] * local_idx[k])
            
            # Vectorized trigonometric and arithmetic execution
            chroma_slice[k] = chroma_slice[k] * -np.cos(theta_k) - dc_val


@njit(cache=True, nogil=True)
def burst_deemphasis(chroma, lineoffset, linesout, outwidth, burstarea):
    for line in range(lineoffset, linesout + lineoffset):
        linestart = (line - lineoffset) * outwidth
        lineend = linestart + outwidth

        chroma[linestart + burstarea[1] + 4 : lineend] *= 2

    return chroma


@njit(cache=True, nogil=True, fastmath=False)
def shift_chroma_and_remove_dc(out_chroma, move):
    n = len(out_chroma)
    move %= n
    
    mean_acc = 0

    # save wrapped values
    tmp = np.empty(move, dtype=out_chroma.dtype)

    for i in range(move):
        tmp[i] = out_chroma[n - move + i]

    # single pass shift
    for i in range(n - move - 1, -1, -1):
        mean_acc += out_chroma[i]
        out_chroma[i + move] = out_chroma[i]

    # small wrap-around copy
    for i in range(move):
        mean_acc += tmp[i]
        out_chroma[i] = tmp[i]

    mean_acc /= n

    # crude DC offset removal
    for i in range(n):
        out_chroma[i] -= mean_acc


def chroma_block_filter(data, fft_gain, blocklen, move):
    """Zero-phase chroma filtering of one demod block through its |H|^2 spectrum gain."""
    out_chroma = sps_fft.irfft(sps_fft.rfft(data[:blocklen]) * fft_gain, n=blocklen).astype(
        np.float32
    )

    shift_chroma_and_remove_dc(out_chroma, move)

    return out_chroma


def chroma_color_under_filter(
    data, filter, blocklen, notch, do_notch=None, move=10, audio_notch=None
):
    out_chroma = sosfiltfilt_rust(filter, data[:blocklen])

    if audio_notch is not None:
        out_chroma = sps.filtfilt(
            audio_notch[0],
            audio_notch[1],
            out_chroma,
        )

    if do_notch is not None and do_notch:
        out_chroma = sps.filtfilt(
            notch[0],
            notch[1],
            out_chroma,
        )

    # Move chroma to compensate for Y filter delay.
    # value needs tweaking, ideally it should be calculated if possible.
    # TODO: Not sure if we need this after hilbert filter change, needs check.
    shift_chroma_and_remove_dc(out_chroma, move)

    return out_chroma


def decode_chroma_phase_rotation(
    field,
    disable_tracking_cafc=False,
    chroma_rotation=None,
    detect_chroma_track_phase=False,
):
    chroma, _, _ = ldd.Field.downscale(field, channel="demod_burst")

    lineoffset = field.lineoffset + 1
    linesout = field.outlinecount
    outwidth = field.outlinelen

    burstarea = get_burst_area(field)
    rotation_check_start_line = lineoffset + linesout - 16

    # Rotation per track
    # VHS PAL:      Track1 0,   Track2 -90
    # VHS NTSC:     Track1 +90, Track2 -90
    # Betamax PAL:  None - uses frequency offset instead
    # Betamax NTSC: Track1 180, Track2 0
    # Video8 PAL:   Track1 0,   Track2 -90
    # Video8 NTSC:  Track1 0,   Track2 180

    chroma_heterodyne = (
        field.rf.chroma_afc.getLatchedChromaHet()
        if (field.rf.do_cafc and not disable_tracking_cafc)
        else field.rf.chroma_heterodyne
    )

    prev_burst_detected_line = 0
    if field.prevfield is not None:
        prev_burst_detected_line = field.prevfield.burst_detected_line

    track_phase, phase_sequence, burst_detected_line, burst_magnitude_avg, burst_phase_avg, even_burst_phase_avg, odd_burst_phase_avg = get_phase_rotation_sequence(
        chroma,
        chroma_heterodyne,
        field.rf.Filters["FChromaFinal"],
        chroma_rotation,
        field.rf.track_phase, # index for chroma rotation, and static if there is no chroma rotation
        lineoffset,
        linesout,
        outwidth,
        burstarea,
        field.rf.fsc_wave,
        field.rf.fsc_cos_wave,
        field.rf.SysParams['fsc_mhz'] * 1e6,
        detect_chroma_track_phase,
        rotation_check_start_line, # check for track phase rotation around the headswitching area (bottom of field)
        field.rf.options.enable_color_killer,
        prev_burst_detected_line,
        field.rf.color_system,
    )

    return track_phase, phase_sequence, burst_detected_line, burst_magnitude_avg, burst_phase_avg, even_burst_phase_avg, odd_burst_phase_avg


def measure_secam_under_carrier_offset(
    chroma,
    linesout,
    outwidth,
    window,
    samp_rate,
    pair_center,
    separation_range=(90e3, 230e3),
):
    """Measure how far a SECAM colour-under rest carrier pair sits from
    its nominal position, using the undeviated subcarrier on the late back
    porch of each line (the early porch is still sweeping from the previous
    line's carrier switch). For ME-SECAM this picks up the recording VCR's
    down-conversion crystal error, which otherwise ends up as an offset of
    both restored subcarriers. (SECAM method 1 has no conversion crystal, so
    for it this is only useful as a diagnostic and to recognise which of the
    two recording methods a tape actually used.)

    separation_range bounds the accepted distance between the two carrier
    clusters: the pair is nominally 156.25 kHz apart for ME-SECAM and
    39.0625 kHz apart for method 1 (a quarter of foR - foB).

    Returns the offset in Hz of the measured pair midpoint from pair_center,
    or None if no reliable measurement could be made. Single-field accuracy
    is on the order of +-100 Hz (ringing from the per-line carrier switch
    beats across the short porch window); averaging across fields washes
    this out. Crystal errors being chased are in the kHz range.
    """
    # Stay clear of the vertical interval and head switch area.
    SKIP_LINES = 20
    MIN_LINES_PER_CLUSTER = 8
    # Reject measurements where the two clusters land somewhere else
    # entirely.
    MIN_SEPARATION, MAX_SEPARATION = separation_range

    window_start, window_end = window
    freq_scale = samp_rate / (2 * np.pi)

    # Analytic signal over the whole field so the short per-line windows are
    # free of transform edge effects (a windowed transform of just the porch
    # would bias the frequency estimate by hundreds of Hz).
    n_fft = sps_fft.next_fast_len(len(chroma))
    analytic = sps.hilbert(chroma, N=n_fft)[: len(chroma)]

    freqs = []
    envs = []

    for linenumber in range(SKIP_LINES, linesout - SKIP_LINES):
        line_start = linenumber * outwidth
        start = line_start + window_start
        end = line_start + window_end
        if start < 0 or end > len(chroma):
            continue

        window_analytic = analytic[start:end]
        # Instantaneous frequency; median rejects FM clicks and noise spikes.
        f_inst = np.diff(np.unwrap(np.angle(window_analytic))) * freq_scale
        freqs.append(np.median(f_inst))
        envs.append(np.median(np.abs(window_analytic)))

    if not freqs:
        return None

    freqs = np.asarray(freqs)
    envs = np.asarray(envs)

    # Ignore lines where the porch carrier is too weak to measure
    # (dropouts, colour killed lines).
    valid = envs > (np.median(envs) * 0.25)
    low = freqs[valid & (freqs < pair_center)]
    high = freqs[valid & (freqs >= pair_center)]

    if len(low) < MIN_LINES_PER_CLUSTER or len(high) < MIN_LINES_PER_CLUSTER:
        return None

    low_carrier = np.median(low)
    high_carrier = np.median(high)
    separation = high_carrier - low_carrier
    if separation < MIN_SEPARATION or separation > MAX_SEPARATION:
        return None

    return ((low_carrier + high_carrier) / 2) - pair_center


# SECAM subcarrier rest frequencies and HF ("cloche"/bell) pre-emphasis
# constants from ITU-R BT.470-6 table 2 / BT.1700: the subcarrier amplitude
# follows G = M0 * |1 + j16F| / |1 + j1.26F| with F = f/f0 - f0/f.
SECAM_FOR = 4406250.0
SECAM_FOB = 4250000.0
SECAM_BELL_F0 = 4286000.0
# Colour-under rest carrier pair midpoints, used to tell the two VHS SECAM
# recording methods apart from the porch carriers.
SECAM_M1_UNDER_PAIR_CENTER = (SECAM_FOB / 4 + SECAM_FOR / 4) / 2  # 1082031.25
MESECAM_UNDER_PAIR_CENTER = 5060571.875 - (SECAM_FOR + SECAM_FOB) / 2  # 732446.875
# Nominal pair separation is 39.0625 kHz; the gates are loose because this is
# measured over active video (see _secam_method_diagnostic) where content
# deviation biases the per-line medians.
SECAM_M1_SEPARATION_RANGE = (18e3, 60e3)
MESECAM_SEPARATION_RANGE = (90e3, 230e3)  # nominal pair separation 156.25 kHz


def secam_bell_gain(freq_hz):
    """Relative SECAM subcarrier HF pre-emphasis (bell) gain at the given
    instantaneous frequency, normalized to 1.0 at f0 (BT.470-6)."""
    f = freq_hz / SECAM_BELL_F0
    bell_f = f - 1.0 / f
    return np.sqrt((1.0 + (16.0 * bell_f) ** 2) / (1.0 + (1.26 * bell_f) ** 2))


def _env_flag(name, default):
    """Boolean env knob: unset -> default; '', '0', 'false', 'no', 'off'
    (any case) -> False; anything else -> True."""
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("", "0", "false", "no", "off")


def secam_cloche_knobs(apply_bells=True):
    """(exponent, min_phase) of the lowband cloche applied to the SECAM
    method 1 under band before the phase measurement.

    Defaults ON: exponent 1.0 (full receiver depth) realised as a min-phase
    network - together with the default-on anti-bell network
    (CHD_AB_ANTIBELL_NETWORK), the measured per-field advance and the
    cloche-derived Y/C delay, the configuration that won the bell study.
    CHD_AB_UNDER_CLOCHE=0 disables the cloche altogether (and with it the
    advance and the Y/C delay); CHD_AB_UNDER_CLOCHE_MINPHASE=0 falls back to
    the zero-phase realisation. apply_bells=False reports the cloche as off
    (the identification pass runs bell-free).
    """
    if not apply_bells:
        return 0.0, False
    exp = float(os.environ.get("CHD_AB_UNDER_CLOCHE", 1.0) or 0)
    return exp, _env_flag("CHD_AB_UNDER_CLOCHE_MINPHASE", True)


def _cloche_gd_equalize(hmp, fax, f0u, samp_rate):
    """Corridor group-delay equaliser for the min-phase cloche: an all-pass
    that flattens the filter's GD to its transition-sideband value across the
    deviation corridor (full correction within +-CHD_AB_UNDER_CLOCHE_GDEQ_W1
    of the centre, cosine-tapered to no correction by +-_W2), leaving the
    skirts' dispersion - where the ghost suppression lives - untouched.
    Magnitude is unchanged. With this, bodies and transitions co-time, so no
    Y/C re-seat delay is needed (the derivation returns ~0 automatically).
    The broadcast-era analogue is the studio group-delay corrector; consumer
    decks never had one."""
    w1 = float(os.environ.get("CHD_AB_UNDER_CLOCHE_GDEQ_W1", 120e3))
    w2 = float(os.environ.get("CHD_AB_UNDER_CLOCHE_GDEQ_W2", 170e3))
    ph = np.unwrap(np.angle(hmp))
    dfreq = fax[1] - fax[0]
    tau = -np.gradient(ph) / (2.0 * np.pi * dfreq)
    off = np.abs(fax - f0u)
    ring = (off >= 100e3) & (off <= 140e3)
    tau_target = float(np.mean(tau[ring]))
    w = np.zeros_like(fax)
    w[off <= w1] = 1.0
    t = (off > w1) & (off < w2)
    w[t] = 0.5 + 0.5 * np.cos(np.pi * (off[t] - w1) / (w2 - w1))
    excess = w * (tau - tau_target)
    phi = 2.0 * np.pi * np.cumsum(excess) * dfreq
    return hmp * np.exp(1j * phi)


def _blend_per_line(sig_db, sig_dr, dr_on_even, outwidth, x0=20, x1=60):
    """Per-line selection between two whole-field signals: D'R lines take
    sig_dr, D'B lines sig_db (line_is_dr = (n % 2 == 0) == dr_on_even, as in
    regenerate_secam_blanking). The switch is a raised-cosine crossfade over
    px x0..x1 of each line, inside sync, where the blanking resynthesis later
    overwrites anyway."""
    n = len(sig_db)
    nlines = (n + outwidth - 1) // outwidth
    w = np.empty(n)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(x1 - x0) / float(x1 - x0))
    prev = None
    for ln in range(nlines):
        a = ln * outwidth; b = min(a + outwidth, n)
        tgt = 1.0 if ((ln % 2 == 0) == bool(dr_on_even)) else 0.0
        if prev is None or prev == tgt:
            w[a:b] = tgt
        else:
            seg = np.full(b - a, tgt)
            seg[: min(x0, b - a)] = prev
            r_end = min(x1, b - a)
            if r_end > x0:
                seg[x0:r_end] = prev + (tgt - prev) * ramp[: r_end - x0]
            w[a:b] = seg
        prev = tgt
    return sig_db * (1.0 - w) + sig_dr * w


def upconvert_secam_method1(
    chroma, samp_rate, under_bpf, carrier_mult, rest_amplitude,
    return_envelope=False, apply_bells=True, dr_on_even=None, outwidth=None
):
    """Restore the studio SECAM chroma block from a method 1 colour-under
    signal (IEC 60774-1 6.4.1: recorded through a divide-by-4 counter) by
    multiplying the carrier phase back up.

    Unlike the heterodyne formats this scales carrier and deviation together,
    so tape timebase error self-corrects and there is no LO to servo. The
    divider outputs a constant-amplitude signal, so the BT.470 bell
    pre-emphasis is regenerated here from the restored instantaneous
    frequency to put the amplitude envelope back on spec for downstream
    SECAM decoders.

    Returns (restored, inst_freq): the restored chroma block signal and the
    smoothed restored-domain instantaneous frequency it was shaped with
    (the latter is reused for line identification). With return_envelope the
    band-passed under-carrier envelope is returned as a third element (used
    by regenerate_secam_blanking for local amplitude matching).

    dr_on_even/outwidth (pass 2 only) give the field's line parity so the
    optional per-component cloche (CHD_AB_UNDER_CLOCHE_PER_COMPONENT=1) can
    centre the weighting on each line's own rest carrier instead of the
    fixed BT.470 centre.

    apply_bells=False ignores the bell stages (the default-on under-cloche
    and the experimental anti-bell/bell network phase knobs) and produces
    the plain quasi-static restoration: used for the identification pass,
    whose output doubles as the dispersion-free timing reference for the
    measured advance.
    """
    mask_spec = os.environ.get("CHD_AB_UNDER_MASK")
    if mask_spec:
        # FFT-domain trapezoid: flat top with independently shaped skirts.
        # Spec: flatlo,flathi,db3lo,db3hi,footlo,foothi in MHz. Each skirt
        # is a cosine taper raised to the power that puts its -3 dB point
        # where specified, so both the flat span and the -3 dB span of the
        # JVC BPF-2 sketch can be matched directly.
        flatlo, flathi, db3lo, db3hi, footlo, foothi = (
            float(v) * 1e6 for v in mask_spec.split(","))
        n_m = sps_fft.next_fast_len(len(chroma))
        fax_m = np.fft.rfftfreq(n_m, 1.0 / samp_rate)
        g_m = np.ones_like(fax_m)
        def _skirt(t3):
            base = 0.5 + 0.5 * np.cos(np.pi * np.clip(t3, 0.0, 1.0))
            return base
        # low skirt
        t = (flatlo - fax_m) / max(flatlo - footlo, 1.0)
        t3 = (flatlo - db3lo) / max(flatlo - footlo, 1.0)
        alpha = np.log(0.7071) / np.log(0.5 + 0.5 * np.cos(np.pi * t3))
        lo_g = _skirt(t) ** alpha
        g_m = np.where(fax_m < flatlo, lo_g, g_m)
        # high skirt
        t = (fax_m - flathi) / max(foothi - flathi, 1.0)
        t3 = (db3hi - flathi) / max(foothi - flathi, 1.0)
        alpha = np.log(0.7071) / np.log(0.5 + 0.5 * np.cos(np.pi * t3))
        hi_g = _skirt(t) ** alpha
        g_m = np.where(fax_m > flathi, hi_g, g_m)
        g_m = np.where((fax_m <= footlo) | (fax_m >= foothi), 0.0, g_m)
        filtered = np.fft.irfft(np.fft.rfft(chroma, n=n_m) * g_m,
                                n=n_m)[: len(chroma)]
    else:
        filtered = sosfiltfilt_rust(under_bpf, chroma)

    # Receiver-style cloche weighting on the under band before the phase
    # extraction: attenuates off-carrier energy (luma-FM splatter) the way a
    # hardware lowband bell block does. CHD_AB_UNDER_CLOCHE is the exponent
    # on the BT.470 inverse-bell magnitude mapped to the counted-down block
    # (1.0 = full receiver depth, the default; 0.5 = ~half depth in dB; 0 =
    # off). Realised min-phase by default (see secam_cloche_knobs).
    cloche_exp, use_minphase = secam_cloche_knobs(apply_bells)
    # Opt-in splatter-probe gate: chroma never lives at 0.55-0.85 MHz, so
    # energy there (relative to the colour-under block) is luma-FM sideband
    # splatter by construction. Below the threshold the tape does not need
    # the min-phase realization's suppression, so fall back to the
    # zero-phase cloche (exact timing, no advance needed). Stateless and
    # thread-safe: decided per call from this block's own signal.
    gate = os.environ.get("CHD_AB_SPLATTER_GATE")
    if cloche_exp > 0 and use_minphase and gate:
        nyq_g = samp_rate / 2
        probe_sos_g = sps.butter(3, [550e3 / nyq_g, 850e3 / nyq_g],
                                 btype="bandpass", output="sos")
        probe_rms = np.sqrt(np.mean(sps.sosfiltfilt(probe_sos_g, chroma) ** 2))
        under_rms = np.sqrt(np.mean(filtered ** 2))
        ratio = probe_rms / max(under_rms, 1e-12)
        use_minphase = ratio >= float(gate)
        ldd.logger.debug(
            "SECAM splatter probe: probe/under RMS %.3f (threshold %s) -> %s cloche"
            % (ratio, gate, "min-phase" if use_minphase else "zero-phase")
        )
    cloche_mag = None
    if cloche_exp > 0:
        def _apply_cloche(sig, f0u):
            """Cloche weighting centred on f0u (under-domain Hz); returns
            (filtered, (fax, magnitude))."""
            n_cl = sps_fft.next_fast_len(len(sig))
            spec = np.fft.rfft(sig, n=n_cl)
            fax = np.fft.rfftfreq(n_cl, 1.0 / samp_rate)
            dz = float(os.environ.get("CHD_AB_UNDER_CLOCHE_DEADZONE_KHZ", 0)) * 1e3
            if dz > 0:
                # Flat within the dead zone around centre (where flat-field
                # parked deviations live), normal slope beyond: rejects the
                # further-out splatter beats without compressing modulation
                # index on low-saturation content.
                eff = np.maximum(np.abs(fax - f0u) - dz, 0.0)
                Fu = 2.0 * eff / f0u
            else:
                Fu = np.where(fax > 0, fax / f0u - f0u / np.maximum(fax, 1.0), 0.0)
            g = np.abs((1 + 1.26j * Fu) / (1 + 16j * Fu)) ** cloche_exp
            floor_db = float(os.environ.get("CHD_AB_UNDER_CLOCHE_FLOOR_DB", 0))
            if floor_db > 0:
                g = np.maximum(g, 10.0 ** (-floor_db / 20.0))
            floor_lo = float(os.environ.get("CHD_AB_UNDER_CLOCHE_FLOOR_LO_DB", 0))
            if floor_lo > 0:
                # shallower floor below centre: saturated reds and yellows park
                # the carrier at the low end of the corridor
                g = np.where(fax < f0u, np.maximum(g, 10.0 ** (-floor_lo / 20.0)), g)
            if use_minphase:
                # Minimum-phase realization of the same magnitude via the
                # cepstral method: phase is the Hilbert transform of ln|g|,
                # so magnitude and phase form the causal pair a real network
                # would have (no symmetric pre-ring, no zero-phase index
                # compression mismatch).
                lnmag = np.concatenate([np.log(np.maximum(g, 1e-6)),
                                        np.log(np.maximum(g, 1e-6))[-2:0:-1]])
                nfull = len(lnmag)
                cep = np.fft.ifft(lnmag).real
                lift = np.zeros(nfull)
                lift[0] = 1.0
                lift[1:nfull // 2] = 2.0
                lift[nfull // 2] = 1.0
                hmp = np.exp(np.fft.fft(cep * lift))[: len(g)]
                if os.environ.get("CHD_AB_UNDER_CLOCHE_GDEQ"):
                    hmp = _cloche_gd_equalize(hmp, fax, f0u, samp_rate)
                adv_env = os.environ.get("CHD_AB_UNDER_CLOCHE_ADVANCE_US", "auto")
                if adv_env == "auto":
                    # cancel the bulk group delay: mean GD of the constructed
                    # filter over the deviation corridor, so it adapts to
                    # whatever magnitude the other knobs sculpted
                    ph_mp = np.unwrap(np.angle(hmp))
                    dfreq = fax[1] - fax[0]
                    tau = -np.gradient(ph_mp) / (2.0 * np.pi * dfreq)
                    sel = (fax >= 975e3) & (fax <= 1189.0625e3)
                    adv_s = float(np.mean(tau[sel]))
                else:
                    adv_s = float(adv_env) * 1e-6
                if adv_s != 0.0:
                    hmp = hmp * np.exp(2j * np.pi * fax * adv_s)
                out = np.fft.irfft(spec * hmp, n=n_cl)[: len(sig)]
            else:
                out = np.fft.irfft(spec * g, n=n_cl)[: len(sig)]
            return out, (fax, g)

        per_comp = (_env_flag("CHD_AB_UNDER_CLOCHE_PER_COMPONENT", False)
                    and dr_on_even is not None and outwidth)
        if per_comp:
            # Per-component cloche: centre the weighting on each line's own
            # rest carrier (f_OB/4 on D'B lines, f_OR/4 on D'R lines) instead
            # of the fixed BT.470 centre, which sits 9 kHz from f_OB/4 but 30
            # kHz from f_OR/4 and so biases D'R transitions (FM capture toward
            # the better-passed carrier) while leaving D'B symmetric. A TV has
            # one fixed cloche; we know every line's component from pass 1.
            # Two filtered copies, blended per line in the sync region.
            f_b, cloche_mag = _apply_cloche(filtered, SECAM_FOB / 4.0)
            f_r, _ = _apply_cloche(filtered, SECAM_FOR / 4.0)
            filtered = _blend_per_line(f_b, f_r, dr_on_even, outwidth)
        else:
            f0u = float(os.environ.get("CHD_AB_UNDER_CLOCHE_F0", SECAM_BELL_F0 / 4.0))
            filtered, cloche_mag = _apply_cloche(filtered, f0u)

    # Analytic signal over the whole field so short-window edge effects don't
    # bias the phase.
    n_fft = sps_fft.next_fast_len(len(filtered))
    analytic = sps.hilbert(filtered, N=n_fft)[: len(filtered)]
    envelope = np.abs(analytic)
    phase = np.unwrap(np.angle(analytic))

    # Clamp under-carrier deviation to SECAM's legal window before x4
    # multiplication.
    # BT.470-6 Table 2 item 2.12 and BT.1700 Part C Table 4 item 10e limit the
    # carrier to 3.900-4.756 MHz: the per-component deviation maxima
    # (D′B -350/+506 kHz, D′R -506/+350 kHz) mirror across the carrier pair, so
    # both components share the corridor (fOB/4 - 87.5 kHz to fOR/4 + 87.5 kHz
    # in the under-carrier domain). The studio or broadcast limiter ideally
    # clipped the pre-corrected color difference to these bounds, so anything
    # outside the window is noise or a tape channel-truncation transient; x4
    # multiply would scale such excursions x4 and downstream de-emphasis smears
    # them into streaks at saturated transitions ("fire"). Clipping
    # instantaneous frequency and reintegrating keeps the carrier segment
    # smooth: clipped spans become constant-frequency stretches.
    f_under = np.gradient(phase) * (samp_rate / (2.0 * np.pi))
    if not os.environ.get("CHD_AB_NO_IF_CLAMP"):
        np.clip(
            f_under,
            SECAM_FOB / 4 - 350e3 / 4,
            SECAM_FOR / 4 + 350e3 / 4,
            out=f_under,
        )
    # Optional envelope-gated excision: additive interference (luma-FM
    # sideband splatter around picture edges) rides on the carrier and shows
    # up as envelope ripple/dips against the local baseline. Where the
    # envelope deviates by more than CHD_AB_EXCISE (fractional), the phase
    # track is untrustworthy: bridge instantaneous frequency across the span
    # instead of multiplying the corrupted phase by 4.
    excise_thr = float(os.environ.get("CHD_AB_EXCISE", 0))
    probe_k = float(os.environ.get("CHD_AB_EXCISE_PROBE", 0))
    if excise_thr > 0 or probe_k > 0:
        from scipy.ndimage import uniform_filter1d
        if probe_k > 0:
            # Probe band below the colour-under block: chroma never lives
            # at 0.55-0.85 MHz, so energy there is luma-FM splatter (or a
            # dropout) by construction. Burst = probe envelope above
            # probe_k x its own 2-line baseline.
            nyq = samp_rate / 2
            probe_sos = sps.butter(3, [550e3 / nyq, 850e3 / nyq],
                                   btype="bandpass", output="sos")
            probe = sps.sosfiltfilt(probe_sos, chroma)
            p_env = uniform_filter1d(np.abs(probe),
                                     int(1e-6 * samp_rate), mode="nearest")
            base_len = int(2 * samp_rate / 15625.0)
            p_base = uniform_filter1d(p_env, base_len, mode="nearest")
            bad = p_env > probe_k * np.maximum(p_base, 1e-9)
        else:
            base_len = int(2 * samp_rate / 15625.0)
            env_base = uniform_filter1d(envelope, base_len, mode="nearest")
            ratio = envelope / np.maximum(env_base, 1e-9)
            bad = np.abs(ratio - 1.0) > excise_thr
        dil = int(float(os.environ.get("CHD_AB_EXCISE_DILATE_US", 0.8))
                  * 1e-6 * samp_rate)
        if dil > 0:
            bad = uniform_filter1d(bad.astype(np.float64), 2 * dil + 1) > 1e-9
        # Long flagged runs are noise regions or dropouts, not splatter
        # bursts: bridging them invents hue, so leave them alone.
        max_span = int(float(os.environ.get("CHD_AB_EXCISE_MAX_US", 3.0))
                       * 1e-6 * samp_rate)
        edges = np.flatnonzero(np.diff(bad.astype(np.int8)))
        run_start = 0 if not bad[0] else None
        starts = list(edges[::2] + 1) if not bad[0] else [0] + list(edges[1::2] + 1)
        ends = list(edges[1::2] + 1) if not bad[0] else list(edges[::2] + 1)
        for a, b in zip(starts, ends):
            if b - a > max_span:
                bad[a:b] = False
        good = ~bad
        if bad.any() and good.any():
            idx = np.arange(len(f_under), dtype=np.float64)
            f_under[bad] = np.interp(idx[bad], idx[good], f_under[good])

    # Deviation-bandwidth limit before reintegration: the software
    # equivalent of a PLL demodulator's loop filter (Stuivenwold's TDA
    # decoder). Legitimate chroma baseband is <= ~325 kHz at the under
    # domain, so a low-pass here rejects faster splatter-driven phase
    # wiggles that an instantaneous discriminator tracks freely.
    flp = float(os.environ.get("CHD_AB_UNDER_DEV_LP", 0))
    if flp > 0:
        dev_sos = sps.butter(3, flp / (samp_rate / 2), btype="lowpass",
                             output="sos")
        f_under = sps.sosfiltfilt(dev_sos, f_under)

    phase = np.cumsum(f_under) * (2.0 * np.pi / samp_rate)

    # Restored instantaneous frequency for the bell shaping. Central
    # difference plus a short moving average keeps sample-level phase noise
    # from ending up as amplitude noise; the bell curve itself is smooth so
    # this doesn't blunt legitimate deviation.
    inst_freq = np.gradient(phase) * (carrier_mult * samp_rate / (2 * np.pi))
    smooth_len = int(float(os.environ.get("CHD_AB_SMOOTH", 9)))
    inst_freq = np.convolve(
        inst_freq, np.full(smooth_len, 1.0 / smooth_len), mode="same"
    )
    # Keep the gain lookup inside the legal carrier excursion (BT.470:
    # 3.900 to 4.756 MHz) so noise and carrier switch transients don't get
    # boosted by the bell skirts.
    if not os.environ.get("CHD_AB_NO_GAIN_CLAMP"):
        np.clip(inst_freq, 3.9e6, 4.756e6, out=inst_freq)
    gain = secam_bell_gain(inst_freq)

    # Scale by the normalized under-carrier envelope (capped just above
    # nominal). Where the carrier is healthy this is ~unity, so the average
    # amplitude stays on the bell curve; where it dips or disappears
    # (dropouts, FM clicks, no colour) the dip is passed through to the
    # output instead of being hard-limited away. Downstream SECAM decoders
    # key their click/dropout concealment off exactly those envelope
    # collapses, so preserving them matters more than emulating the
    # constant-amplitude divider chain of a real deck - and it doubles as
    # the squelch that keeps carrier-free noise from becoming full-scale
    # splatter.
    env_amp = envelope
    if cloche_mag is not None and _env_flag("CHD_AB_UNDER_CLOCHE_ENVCOMP", False):
        # Divide the lowband cloche's (quasi-static) attenuation back out of
        # the envelope before it becomes the amplitude term, so the emitted
        # amplitude law is the anti-bell alone - as in a deck, where a
        # limiter sits between the PB bell and the PB A-bell (LA70100M PB
        # chain: 1.1 MHz BELL -> x2 -> x2 -> LIM -> 4.3 MHz A-BELL). Without
        # this the passthrough carries the cloche's inverse-bell weighting
        # into the output and the regenerated bell is cancelled (flat
        # envelope at exponent 1). Genuine dips (dropouts, clicks) are
        # preserved either way. Honours the sculpting knobs through the
        # actual constructed magnitude.
        fax_c, g_c = cloche_mag
        g_at = np.interp(inst_freq / carrier_mult, fax_c, g_c)
        env_amp = envelope / np.maximum(g_at, 1e-3)
    env_med = np.median(env_amp)
    if env_med > 0:
        limited = np.minimum(env_amp / env_med,
                             float(os.environ.get("CHD_AB_ENV_CAP", 1.25)))
    else:
        limited = np.zeros_like(env_amp)

    if apply_bells and _env_flag("CHD_AB_ANTIBELL_NETWORK", True):
        # JVC playback-style anti-bell as a true LTI network (magnitude and
        # phase of the standard rational function) instead of the
        # quasi-static amplitude law. Default on (the Bells Study
        # configuration); CHD_AB_ANTIBELL_NETWORK=0 restores the
        # quasi-static gain.
        restored = rest_amplitude * limited * np.cos(carrier_mult * phase)
        n_ab = sps_fft.next_fast_len(len(restored))
        spec_ab = np.fft.rfft(restored, n=n_ab)
        fax_ab = np.fft.rfftfreq(n_ab, 1.0 / samp_rate)
        Fb_ab = np.where(fax_ab > 0,
                         fax_ab / SECAM_BELL_F0 - SECAM_BELL_F0 / np.maximum(fax_ab, 1.0),
                         0.0)
        hb_ab = (1 + 16j * Fb_ab) / (1 + 1.26j * Fb_ab)
        restored = np.fft.irfft(spec_ab * hb_ab, n=n_ab)[: len(restored)]
    else:
        restored = rest_amplitude * gain * limited * np.cos(carrier_mult * phase)
    if apply_bells and os.environ.get("CHD_AB_BELL_NETWORK_PHASE"):
        n_ph = sps_fft.next_fast_len(len(restored))
        spec = np.fft.rfft(restored, n=n_ph)
        fax = np.fft.rfftfreq(n_ph, 1.0 / samp_rate)
        Fb = np.where(fax > 0,
                      fax / SECAM_BELL_F0 - SECAM_BELL_F0 / np.maximum(fax, 1.0),
                      0.0)
        hb = (1 + 16j * Fb) / (1 + 1.26j * Fb)
        hb = hb / np.abs(hb)
        bp_exp = float(os.environ.get("CHD_AB_BELL_NETWORK_PHASE", 1) or 1)
        if bp_exp != 1.0:
            hb = np.exp(1j * np.angle(hb) * bp_exp)
        restored = np.fft.irfft(spec * hb, n=n_ph)[: len(restored)]
    if return_envelope:
        return restored, inst_freq, envelope
    return restored, inst_freq


SECAM_IDENT_MIN_CONFIDENCE = 0.7


def fit_secam_line_alternation(inst_freq, linesout, outwidth, first_line, porch_end_px):
    """Fit the field's D'R/D'B line alternation from the active-region median
    restored frequency of each line: D'R lines sit in the top half of the
    chroma block, D'B in the bottom.

    The sequence alternates strictly (BT.470), so fit the better of the two
    possible parities; per-line deviation medians can land on the wrong side
    on heavily saturated lines, the majority never does.

    Returns (dr_on_even, confidence) where confidence is the fraction of
    lines whose measured identity matches the fitted alternation, or None if
    there are too few lines to fit.
    """
    n_lines = linesout - first_line
    if n_lines < 32:
        return None

    active_start = porch_end_px + 30
    active_end = outwidth - 40
    freq_lines = inst_freq[first_line * outwidth : linesout * outwidth].reshape(
        n_lines, outwidth
    )
    line_medians = np.median(freq_lines[:, active_start:active_end], axis=1)
    is_dr = line_medians > (SECAM_FOR + SECAM_FOB) / 2

    line_index = np.arange(first_line, linesout)
    even_is_dr = np.count_nonzero(is_dr == (line_index % 2 == 0))
    confidence = max(even_is_dr, n_lines - even_is_dr) / n_lines
    return (even_is_dr >= (n_lines - even_is_dr)), confidence


# Field identification signals ("bottles", BT.470-6 option B): on lines 7-15
# of the first field and 320-328 of the second the studio signal carries
# trapezoid identification signals that deviate D'R lines up to 4.756 MHz and
# D'B lines down to 3.900 MHz - beyond any picture deviation, at full
# amplitude, for most of the line. Field-relative that is rows 7-14 of every
# TBC field on the tapes that carry them; the rows either side are searched
# too and fall out through the deviation gate.
SECAM_BOTTLE_ROWS = (5, 16)  # half-open field-relative row range searched
SECAM_BOTTLE_MIN_DEVIATION = 250e3  # Hz from the block centre, per row
SECAM_BOTTLE_MIN_ENVELOPE = 0.5  # x the active-picture envelope median
SECAM_BOTTLE_MIN_ROWS = 4
SECAM_BOTTLE_MIN_CONFIDENCE = 0.75


def fit_secam_field_ident(
    inst_freq, envelope, linesout, outwidth, first_line, porch_end_px
):
    """Fit the field's D'R/D'B parity from the vertical-interval field
    identification signals, if the tape carries them.

    Unlike fit_secam_line_alternation this does not depend on the picture:
    a row counts only if it carries a full-amplitude carrier deviated past
    SECAM_BOTTLE_MIN_DEVIATION from the block centre (D'R above, D'B below),
    and at least SECAM_BOTTLE_MIN_ROWS such rows must be present. Carrier-free
    vertical-interval rows (the usual case on tapes without bottles) never
    qualify, so a tape without them just gets None.

    Returns (dr_on_even, confidence) like the line fit, or None.
    """
    first_row, end_row = SECAM_BOTTLE_ROWS
    if linesout < end_row or first_line >= linesout:
        return None
    n = linesout * outwidth
    if len(inst_freq) < n or len(envelope) < n:
        return None
    active_start = porch_end_px + 30
    active_end = outwidth - 40
    freq_rows = inst_freq[:n].reshape(linesout, outwidth)[:, active_start:active_end]
    env_rows = envelope[:n].reshape(linesout, outwidth)[:, active_start:active_end]
    env_ref = np.median(env_rows[first_line:])
    if not env_ref > 0:
        return None

    rows = np.arange(first_row, end_row)
    row_freq = np.median(freq_rows[rows], axis=1)
    row_env = np.median(env_rows[rows], axis=1)
    centre = (SECAM_FOR + SECAM_FOB) / 2
    usable = (row_env >= SECAM_BOTTLE_MIN_ENVELOPE * env_ref) & (
        np.abs(row_freq - centre) >= SECAM_BOTTLE_MIN_DEVIATION
    )
    n_rows = int(np.count_nonzero(usable))
    if n_rows < SECAM_BOTTLE_MIN_ROWS:
        return None
    rows = rows[usable]
    is_dr = row_freq[usable] > centre
    even_is_dr = np.count_nonzero(is_dr == (rows % 2 == 0))
    confidence = max(even_is_dr, n_rows - even_is_dr) / n_rows
    return (even_is_dr >= (n_rows - even_is_dr)), confidence


class SecamParityFlywheel:
    """Carry the fitted D'R/D'B alternation across fields.

    Each TBC field is 312.5 line periods, so the alternation phase of
    consecutive fields walks a strict 4-field cycle:

        dr_on_even(n) = base ^ (((n + 1) >> 1) & 1)

    (verified on all method 1 fixture tapes: TFFT/FTTF sequences). A single
    bit therefore locks the parity of every field in the recording. Fields
    with a confident parity of their own teach `base` - from the
    vertical-interval field identification signals where the tape carries
    them (fit_secam_field_ident), else from the picture's line alternation
    (fit_secam_line_alternation); fields with neither (near-neutral or
    single-colour pictures without bottles, noisy tape) inherit the predicted
    parity instead of losing their blanking regeneration.

    The lock requires MIN_LOCK agreeing confident fields, expires after
    MAX_AGE fields without confirmation, and a confident contradiction resets
    it - a dropped field upstream shifts the cycle phase, and re-learning is
    cheaper than trusting a stale lock.
    """

    MIN_LOCK = 4
    MAX_AGE = 32

    def __init__(self):
        self._index = -1
        self._last_readloc = None
        self._base = None
        self._agree = 0
        self._last_confirm = None

    @staticmethod
    def _flip(index):
        return ((index + 1) >> 1) & 1

    def _learn(self, n, dr_on_even):
        base = bool(dr_on_even) ^ bool(self._flip(n))
        if base == self._base:
            self._agree += 1
        else:
            self._base = base
            self._agree = 1
        self._last_confirm = n

    def resolve(self, readloc, fit, field_ident=None):
        """Advance to the field identified by readloc and resolve its parity.

        fit is the line-alternation fit (dr_on_even, confidence) or None;
        field_ident is the field identification (bottle) fit in the same form
        or None. A confident field ident decides outright - it is the
        standard's own absolute reference and does not depend on picture
        content - then a confident line fit; both teach the cycle.

        Returns (dr_on_even, source) with source "bottles", "measured" or
        "flywheel", or (None, "unlocked") when neither a fit nor the lock can
        identify the field.
        """
        if readloc != self._last_readloc:
            self._last_readloc = readloc
            self._index += 1
        n = self._index
        flip = self._flip(n)

        if field_ident is not None and field_ident[1] >= SECAM_BOTTLE_MIN_CONFIDENCE:
            self._learn(n, field_ident[0])
            return bool(field_ident[0]), "bottles"

        if fit is not None and fit[1] >= SECAM_IDENT_MIN_CONFIDENCE:
            self._learn(n, fit[0])
            return bool(fit[0]), "measured"

        if (
            self._base is not None
            and self._agree >= self.MIN_LOCK
            and self._last_confirm is not None
            and n - self._last_confirm <= self.MAX_AGE
        ):
            return bool(self._base ^ bool(flip)), "flywheel"
        return None, "unlocked"


def _measure_under_carrier(chroma, samp_rate, start, length, f_rot, max_df=130e3):
    """Narrowband frequency/phase estimate of the colour-under carrier over
    chroma[start:start+length] by correlation against a rotor at f_rot.

    Correlation projects out everything away from f_rot, so this stays usable
    on the raw (pre-band-pass) chroma channel where luma crosstalk would bias
    a broadband analytic-signal measurement. Two half-window correlations
    give the frequency offset from the rotor; the pooled correlation gives
    the phase. Returns (freq, phase_at) with phase_at(t) evaluating the
    carrier phase at absolute sample t, or None if there is no carrier.
    """
    x = chroma[start : start + length]
    if len(x) < length:
        return None
    t_abs = np.arange(start, start + length)
    xz = x * np.exp(-2j * np.pi * (f_rot / samp_rate) * t_abs)
    # Hann-window each half: the real input's image term (at 2*f_rot) does
    # not cancel over a short rectangular window and leaves a phase error
    # of ~1/length rad, which becomes a click at a phase-closed splice (x4
    # after the colour-under restoration). Per-half windows keep each
    # half's centroid at its own middle, so the frequency estimate from the
    # two halves' phase difference is unbiased.
    half = length // 2
    w = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(half) + 0.5) / half)
    z1 = np.sum(xz[:half] * w)
    z2 = np.sum(xz[half : 2 * half] * w)
    zf = z1 + z2
    if np.abs(z1) == 0 or np.abs(z2) == 0 or np.abs(zf) == 0:
        return None
    dphi = np.angle(z2 * np.conj(z1))
    df = dphi / (2 * np.pi * (length / 2) / samp_rate)
    # Keep runaway estimates (no real carrier in the window) inside the
    # format's legal deviation (colour-under domain by default; callers in
    # the restored 4.3 MHz domain pass the x4 figure).
    df = np.clip(df, -max_df, max_df)
    freq = f_rot + df
    t_mid = start + (length - 1) / 2.0
    phase_mid = np.angle(zf)

    def phase_at(t):
        return (
            2 * np.pi * (f_rot / samp_rate) * t
            + phase_mid
            + 2 * np.pi * (df / samp_rate) * (t - t_mid)
        )

    return freq, phase_at


def regenerate_secam_blanking(
    chroma,
    envelope,
    samp_rate,
    linesout,
    outwidth,
    blank_start_px,
    porch_end_px,
    first_line,
    dr_on_even,
    carrier_mult,
):
    """Replace each line's horizontal blanking interval - front porch, sync
    and back porch in one continuous run - with a synthesized undeviated
    colour-under rest carrier, phase-continuous with the active video on both
    sides.

    On method 1 tapes the whole blanking interval carries the record chain's
    divide-by-4 counter settling transient (blanking edges / SECAM subcarrier
    phase reversals upset the divider), not the undeviated reference BT.470
    promises. Two things go wrong if it is left in place:

    - the zero-phase filters in this chain (the under-carrier band-pass here,
      FChromaFinal later) and the linear-phase cloche filters in downstream
      SECAM decoders smear the end-of-line transient BACKWARDS into the last
      ~2 us of active video, which demodulates as a magenta band down the
      right edge of the picture (D'R deviates negative, D'B positive, so the
      transient reads red on D'R lines and blue on D'B lines);
    - decoders calibrate their discriminator zeros and line identification
      from the back porch, and transient energy ringing into that window
      biases the zeros, which shows up as a full-field colour cast.

    This runs in the colour-under domain BEFORE the band-pass/analytic-signal
    restoration pass, so the zero-phase filtering never sees the transient.
    One continuous synthesis per blanking interval, phase-aligned to the
    outgoing active carrier at its start and the incoming one at its end,
    with no interior splices: an earlier version that spliced the back porch
    separately left an unaligned interior seam whose click rang into the
    decoders' porch measurement window.

    The synthesized frequency ramps from the measured outgoing carrier to the
    outgoing line's rest frequency across the front porch, steps to the
    incoming line's rest over the sync tip, and holds it through the back
    porch and the fade-out; the phase is the integral of that profile, so it
    is continuous throughout. The random phase difference
    between the two lines' carriers is closed by a frequency bump over the
    sync region plus a small constant offset across the hold (see the
    closure comment below). All disturbances are anchored to the line
    structure so that everything from ~90 px into the next line onwards - in
    particular the back-porch window decoders calibrate their discriminator
    zeros from (~65..5 px before active video) - stays within a few kHz of
    the incoming rest frequency, with margin for the ~25 px ring of the
    zero-phase band-passes.

    Returns a float64 copy of chroma with the blanking intervals replaced.
    """
    FADE_LEN = 8
    RAMP_LEN = 20
    MEAS_LEN = 32
    # Rest-to-rest frequency step position within the NEXT line (px from its
    # start): over the sync tip.
    STEP_PX = (8, 40)
    # Phase closure: the outgoing and incoming carriers are independent
    # oscillator segments, so the synthesis must absorb a uniformly random
    # phase difference of up to +-pi (x4 by the restoration - a step is not
    # an option anywhere near the picture or the porch). It goes into a
    # cosine-tapered flat-top frequency excursion across the sync region,
    # sized to the error but capped inside the under band-pass (BUMP_MAX_HZ
    # around either rest carrier stays within the 550..1300 kHz pass band),
    # and finished early enough that the band-pass ring stays out of the
    # porch reference window. Any spill past the cap (degenerately short
    # blanking only) becomes a constant offset across the rest-frequency
    # hold - never more than a few kHz, too small to bias the per-field
    # porch cluster medians or flip a line identity label.
    BUMP_END_PX = 88
    BUMP_MAX_HZ = 170e3
    BUMP_TAPER = 12

    f_rest = {
        True: SECAM_FOR / carrier_mult,
        False: SECAM_FOB / carrier_mult,
    }

    cleaned = np.array(chroma, dtype=np.float64, copy=True)
    fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(FADE_LEN) / FADE_LEN)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(RAMP_LEN) / RAMP_LEN)
    mid_step = 0.5 - 0.5 * np.cos(np.pi * np.arange(32) / 32)

    for linenumber in range(first_line, linesout - 1):
        line_is_dr = (linenumber % 2 == 0) == dr_on_even
        f_out_rest = f_rest[line_is_dr]
        f_in_rest = f_rest[not line_is_dr]
        start = linenumber * outwidth + blank_start_px
        end = (linenumber + 1) * outwidth + porch_end_px
        span = end - start
        if start - 2 * MEAS_LEN - FADE_LEN < 0 or end + 2 * MEAS_LEN > len(cleaned):
            continue

        out_meas = _measure_under_carrier(
            cleaned, samp_rate, start - MEAS_LEN, MEAS_LEN, f_out_rest
        )
        in_meas = _measure_under_carrier(
            cleaned, samp_rate, end, MEAS_LEN, f_in_rest
        )
        if out_meas is None or in_meas is None:
            continue
        f_out, out_phase_at = out_meas
        f_in, in_phase_at = in_meas

        # Local amplitudes from the band-passed envelope: narrowband
        # correlation under-reads a deviating FM carrier, and an amplitude
        # step at the splice would read as a click downstream. Measured a
        # little away from the splice points, where the pass-1 envelope is
        # still inflated by the band-pass smear of the adjacent transient.
        amp_out = np.median(envelope[start - 2 * MEAS_LEN : start - MEAS_LEN])
        amp_in = np.median(envelope[end + MEAS_LEN : end + 2 * MEAS_LEN])

        # Frequency profile: measured outgoing -> outgoing rest (over the
        # front porch) -> incoming rest (step over the sync tip) -> measured
        # incoming (final ramp), all raised-cosine.
        next_line_p = span - porch_end_px  # px offset of the next line start
        step0 = min(max(next_line_p + STEP_PX[0], RAMP_LEN), span - RAMP_LEN - 96)
        step1 = step0 + (STEP_PX[1] - STEP_PX[0])
        # The write extends FADE_LEN beyond `start` on the outside, so the
        # fade-in sits OVER the phase-matched measured outgoing carrier
        # (before the transient sets in) instead of over raw transient next
        # to the picture. The incoming side gets NO fade at all: the synth
        # ends phase-closed against the incoming carrier model at `end`, and
        # the raw signal (blanking edge, colour turn-on, picture) takes over
        # with its natural continuity. Fading out over the raw porch tail
        # mixes settling transient back in next to the decoders' porch
        # measurement window; fading out past `end` (over the incoming
        # picture) leaves a synthetic-to-content seam whose phase and
        # amplitude mismatch rings green/red fire down the left edge. Both
        # were measurably worse than the phase-closed hard handover.
        q = FADE_LEN  # profile offset of `start`
        span_ext = span + FADE_LEN
        f_prof = np.empty(span_ext)
        f_prof[:q] = f_out
        f_prof[q : q + RAMP_LEN] = f_out + (f_out_rest - f_out) * ramp
        f_prof[q + RAMP_LEN : q + step0] = f_out_rest
        f_prof[q + step0 : q + step1] = (
            f_out_rest + (f_in_rest - f_out_rest) * mid_step
        )
        # Rest frequency holds right through the back porch AND the fade-out:
        # the porch is the decoders' discriminator-zero reference, and the
        # undeviated carrier is also zero colour difference, so the fade-out
        # region (over the incoming line's low-amplitude colour turn-on
        # strip) decodes as neutral instead of as a per-line click - ramping
        # toward the measured content frequency there put green/red fire down
        # the left edge of the picture.
        f_prof[q + step1 :] = f_in_rest

        phase = out_phase_at(start - q) + (
            2 * np.pi * np.concatenate(([0.0], np.cumsum(f_prof[:-1]))) / samp_rate
        )
        phase_at_end = phase[-1] + 2 * np.pi * f_prof[-1] / samp_rate
        err = np.angle(np.exp(1j * (in_phase_at(end) - phase_at_end)))

        # Flat-top frequency excursion over the sync region: area = absorbed
        # phase. Starts no earlier than just before the next line (its
        # band-pass ring must stay out of the outgoing picture) and ends
        # early enough that the ring stays out of the porch reference window.
        b0 = max(RAMP_LEN + 4, next_line_p - 16)
        b1 = min(next_line_p + BUMP_END_PX, span - RAMP_LEN - 4)
        hold_len = (span - RAMP_LEN) - b1
        if b1 - b0 < 2 * BUMP_TAPER + 8 or hold_len < 24:
            continue
        bump_area = b1 - b0 - BUMP_TAPER  # in units of amplitude * samples
        bump_capacity = 2 * np.pi * BUMP_MAX_HZ * bump_area / samp_rate
        err_bump = np.clip(err, -bump_capacity, bump_capacity)
        bump_amp = err_bump * samp_rate / (2 * np.pi * bump_area)
        bump = np.full(b1 - b0, bump_amp)
        taper = 0.5 - 0.5 * np.cos(np.pi * np.arange(BUMP_TAPER) / BUMP_TAPER)
        bump[:BUMP_TAPER] *= taper
        bump[-BUMP_TAPER:] *= taper[::-1]
        f_prof[q + b0 : q + b1] += bump
        # Constant-offset spill over the rest-frequency hold (usually zero).
        f_prof[q + b1 : q + span - RAMP_LEN] += (
            (err - err_bump) * samp_rate / (2 * np.pi * hold_len)
        )
        phase = out_phase_at(start - q) + (
            2 * np.pi * np.concatenate(([0.0], np.cumsum(f_prof[:-1]))) / samp_rate
        )

        synth = np.linspace(amp_out, amp_in, span_ext) * np.cos(phase)
        blend = np.ones(span_ext)
        blend[:FADE_LEN] = fade
        cleaned[start - q : end] = cleaned[start - q : end] * (1.0 - blend) + synth * blend

    return cleaned


def resynthesize_secam_blanking_output(
    uphet,
    samp_rate,
    linesout,
    outwidth,
    blank_start_px,
    porch_end_px,
    first_line,
    dr_on_even,
    rest_amplitude,
):
    """Re-synthesize each line's blanking interval in the RESTORED 4.3 MHz
    chroma signal, after every filter in the chain has run.

    regenerate_secam_blanking cleans the blanking in the colour-under domain
    before the restoration pass, which is the right place to keep the
    divider transient out of the zero-phase band-passes. But any dispersive
    or narrowband element that runs after it - the lowband cloche weighting
    (impulse response >10 us at its ~+-25 kHz width), its min-phase
    realization and time advance, the anti-bell network's HF emphasis - rings
    the synth-to-content handover and whatever residual blanking energy is
    left back into the back porch. Downstream decoders calibrate their
    discriminator zeros (full-field tint) and line identification (D'R/D'B
    flips) from exactly that window, so the emitted porch has to be pristine
    regardless of how the bells are configured. This pass rewrites the same
    interval one last time with a phase-closed undeviated rest carrier at the
    restored frequency: ramp from the measured outgoing carrier to the
    outgoing line's rest over the front porch, step to the incoming rest over
    the sync tip, hold through the back porch, hard phase-closed handover at
    `porch_end_px` (the same design, and the same reasons for it, as the
    colour-under version; see there). The phase closure is x1 here, not x4,
    so the sync-region frequency bump that absorbs it is small.

    Amplitude is the local analytic envelope of the existing signal at either
    end (which pass 2 put on the BT.470 bell curve), so there is no level
    step at the splices. Returns uphet modified in place.
    """
    FADE_LEN = 8
    RAMP_LEN = 20
    MEAS_LEN = 32
    STEP_PX = (8, 40)
    BUMP_END_PX = 88
    BUMP_MAX_HZ = 350e3  # stays inside the 3.900-4.756 MHz legal corridor
    BUMP_TAPER = 12
    MAX_DF = 520e3

    f_rest = {True: SECAM_FOR, False: SECAM_FOB}
    fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(FADE_LEN) / FADE_LEN)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(RAMP_LEN) / RAMP_LEN)
    mid_step = 0.5 - 0.5 * np.cos(np.pi * np.arange(32) / 32)

    n_fft = sps_fft.next_fast_len(len(uphet))
    envelope = np.abs(sps.hilbert(uphet, N=n_fft)[: len(uphet)])

    for linenumber in range(first_line, linesout - 1):
        line_is_dr = (linenumber % 2 == 0) == dr_on_even
        f_out_rest = f_rest[line_is_dr]
        f_in_rest = f_rest[not line_is_dr]
        start = linenumber * outwidth + blank_start_px
        end = (linenumber + 1) * outwidth + porch_end_px
        span = end - start
        if start - 2 * MEAS_LEN - FADE_LEN < 0 or end + 2 * MEAS_LEN > len(uphet):
            continue
        out_meas = _measure_under_carrier(
            uphet, samp_rate, start - MEAS_LEN, MEAS_LEN, f_out_rest, MAX_DF
        )
        in_meas = _measure_under_carrier(
            uphet, samp_rate, end, MEAS_LEN, f_in_rest, MAX_DF
        )
        if out_meas is None or in_meas is None:
            continue
        f_out, out_phase_at = out_meas
        f_in, in_phase_at = in_meas
        amp_out = np.median(envelope[start - 2 * MEAS_LEN : start - MEAS_LEN])
        amp_in = np.median(envelope[end + MEAS_LEN : end + 2 * MEAS_LEN])
        if not (amp_out > 0 and amp_in > 0):
            continue
        # Do not let a collapsed or inflated splice neighbourhood set the
        # level of the whole interval: keep within a factor of the nominal
        # rest amplitude on the bell curve.
        nominal_out = rest_amplitude * secam_bell_gain(f_out_rest)
        nominal_in = rest_amplitude * secam_bell_gain(f_in_rest)
        amp_out = float(np.clip(amp_out, 0.5 * nominal_out, 1.5 * nominal_out))
        amp_in = float(np.clip(amp_in, 0.5 * nominal_in, 1.5 * nominal_in))

        next_line_p = span - porch_end_px
        step0 = min(max(next_line_p + STEP_PX[0], RAMP_LEN), span - RAMP_LEN - 96)
        step1 = step0 + (STEP_PX[1] - STEP_PX[0])
        q = FADE_LEN
        span_ext = span + FADE_LEN
        f_prof = np.empty(span_ext)
        f_prof[:q] = f_out
        f_prof[q : q + RAMP_LEN] = f_out + (f_out_rest - f_out) * ramp
        f_prof[q + RAMP_LEN : q + step0] = f_out_rest
        f_prof[q + step0 : q + step1] = (
            f_out_rest + (f_in_rest - f_out_rest) * mid_step
        )
        f_prof[q + step1 :] = f_in_rest

        phase = out_phase_at(start - q) + (
            2 * np.pi * np.concatenate(([0.0], np.cumsum(f_prof[:-1]))) / samp_rate
        )
        phase_at_end = phase[-1] + 2 * np.pi * f_prof[-1] / samp_rate
        err = np.angle(np.exp(1j * (in_phase_at(end) - phase_at_end)))

        b0 = max(RAMP_LEN + 4, next_line_p - 16)
        b1 = min(next_line_p + BUMP_END_PX, span - RAMP_LEN - 4)
        hold_len = (span - RAMP_LEN) - b1
        if b1 - b0 < 2 * BUMP_TAPER + 8 or hold_len < 24:
            continue
        bump_area = b1 - b0 - BUMP_TAPER
        bump_capacity = 2 * np.pi * BUMP_MAX_HZ * bump_area / samp_rate
        err_bump = np.clip(err, -bump_capacity, bump_capacity)
        bump_amp = err_bump * samp_rate / (2 * np.pi * bump_area)
        bump = np.full(b1 - b0, bump_amp)
        taper = 0.5 - 0.5 * np.cos(np.pi * np.arange(BUMP_TAPER) / BUMP_TAPER)
        bump[:BUMP_TAPER] *= taper
        bump[-BUMP_TAPER:] *= taper[::-1]
        f_prof[q + b0 : q + b1] += bump
        f_prof[q + b1 : q + span - RAMP_LEN] += (
            (err - err_bump) * samp_rate / (2 * np.pi * hold_len)
        )
        phase = out_phase_at(start - q) + (
            2 * np.pi * np.concatenate(([0.0], np.cumsum(f_prof[:-1]))) / samp_rate
        )
        synth = np.linspace(amp_out, amp_in, span_ext) * np.cos(phase)
        blend = np.ones(span_ext)
        blend[:FADE_LEN] = fade
        uphet[start - q : end] = uphet[start - q : end] * (1.0 - blend) + synth * blend

    return uphet


ntsc_color_framing_phase_shift = 33
ntsc_color_framing_map = {
    # Color Frame I
    (1, 0): (1, 0 - ntsc_color_framing_phase_shift),
    (0, 1): (2, 180 - ntsc_color_framing_phase_shift),
    # Color Frame II
    (1, 1): (3, 180 - ntsc_color_framing_phase_shift),
    (0, 0): (4, 0 - ntsc_color_framing_phase_shift),
}

# fieldPhaseID, even_burst_phase, odd_burst_phase
pal_offset_I   = -90*1
pal_offset_II  = -90*2
pal_offset_III = -90*3
pal_offset_IV  = -90*4
pal_phase_swing = 135

# Rec. ITU-R BT.1700, pp.6 (phase poliarity 525 and 625 PAL)
# Field         |   1 |   2 |   3 |   4 |   5 |   6 |   7 |   8 |
# Color frame   |   I |  II | III |  IV |   I |  II | III |  IV |
# Even polarity |   - |   - |   + |   + |   - |   - |   + |   + |
# Odd  polarity |   + |   + |   - |   - |   + |   + |   - |   - |

# first_field, has_line_6_burst, frame_number 0-3 or 4-7
pal_color_framing_map = {
    (1, 0, 0): (1, -pal_phase_swing + pal_offset_I,    pal_phase_swing + pal_offset_I), #   field 1, Color Frame I
    (0, 1, 0): (2, -pal_phase_swing + pal_offset_II,   pal_phase_swing + pal_offset_II), #  field 2, Color Frame II
    (1, 1, 0): (3,  pal_phase_swing + pal_offset_III, -pal_phase_swing + pal_offset_III), # field 3, Color Frame III
    (0, 0, 0): (4,  pal_phase_swing + pal_offset_IV,  -pal_phase_swing + pal_offset_IV), #  field 4, Color Frame IV
    (1, 0, 1): (5, 180 + -pal_phase_swing + pal_offset_I,   180 +  pal_phase_swing + pal_offset_I), #   field 5, Color Frame I
    (0, 1, 1): (6, 180 + -pal_phase_swing + pal_offset_II,  180 +  pal_phase_swing + pal_offset_II), #  field 6, Color Frame II
    (1, 1, 1): (7, 180 +  pal_phase_swing + pal_offset_III, 180 + -pal_phase_swing + pal_offset_III), # field 7, Color Frame III
    (0, 0, 1): (8, 180 +  pal_phase_swing + pal_offset_IV,  180 + -pal_phase_swing + pal_offset_IV), #  field 8, Color Frame IV
}

def _secam_method_diagnostic(field, chroma, linesout, outwidth):
    """For the first fields of a SECAM method 1 decode, check that the
    colour-under energy actually sits where method 1 puts it, and warn if the
    tape looks like it was recorded with the ME-SECAM heterodyne method
    instead (the two methods are mutually incompatible in chroma).

    The methods are told apart by band energy: the ME-SECAM carrier pair
    lives around 654/811 kHz while the method 1 pair lives around
    1062.5/1101.6 kHz, and unlike a carrier cluster measurement this works
    regardless of content saturation. (The back porch is not a usable rest
    carrier reference here as it is for the ME-SECAM servo: the deck's
    divide-by-4 counter output takes most of the porch to settle after the
    blanking edges / SECAM subcarrier phase reversals.)"""
    diag = getattr(field.rf, "secam_method_diag", None)
    if diag is None or diag["done"]:
        return

    samp_rate = field.rf.chroma_afc.true_samp_rate
    freqs, power = sps.welch(chroma, fs=samp_rate, nperseg=16384)

    mesecam_band = power[(freqs >= 550e3) & (freqs < 900e3)].mean()
    method1_band = power[(freqs >= 1000e3) & (freqs < 1300e3)].mean()

    if method1_band > 3 * mesecam_band:
        diag["method1"] += 1
    elif mesecam_band > 3 * method1_band:
        diag["mesecam"] += 1

    diag["fields"] += 1
    if diag["fields"] >= 20:
        diag["done"] = True
        ldd.logger.debug(
            "SECAM recording method check: %d/%d fields matched method 1, "
            "%d looked like ME-SECAM"
            % (diag["method1"], diag["fields"], diag["mesecam"])
        )
        if diag["mesecam"] > diag["method1"] and diag["mesecam"] >= 5:
            ldd.logger.warning(
                "The colour-under carriers look like ME-SECAM "
                "(pair around 654/811 kHz) rather than SECAM method 1 "
                "(1062.5/1101.6 kHz). If the colour comes out wrong, "
                "decode with --system MESECAM instead."
            )


def measure_secam_chroma_shift(
    ref_freq, freq, linesout, outwidth, porch_end_px, blank_start_px,
    first_line, max_lag=64,
):
    """Per-field chroma timing offset of `freq` relative to `ref_freq`
    (instantaneous-frequency arrays from two restoration passes of the same
    field), in samples; positive = `freq` is later. Pooled over the active
    video only (the two passes differ in the blanking on purpose), by
    normalized FFT cross-correlation with parabolic sub-sample refinement.
    Stateless: a pure function of one field's data. Returns (lag, peak_corr)
    or None if there is not enough active-region contrast to measure.
    """
    n = min(len(ref_freq), len(freq), linesout * outwidth)
    mask = np.zeros(n, dtype=bool)
    for line in range(first_line, linesout - 1):
        a = line * outwidth + porch_end_px + 8
        b = line * outwidth + blank_start_px - 8
        if b > a:
            mask[a : min(b, n)] = True
    a_sig = np.where(mask, ref_freq[:n], 0.0)
    b_sig = np.where(mask, freq[:n], 0.0)
    m = mask.sum()
    if m < 1000:
        return None
    a_sig[mask] -= a_sig[mask].mean()
    b_sig[mask] -= b_sig[mask].mean()
    na = np.sqrt(np.sum(a_sig**2))
    nb = np.sqrt(np.sum(b_sig**2))
    # Require real deviation contrast, not just noise (~5 kHz rms on an
    # undeviated field would make the peak meaningless anyway).
    if na < 1.0 or nb < 1.0 or np.std(a_sig[mask]) < 3e3:
        return None
    nfft = sps_fft.next_fast_len(n + max_lag)
    xc = np.fft.irfft(
        np.fft.rfft(b_sig, nfft) * np.conj(np.fft.rfft(a_sig, nfft)), nfft
    )
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    vals = np.concatenate([xc[: max_lag + 1], xc[-max_lag:]]) / (na * nb)
    k = int(np.argmax(vals))
    peak = vals[k]
    # parabolic refinement on the circular neighbourhood
    km = (k - 1) % len(vals)
    kp = (k + 1) % len(vals)
    den = vals[km] - 2 * vals[k] + vals[kp]
    frac = 0.5 * (vals[km] - vals[kp]) / den if den != 0 else 0.0
    return float(lags[k] + frac), float(peak)


def shift_secam_chroma(restored, lag_samples):
    """Translate the restored chroma signal LEFT by lag_samples (advance a
    late signal into alignment) with a linear-phase ramp; sub-sample capable.
    Zero-padded so nothing wraps into the field."""
    if abs(lag_samples) < 0.02:
        return restored
    n = len(restored)
    nfft = sps_fft.next_fast_len(n + 256)
    spec = np.fft.rfft(restored, nfft)
    fax = np.fft.rfftfreq(nfft)
    out = np.fft.irfft(spec * np.exp(2j * np.pi * fax * lag_samples), nfft)
    return out[:n]


def secam_yc_registration_delay_us(rf):
    """Y/C registration delay (us) that re-seats colour transitions after the
    min-phase lowband cloche: the measured advance nulls the power-weighted
    MEAN group delay of the field (dominated by slow, near-carrier body
    modulation, GD up to ~4.4 us), but colour transitions ride the sidebands
    at ~50-120 kHz from the cloche centre where the GD is far smaller - so
    after the advance they land early by the difference. This computes that
    difference from the same cloche construction the restoration uses
    (magnitude knobs included): corridor-mean GD minus mean sideband GD.
    Zero when the cloche is zero-phase or absent - those configurations have
    no dispersion to re-seat (verified on the ME-SECAM bars fixture, whose
    cloche-free path needs no delay).

    Empirical anchor: ~0.9 us at the default knobs (exp 1.0, min-phase, no
    floors), the winner of a d0.5/d0.9/d1.3 visual triple on two decks. The
    sideband band choice (50..120 kHz) sets the exact figure within
    +-0.2 us; the mechanism sets the scale.

    Caveat: with the experimental CHD_AB_SPLATTER_GATE, fields that fall
    back to the zero-phase cloche need no delay but still get this one.
    Cached on the rf object (env knobs are static per process).
    """
    cached = getattr(rf, "_secam_yc_delay_us", None)
    if cached is not None:
        return cached
    val = 0.0
    cloche_exp, use_minphase = secam_cloche_knobs()
    if cloche_exp > 0 and use_minphase:
        samp_rate = rf.chroma_afc.true_samp_rate
        f0u = float(os.environ.get("CHD_AB_UNDER_CLOCHE_F0", SECAM_BELL_F0 / 4.0))
        n_cl = 65536
        fax = np.fft.rfftfreq(n_cl, 1.0 / samp_rate)
        dz = float(os.environ.get("CHD_AB_UNDER_CLOCHE_DEADZONE_KHZ", 0)) * 1e3
        if dz > 0:
            eff = np.maximum(np.abs(fax - f0u) - dz, 0.0)
            Fu = 2.0 * eff / f0u
        else:
            Fu = np.where(fax > 0, fax / f0u - f0u / np.maximum(fax, 1.0), 0.0)
        g = np.abs((1 + 1.26j * Fu) / (1 + 16j * Fu)) ** cloche_exp
        floor_db = float(os.environ.get("CHD_AB_UNDER_CLOCHE_FLOOR_DB", 0))
        if floor_db > 0:
            g = np.maximum(g, 10.0 ** (-floor_db / 20.0))
        floor_lo = float(os.environ.get("CHD_AB_UNDER_CLOCHE_FLOOR_LO_DB", 0))
        if floor_lo > 0:
            g = np.where(fax < f0u, np.maximum(g, 10.0 ** (-floor_lo / 20.0)), g)
        # same cepstral min-phase construction as the restoration pass
        lnmag = np.concatenate([np.log(np.maximum(g, 1e-6)),
                                np.log(np.maximum(g, 1e-6))[-2:0:-1]])
        nfull = len(lnmag)
        cep = np.fft.ifft(lnmag).real
        lift = np.zeros(nfull)
        lift[0] = 1.0
        lift[1:nfull // 2] = 2.0
        lift[nfull // 2] = 1.0
        hmp = np.exp(np.fft.fft(cep * lift))[: len(g)]
        if os.environ.get("CHD_AB_UNDER_CLOCHE_GDEQ"):
            hmp = _cloche_gd_equalize(hmp, fax, f0u, samp_rate)
        ph = np.unwrap(np.angle(hmp))
        dfreq = fax[1] - fax[0]
        tau = -np.gradient(ph) / (2.0 * np.pi * dfreq)
        # effective advance = what the measured advance converges on
        # (content power-weighted mean GD); the corridor mean is its proxy,
        # and the numeric ADVANCE_US override replaces it only when the
        # measured advance is disabled.
        sel = (fax >= 975e3) & (fax <= 1189.0625e3)
        adv_s = float(np.mean(tau[sel]))
        adv_env = os.environ.get("CHD_AB_UNDER_CLOCHE_ADVANCE_US", "auto")
        if os.environ.get("CHD_AB_NO_MEASURED_ADVANCE") and adv_env != "auto":
            adv_s = float(adv_env) * 1e-6
        side = ((np.abs(fax - f0u) >= 40e3) & (np.abs(fax - f0u) <= 100e3)
                & (fax > 0))
        val = (adv_s - float(np.mean(tau[side]))) * 1e6
    rf._secam_yc_delay_us = val
    if ldd.logger is not None:
        ldd.logger.debug(
            "SECAM Y/C registration delay (cloche dispersion residual): "
            "delaying chroma %.03f us" % val
        )
    return val


def _process_chroma_secam_method1(field, chroma, linesout, outwidth, burstarea):
    """SECAM method 1 chroma restoration: x4 phase multiplication instead of
    a heterodyne mix, plus BT.470 bell amplitude regeneration."""
    _secam_method_diagnostic(field, chroma, linesout, outwidth)

    afc = field.rf.chroma_afc
    # Peak amplitude such that the undeviated carrier lands near the same
    # porch RMS level the other formats' chroma AGC normalizes to.
    rest_amplitude = field.rf.SysParams["burst_abs_ref"] * np.sqrt(2.0)

    # Y/C registration delay (us, positive = delay chroma): calculated from
    # the min-phase cloche's own dispersion (see
    # secam_yc_registration_delay_us; ~0.9 us at the default bell knobs,
    # winner of a d0.5/d0.9/d1.3 visual triple on two decks; exactly 0 when
    # the cloche is zero-phase or absent). Applied in the under domain
    # BEFORE the two-pass restore, so the content's own blanking edges land
    # where the line-anchored blanking regeneration and porch windows expect
    # them; applying it after the blanking passes shifted the synthesized
    # rest hold into active video instead. CHD_AB_CHROMA_DELAY_US overrides
    # (0 disables).
    yc_env = os.environ.get("CHD_AB_CHROMA_DELAY_US")
    if yc_env not in (None, ""):
        yc_delay_us = float(yc_env)
    else:
        yc_delay_us = secam_yc_registration_delay_us(field.rf)
    if yc_delay_us != 0.0:
        chroma = shift_secam_chroma(
            np.asarray(chroma, dtype=np.float64),
            -yc_delay_us * 1e-6 * afc.true_samp_rate,
        )
    # Pass 1 always runs bell-free: it feeds line identification, and its
    # dispersion-free inst_freq doubles as the timing reference for the
    # measured advance below.
    restored, inst_freq, envelope = upconvert_secam_method1(
        chroma,
        afc.true_samp_rate,
        field.rf.Filters["FSecamUnder"],
        afc.carrier_mult,
        rest_amplitude,
        return_envelope=True,
        apply_bells=False,
    )
    ref_inst_freq = inst_freq
    bells_active = (
        secam_cloche_knobs()[0] > 0
        or _env_flag("CHD_AB_ANTIBELL_NETWORK", True)
        or bool(os.environ.get("CHD_AB_BELL_NETWORK_PHASE"))
    )

    STARTING_LINE = 16
    first_line = max(STARTING_LINE, field.burst_detected_line)

    # Give downstream decoders the undeviated blanking-interval reference the
    # standard promises them; what comes off tape there is the record
    # divider's settling transient (see regenerate_secam_blanking). This is a
    # two-pass restore: the first pass above identifies the lines, then the
    # blanking is replaced in the colour-under domain and the restoration is
    # run again on the cleaned signal, so the zero-phase filtering never gets
    # to smear the transient into the picture or the porch reference. The
    # interval runs right up to active video, so the fade-out lands on the
    # picture's own (band-limited, desaturated) colour turn-on strip rather
    # than next to the decoders' porch measurement window.
    porch_end_px = int(field.usectooutpx(field.rf.SysParams["activeVideoUS"][0]))
    fit = fit_secam_line_alternation(
        inst_freq, linesout, outwidth, first_line, porch_end_px
    )
    # Field identification signals in the vertical interval, where the tape
    # has them: an absolute parity reference that survives the pictures the
    # line fit can't resolve (near-neutral or dominated by one colour).
    field_ident = fit_secam_field_ident(
        inst_freq, envelope, linesout, outwidth, first_line, porch_end_px
    )
    flywheel = getattr(field.rf, "secam_parity_flywheel", None)
    if flywheel is None:
        flywheel = SecamParityFlywheel()
        field.rf.secam_parity_flywheel = flywheel
    dr_on_even, parity_source = flywheel.resolve(field.readloc, fit, field_ident)
    if (
        field_ident is not None
        and fit is not None
        and field_ident[1] >= SECAM_BOTTLE_MIN_CONFIDENCE
        and fit[1] >= SECAM_IDENT_MIN_CONFIDENCE
        and bool(field_ident[0]) != bool(fit[0])
    ):
        ldd.logger.warning(
            "SECAM field identification (bottles, confidence %.02f) contradicts "
            "the line alternation fit (confidence %.02f); trusting the bottles"
            % (field_ident[1], fit[1])
        )

    if dr_on_even is not None:
        # The record chain's blanking-edge transient sets in slightly before
        # the nominal end of active video (the source's own blanking edge
        # lands inside the TBC active window), so the splice starts a little
        # early.
        blank_start_px = int(
            field.usectooutpx(field.rf.SysParams["activeVideoUS"][1] - 0.85)
        )
        if os.environ.get("CHD_AB_NO_BLANKING_REGEN"):
            # A/B knob: pass the tape's own blanking (record-divider
            # transient included) into pass 2. blank_start_px stays set
            # because the measured advance window and the output
            # resynthesis use it; CHD_AB_NO_OUTPUT_BLANKING is the matching
            # knob for that stage.
            cleaned = chroma
            ldd.logger.debug(
                "SECAM blanking regeneration disabled (CHD_AB_NO_BLANKING_REGEN)"
            )
        else:
            cleaned = regenerate_secam_blanking(
                chroma,
                envelope,
                afc.true_samp_rate,
                linesout,
                outwidth,
                blank_start_px,
                porch_end_px,
                first_line,
                dr_on_even,
                afc.carrier_mult,
            )
            ldd.logger.debug(
                "SECAM blanking reference regenerated (%s, line fit confidence "
                "%s, field ident confidence %s)"
                % (
                    parity_source,
                    "%.02f" % fit[1] if fit is not None else "n/a",
                    "%.02f" % field_ident[1] if field_ident is not None else "n/a",
                )
            )
    else:
        blank_start_px = None
        cleaned = chroma
        ldd.logger.debug(
            "SECAM blanking left as-is (line ident confidence too low, no "
            "field identification signals, no parity lock)"
        )

    if dr_on_even is not None or bells_active:
        restored, inst_freq = upconvert_secam_method1(
            cleaned,
            afc.true_samp_rate,
            field.rf.Filters["FSecamUnder"],
            afc.carrier_mult,
            rest_amplitude,
            dr_on_even=dr_on_even,
            outwidth=outwidth,
        )

    # Measured advance: the bell stages (min-phase cloche + constant
    # advance, anti-bell network) carry a content-weighted effective group
    # delay that no analytic constant predicts per tape (measured 0.5-1.0 us
    # spread across decks). Cross-correlate this field's restored deviation
    # against the bell-free pass-1 reference and translate the output onto
    # it. Stateless: measured and applied per field.
    if bells_active and not os.environ.get("CHD_AB_NO_MEASURED_ADVANCE"):
        bsp = blank_start_px
        if bsp is None:
            bsp = int(field.usectooutpx(field.rf.SysParams["activeVideoUS"][1] - 0.85))
        meas = measure_secam_chroma_shift(
            ref_inst_freq, inst_freq, linesout, outwidth,
            porch_end_px, bsp, first_line,
        )
        if meas is not None and meas[1] > 0.5 and abs(meas[0]) < 60:
            restored = shift_secam_chroma(restored, meas[0])
            ldd.logger.debug(
                "SECAM measured advance: %.02f px (%.03f us), corr %.02f"
                % (meas[0], meas[0] / afc.true_samp_rate * 1e6, meas[1])
            )
        else:
            ldd.logger.debug(
                "SECAM measured advance skipped (unmeasurable field: %s)"
                % (("corr %.02f lag %.01f" % (meas[1], meas[0])) if meas else "no contrast")
            )

    uphet = restored[: linesout * outwidth]

    # Block-anchored final band-pass (same band as ME-SECAM).
    uphet = sosfiltfilt_rust(field.rf.Filters["FChromaFinal"], uphet)

    # Final pass over the blanking in the restored domain: whatever the bell
    # stages and the band-passes rang back into the porch reference window,
    # rewrite it with the undeviated rest carrier (see
    # resynthesize_secam_blanking_output).
    if dr_on_even is not None and not os.environ.get("CHD_AB_NO_OUTPUT_BLANKING"):
        uphet = resynthesize_secam_blanking_output(
            uphet,
            afc.true_samp_rate,
            linesout,
            outwidth,
            blank_start_px,
            porch_end_px,
            first_line,
            dr_on_even,
            rest_amplitude,
        )

    # No per-line chroma AGC here: the amplitude envelope was synthesised
    # from the BT.470 bell above, and normalizing every line to its porch
    # level would flatten the intended foR/foB rest amplitude difference.
    # Blank only colour-killed lines, like chroma_automatic_gain does for
    # the other formats; the vertical interval ships restored so the field
    # identification signals (rows 7-14) reach downstream decoders.
    uphet[: max(field.burst_detected_line, 0) * outwidth] = 0

    porch_rms_total = 0.0
    for linenumber in range(STARTING_LINE, linesout):
        linestart = linenumber * outwidth
        porch_rms_total += lddu.rms(
            uphet[linestart + burstarea[0] : linestart + burstarea[1]]
        )
    field.rf.field_averages.chroma_level.push(
        porch_rms_total / (linesout - STARTING_LINE)
    )

    return uphet


@cache
def _gen_chroma_fft_filter(
    filter_len: int,
    fsc: float,
    color_under_carrier_f: float,
    bw_lower_hz: float,
    heterodyne_attenuation_db: float,
    order: int,
) -> np.ndarray:
    """
    Generate asymmetric Super-Gaussian bandpass mask in the frequency domain.
    """

    # calculate upper bandwidth limit that is required to remove the heterodyne up conversion product
    # at the supplied attenuation
    A = 10.0 ** (-abs(heterodyne_attenuation_db) / 20.0)
    delta_f = 2.0 * color_under_carrier_f
    exponent = 1.0 / (2.0 * order)
    bw_upper_hz = delta_f / ((-np.log(A)) ** exponent)

    freqs_up = sps_fft.rfftfreq(filter_len, d=1.0 / (fsc * 4.0))
    mask = np.zeros_like(freqs_up, dtype=np.float64)

    lower_idx = freqs_up <= fsc
    upper_idx = freqs_up > fsc

    # asymmetric Super-Gaussian evaluation around subcarrier (fsc)
    mask[lower_idx] = np.exp(-((freqs_up[lower_idx] - fsc) / bw_lower_hz) ** (2 * order))
    mask[upper_idx] = np.exp(-((freqs_up[upper_idx] - fsc) / bw_upper_hz) ** (2 * order))

    return mask


def filter_chroma_fft(
    uphet: np.ndarray, 
    fsc: float,
    color_under_carrier_f: float,
    bw_lower_hz: float,               # Lower chroma bandwidth (1.3 MHz below fsc)
    heterodyne_attenuation_db: float, # Rejection target at sum product (dB)
    order: int = 2,                   # filter order
    pad_samples: int = 256,
) -> np.ndarray:
    """
    Zero-phase FFT bandpass filter using a Super-Gaussian mask.
    Dynamically computes bw_upper_hz from color_under_carrier_f to guarantee
    stopband attenuation at the heterodyne sum product.
    """
    N_raw = len(uphet)

    # pad to nearest fast FFT length (combines 2, 3, 5, 7 prime factors)
    min_pad_len = N_raw + 2 * max(1, int(pad_samples))
    N_up = sps_fft.next_fast_len(min_pad_len)

    # Symmetric pad calculation to center the signal in the fast length array
    pad_left = (N_up - N_raw) // 2
    pad_right = N_up - N_raw - pad_left

    x_padded = np.pad(uphet, (pad_left, pad_right), mode='reflect')

    mask = _gen_chroma_fft_filter(
        N_up,
        fsc,
        color_under_carrier_f,
        bw_lower_hz,
        heterodyne_attenuation_db,
        order
    )

    # apply filter against Forward Real FFT
    F_filtered = sps_fft.rfft(x_padded)
    F_filtered *= mask

    # return to real signal
    chroma_padded = sps_fft.irfft(F_filtered, n=N_up)

    # remove padding
    return chroma_padded[pad_left : pad_left + N_raw]


def process_chroma(
    field,
    disable_deemph=False,
    disable_comb=False,
    disable_tracking_cafc=False,
    do_chroma_deemphasis=False,
):
    lineoffset = field.lineoffset + 1
    linesout = field.outlinecount
    outwidth = field.outlinelen

    if field.burst_detected_line == -1:
        # skip chroma if the color killer is active for the whole field
        return np.zeros((linesout * outwidth), dtype=np.float32)
    
    if (
        not field.rf.options.disable_phase_correction
        and field.rf.color_system == "NTSC"
    ):
        field.fieldPhaseID, target_phase = ntsc_color_framing_map[
            (field.isFirstField, (field.field_number // 2) % 2)
        ]
        chroma_shift_direction = 1 if target_phase else -1
    else:
        chroma_shift_direction = 0

    # Run TBC/downscale on chroma (if new field, else uses cache)
    # Cached if chroma process is run multiple times on one field due to track detection.
    if field.chroma_tbc_buffer is None:
        # shift the chroma to reverse group delay caused by the color under heterodyne filter
        # this is dependent on color framing, and is disabled if color framing is disabled
        # TODO: shift amount may need tuning / needs validation
        # The delay is one radian of the colour-under carrier, as a time.
        chroma_group_delay_s = 1.0 / (2.0 * np.pi * field.rf.DecoderParams["color_under_carrier"])
        # downscale's shift indexes the input-rate demod data, so convert the
        # delay to input samples.
        chroma_group_delay_samples = chroma_group_delay_s * field.rf.freq_hz
        chroma, _, _ = ldd.Field.downscale(field, channel="demod_burst", shift=chroma_group_delay_samples * chroma_shift_direction)

        # If chroma AFC is enabled
        if field.rf.do_cafc:
            # it does the chroma filtering AFTER the TBC
            chroma = chroma_color_under_filter(
                chroma,
                field.rf.chroma_afc.get_chroma_bandpass(),
                len(chroma),
                field.rf.Filters["FVideoNotch"],
                field.rf.notch,
                move=(int(10 * (field.rf.sys_params["outfreq"] / 40))),
                audio_notch=field.rf.Filters.get("FChromaAudioNotch", None),
            )

            if not disable_tracking_cafc:
                spec, meas, offset, cphase = field.rf.chroma_afc.freqOffset(chroma)
                ldd.logger.debug(
                    "Chroma under AFC: %.02f kHz, Offset (long term): %.02f Hz, Phase: %.02f deg"
                    % (meas / 1e3, offset, cphase * 360 / (2 * np.pi))
                )

        if (
            field.rf.color_system == "MESECAM"
            and field.rf.options.secam_carrier_servo
        ):
            # Measure the rest carrier pair on the late back porch,
            # 3.7 to 0.3 us before active video starts.
            active_start_px = field.usectooutpx(field.rf.SysParams["activeVideoUS"][0])
            porch_window = (int(active_start_px) - 65, int(active_start_px) - 5)

            carrier_offset = measure_secam_under_carrier_offset(
                chroma,
                linesout,
                outwidth,
                porch_window,
                field.rf.chroma_afc.true_samp_rate,
                field.rf.DecoderParams["color_under_carrier"],
            )
            if carrier_offset is not None:
                field.rf.secam_servo_avg.push(carrier_offset)
                ldd.logger.debug(
                    "SECAM carrier servo: measured offset %.02f Hz" % carrier_offset
                )

        field.rf.chroma_tbc_buffer = chroma
        field.chroma_tbc_buffer = chroma
    else:
        chroma = field.chroma_tbc_buffer

    burstarea = get_burst_area(field)

    if field.rf.color_system == "SECAM":
        # Method 1 restores the chroma block by phase multiplication rather
        # than by mixing against a heterodyne, so it skips the shared
        # up-conversion path below entirely.
        return _process_chroma_secam_method1(
            field, chroma, linesout, outwidth, burstarea
        )

    # For NTSC, the color burst amplitude is doubled when recording, so we have to undo that.
    if field.rf.color_system == "NTSC":
        if not disable_deemph:
            chroma = burst_deemphasis(chroma, lineoffset, linesout, outwidth, burstarea)

    if (
        not field.rf.options.disable_phase_correction
        and field.rf.color_system == "NTSC"
    ):
        target_phase_even = target_phase
        target_phase_odd = target_phase

        # TODO: PAL color framing is disabled for now.
        #       need to find a reliable way to detect if this is field 1,2 vs 3,4
        # if field.rf.color_system == "PAL":
        #     line_6_burst_present = field.phase_sequence[4 + lineoffset][3] > field.burst_magnitude_avg / 3
        #     field.fieldPhaseID, target_phase_even, target_phase_odd = pal_color_framing_map[
        #         (field.isFirstField, line_6_burst_present, (field.field_number // 4) % 2)
        #     ]

        # this uses the burst measurements to interpolate the correct phase of the color under heterodyne
        # phase issues are corrected continiously for each sample using a linear spline interpolated from the burst measurements
        # the mixing is performed on the upsampled signal to avoid aliasing introduced from the up-heterodyne mixing product
        upconvert_chroma_phase_comp(
            chroma, # modifies this in place
            lineoffset,
            outwidth,
            field.phase_sequence,
            field.rf.DecoderParams["color_under_carrier"],
            field.rf.SysParams["fsc_mhz"] * 1e6,
            target_phase_even,
            target_phase_odd,
        )
        uphet = chroma
    else:
        if field.rf.chroma_afc.conversion_lo is not None:
            # Explicit conversion LO (ME-SECAM): trim it by the smoothed
            # measured carrier offset (cancelling the recording VCR's
            # converter crystal error), and keep the heterodyne phase
            # continuous across fields.
            lo_trim = 0.0
            # Holds either live servo measurements or a seeded/fixed trim
            # (secam_lo_trim); with the servo disabled and no seed it's empty.
            if field.rf.secam_servo_avg.has_values():
                # Quantize so measurement noise doesn't dither the LO.
                lo_trim = np.clip(
                    round(field.rf.secam_servo_avg.pull() / 10.0) * 10.0,
                    -10e3,
                    10e3,
                )
            field.rf.chroma_afc.updateConversion(
                lo_trim, field.field_number * linesout * outwidth
            )
            chroma_heterodyne = field.rf.chroma_afc.getChromaHet()
        else:
            chroma_heterodyne = (
                field.rf.chroma_afc.getChromaHet()
                if (field.rf.do_cafc and not disable_tracking_cafc)
                else field.rf.chroma_heterodyne
            )

        uphet = np.zeros((linesout * outwidth), dtype=np.float32)
        upconvert_chroma(
            chroma,
            uphet,
            lineoffset,
            outwidth,
            field.phase_sequence,
            chroma_heterodyne
        )

    # Filter out unwanted frequencies from the final chroma signal.
    # Mixing the signals will produce waves at the difference and sum of the
    # frequencies. We only want the difference wave which is at the correct color
    # carrier frequency here.
    if field.rf.color_system == "MESECAM":
        # The restored SECAM FM block is anchored at conversion_lo -
        # color_under (4.328125 MHz), not fsc, so the fsc-anchored FFT mask
        # sits ~106 kHz high on it and loses the tight top edge that
        # suppresses high-side FM splatter from saturated transitions. Keep
        # the block-anchored Butterworth here.
        uphet = sosfiltfilt_rust(field.rf.Filters["FChromaFinal"], uphet)
    else:
        uphet = filter_chroma_fft(
            uphet,
            field.rf.SysParams["fsc_mhz"] * 1e6,
            field.rf.DecoderParams["color_under_carrier"],
            1.3e6, # lower chroma bandwidth (roughly this for PAL / NTSC)
            80.0   # heterodyne up-mixing attenuation
        )

    if do_chroma_deemphasis:
        b, a = field.rf.Filters["chroma_deemphasis"]
        uphet = sps.lfilter(b, a, uphet)

    # Basic comb filter for NTSC to calm the color a little.
    if not disable_comb:
        if field.rf.color_system == "NTSC":
            uphet = comb_c_ntsc(uphet, outwidth)
        else:
            uphet = comb_c_pal(uphet, outwidth)

    # Chroma AGC
    mean_rms, chroma_noise_floor = chroma_automatic_gain(
        uphet,
        field.rf.SysParams["burst_abs_ref"],
        field.phase_sequence,
        field.burst_detected_line,
        math.floor(field.usectooutpx(field.rf.SysParams["hsyncPulseUS"])),
        lineoffset,
        outwidth,
    )

    field.rf.field_averages.chroma_level.push(mean_rms)

    if field.rf.options.cti_mix != 0:
        chroma_transient_improvement(
            uphet,
            lineoffset * outwidth,
            outwidth,
            chroma_noise_floor,
            field.rf.options.cti_width,
            field.rf.options.cti_mix,
        )

    return uphet


@njit(cache=True, fastmath=True, nogil=True)
def chroma_transient_improvement(
    chroma_data: np.ndarray,
    line_start: int,
    line_length: int,
    base_noise_floor: float,
    cti_width: int,
    cti_mix: float,
) -> np.ndarray:
    """
    Accelerates the sweep rate between color states without warping phase.
    Operates symmetrically by measuring forward/backward vector neighbors simultaneously.
    """
    # Configure geometric multi-pass decay
    decay = 0.25
    num_passes = 4

    # Pre-calculate mix factors
    mix_factors = np.empty(num_passes, dtype=np.float32)
    for p in range(num_passes):
        mix_factors[p] = cti_mix * (decay ** p)

    # Establish spatial boundaries
    remaining_samples = chroma_data.shape[0] - line_start
    line_count = remaining_samples // line_length
    
    # Establish the 4fsc phase-locked sweep radius and scaling threshold
    sweep_radius = int(max(4, cti_width * 4))
    mad_threshold = base_noise_floor * math.sqrt(cti_width)

    # Protect against edge bleeding
    start_s = sweep_radius + 1
    end_s = line_length - (sweep_radius + 1)

    line_buffer = np.empty(line_length, dtype=chroma_data.dtype)

    # --- Optimized Vector-Ready Loop ---
    for l in range(line_count):
        curr_line_offset = line_start + (l * line_length)

        for p in range(num_passes):
            current_mix = mix_factors[p]
            line_buffer[:] = chroma_data[curr_line_offset : curr_line_offset + line_length]

            for s in range(start_s, end_s):
                idx = curr_line_offset + s
                
                i_curr = line_buffer[s]
                q_curr = line_buffer[s - 1]
                
                i_past = line_buffer[s - sweep_radius]
                q_past = line_buffer[s - sweep_radius - 1]
                
                i_future = line_buffer[s + sweep_radius]
                q_future = line_buffer[s + sweep_radius - 1]
                
                # Measure vector distances
                i_delta_back = i_curr - i_past
                q_delta_back = q_curr - q_past
                dist_back = math.sqrt(i_delta_back * i_delta_back + q_delta_back * q_delta_back)
                
                i_delta_forw = i_future - i_curr
                q_delta_forw = q_future - q_curr
                dist_forw = math.sqrt(i_delta_forw * i_delta_forw + q_delta_forw * q_delta_forw)
                
                total_sweep_distance = dist_back + dist_forw
                
                # Noise Gate
                gate_mask = 1.0 if total_sweep_distance > mad_threshold else 0.0
                
                # Inherent Boundary (Naturally bounds to [0.0, 1.0) because distances are >= 0)
                norm_progress = dist_back / total_sweep_distance if total_sweep_distance != 0 else 0
                
                # Transform the progress via sigmoidal sweep-acceleration function
                is_lower = norm_progress < 0.5
                
                inv_prog = 1.0 - norm_progress
                t_low = 4.0 * (norm_progress * norm_progress)
                t_high = 1.0 - 4.0 * (inv_prog * inv_prog)
                
                # Select interpolation weights and anchor to the closer sample (before or after)
                t = t_low if is_lower else t_high
                anchor_a = i_past if is_lower else i_curr
                anchor_b = i_curr if is_lower else i_future
                
                # 4. Final vector mix
                # If gate_mask is 0.0, the delta cancels out and i_curr is cleanly written back
                i_target = anchor_a + t * (anchor_b - anchor_a)
                chroma_data[idx] = i_curr + (current_mix * gate_mask) * (i_target - i_curr)


def decode_chroma(field, do_chroma_deemphasis=False):
    if field.rf.options.write_chroma:
        """Do track detection if needed and upconvert the chroma signal"""
        field.chroma_tbc_buffer = None

        uphet = process_chroma(
            field,
            disable_comb=field.rf.options.disable_comb,
            disable_tracking_cafc=False,
            do_chroma_deemphasis=do_chroma_deemphasis,
        )
        field.uphet_temp = uphet
        # Release to avoid keeping this im memory - should do this in a cleaner manner.
        field.chroma_tbc_buffer = None
        return chroma_to_u16(uphet)

    return None


def get_burst_area(field):
    burst_start = math.floor(field.usectooutpx(field.rf.SysParams["colorBurstUS"][0])) - 4
    burst_end = math.ceil(field.usectooutpx(field.rf.SysParams["colorBurstUS"][1])) + 8

    # burst length must be multiple of 4
    burst_end = burst_end - ((burst_end - burst_start) % 4)

    return burst_start, burst_end
