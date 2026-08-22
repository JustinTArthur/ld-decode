"""Tests for the SECAM/MESECAM chroma up-conversion.

ME-SECAM (IEC 60774-1 Annex E) is recorded like PAL colour-under with an
inverting mix against the PAL converter LO of 5060571.875 Hz, so up-converting
with that same LO must put the rest carriers back on the studio frequencies
foR = 4406250 Hz and foB = 4250000 Hz (ITU-R BT.470/BT.1700).

SECAM method 1 (IEC 60774-1 6.4.1, the standard method used in France) is
recorded through a divide-by-4 counter instead, so the tape carriers are
foB/4 = 1062500 Hz and foR/4 = 1101562.5 Hz with the deviations also divided
by 4, and restoration is a x4 phase multiplication that must scale carrier
and deviation back up together.
"""

import logging

import numpy as np
import pytest
import scipy.signal as sps

import vhsdecode.process as process
import vhsdecode.formats as vhs_formats
from vhsdecode.addons.chromaAFC import ChromaAFC
from vhsdecode.chroma import (
    measure_secam_under_carrier_offset,
    secam_bell_gain,
    upconvert_secam_method1,
    SECAM_M1_UNDER_PAIR_CENTER,
    SECAM_M1_SEPARATION_RANGE,
)

FOR = 4406250.0
FOB = 4250000.0
CONVERSION_LO = 5060571.875
DR_UNDER = CONVERSION_LO - FOR  # 654321.875 Hz
DB_UNDER = CONVERSION_LO - FOB  # 810571.875 Hz

M1_DR_UNDER = FOR / 4  # 1101562.5 Hz
M1_DB_UNDER = FOB / 4  # 1062500 Hz

LINES = 313


def _get_params():
    return vhs_formats.get_format_params(
        "MESECAM", "VHS", 0, logging.getLogger("test")
    )


def _make_afc(sys_params, rf_params):
    return ChromaAFC(
        40e6,
        rf_params["chroma_bpf_upper"] / rf_params["color_under_carrier"],
        sys_params,
        rf_params["color_under_carrier"],
        tape_format="VHS",
        do_cafc=False,
        conversion_lo_freq=rf_params["chroma_conversion_lo"],
    )


def _make_under_signal(outlinelen, true_rate, crystal_error_hz):
    """Line-alternating colour-under rest carriers as they come off the TBC."""
    num_samples = LINES * outlinelen
    t = np.arange(num_samples) / true_rate
    sig = np.zeros(num_samples)
    for line in range(LINES):
        start, end = line * outlinelen, (line + 1) * outlinelen
        freq = (DR_UNDER if line % 2 else DB_UNDER) + crystal_error_hz
        sig[start:end] = np.sin(2 * np.pi * freq * t[start:end])
    return sig


def _measure_restored_carriers(afc, uphet, outlinelen, true_rate):
    """Median instantaneous frequency of the mixed+filtered signal per line parity."""
    filtered = sps.sosfiltfilt(afc.get_chroma_bandpass_final(True), uphet)
    analytic = sps.hilbert(filtered)
    f_inst = np.diff(np.unwrap(np.angle(analytic))) * true_rate / (2 * np.pi)
    odd, even = [], []
    for line in range(20, LINES - 20):
        start = line * outlinelen + 200
        end = (line + 1) * outlinelen - 200
        (odd if line % 2 else even).append(np.median(f_inst[start:end]))
    return np.median(odd), np.median(even)


class TestMESECAMUpconversion:
    def test_format_params(self):
        sys_params, rf_params = _get_params()

        assert rf_params["chroma_conversion_lo"] == CONVERSION_LO
        # fsc must stay at the PAL value so it is consistent with outlinelen
        # and the true TBC output rate.
        assert sys_params["fsc_mhz"] == 4.43361875
        assert rf_params["color_under_carrier"] == (DR_UNDER + DB_UNDER) / 2

    def test_carriers_restored_to_studio_frequencies(self):
        sys_params, rf_params = _get_params()
        afc = _make_afc(sys_params, rf_params)
        outlinelen = sys_params["outlinelen"]
        true_rate = outlinelen * sys_params["FPS"] * sys_params["frame_lines"]
        num_samples = LINES * outlinelen

        sig = _make_under_signal(outlinelen, true_rate, 0.0)
        het = afc.getChromaHet()[0][:num_samples]
        restored_dr, restored_db = _measure_restored_carriers(
            afc, sig * het, outlinelen, true_rate
        )

        # The old code restored the carriers about 110 kHz high.
        np.testing.assert_allclose(restored_dr, FOR, atol=5)
        np.testing.assert_allclose(restored_db, FOB, atol=5)

    def test_servo_measures_crystal_error(self):
        sys_params, rf_params = _get_params()
        afc = _make_afc(sys_params, rf_params)
        outlinelen = sys_params["outlinelen"]
        true_rate = outlinelen * sys_params["FPS"] * sys_params["frame_lines"]
        num_samples = LINES * outlinelen

        error = 1500.0
        sig = _make_under_signal(outlinelen, true_rate, error)

        active_start_px = int(10.5e-6 * true_rate)
        window = (active_start_px - 65, active_start_px - 5)
        measured = measure_secam_under_carrier_offset(
            sig, LINES, outlinelen, window, true_rate, afc.color_under
        )

        assert measured is not None
        # Single-field accuracy is on the order of +-100 Hz.
        np.testing.assert_allclose(measured, error, atol=150)

        # Applying the measurement as LO trim must bring the restored
        # carriers back near nominal.
        afc.updateConversion(measured, 0)
        het = afc.getChromaHet()[0][:num_samples]
        restored_dr, restored_db = _measure_restored_carriers(
            afc, sig * het, outlinelen, true_rate
        )
        np.testing.assert_allclose(restored_dr, FOR, atol=200)
        np.testing.assert_allclose(restored_db, FOB, atol=200)

    def test_servo_rejects_signal_without_carrier_pair(self):
        sys_params, rf_params = _get_params()
        afc = _make_afc(sys_params, rf_params)
        outlinelen = sys_params["outlinelen"]
        true_rate = outlinelen * sys_params["FPS"] * sys_params["frame_lines"]

        rng = np.random.default_rng(1234)
        noise = rng.normal(0, 1, LINES * outlinelen)
        active_start_px = int(10.5e-6 * true_rate)
        window = (active_start_px - 65, active_start_px - 5)
        measured = measure_secam_under_carrier_offset(
            noise, LINES, outlinelen, window, true_rate, afc.color_under
        )

        assert measured is None

    def test_heterodyne_phase_continuous_across_fields(self):
        sys_params, rf_params = _get_params()
        afc = _make_afc(sys_params, rf_params)
        outlinelen = sys_params["outlinelen"]
        num_samples = LINES * outlinelen

        afc.updateConversion(0.0, 0)
        field0 = afc.getChromaHet()[0][:num_samples].copy()
        afc.updateConversion(0.0, num_samples)
        field1 = afc.getChromaHet()[0][:outlinelen].copy()

        joined = np.concatenate([field0, field1])
        # A phase step shows up as a spike in the second difference.
        second_diff = np.abs(np.diff(joined, 2))
        boundary = second_diff[num_samples - 10 : num_samples + 10].max()
        assert boundary <= second_diff[: num_samples // 2].max() * 1.01


def _get_m1_params():
    return vhs_formats.get_format_params(
        "SECAM", "VHS", 0, logging.getLogger("test")
    )


def _make_m1_afc(sys_params, rf_params):
    return ChromaAFC(
        40e6,
        rf_params["chroma_bpf_upper"] / rf_params["color_under_carrier"],
        sys_params,
        rf_params["color_under_carrier"],
        tape_format="VHS",
        do_cafc=False,
        carrier_mult=rf_params["chroma_carrier_mult"],
    )


def _make_m1_under_signal(outlinelen, true_rate, deviation_hz):
    """Line-alternating method 1 colour-under carriers as they come off the
    TBC: foB/4 on even lines, foR/4 on odd lines, offset by a per-line
    constant tape-domain deviation (studio deviation / 4)."""
    num_samples = LINES * outlinelen
    t = np.arange(num_samples) / true_rate
    sig = np.zeros(num_samples)
    for line in range(LINES):
        start, end = line * outlinelen, (line + 1) * outlinelen
        freq = (M1_DR_UNDER if line % 2 else M1_DB_UNDER) + deviation_hz
        sig[start:end] = np.sin(2 * np.pi * freq * t[start:end])
    return sig


def _restore_m1(afc, sig):
    restored, _ = upconvert_secam_method1(
        sig,
        afc.true_samp_rate,
        afc.get_secam_under_bandpass(),
        afc.carrier_mult,
        5000.0 * np.sqrt(2.0),
    )
    return restored


class TestSECAMMethod1Upconversion:
    def test_format_params(self):
        sys_params, rf_params = _get_m1_params()

        assert rf_params["color_under_carrier"] == (M1_DR_UNDER + M1_DB_UNDER) / 2
        assert rf_params["chroma_carrier_mult"] == 4
        # Method 1 restores by phase multiplication; there is no conversion
        # crystal in the chain, so it must NOT get a conversion LO (that
        # would route it down the heterodyne path).
        assert "chroma_conversion_lo" not in rf_params
        assert rf_params["chroma_rotation"] is None
        # fsc must stay at the PAL value so it is consistent with outlinelen
        # and the true TBC output rate.
        assert sys_params["fsc_mhz"] == 4.43361875

    def test_carriers_restored_to_studio_frequencies(self, monkeypatch):
        sys_params, rf_params = _get_m1_params()
        afc = _make_m1_afc(sys_params, rf_params)
        outlinelen = sys_params["outlinelen"]
        true_rate = afc.true_samp_rate

        sig = _make_m1_under_signal(outlinelen, true_rate, 0.0)
        # Default path (min-phase lowband cloche on): the dispersive
        # cloche's line-switch transient leaves up to ~100 Hz of per-line
        # median bias, far inside the +-2 kHz rest-carrier tolerance.
        restored = _restore_m1(afc, sig)
        restored_dr, restored_db = _measure_restored_carriers(
            afc, restored, outlinelen, true_rate
        )
        np.testing.assert_allclose(restored_dr, FOR, atol=500)
        np.testing.assert_allclose(restored_db, FOB, atol=500)
        # Plain x4 restoration (cloche off): exact.
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE", "0")
        restored = _restore_m1(afc, sig)
        restored_dr, restored_db = _measure_restored_carriers(
            afc, restored, outlinelen, true_rate
        )
        np.testing.assert_allclose(restored_dr, FOR, atol=5)
        np.testing.assert_allclose(restored_db, FOB, atol=5)

    def test_deviation_restored_times_four(self):
        sys_params, rf_params = _get_m1_params()
        afc = _make_m1_afc(sys_params, rf_params)
        outlinelen = sys_params["outlinelen"]
        true_rate = afc.true_samp_rate

        # Nominal D'R deviation is 280 kHz at studio, 70 kHz on tape; the
        # x4 multiplication must scale the deviation back up together with
        # the carrier (this is what makes the format self-time-correcting).
        tape_deviation = 70e3 / 4  # deliberately small: 17.5 kHz on tape
        sig = _make_m1_under_signal(outlinelen, true_rate, tape_deviation)
        restored = _restore_m1(afc, sig)
        restored_dr, restored_db = _measure_restored_carriers(
            afc, restored, outlinelen, true_rate
        )

        np.testing.assert_allclose(restored_dr, FOR + 4 * tape_deviation, atol=100)
        np.testing.assert_allclose(restored_db, FOB + 4 * tape_deviation, atol=100)

    @staticmethod
    def _restored_bell_ratio(afc, outlinelen, true_rate):
        sig = _make_m1_under_signal(outlinelen, true_rate, 0.0)
        restored = _restore_m1(afc, sig)
        envelope = np.abs(sps.hilbert(restored))
        odd, even = [], []
        for line in range(20, LINES - 20):
            start = line * outlinelen + 200
            end = (line + 1) * outlinelen - 200
            (odd if line % 2 else even).append(np.median(envelope[start:end]))
        return np.median(odd) / np.median(even)

    def test_bell_amplitude_regenerated(self, monkeypatch):
        sys_params, rf_params = _get_m1_params()
        afc = _make_m1_afc(sys_params, rf_params)
        outlinelen = sys_params["outlinelen"]
        true_rate = afc.true_samp_rate

        # The divide-by-4 counter output has constant amplitude, so the
        # BT.470 HF bell must be regenerated at restore time: the D'R rest
        # carrier (4.40625 MHz) sits further up the bell skirt than D'B
        # (4.25 MHz), G(foR)/G(foB) = 1.2868. Checked with the lowband
        # cloche off (anti-bell network at its default) - see the
        # default-path test below.
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE", "0")
        ratio = self._restored_bell_ratio(afc, outlinelen, true_rate)

        np.testing.assert_allclose(ratio, 1.2868, rtol=0.05)
        # And the formula itself against values computed from BT.470-6
        # (G = |1+j16F| / |1+j1.26F|, F = f/f0 - f0/f, f0 = 4286 kHz).
        np.testing.assert_allclose(
            secam_bell_gain(np.array([FOR, FOB])),
            [1.3325067, 1.0355542],
            rtol=1e-6,
        )

    @pytest.mark.xfail(
        strict=True,
        reason="default-on lowband cloche weights the under-band envelope "
        "by the inverse bell, and the envelope passthrough carries that "
        "into the output, cancelling the regenerated bell (ratio ~1.0)",
    )
    def test_bell_amplitude_regenerated_default_path(self):
        sys_params, rf_params = _get_m1_params()
        afc = _make_m1_afc(sys_params, rf_params)
        ratio = self._restored_bell_ratio(
            afc, sys_params["outlinelen"], afc.true_samp_rate
        )
        np.testing.assert_allclose(ratio, 1.2868, rtol=0.05)

    @staticmethod
    def _blanking_regeneration_chain():
        """Under-domain blanking regeneration followed by the rest of the
        production chain; returns the output's instantaneous frequency with
        the line geometry."""
        from vhsdecode.chroma import (
            fit_secam_line_alternation,
            regenerate_secam_blanking,
            resynthesize_secam_blanking_output,
        )

        sys_params, rf_params = _get_m1_params()
        afc = _make_m1_afc(sys_params, rf_params)
        outlinelen = sys_params["outlinelen"]
        true_rate = afc.true_samp_rate

        # Under signal with the whole blanking interval of every line
        # polluted by an off-frequency transient like the record divider's
        # settling artifact (~960 kHz at 2x amplitude, as measured on tape).
        porch_end = int(10.3e-6 * true_rate)
        blank_start = outlinelen - int(0.85e-6 * true_rate)
        sig = _make_m1_under_signal(outlinelen, true_rate, 0.0)
        t = np.arange(len(sig)) / true_rate
        junk = 2.0 * np.sin(2 * np.pi * 960e3 * t)
        for line in range(LINES - 1):
            s = line * outlinelen + blank_start
            e = (line + 1) * outlinelen + porch_end
            sig[s:e] = junk[s:e]

        restored, inst_freq, envelope = upconvert_secam_method1(
            sig,
            true_rate,
            afc.get_secam_under_bandpass(),
            afc.carrier_mult,
            5000.0 * np.sqrt(2.0),
            return_envelope=True,
        )
        fit = fit_secam_line_alternation(inst_freq, LINES, outlinelen, 16, porch_end)
        assert fit is not None
        dr_on_even, confidence = fit
        assert confidence > 0.9
        # _make_m1_under_signal puts foB/4 on even lines
        assert dr_on_even == False  # noqa: E712

        cleaned = regenerate_secam_blanking(
            sig,
            envelope,
            true_rate,
            LINES,
            outlinelen,
            blank_start,
            porch_end,
            16,
            dr_on_even,
            afc.carrier_mult,
        )
        rest_amplitude = 5000.0 * np.sqrt(2.0)
        restored2, _ = upconvert_secam_method1(
            cleaned,
            true_rate,
            afc.get_secam_under_bandpass(),
            afc.carrier_mult,
            rest_amplitude,
        )
        # Rest of the production chain: final band-pass, then the
        # restored-domain blanking resynthesis. The under-domain
        # regeneration keeps the transient out of the zero-phase filters;
        # the porch guarantee itself is made after every filter has run
        # (the steep take-off and the dispersive default cloche both ring
        # the regenerated blanking's rest step back into the porch by a
        # kHz or two at this intermediate stage).
        final = sps.sosfiltfilt(afc.get_chroma_bandpass_final(True), restored2)
        output = resynthesize_secam_blanking_output(
            final,
            true_rate,
            LINES,
            outlinelen,
            blank_start,
            porch_end,
            16,
            dr_on_even,
            rest_amplitude,
        )

        # The restored porch must measure at the rest carriers per line
        # parity (this is the window downstream decoders calibrate their
        # discriminator zeros from), and the end of active video must no
        # longer carry the transient.
        analytic = sps.hilbert(output)
        f_inst = np.diff(np.unwrap(np.angle(analytic))) * true_rate / (2 * np.pi)
        return f_inst, outlinelen, true_rate, porch_end

    def test_bell_amplitude_regenerated_envcomp(self, monkeypatch):
        # The cloche envelope compensation restores the emitted bell on the
        # default (cloche-on) path, at both study depths.
        sys_params, rf_params = _get_m1_params()
        afc = _make_m1_afc(sys_params, rf_params)
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE_ENVCOMP", "1")
        for exp in ("1.0", "0.88"):
            monkeypatch.setenv("CHD_AB_UNDER_CLOCHE", exp)
            ratio = self._restored_bell_ratio(
                afc, sys_params["outlinelen"], afc.true_samp_rate
            )
            np.testing.assert_allclose(ratio, 1.2868, rtol=0.05)

    def test_blanking_regeneration(self):
        f_inst, outlinelen, true_rate, porch_end = self._blanking_regeneration_chain()
        porch_odd, porch_even = [], []
        porch_meas_start = int(6.6e-6 * true_rate)
        for line in range(30, LINES - 30):
            s = line * outlinelen + porch_meas_start
            e = line * outlinelen + porch_end - 10
            (porch_odd if line % 2 else porch_even).append(np.median(f_inst[s:e]))
        np.testing.assert_allclose(np.median(porch_odd), FOR, atol=1500)
        np.testing.assert_allclose(np.median(porch_even), FOB, atol=1500)

    @pytest.mark.xfail(
        strict=True,
        reason="regenerate_secam_blanking's phase-closure excursion "
        "(BUMP_MAX_HZ=170 kHz) was sized for the 550..1300 kHz take-off; "
        "with the 960 kHz corner (ce106d3e) the downward excursion on D'B "
        "lines lands on the skirt and the zero-phase take-off pre-rings it "
        "~2 us back into the end of active video (~-11..-17 kHz restored)",
    )
    def test_blanking_regeneration_active_edge(self):
        f_inst, outlinelen, true_rate, porch_end = self._blanking_regeneration_chain()
        edge_odd, edge_even = [], []
        for line in range(30, LINES - 30):
            s = (line + 1) * outlinelen - int(2.5e-6 * true_rate)
            e = (line + 1) * outlinelen - int(1.2e-6 * true_rate)
            (edge_odd if line % 2 else edge_even).append(np.median(f_inst[s:e]))
        # Last ~2 us of active video: with the raw junk the zero-phase
        # band-pass smears the transient here (hundreds of kHz); cleaned it
        # must stay within a few kHz of the line's carrier.
        np.testing.assert_allclose(np.median(edge_odd), FOR, atol=8000)
        np.testing.assert_allclose(np.median(edge_even), FOB, atol=8000)

    def test_output_blanking_resynthesis(self):
        from vhsdecode.chroma import (
            resynthesize_secam_blanking_output,
            secam_bell_gain,
        )

        sys_params, rf_params = _get_m1_params()
        afc = _make_m1_afc(sys_params, rf_params)
        outlinelen = sys_params["outlinelen"]
        true_rate = afc.true_samp_rate
        rest_amplitude = 5000.0 * np.sqrt(2.0)

        # Restored-domain signal: per-line rest carrier on the bell curve
        # (foB on even lines, foR on odd), deviated +-150 kHz in the middle
        # of active video, with the whole blanking interval polluted by an
        # off-frequency tone at an odd amplitude - the kind of residue the
        # bell stages ring back into the porch.
        porch_end = int(10.3e-6 * true_rate)
        blank_start = outlinelen - int(0.85e-6 * true_rate)
        n = LINES * outlinelen
        t = np.arange(n) / true_rate
        f_prof = np.empty(n)
        for line in range(LINES):
            rest = FOR if line % 2 else FOB
            seg = slice(line * outlinelen, (line + 1) * outlinelen)
            f_prof[seg] = rest
            a = line * outlinelen + int(25e-6 * true_rate)
            b = line * outlinelen + int(40e-6 * true_rate)
            f_prof[a:b] = rest + (150e3 if line % 2 else -150e3)
        phase = 2 * np.pi * np.cumsum(f_prof) / true_rate
        amp = rest_amplitude * secam_bell_gain(f_prof)
        sig = amp * np.cos(phase)
        junk = 0.6 * rest_amplitude * np.sin(2 * np.pi * 3.95e6 * t + 1.0)
        for line in range(LINES - 1):
            s = line * outlinelen + blank_start
            e = (line + 1) * outlinelen + porch_end
            sig[s:e] = junk[s:e]

        out = resynthesize_secam_blanking_output(
            sig.copy(), true_rate, LINES, outlinelen, blank_start, porch_end,
            16, False, rest_amplitude,
        )

        analytic = sps.hilbert(out)
        f_inst = np.diff(np.unwrap(np.angle(analytic))) * true_rate / (2 * np.pi)
        env = np.abs(analytic)
        porch_meas_start = int(6.6e-6 * true_rate)
        porch_odd, porch_even, amp_err, seam_click = [], [], [], []
        for line in range(30, LINES - 30):
            rest = FOR if line % 2 else FOB
            s = line * outlinelen + porch_meas_start
            e = line * outlinelen + porch_end - 10
            (porch_odd if line % 2 else porch_even).append(np.median(f_inst[s:e]))
            # porch amplitude must sit on the bell curve at the rest carrier
            amp_err.append(np.median(env[s:e]) / (rest_amplitude * secam_bell_gain(rest)) - 1)
            # no click at the phase-closed handover into active video: the
            # instantaneous frequency just after porch_end must be the
            # carrier, not a phase-step spike
            h = line * outlinelen + porch_end
            seam_click.append(np.max(np.abs(f_inst[h - 2 : h + 6] - rest)))
        np.testing.assert_allclose(np.median(porch_odd), FOR, atol=1000)
        np.testing.assert_allclose(np.median(porch_even), FOB, atol=1000)
        assert np.max(np.abs(np.array(porch_odd) - FOR)) < 5000
        assert np.max(np.abs(np.array(porch_even) - FOB)) < 5000
        assert np.max(np.abs(amp_err)) < 0.1
        assert np.median(seam_click) < 30e3

    def test_measured_chroma_shift_roundtrip(self):
        from vhsdecode.chroma import measure_secam_chroma_shift, shift_secam_chroma

        sys_params, _ = _get_m1_params()
        outlinelen = sys_params["outlinelen"]
        rng = np.random.default_rng(7)
        porch_end = 180
        blank_start = outlinelen - 15
        n = LINES * outlinelen
        # deviation-like reference: band-limited noise + per-line steps
        ref = np.convolve(rng.normal(0, 30e3, n), np.ones(9) / 9, "same")
        for line in range(LINES):
            a = line * outlinelen + 400
            ref[a : a + 300] += 120e3 * (1 if line % 2 else -1)
        true_lag = 17.4
        x = np.interp(np.arange(n) - true_lag, np.arange(n), ref)
        # blanking made deliberately different (the two passes differ there)
        for line in range(LINES - 1):
            a = line * outlinelen + blank_start
            b = (line + 1) * outlinelen + porch_end
            x[a:b] = rng.normal(0, 80e3, b - a)
        meas = measure_secam_chroma_shift(
            ref, x, LINES, outlinelen, porch_end, blank_start, 16
        )
        assert meas is not None
        lag, corr = meas
        assert corr > 0.6
        np.testing.assert_allclose(lag, true_lag, atol=0.3)
        # applying the shift must re-align it
        y = shift_secam_chroma(x, lag)
        meas2 = measure_secam_chroma_shift(
            ref, y, LINES, outlinelen, porch_end, blank_start, 16
        )
        assert meas2 is not None
        assert abs(meas2[0]) < 0.3

    def test_apply_bells_false_ignores_env_knobs(self, monkeypatch):
        sys_params, rf_params = _get_m1_params()
        afc = _make_m1_afc(sys_params, rf_params)
        outlinelen = sys_params["outlinelen"]
        true_rate = afc.true_samp_rate
        sig = _make_m1_under_signal(outlinelen, true_rate, 100e3)
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE", "0")
        monkeypatch.setenv("CHD_AB_ANTIBELL_NETWORK", "0")
        base, base_freq = upconvert_secam_method1(
            sig, true_rate, afc.get_secam_under_bandpass(),
            afc.carrier_mult, 5000.0,
        )
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE", "1.0")
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE_MINPHASE", "1")
        monkeypatch.setenv("CHD_AB_ANTIBELL_NETWORK", "1")
        with_bells, _ = upconvert_secam_method1(
            sig, true_rate, afc.get_secam_under_bandpass(),
            afc.carrier_mult, 5000.0,
        )
        without, without_freq = upconvert_secam_method1(
            sig, true_rate, afc.get_secam_under_bandpass(),
            afc.carrier_mult, 5000.0, apply_bells=False,
        )
        assert not np.allclose(with_bells, base)
        np.testing.assert_allclose(without, base)
        np.testing.assert_allclose(without_freq, base_freq)

    def test_yc_registration_delay_derivation(self, monkeypatch):
        from vhsdecode.chroma import secam_yc_registration_delay_us

        sys_params, rf_params = _get_m1_params()
        afc = _make_m1_afc(sys_params, rf_params)

        class FakeRF:
            chroma_afc = afc

        for var in ("CHD_AB_UNDER_CLOCHE", "CHD_AB_UNDER_CLOCHE_MINPHASE"):
            monkeypatch.delenv(var, raising=False)

        def val():
            rf = FakeRF()
            return secam_yc_registration_delay_us(rf)

        # defaults (min-phase cloche, exp 1.0): the visually validated ~0.9 us
        nominal = val()
        assert 0.7 < nominal < 1.1
        # no cloche / zero-phase cloche: no dispersion, no delay
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE", "0")
        assert val() == 0.0
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE", "1.0")
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE_MINPHASE", "0")
        assert val() == 0.0
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE_MINPHASE", "1")
        assert val() == nominal
        # shallower cloche has less dispersion -> smaller delay
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE", "0.5")
        assert 0.0 < val() < nominal
        # cached per rf object
        rf = FakeRF()
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE", "1.0")
        a = secam_yc_registration_delay_us(rf)
        monkeypatch.setenv("CHD_AB_UNDER_CLOCHE", "0.5")
        assert secam_yc_registration_delay_us(rf) == a

    def test_alternation_fit_rejects_nonalternating(self):
        from vhsdecode.chroma import (
            fit_secam_line_alternation,
            SECAM_IDENT_MIN_CONFIDENCE,
            SecamParityFlywheel,
        )

        sys_params, _ = _get_m1_params()
        outlinelen = sys_params["outlinelen"]

        # Random line identities (e.g. noise with the colour killer off) must
        # not fabricate a reference: the fit comes back with low confidence
        # and an unlocked flywheel must not resolve a parity from it.
        rng = np.random.default_rng(42)
        inst_freq = rng.uniform(3.9e6, 4.756e6, LINES * outlinelen)
        fit = fit_secam_line_alternation(
            inst_freq, LINES, outlinelen, 16, int(10.3e-6 * 17734475.0)
        )
        assert fit is not None
        assert fit[1] < SECAM_IDENT_MIN_CONFIDENCE

        flywheel = SecamParityFlywheel()
        parity, source = flywheel.resolve(0, fit)
        assert parity is None
        assert source == "unlocked"

    def test_parity_flywheel_predicts_and_resets(self):
        from vhsdecode.chroma import SecamParityFlywheel

        # dr_on_even walks base ^ (((n + 1) >> 1) & 1) across consecutive
        # fields (the 312.5-line field offset; TFFT observed on all fixture
        # tapes).
        pattern = lambda n, base: bool(base ^ (((n + 1) >> 1) & 1))  # noqa: E731

        flywheel = SecamParityFlywheel()
        # Confident fields teach the cycle...
        for n in range(4):
            parity, source = flywheel.resolve(n * 1000, (pattern(n, True), 1.0))
            assert source == "measured"
            assert parity == pattern(n, True)
        # ...then unfittable fields (near-neutral content) inherit it.
        for n in range(4, 12):
            parity, source = flywheel.resolve(n * 1000, (True, 0.55))
            assert source == "flywheel"
            assert parity == pattern(n, True)
        # Same readloc = same field reprocessed: the index must not advance.
        parity_again, _ = flywheel.resolve(11 * 1000, (True, 0.55))
        assert parity_again == parity

        # A confident contradiction (e.g. a dropped field shifted the cycle
        # phase) resets the lock; predictions stop until it re-locks.
        parity, source = flywheel.resolve(12000, (not pattern(12, True), 0.95))
        assert source == "measured"
        parity, source = flywheel.resolve(13000, (True, 0.55))
        assert parity is None and source == "unlocked"

    def test_field_ident_bottles_fit(self):
        from vhsdecode.chroma import (
            fit_secam_field_ident,
            SECAM_BOTTLE_MIN_CONFIDENCE,
        )

        sys_params, _ = _get_m1_params()
        outlinelen = sys_params["outlinelen"]
        porch_end = int(10.3e-6 * 17734475.0)
        rng = np.random.default_rng(7)

        def make(bottles, dr_on_even=True, deviated=True):
            # Picture rows: low-saturation content around the block centre
            # at nominal amplitude; vertical interval: carrier-free noise.
            freq = rng.uniform(4.2e6, 4.45e6, (LINES, outlinelen))
            env = np.full((LINES, outlinelen), 1.0)
            freq[:16] = rng.uniform(3.9e6, 4.756e6, (16, outlinelen))
            env[:16] = 0.03
            if bottles:
                # BT.470 field identification: lines 7-15 / 320-328, D'R
                # rows held at 4.756 MHz, D'B rows at 3.900 MHz, at a
                # higher amplitude than the picture (the tapes measure
                # ~1.5-1.9x).
                for row in range(7, 15):
                    is_dr = (row % 2 == 0) == dr_on_even
                    if deviated:
                        freq[row] = 4.756e6 if is_dr else 3.9e6
                    else:
                        freq[row] = 4.33e6
                    env[row] = 1.7
            return freq.ravel(), env.ravel()

        for parity in (True, False):
            fit = fit_secam_field_ident(
                *make(True, parity), LINES, outlinelen, 16, porch_end
            )
            assert fit is not None
            assert fit[0] == parity
            assert fit[1] >= SECAM_BOTTLE_MIN_CONFIDENCE
        # No bottles (carrier-free vertical interval): nothing to fit from,
        # even though the noise frequencies there are wildly deviated.
        assert (
            fit_secam_field_ident(*make(False), LINES, outlinelen, 16, porch_end)
            is None
        )
        # Full-amplitude but undeviated vertical-interval carrier (e.g. a
        # regenerated rest carrier) is not a field identification signal.
        assert (
            fit_secam_field_ident(
                *make(True, deviated=False), LINES, outlinelen, 16, porch_end
            )
            is None
        )

    def test_parity_flywheel_prefers_field_ident(self):
        from vhsdecode.chroma import SecamParityFlywheel

        pattern = lambda n, base: bool(base ^ (((n + 1) >> 1) & 1))  # noqa: E731
        flywheel = SecamParityFlywheel()

        # Unfittable pictures with bottles: the bottles decide and teach.
        for n in range(4):
            parity, source = flywheel.resolve(
                n * 1000, (not pattern(n, True), 0.6), (pattern(n, True), 1.0)
            )
            assert source == "bottles"
            assert parity == pattern(n, True)
        # Neither available: the flywheel carries the bottle-taught cycle.
        parity, source = flywheel.resolve(4000, (True, 0.55), None)
        assert source == "flywheel"
        assert parity == pattern(4, True)
        # Bottles outrank a confident but contradicting line fit...
        parity, source = flywheel.resolve(
            5000, (not pattern(5, True), 0.95), (pattern(5, True), 1.0)
        )
        assert source == "bottles"
        assert parity == pattern(5, True)
        # ...and a low-confidence bottle fit defers to the line fit.
        parity, source = flywheel.resolve(
            6000, (pattern(6, True), 0.9), (not pattern(6, True), 0.6)
        )
        assert source == "measured"
        assert parity == pattern(6, True)

    def test_porch_pair_measurable_with_method1_gates(self):
        sys_params, rf_params = _get_m1_params()
        afc = _make_m1_afc(sys_params, rf_params)
        outlinelen = sys_params["outlinelen"]
        true_rate = afc.true_samp_rate

        sig = _make_m1_under_signal(outlinelen, true_rate, 0.0)
        active_start_px = int(10.5e-6 * true_rate)
        window = (active_start_px - 65, active_start_px - 5)
        measured = measure_secam_under_carrier_offset(
            sig,
            LINES,
            outlinelen,
            window,
            true_rate,
            SECAM_M1_UNDER_PAIR_CENTER,
            SECAM_M1_SEPARATION_RANGE,
        )

        assert measured is not None
        np.testing.assert_allclose(measured, 0.0, atol=150)


class TestSECAMMethod1DecoderConstruction:
    def test_construct(self):
        decoder = process.VHSRFDecode(inputfreq=40, system="SECAM")

        # SECAM has no phase-locked burst, so burst-locked hsync must be off.
        assert decoder.options.disable_burst_hsync
        assert not decoder.do_cafc
        # Phase multiplication, not a heterodyne.
        assert decoder.chroma_afc.conversion_lo is None
        assert decoder.chroma_afc.carrier_mult == 4
        assert "FSecamUnder" in decoder.Filters
        # The recording-method sanity check starts fresh.
        assert decoder.secam_method_diag["fields"] == 0
        assert not decoder.secam_method_diag["done"]


class TestMESECAMDecoderConstruction:
    def test_construct(self):
        decoder = process.VHSRFDecode(inputfreq=40, system="MESECAM")

        # SECAM has no phase-locked burst, so burst-locked hsync must be off.
        assert decoder.options.disable_burst_hsync
        # cafc peak measurement is meaningless on the two-carrier SECAM signal.
        assert not decoder.do_cafc
        assert decoder.chroma_afc.conversion_lo == CONVERSION_LO
        # No trim seed given, so the servo average starts empty and no trim
        # is applied until enough fields have been measured.
        assert not decoder.secam_servo_avg.has_values()

    def test_lo_trim_seed(self):
        decoder = process.VHSRFDecode(
            inputfreq=40,
            system="MESECAM",
            rf_options={"secam_lo_trim": 2000.0},
        )

        # Seeded (e.g. by the two-pass calibration) so the trim applies from
        # the first field.
        assert decoder.secam_servo_avg.has_values()
        np.testing.assert_allclose(decoder.secam_servo_avg.pull(), 2000.0)
