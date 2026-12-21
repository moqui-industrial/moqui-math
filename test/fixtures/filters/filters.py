"""Digital filters by scipy 1.18.1, for crates/math-engines/tests/filters.rs. A filter is compared by its response, which does not see
how its sections are ordered, and by what it gives of a signal.
Run: podman run --rm --network=none -v "$PWD:/w:ro" localhost/sci-oracle python -I /w/filters.py > filters.json"""
import json
import numpy as np
from scipy import signal

rng = np.random.default_rng(3)
RATE = 200.0
t = np.arange(120) / RATE
x = np.round(np.sin(2 * np.pi * 4 * t) + 0.5 * np.sin(2 * np.pi * 45 * t) + 0.3 + rng.normal(0, 0.1, 120), 6)
at = np.array([0.0, 0.5, 3, 7.5, 10, 12, 20, 33, 60, 95, 100])
out = {"rate": RATE, "x": x.tolist(), "at": at.tolist(), "iir": [], "fir": []}


def pairs(h):
    return [[float(v.real), float(v.imag)] for v in h]


for kind, edges in [("lowpass", [10]), ("highpass", [10]), ("bandpass", [7, 21]), ("bandstop", [7, 21]), ("lowpass", [0.05]), ("bandpass", [1, 90])]:
    for order in [1, 2, 3, 4, 7]:
        for family in ["butter", "cheby1"]:
            w = edges[0] if len(edges) == 1 else edges
            if family == "butter":
                sos = signal.butter(order, w, kind, fs=RATE, output="sos")
            else:
                sos = signal.cheby1(order, 0.8, w, kind, fs=RATE, output="sos")
            _, h = signal.freqz_sos(sos, at, fs=RATE)
            out["iir"].append(dict(family=family, order=order, kind=kind, edges=edges, sections=len(sos), response=pairs(h),
                                   once=signal.sosfilt(sos, x).tolist(), twice=signal.sosfiltfilt(sos, x).tolist()))
for kind, edges in [("lowpass", [20]), ("highpass", [20]), ("bandpass", [15, 40]), ("bandstop", [15, 40])]:
    for taps in [11, 25]:
        for window in ["hamming", "hann", "blackman", "boxcar"]:
            w = edges[0] if len(edges) == 1 else edges
            h = signal.firwin(taps, w, window=window, pass_zero=kind, fs=RATE)
            _, r = signal.freqz(h, 1, at, fs=RATE)
            out["fir"].append(dict(taps=taps, window=window, kind=kind, edges=edges, h=h.tolist(), response=pairs(r),
                                   once=signal.lfilter(h, 1, x).tolist(), twice=signal.filtfilt(h, 1, x).tolist()))
h = signal.firwin(24, 20, fs=RATE)
out["fir"].append(dict(taps=24, window="hamming", kind="lowpass", edges=[20], h=h.tolist(),
                       response=pairs(signal.freqz(h, 1, at, fs=RATE)[1]), once=signal.lfilter(h, 1, x).tolist(),
                       twice=signal.filtfilt(h, 1, x).tolist()))
print(json.dumps(out))
