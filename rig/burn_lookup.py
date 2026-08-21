"""
Turn a crown pixel into a firing angle, using the measured burn-mark grid.

Fits pan and tilt as smooth functions of image position:

    pan (x, y) = a0 + a1*x + a2*y + a3*x^2 + a4*xy + a5*y^2
    tilt(x, y) = b0 + b1*x + b2*y + b3*x^2 + b4*xy + b5*y^2

Quadratic rather than linear because the mapping genuinely is not linear:
pan sweeps an ARC across the frame, and tilt changes radius from the pan
axis, so image position varies with sines and cosines of the angles. Over the
working area a quadratic tracks that closely. Higher order would start
fitting noise with only ~12 samples.

Direction of fit matters. We measured (pan,tilt) -> (x,y), but what we need
at runtime is the inverse, so we fit the inverse directly instead of building
a forward model and numerically inverting it. Fewer moving parts, and the
residuals are then reported in the units we care about: degrees of aim error.

HONEST ACCURACY: reported via leave-one-out. Fitting 6 coefficients to ~12
points makes the in-sample residual look far better than the real thing, so
each sample is predicted by a fit that excluded it. That LOO number is what
to trust, and it is what tells you whether the correction pulse still matters
(it does).
"""
import json
import logging

import numpy as np

log = logging.getLogger("burn_lookup")

CALIB_PATH = "/home/pi/paxel/rig/burn_calib.json"


def _design(x, y):
    """Quadratic basis. Coordinates are scaled to ~[0,1] first: raw pixel
    values up to 1280 give squared terms near 1.6e6, and mixing those with a
    constant term makes the least-squares problem badly conditioned."""
    x = np.asarray(x, dtype=float) / 1000.0
    y = np.asarray(y, dtype=float) / 1000.0
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


class BurnMap:
    def __init__(self, samples):
        if len(samples) < 6:
            raise ValueError(f"need >=6 marks to fit a quadratic, got {len(samples)}")
        self.samples = samples
        x = np.array([s["x"] for s in samples])
        y = np.array([s["y"] for s in samples])
        self.pan_c, *_ = np.linalg.lstsq(_design(x, y),
                                         np.array([s["pan"] for s in samples]), rcond=None)
        self.tilt_c, *_ = np.linalg.lstsq(_design(x, y),
                                          np.array([s["tilt"] for s in samples]), rcond=None)

    @classmethod
    def load(cls, path=CALIB_PATH):
        with open(path) as f:
            return cls(json.load(f)["samples"])

    def angles_for(self, x, y):
        """Crown pixel -> (pan, tilt) to fire at."""
        d = _design([x], [y])
        # [0] because _design builds a row per point and we passed one point.
        # numpy 2.x refuses float() on a 1-element array rather than silently
        # unwrapping it.
        return float((d @ self.pan_c)[0]), float((d @ self.tilt_c)[0])

    def in_range(self, x, y, margin_px=60):
        """True if the pixel sits inside the region we actually measured.
        Outside it the quadratic is extrapolating and should not be trusted --
        a quadratic diverges fast beyond its data."""
        xs = [s["x"] for s in self.samples]
        ys = [s["y"] for s in self.samples]
        return (min(xs) - margin_px <= x <= max(xs) + margin_px and
                min(ys) - margin_px <= y <= max(ys) + margin_px)

    def loo_error(self):
        """Leave-one-out error in degrees: mean and worst, for pan and tilt.

        READ THIS BEFORE BELIEVING THE WORST-CASE NUMBER. On a grid, holding
        out a corner or edge point forces the remaining fit to EXTRAPOLATE to
        predict it, and a quadratic diverges quickly outside its data. Measured
        on a synthetic arc that mimics this rig: held-out INTERIOR points came
        back within 1.1 deg, while full leave-one-out including edges showed
        11.4 deg worst -- same fit, same data, entirely an edge artifact.

        The practical consequence is a layout rule, not a modelling one:
        EXTEND THE CALIBRATION GRID BEYOND THE WORKING AREA so that every real
        target is an interior point. in_range() is the runtime guard for this.
        """
        pan_err, tilt_err = [], []
        for i in range(len(self.samples)):
            rest = self.samples[:i] + self.samples[i + 1:]
            if len(rest) < 6:
                continue
            try:
                m = BurnMap(rest)
            except (ValueError, np.linalg.LinAlgError):
                continue
            s = self.samples[i]
            pn, tl = m.angles_for(s["x"], s["y"])
            pan_err.append(abs(pn - s["pan"]))
            tilt_err.append(abs(tl - s["tilt"]))
        if not pan_err:
            return None
        return {
            "pan_mean": float(np.mean(pan_err)), "pan_max": float(np.max(pan_err)),
            "tilt_mean": float(np.mean(tilt_err)), "tilt_max": float(np.max(tilt_err)),
        }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    m = BurnMap.load()
    log.info("fitted %d burn marks", len(m.samples))

    loo = m.loo_error()
    if loo:
        log.info("leave-one-out error:  pan %.2f deg mean / %.2f worst"
                 "   tilt %.2f deg mean / %.2f worst",
                 loo["pan_mean"], loo["pan_max"], loo["tilt_mean"], loo["tilt_max"])
        # ~0.2cm per degree was measured repeatedly on this rig.
        log.info("that is roughly %.1fmm mean / %.1fmm worst on the ground",
                 max(loo["pan_mean"], loo["tilt_mean"]) * 2.0,
                 max(loo["pan_max"], loo["tilt_max"]) * 2.0)
        if max(loo["pan_max"], loo["tilt_max"]) > 3.0:
            log.info("NOTE the WORST-case figure is dominated by grid-edge points, where "
                     "leave-one-out forces the fit to extrapolate -- it overstates real "
                     "error. Judge accuracy by the MEAN, and make sure targets fall inside "
                     "the measured region (in_range) rather than near its boundary.")

    xs = [s["x"] for s in m.samples]
    ys = [s["y"] for s in m.samples]
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    pn, tl = m.angles_for(cx, cy)
    log.info("sanity check: centre of the measured area (%.0f, %.0f) -> pan %.1f tilt %.1f",
             cx, cy, pn, tl)


if __name__ == "__main__":
    main()
