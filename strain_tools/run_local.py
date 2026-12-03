#!/usr/bin/env python3
# ============================================================================
#  BEAD VOLUME -> STRAIN  |  runner
#
#  Point it at a folder of side-view bead images.  It measures every image,
#  cross-checks four volume estimators against each other, quarantines the
#  frames they disagree on, and writes the table and the plots into
#
#      <folder>/analysis/
#
#  so the results live beside the data they came from.
#
#      python run_local.py /path/to/set --roi 800,2800,600,2000 --interval 30
#      python run_local.py /path/to/parent --each          # every subfolder
#
#  Nothing in here is specific to one set of images.  Every setting is a flag,
#  and whatever was used is written to analysis/settings.json beside the
#  results so a run can always be reproduced.
# ============================================================================
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")                 # headless: never pops a window, always saves
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bead_pipeline as bp

# --- palette -----------------------------------------------------------------
# Validated categorical slots, assigned in fixed order and never cycled, plus
# the reserved status colours for the verdict tiers.  A tier is never carried
# by colour alone: every tier also has its own marker and is named in the text.
SERIES = {"V_disk": "#2a78d6", "V_trunc": "#eb6834",
          "V_base": "#1baf7a", "V_extrap": "#eda100"}
STATUS = {"CERTIFIED": "#0ca30c", "LIKELY": "#fab219",
          "SINGLE": "#ec835a", "CONFLICT": "#ec835a", "REJECT": "#d03b3b"}
MARKER = {"CERTIFIED": "o", "LIKELY": "s", "SINGLE": "^", "CONFLICT": "X", "REJECT": "v"}
SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": "#d8d7d2", "grid.color": "#e8e7e2",
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 12, "figure.dpi": 110,
})


def save_fig(fig, out):
    """Render to a temp file on the local disk, then copy the finished file
    into place.

    matplotlib writes a PNG to its destination in many small writes.  Onto a
    removable drive that is many chances to fail, and one did: a run died with
    OSError 22 on the fifth of seven figures, in a folder where the previous
    four had just saved.  Rendering locally and copying one complete file is a
    single sequential write, and it also makes a half-written figure on the
    drive impossible.  Falls back to writing straight to `out` if no temp file
    can be made at all.
    """
    import shutil
    import tempfile
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(suffix=".png")
        os.close(fd)
    except Exception:
        fig.savefig(out, bbox_inches="tight")
        return
    try:
        fig.savefig(tmp, bbox_inches="tight")
        shutil.copyfile(tmp, out)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def time_axis(df, info):
    """x values and their label: seconds, minutes or hours, whichever reads best.

    Returns (values, label, is_time).  A 77-frame run at one frame a minute is
    4560 s, which nobody reads as "an hour and a quarter".  Only a run timed by
    --interval is converted: with --time-regex the number came out of the file
    name and its unit is whatever you named it, so it is left exactly as read.
    """
    t = df["t_s"].to_numpy(float)
    cfg = info["cfg"]
    if cfg.get("TIME_REGEX"):
        return t, "time (from file name)", True
    if not cfg.get("INTERVAL_S"):
        return t, "image number", False
    span = float(np.nanmax(t) - np.nanmin(t)) if len(t) else 0.0
    if span >= 7200:
        return t / 3600.0, "time (h)", True
    if span >= 180:
        return t / 60.0, "time (min)", True
    return t, "time (s)", True


def place_end_labels(ax, items, pad_frac=0.052):
    """Direct-label each series at its right-hand end, pushed apart so they stay
    readable where the series converge -- which, for four estimators of the same
    volume, is most of the run.  A leader line keeps a nudged label tied to the
    point it belongs to."""
    if not items:
        return
    y0, y1 = ax.get_ylim()
    span = (y1 - y0) or 1.0
    items = sorted(items, key=lambda it: it[1])          # bottom to top
    placed = []
    for x, y, text, colour in items:
        yy = y
        if placed and yy - placed[-1] < pad_frac * span:
            yy = placed[-1] + pad_frac * span
        placed.append(yy)
        ax.annotate("\u2014", xy=(x, yy), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=11, color=colour, fontweight="bold",
                    annotation_clip=False)
        ax.annotate(text, xy=(x, yy), xytext=(20, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK, annotation_clip=False)
        if abs(yy - y) > 0.004 * span:                   # nudged: show where it belongs
            ax.plot([x, x], [y, yy], lw=0.8, color=colour, alpha=0.55, zorder=1)


def legend_below(ax, ncol=4):
    """Legend under the x axis label, where it can never cover a point.
    save_fig crops with bbox_inches="tight", so it stays in the picture."""
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=9, ncol=ncol, loc="upper left",
                  bbox_to_anchor=(0.0, -0.16))


def tidy(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, loc="left", pad=10, color=INK)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", lw=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def add_image_number_axis(ax, df, t=None):
    """A second x axis across the top showing the image number.

    The same data on both axes -- time below, frame index above -- so a point
    can be read either way.  (Not a second y scale: those are never allowed.)
    """
    t = df["t_s"].to_numpy(float) if t is None else np.asarray(t, float)
    i = df["index"].to_numpy(float)
    if len(t) < 2 or np.ptp(t) == 0:
        return
    # t and i are related by a straight line whenever the interval is constant,
    # which is the only case where a second axis is honest.
    a, b = np.polyfit(t, i, 1)
    sec = ax.secondary_xaxis("top", functions=(lambda x: a * x + b,
                                               lambda y: (y - b) / a))
    sec.set_xlabel("image number", color=INK2)
    sec.tick_params(colors=INK2)


# ------------------------------------------------------------------ plotting
def plot_vs_time(df, info, out, col, title, ylabel, headline="final  {v:+.2f}%",
                 colour=None, zero_line=True):
    """One measured quantity against time, every point wearing its verdict.

    Shared by the strain and the geometry plots so they read as one family and
    a quarantined frame is marked the same way everywhere.
    """
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    t, xl, is_time = time_axis(df, info)
    y = df[col].to_numpy(float)
    use = df["use"].to_numpy(bool)

    if zero_line:
        ax.axhline(0, lw=1, color="#c9c8c3", zorder=1)
    ax.plot(t[use], y[use], "-", lw=2, color=colour or SERIES["V_disk"], zorder=3,
            label=ylabel)

    # Each point wears its verdict: colour AND marker AND the legend naming it.
    for tier in ("CERTIFIED", "LIKELY", "SINGLE", "CONFLICT", "REJECT"):
        sel = (df["tier"] == tier).to_numpy()
        if not sel.any():
            continue
        ax.plot(t[sel], y[sel], MARKER[tier], ms=8, mfc=STATUS[tier],
                mec=SURFACE, mew=2, ls="none", zorder=4,
                label=f"{tier}  ({int(sel.sum())})")
    if (~use).any():
        ax.plot(t[~use], y[~use], "o", ms=14, mfc="none", mec=STATUS["REJECT"],
                mew=1.4, ls="none", zorder=5, label="quarantined (left out)")

    tidy(ax, title, xl, ylabel)
    if is_time:
        add_image_number_axis(ax, df, t)
    if headline:
        fin = y[use][-1] if use.any() and np.isfinite(y[use]).any() else np.nan
        # in the title row, not on the plot: inside the axes the points of a
        # rising curve run straight through it (mat_height.png, 88% f-sets)
        ax.set_title(headline.format(v=fin), loc="right", pad=10, fontsize=13,
                     fontweight="bold", color=INK)
    legend_below(ax, ncol=4)
    fig.tight_layout()
    save_fig(fig, out)
    plt.close(fig)


TRACK_PANELS = 50        # at most this many frames on a contact sheet
TRACK_COLS = 5
TRACK_INSET = (0.30, 0.46)   # magnifier size, as a fraction of the panel (w, h)


def plot_track_sheets(df, info, outdir):
    """Two contact sheets, height_track.png and radius_track.png: one panel per
    sampled frame showing the cropped picture (the box drawn for the run).

    At true scale a run's change is small against the crop (~75 px of 900 for
    the height), so each panel also shows
      - the first frame's outline (cyan dashed) and this frame's (red), with
        the band the bead has lost since the first frame filled yellow;
      - a magnifier in the top corner(s) on the tracked point: the top of the
        bead (height), or the left and right edge at the widest row (radius),
        with the first frame's position (cyan) and this frame's (red +).
    Panel title: time, value, change since the first frame, confidence.
    """
    need = {"Y_apex_full", "x_apex_full", "x_left_widest_full", "x_right_widest_full",
            "Y_widest_full", "h_um", "a_um", "path", "baseline_y"}
    u = df[df["use"]] if df["use"].any() else df
    if not need <= set(u.columns) or len(u) < 2:
        return
    n = len(u)
    step = max(1, int(np.ceil(n / TRACK_PANELS)))
    pick = list(range(0, n, step))
    if pick[-1] != n - 1:
        pick.append(n - 1)
    cfg = info["cfg"]
    timed = bool(cfg.get("INTERVAL_S") or cfg.get("TIME_REGEX"))
    deciders = list(info.get("deciders", []))
    f0 = u.iloc[0]
    um = "um" if cfg.get("SCALE_PX_PER_UM") else "px"
    cyan, yel, red = "#22d3ee", "#facc15", "#ef4444"

    def outline(row):
        """Grey crop and the bead's silhouette above the floor, crop coords."""
        m = bp.measure_one((row["path"], cfg, True))
        if not m.get("ok"):
            return None
        x0_, x1_, y0_, y1_ = m["roi"]
        mask = m["mask"] > 0
        cut = int(round(float(row["baseline_y"]) - y0_)) + 1
        if 0 <= cut < mask.shape[0]:
            mask[cut:] = False
        return m["img"], mask, (x0_, x1_, y0_, y1_)

    first = outline(f0)
    if first is None:
        return
    _, mask0, (x0, x1, y0, y1) = first
    cw, ch = x1 - x0, y1 - y0
    X, Y = np.arange(x0, x0 + mask0.shape[1]), np.arange(y0, y0 + mask0.shape[0])

    # magnifier windows, fixed for the whole sheet so every panel is to scale
    iw, ih = TRACK_INSET
    ratio = (iw * cw) / (ih * ch)            # data w/h that fills the inset box
    ya = u["Y_apex_full"].to_numpy(float)
    hh = max(120.0, 2.6 * np.ptp(ya) + 60)
    hwin = (float(f0["x_apex_full"]) - hh * ratio / 2, float(ya.min()) - 0.25 * hh, hh * ratio, hh)
    yw = u["Y_widest_full"].to_numpy(float)
    mv = max(float(np.nanmax(np.abs(u["x_left_widest_full"] - f0["x_left_widest_full"]))),
             float(np.nanmax(np.abs(u["x_right_widest_full"] - f0["x_right_widest_full"]))))
    rw = max(100.0, 3.0 * mv + 60, (np.ptp(yw) + 60) * ratio)
    rh = rw / ratio
    rcy = float(np.median(yw))
    ry = float(np.clip(rcy - rh / 2, y0, max(y0, y1 - rh)))     # stay inside the crop
    lwin = (float(f0["x_left_widest_full"]) - 0.4 * rw, ry, rw, rh)
    rwin = (float(f0["x_right_widest_full"]) - 0.6 * rw, ry, rw, rh)
    hwin = (hwin[0], float(np.clip(hwin[1], y0, max(y0, y1 - hwin[3]))), hwin[2], hwin[3])

    nrow = int(np.ceil(len(pick) / TRACK_COLS))
    pw = 3.0
    size = (TRACK_COLS * pw, nrow * (pw * ch / cw + 0.35) + 0.3)
    fh, ah = plt.subplots(nrow, TRACK_COLS, figsize=size, squeeze=False)
    fr, ar = plt.subplots(nrow, TRACK_COLS, figsize=size, squeeze=False)
    for ax in list(ah.flat) + list(ar.flat):
        ax.axis("off")

    stride = max(1, int(np.ceil(cw / 500)))   # main panels at screen size: 50 full-res
                                              # layers per sheet run out of memory

    def draw(ax, img, mask, lw=1.0, win=None):
        """Crop, lost band and both outlines; `win` = (x, y, w, h) draws only
        that window at full resolution (the magnifier), else the whole crop
        at screen size."""
        if win is None:
            sl = (slice(None, None, stride), slice(None, None, stride))
            ext = (x0, x1, y1, y0)
            xs, ys = X[::stride], Y[::stride]
        else:
            wx, wy, ww, wh = win
            c0, c1 = max(0, int(wx - x0) - 2), min(cw, int(wx + ww - x0) + 2)
            r0, r1 = max(0, int(wy - y0) - 2), min(ch, int(wy + wh - y0) + 2)
            if c1 <= c0 or r1 <= r0:
                return
            sl = (slice(r0, r1), slice(c0, c1))
            ext = (x0 + c0, x0 + c1, y0 + r1, y0 + r0)
            xs, ys = X[c0:c1], Y[r0:r1]
        m0, m1 = mask0[sl], mask[sl]
        ax.imshow(img[sl], cmap="gray", vmin=0, vmax=255, extent=ext)
        lost = m0 & ~m1
        if lost.any():
            over = np.zeros(m1.shape + (4,), np.uint8)
            over[lost] = (250, 204, 21, 190)
            ax.imshow(over, extent=ext, interpolation="nearest")
        if m0.any() and not m0.all():
            ax.contour(xs, ys, m0, levels=[0.5], colors=[cyan], linewidths=lw, linestyles="--")
        if m1.any() and not m1.all():
            ax.contour(xs, ys, m1, levels=[0.5], colors=[red], linewidths=lw)

    def magnifier(ax, img, mask, win, rect, points):
        ins = ax.inset_axes(rect)
        ins.set_facecolor("black")
        draw(ins, img, mask, lw=1.4, win=win)
        for (xr_, yr_, xn, yn) in points:
            ins.plot([xr_, xn], [yr_, yn], color=yel, lw=2.5, zorder=4)
            ins.plot(xn, yn, "+", color=red, ms=9, mew=1.8, zorder=5)
        wx, wy, ww, wh = win
        ins.set_xlim(wx, wx + ww)
        ins.set_ylim(wy + wh, wy)
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_edgecolor(yel)
            sp.set_linewidth(1.2)
        ax.add_patch(plt.Rectangle((wx, wy), ww, wh, fill=False, ec=yel, lw=0.8, ls=":"))

    for k, i in enumerate(pick):
        r = u.iloc[i]
        got = outline(r)
        if got is None:
            continue
        img, mask, _ = got
        conf = max((float(r.get(f"conf_{c}", np.nan)) for c in deciders), default=np.nan)
        tl = f"t={float(r['t_s']):.0f}s" if timed else f"#{int(r['index'])}"
        for ax in (ah.flat[k], ar.flat[k]):
            ax.axis("on")
            draw(ax, img, mask)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
            ax.tick_params(labelsize=6)
            ax.set_xticks([])

        # ---- height
        ax = ah.flat[k]
        ax.axhline(float(r["baseline_y"]), color="white", ls=":", lw=0.9)
        magnifier(ax, img, mask, hwin, (0.0, 1 - ih, iw, ih),
                  [(float(r["x_apex_full"]), float(f0["Y_apex_full"]),
                    float(r["x_apex_full"]), float(r["Y_apex_full"]))])
        d = float(r["h_um"]) - float(f0["h_um"])
        ax.set_title(f"{tl}   h {float(r['h_um']):,.0f} {um}   {d:+.1f}   cf {conf:.2f}",
                     fontsize=7.5)

        # ---- radius: left edge magnified top-left, right edge top-right
        ax = ar.flat[k]
        yy = float(r["Y_widest_full"])
        magnifier(ax, img, mask, lwin, (0.0, 1 - ih, iw, ih),
                  [(float(f0["x_left_widest_full"]), yy, float(r["x_left_widest_full"]), yy)])
        magnifier(ax, img, mask, rwin, (1 - iw, 1 - ih, iw, ih),
                  [(float(f0["x_right_widest_full"]), yy, float(r["x_right_widest_full"]), yy)])
        d = float(r["a_um"]) - float(f0["a_um"])
        ax.set_title(f"{tl}   r {float(r['a_um']):,.0f} {um}   {d:+.1f}   cf {conf:.2f}",
                     fontsize=7.5)

    common = ("cyan dashed = first frame's outline, red = this frame's, yellow = what the bead "
              "has lost; corner = magnified")
    fh.suptitle("bead height  |  " + common + " top of the bead (yellow bar = drop)",
                fontsize=9.5, color=INK)
    fr.suptitle("bead radius  |  " + common + " left / right edge at the widest row",
                fontsize=9.5, color=INK)
    for fig, name in ((fh, "height_track.png"), (fr, "radius_track.png")):
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        save_fig(fig, os.path.join(outdir, name))
        plt.close(fig)


def plot_shape_strain(df, info, out):
    """Height, footprint and the cube-root number on one axis, so it is obvious
    whether the bead is shrinking the same way in every direction.

    All three are percentages of the same reference frame, which is why they
    can share an axis -- and sharing it is the point: the gap between the top
    and bottom curves IS the anisotropy.
    """
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    t, xl, is_time = time_axis(df, info)
    use = df["use"].to_numpy(bool)
    series = [("height_strain_pct", "vertical", SERIES["V_disk"]),
              ("radial_strain_pct", "radial (base)", SERIES["V_extrap"]),
              ("linear_strain_pct", "isotropic equivalent", SERIES["V_base"])]
    ax.axhline(0, lw=1, color="#c9c8c3", zorder=1)
    ends = []
    for col, lab, c in series:
        if col not in df.columns:
            continue
        y = df[col].to_numpy(float)
        ax.plot(t[use], y[use], "-", lw=2.2, color=c, zorder=3, label=lab)
        ends.append((t[use][-1], y[use][-1], lab, c))
    tidy(ax, "Is the bead shrinking the same way in every direction?", xl, "strain (%)")
    if is_time:
        add_image_number_axis(ax, df, t)
    # room on the right for the direct labels, none on the left: padding there
    # just puts negative time on the axis
    span = (t.max() - t.min()) or 1.0
    ax.set_xlim(t.min() - 0.02 * span, t.max() + 0.26 * span)
    place_end_labels(ax, ends)

    if {"height_strain_pct", "radial_strain_pct"} <= set(df.columns) and use.any():
        ez = df["height_strain_pct"].to_numpy(float)[use][-1]
        er = df["radial_strain_pct"].to_numpy(float)[use][-1]
        if np.isfinite(ez) and np.isfinite(er) and abs(er) > 1e-9:
            note = (f"vertical {ez:+.1f}%  vs  radial {er:+.1f}%   =  {ez/er:.1f}x"
                    if ez / er > 1.25 else
                    f"vertical {ez:+.1f}%  vs  radial {er:+.1f}%   (near isotropic)")
            ax.set_title(note, loc="right", pad=10, fontsize=10, fontweight="bold",
                         color=INK)
    legend_below(ax, ncol=4)
    fig.tight_layout()
    save_fig(fig, out)
    plt.close(fig)


def method_strains(df):
    """Final volumetric strain (%) by each estimator, first to last USED frame --
    the same frames the reported strain is taken from."""
    u = df[df["use"]] if "use" in df.columns and df["use"].any() else df
    out = {}
    for k in SERIES:
        if k in u.columns and len(u) > 1:
            v0, v1 = float(u[k].iloc[0]), float(u[k].iloc[-1])
            out[k] = 100.0 * (v1 / v0 - 1.0) if v0 > 0 else np.nan
    return out


BOTH = ("V_disk", "V_extrap")


def method_table(df, info, scale, forced=False):
    """V_disk and V_extrap side by side, whichever of them decided: start and
    end volume (mm^3), strain, median confidence, and whether it voted.  Both
    are shown because a method can lose its vote on a technicality -- a bead
    whose bottom edge is tilted against the mat row reads as a narrowing base
    and costs V_disk its vote though its volume is sound."""
    u = df[df["use"]] if "use" in df.columns and df["use"].any() else df
    to_mm3 = 1.0 / scale ** 3 / 1e9 if scale else 1.0
    out = {}
    for k in BOTH:
        if k not in u.columns or len(u) < 2:
            continue
        v0, v1 = float(u[k].iloc[0]), float(u[k].iloc[-1])
        out[k] = dict(v0=v0 * to_mm3, v1=v1 * to_mm3,
                      strain=100.0 * (v1 / v0 - 1.0) if v0 > 0 else np.nan,
                      conf=float(info["med_conf"].get(k, np.nan)),
                      votes=k in info["deciders"],
                      trusted=k in info.get("trust", BOTH), forced=forced)
    return out


def method_lines(tab, indent="     "):
    L = []
    for k, r in tab.items():
        if r["votes"]:
            why = "<- used"
        elif r.get("forced"):
            why = "not voting (step 3 uses the time-lapse's method at both ends)"
        elif r["conf"] < bp.MIN_CONF:
            why = f"not voting (confidence {r['conf']:.2f} < {bp.MIN_CONF})"
        elif not r["trusted"]:
            why = "not voting (mat edge in front of the bead: counts only what shows above it)"
        else:
            why = "not voting"
        L.append(f"{indent}{k:<9s} {r['v0']:8.3f} -> {r['v1']:8.3f} mm^3   "
                 f"{r['strain']:+7.2f} %   conf {r['conf']:.2f}  {why}")
    return L


def plot_volumes(df, info, out):
    """The four estimators over the run, each labelled with its own final
    volumetric strain, and the reported (voting) result named in the title."""
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    t, xl, is_time = time_axis(df, info)
    unit = "mm3" if "V_disk_mm3" in df.columns else None
    strains = method_strains(df)
    deciders = info.get("deciders", [])
    ends = []
    for k, c in SERIES.items():
        col = f"{k}_mm3" if unit else k
        v = df[col].to_numpy(float)
        votes = k in deciders
        ax.plot(t, v, "-", lw=2.2 if votes else 1.4, color=c,
                alpha=1.0 if votes else 0.55,
                label=k + (" (votes)" if votes else ""))
        s = strains.get(k, np.nan)
        ends.append((t[-1], v[-1], f"{k}  {s:+.2f} %" if np.isfinite(s) else k, c))

    u = df[df["use"]] if "use" in df.columns and df["use"].any() else df
    rep = (f"reported {u['vol_strain_pct'].iloc[-1]:+.2f} %  ({' + '.join(deciders)})"
           if "vol_strain_pct" in u.columns and len(u) else "")
    tidy(ax, "Volume by method, final volumetric strain at right\n" + rep,
         xl, "volume (mm$^3$)" if unit else "volume (px$^3$)")
    if is_time:
        add_image_number_axis(ax, df, t)
    span = (t.max() - t.min()) or 1.0
    ax.set_xlim(t.min() - 0.02 * span, t.max() + 0.30 * span)
    # direct labels last, once the limits are final: the contrast WARN on two
    # of these four slots is relieved by a visible label, not by the legend
    place_end_labels(ax, ends)
    legend_below(ax, ncol=4)
    fig.tight_layout()
    save_fig(fig, out)
    plt.close(fig)


def plot_agreement(df, info, out):
    """How far apart the trusted estimators were, frame by frame -- the evidence
    behind each verdict."""
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    t, xl, is_time = time_axis(df, info)
    s = df["spread_pct"].to_numpy(float)
    ax.axhspan(0, 100 * bp.CERT_TOL, color=STATUS["CERTIFIED"], alpha=0.10, zorder=0)
    ax.axhspan(100 * bp.CERT_TOL, 100 * bp.LIKELY_TOL, color=STATUS["LIKELY"],
               alpha=0.12, zorder=0)
    ax.axhline(100 * bp.CERT_TOL, lw=1, ls="--", color=STATUS["CERTIFIED"])
    ax.axhline(100 * bp.LIKELY_TOL, lw=1, ls="--", color=STATUS["LIKELY"])
    ax.text(t[0], 100 * bp.CERT_TOL, " CERTIFIED below", va="top", fontsize=8, color=INK2)
    ax.text(t[0], 100 * bp.LIKELY_TOL, " LIKELY below", va="top", fontsize=8, color=INK2)
    for tier in ("CERTIFIED", "LIKELY", "SINGLE", "CONFLICT", "REJECT"):
        sel = (df["tier"] == tier).to_numpy()
        if not sel.any():
            continue
        ax.plot(t[sel], s[sel], MARKER[tier], ms=7, mfc=STATUS[tier], mec=SURFACE,
                mew=1.5, ls="none", label=f"{tier} ({int(sel.sum())})")
    tidy(ax, f"Disagreement between {' and '.join(info['deciders'])}", xl,
         "spread (% of volume)")
    ax.margins(y=0.18)
    # below the axes: inside, it lands on the band labels
    ax.legend(frameon=False, fontsize=9, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    save_fig(fig, out)
    plt.close(fig)


# -------------------------------------------------------------------- report
def drying_lines(u, cfg):
    """Summary lines answering: had the bead stopped losing water?"""
    if not cfg.get("INTERVAL_S") or cfg.get("TIME_REGEX"):
        return ["    drying            not judged -- needs --interval to know minutes"]
    try:
        v = 100.0 * u["V_consensus"].to_numpy(float) / float(u["V_consensus"].iloc[0])
        r = bp.drying_status(u["t_s"].to_numpy(float) / 60.0, v)
    except Exception as e:                       # never let this cost the summary
        return [f"    drying            not judged ({e})"]
    rule = (f"(rate over the last {r['window']:.0f} min under {r['rate']} %/min, "
            f"held {r['hold']:.0f} min)")
    st = r["state"]
    if st == "DRY":
        out = [f"    drying            DRY -- flat from {r['onset_min']:.0f} min, "
               f"held for {r['flat_for_min']:.0f} min",
               f"                      the strain above is the bead's final value"]
    elif st == "LEVELLING":
        need = r["hold"] - r["flat_for_min"]
        out = [f"    drying            LEVELLING OFF -- flat from {r['onset_min']:.0f} min, "
               f"but only for {r['flat_for_min']:.0f} min",
               f"                      about {need:.0f} more min would have confirmed it"]
    elif st == "DRYING":
        out = [f"    drying            STILL DRYING at the last frame "
               f"({r['rate_now']:+.3f} %/min)",
               f"                      slowest rate reached {r['min_rate']:.3f} %/min -- "
               f"the strain above is not final"]
    elif st == "RISING":
        out = [f"    drying            VOLUME RISING at the last frame "
               f"({r['rate_now']:+.3f} %/min)",
               f"                      a drying bead cannot gain volume, so the last frames "
               f"are mis-measured --",
               f"                      read volumes.png and the last images before trusting "
               f"the final value"]
    elif st == "NOISY":
        out = [f"    drying            NOT JUDGED -- frames too noisy: a local rate is only "
               f"known to +/-{r['rate_noise']:.3f} %/min",
               f"                      (check the crop and the brightness plot)"]
    else:
        return ["    drying            not judged -- too few frames"]
    return out + [f"                      {rule}"]


def mat_rise(df, scale):
    """How far the mat's edge rose over the run, from each frame's own read.

    The edge is read off the mat's colour on every frame (mat_edge_y, image
    rows, so a RISING mat has a falling Y).  Start and end are the median of
    the first and last five frames that read it, so one bad read cannot set
    either.  Adds mat_rise_px / mat_rise_um columns; None when nothing read.
    """
    if "mat_edge_y" not in df.columns:
        return None
    y = df["mat_edge_y"].to_numpy(float)
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return None
    yo = y[ok]
    k = min(5, len(yo))
    y0, y1 = float(np.median(yo[:k])), float(np.median(yo[-k:]))
    df["mat_rise_px"] = y0 - y
    if scale:
        df["mat_rise_um"] = (y0 - y) / scale
    rise = y0 - y1
    return dict(y_start=y0, y_end=y1, rise_px=rise,
                rise_um=rise / scale if scale else np.nan,
                max_rise_px=float(np.nanmax(y0 - yo)), n_read=int(ok.sum()))


def mat_rise_line(mr):
    if not mr:
        return "    mat height        not read (no blue mat edge in the crop)"
    return (f"    mat height        rises {mr['rise_px']:+.0f} px = {mr['rise_um']:+,.0f} um   "
            f"(edge Y {mr['y_start']:.0f} -> {mr['y_end']:.0f}; highest "
            f"{mr['max_rise_px']:+.0f} px)")


def write_report(df, info, outdir):
    cfg = info["cfg"]
    L = []
    L.append("=" * 72)
    L.append(" BEAD VOLUME -> SHRINKAGE STRAIN")
    L.append("=" * 72)
    L.append(f"  images            {info['n_ok']} of {info['n_input']} measured"
             + (f"  ({len(info['failures'])} failed)" if info["failures"] else ""))
    L.append(f"  scale             {cfg['SCALE_PX_PER_UM']} px/um"
             f"   (1 px = {1/cfg['SCALE_PX_PER_UM']:.4f} um)")
    L.append(f"  crop              {cfg['ROI'] or 'whole frame'}")
    if cfg.get("THRESH_OFFSET"):
        L.append(f"  threshold offset  {cfg['THRESH_OFFSET']:+d}   (added to the automatic level; "
                 f"negative takes in darker parts of the bead)")
    if info.get("baseline_moving"):
        a, b = info["baseline_range"]
        L.append(f"  mat row           Y = {a:.0f} -> {b:.0f}, "
                 + ("each photo its own" if "each photo" in info["baseline_source"]
                    else "moving") + "   "
                 f"(source: {info['baseline_source']}, confidence {info['baseline_conf']:.2f})")
    else:
        L.append(f"  mat row           Y = {info['baseline_y']:.0f}   "
                 f"(source: {info['baseline_source']}, confidence {info['baseline_conf']:.2f})")
    L.append(f"  decided by        {' + '.join(info['deciders'])}"
             + (f"   (of {' + '.join(info['trust'])})"
                if list(info['deciders']) != list(info['trust']) else ""))
    L.append("")

    tiers = df["tier"].value_counts()
    L.append("  median confidence")
    for k in bp.METHODS:
        mark = "  <- decides" if k in info["deciders"] else ""
        L.append(f"    {k:<10s} {info['med_conf'][k]:.2f}{mark}")
    L.append(f"    (a frame is called broken below {info['reject_below']:.2f})")
    L.append("")
    L.append("  verdicts")
    for t in ("CERTIFIED", "LIKELY", "SINGLE", "CONFLICT", "REJECT"):
        if t in tiers:
            L.append(f"    {t:<10s} {tiers[t]:4d}")
    L.append("")

    u = df[df["use"]]
    if not len(u):
        L.append("  NO USABLE FRAME -- every image was quarantined, so there is no result.")
        L.append("  Read the notes below: they say which check failed and what to change.")
    if len(u):
        scale = cfg["SCALE_PX_PER_UM"]
        v0, v1 = u["V_consensus"].iloc[0], u["V_consensus"].iloc[-1]
        f0, f1 = u["image"].iloc[0], u["image"].iloc[-1]
        L.append(f"  RESULT  ({f0} -> {f1}; {len(u)} of {len(df)} frames used)")
        L.append(f"    initial volume    {v0:.4e} px^3   =  {v0/scale**3/1e9:.4f} mm^3")
        L.append(f"    final volume      {v1:.4e} px^3   =  {v1/scale**3/1e9:.4f} mm^3")
        L.append(f"    VOLUMETRIC STRAIN {u['vol_strain_pct'].iloc[-1]:+.2f} %"
                 f"   (shrinkage {u['vol_shrinkage_pct'].iloc[-1]:+.2f} %)")
        ms = method_strains(df)
        if ms:
            L.append("      by method       " + "   ".join(
                f"{k} {v:+.2f}%" + ("*" if k in info["deciders"] else "")
                for k, v in ms.items()) + "   (* votes)")
        L.extend(method_lines(method_table(df, info, scale), indent="        "))
        L.append(f"    linear strain     {u['linear_strain_pct'].iloc[-1]:+.2f} %"
                 f"   (cube root of the volume ratio)")
        if {"height_strain_pct", "radial_strain_pct"} <= set(u.columns):
            ez = float(u["height_strain_pct"].iloc[-1])
            er = float(u["radial_strain_pct"].iloc[-1])
            L.append(f"      vertical        {ez:+.2f} %   "
                     f"height {u['h_um'].iloc[0]:,.0f} -> {u['h_um'].iloc[-1]:,.0f} um"
                     if "h_um" in u.columns else f"      vertical        {ez:+.2f} %")
            if "contact_angle_deg" in u.columns:
                L.append(f"      drop shape      h/a {u['aspect_h_over_a'].iloc[0]:.3f} "
                         f"-> {u['aspect_h_over_a'].iloc[-1]:.3f}, contact angle "
                         f"{u['contact_angle_deg'].iloc[0]:.0f} -> "
                         f"{u['contact_angle_deg'].iloc[-1]:.0f} deg")
            L.append(f"      radial          {er:+.2f} %   "
                     f"widest r {u['a_um'].iloc[0]:,.0f} -> {u['a_um'].iloc[-1]:,.0f} um"
                     if "a_um" in u.columns else f"      radial          {er:+.2f} %")
            if "radial_contact_pct" in u.columns:
                cp = u["radial_contact_pct"].dropna()
                if len(cp) > 1:
                    good = u.loc[cp.index]
                    L.append(f"      contact line    {cp.iloc[-1]:+.2f} %   "
                             f"over the {len(cp)} frame(s) with a measurable base "
                             f"({good['image'].iloc[0]} -> {good['image'].iloc[-1]})")
            if abs(er) > 1e-9 and ez / er > 1.25:
                L.append(f"      -> this bead shrinks {ez/er:.1f}x more vertically than it does")
                L.append( "         radially, so the linear strain above is a geometric mean")
                L.append( "         and not the strain in any direction the bead actually has.")
                L.append( "         A footprint held back while the height collapses means the")
                L.append( "         contact line is resisting, which puts the material in radial")
                L.append( "         tension as it dries. Read base_radius.png to see whether it")
                L.append( "         is fully pinned (flat) or receding slowly (sloping) -- those")
                L.append( "         are different mechanisms and this ratio alone cannot tell")
                L.append( "         them apart.")
        if len(info["deciders"]) > 1:
            L.append(f"    median spread     {u['spread_pct'].median():.2f} % between "
                     f"{' and '.join(info['deciders'])}")
        else:
            L.append(f"    median spread     none -- only {info['deciders'][0]} votes, so "
                     f"nothing cross-checks it")
        L.extend(drying_lines(u, cfg))
        L.append(mat_rise_line(info.get("mat_rise")))
        alt = info.get("mat_alt")
        if alt:
            L.append(f"    moving mat        read as: {alt['chosen']}  "
                     f"(V_extrap {alt['chosen_pct']:+.2f} %)")
            L.append(f"                      if instead the {alt['other']}: "
                     f"V_extrap {alt['other_pct']:+.2f} %")
            if alt.get("travel_px", 0) >= MAT_PAIR_PX:
                L.append(f"                      the mat moved {alt['travel_px']:.0f} px: for an "
                         f"exact value measure two photos with")
                L.append( "                      the mat flat (the prompt after this run, or "
                          "--pair INITIAL FINAL)")
            if abs(alt["chosen_pct"] - alt["other_pct"]) > 2:
                L.append("                      -- the reading matters here; check the mat on "
                         "the stage (see the [baseline] notes)")
    L.append("")

    for n in info["baseline_notes"]:
        L.append("  [baseline] " + n)
    warns = bp.warnings_for(df, info)
    if warns:
        L.append("")
        L.append("  NOTES")
        for w in warns:
            L.append("    - " + w)
    if info["failures"]:
        L.append("")
        L.append("  FAILED")
        for p, e in info["failures"]:
            L.append(f"    - {os.path.basename(p)}: {e}")
    L.append("")
    L.append(f"  saved to  {outdir}")
    return "\n".join(L)


# ----------------------------------------------------------------------- run
def series_paths(folder, pattern="*", skip=(), last_is_final=False, by_time=False):
    """(time-lapse images, final photo or None) for one set.

    `skip` names files to leave out.  With `last_is_final` the last file is a
    separate final photo (for example taken after pressing the mat flat): it
    is kept out of the time-lapse, where its time would be wrong, and used only
    for the first + last measurement.  `by_time` orders the images by when
    they were taken (camera clock) instead of by file name -- for a set whose
    files were renamed out of order."""
    skip = {os.path.basename(x) for x in skip}
    paths = [p for p in bp.list_frames(folder, pattern) if os.path.basename(p) not in skip]
    if by_time:
        paths = bp.sort_by_capture_time(paths)
    final = paths.pop() if last_is_final and paths else None
    return paths, final


def run_folder(folder, cfg, pattern="*", workers=None, quiet=False, out_name="analysis",
               skip=(), last_is_final=False, progress=None):
    paths, final = series_paths(folder, pattern, skip, last_is_final,
                                by_time=bool(cfg.get("ORDER_BY_TIME")))
    if len(paths) < 2:
        raise SystemExit(f"{folder}: found {len(paths)} image(s); need at least 2")

    t0 = time.time()
    df, info = bp.analyse_folder(paths, cfg, workers=workers, progress=progress)
    secs = time.time() - t0
    info["series"] = paths
    info["final_photo"] = final
    info["mat_rise"] = mat_rise(df, cfg.get("SCALE_PX_PER_UM"))

    outdir = os.path.join(folder, out_name or "analysis")
    os.makedirs(outdir, exist_ok=True)

    cols = (["index", "image", "t_s", "tier", "use", "outlier", "V_consensus",
             "spread_pct", "deciders"]
            + [f"{k}{s}" for k in bp.METHODS for s in ("", "_um3", "_mm3")
               if f"{k}{s}" in df.columns]
            + [f"conf_{k}" for k in bp.METHODS]
            + ["h_px", "a_px", "a_contact_px", "h_um", "a_um", "a_contact_um",
               "base_lost", "radial_contact_pct", "aspect_h_over_a", "contact_angle_deg",
               "n_rows", "base_taper", "rows_short",
               "fill_px", "edge_holdout_px", "baseline_y", "Y_apex_full",
               "Y_widest_full", "Y_bottom_full", "x_apex_full", "x_left_widest_full",
               "x_right_widest_full", "clipped", "clipped_at_mat", "leak_rows",
               "mat_edge_y", "mat_rise_px", "mat_rise_um",
               "brightness", "V_over_V0", "vol_shrinkage_pct", "vol_strain_pct",
               "linear_strain_pct", "height_strain_pct", "radial_strain_pct"])
    cols = [c for c in cols if c in df.columns]
    df[cols].to_csv(os.path.join(outdir, "per_image.csv"), index=False)

    # The numbers go out BEFORE the pictures.  A figure that will not save --
    # a removable drive hiccuping mid-run is enough -- used to take summary.txt
    # down with it and leave a run with no readable result at all.
    report = write_report(df, info, outdir)
    timing = (f"\n  run time  {secs:.1f} s for {info['n_ok']} images "
              f"({secs / max(1, info['n_ok']) * 1000:.0f} ms each, "
              f"{info['workers']} workers)\n")
    with open(os.path.join(outdir, "summary.txt"), "w") as f:
        f.write(report + timing)

    um = "h_um" in df.columns
    plots = [
        ("linear_strain.png", lambda o: plot_vs_time(
            df, info, o, "linear_strain_pct", "Linear shrinkage strain of the bead",
            "linear strain (%)")),
        ("volumetric_strain.png", lambda o: plot_vs_time(
            df, info, o, "vol_strain_pct", "Volumetric strain of the bead",
            "volumetric strain (%)", colour=SERIES["V_extrap"])),
        ("height.png", lambda o: plot_vs_time(
            df, info, o, "h_um" if um else "h_px", "Bead height",
            "height (um)" if um else "height (px)",
            headline="final  {v:,.0f} " + ("um" if um else "px"), colour=SERIES["V_disk"], zero_line=False)),
        ("base_radius.png", lambda o: plot_vs_time(
            df, info, o, "a_um" if um else "a_px", "Bead base radius",
            "base radius (um)" if um else "base radius (px)",
            headline="final  {v:,.0f} " + ("um" if um else "px"), colour=SERIES["V_extrap"], zero_line=False)),
        ("shape_strain.png", lambda o: plot_shape_strain(df, info, o)),
        ("mat_height.png", lambda o: plot_vs_time(
            df, info, o, "mat_rise_um" if um else "mat_rise_px",
            "How far the mat edge has risen", "mat rise (um)" if um else "mat rise (px)",
            headline="final  {v:+,.0f} " + ("um" if um else "px"), colour=SERIES["V_disk"])
            if "mat_rise_px" in df.columns else None),
        ("volumes.png", lambda o: plot_volumes(df, info, o)),
        # one pass over the images makes both height_track.png and radius_track.png
        ("height_track.png + radius_track.png", lambda o: plot_track_sheets(df, info, outdir)),
        ("agreement.png", lambda o: plot_agreement(df, info, o)),
    ]
    failed = []
    for name, draw in plots:
        try:
            draw(os.path.join(outdir, name))
        except Exception as e:                  # one bad figure, not a lost run
            failed.append(f"{name}: {type(e).__name__}: {e}")
            plt.close("all")
    if failed:
        msg = ("\n  PLOTS THAT WOULD NOT SAVE (the numbers above are unaffected):\n"
               + "\n".join("    - " + f for f in failed)
               + "\n    An OSError here is usually the drive, not the data. Copy the\n"
                 "    folder to a local disk and re-run; results are written next to\n"
                 "    the images, and a removable drive can refuse a write mid-run.\n")
        with open(os.path.join(outdir, "summary.txt"), "a") as f:
            f.write(msg)
        if not quiet:
            print(msg)

    with open(os.path.join(outdir, "settings.json"), "w") as f:
        json.dump({k: (list(v) if isinstance(v, tuple) else v)
                   for k, v in info["cfg"].items()}, f, indent=2)

    if not quiet:
        print(report + timing)
    return df, info


# ------------------------------------------------------------ two-photo pair
# When the mat moves a lot, part of the bead is hidden behind its edge and the
# tracked strain rests on a rebuild of the hidden band. Two photos in which the
# mat is flat -- the first one, and one taken at the end after pressing the mat
# flat -- measure the whole bead directly. The tracked run is kept as it is;
# the pair goes into its own folder beside it.
MAT_PAIR_PX = 20.0   # mat travel (px, ~80 um) at which the pair is offered


def mat_moved_a_lot(info):
    alt = info.get("mat_alt")
    return bool(alt) and alt.get("travel_px", 0.0) >= MAT_PAIR_PX


def choose_image(title, start=None):
    """One image file, from a dialog, falling back to a typed path."""
    print(f"  {title} - a file picker is opening (check the taskbar / Alt+Tab)",
          flush=True)
    try:
        from tkinter import filedialog
        root = _tk_root()
        try:
            p = filedialog.askopenfilename(
                title=title, parent=root,
                initialdir=start if start and os.path.isdir(start) else os.path.expanduser("~"),
                filetypes=[("images", "*.png *.tif *.tiff *.jpg *.jpeg *.bmp"),
                           ("all files", "*.*")])
        finally:
            root.destroy()
        if p:
            return p
        print("  nothing chosen in the picker.")
    except Exception as e:
        print(f"  the file picker could not open ({type(e).__name__}: {e}).")
    p = _ask_console("  type or paste the image path, then Enter (blank to skip):\n  image> ")
    return p or None


def _ask_yes(prompt, default=True):
    raw = _ask_console(prompt).lower()
    return default if not raw else raw.startswith("y")


def plot_pair(paths, cfg, df, out):
    """Both photos side by side, with the outline that was measured and the mat
    row it was measured to -- so a tilted bead or a missed edge is visible."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, p, (_, row) in zip(axes, paths, df.iterrows()):
        m = bp.measure_one((p, cfg, True))
        if not m.get("ok"):
            ax.set_title(f"{os.path.basename(p)}: {m.get('error', 'failed')}", fontsize=9)
            ax.axis("off")
            continue
        x0, x1, y0, y1 = m["roi"]
        ax.imshow(m["img"], cmap="gray", extent=(x0, x1, y1, y0))
        ax.contour(np.arange(x0, x0 + m["mask"].shape[1]),
                   np.arange(y0, y0 + m["mask"].shape[0]), m["mask"] > 0,
                   levels=[0.5], colors=[SERIES["V_extrap"]], linewidths=1.2)
        ax.axhline(row["baseline_y"], color=SERIES["V_disk"], lw=1.2, ls="--")
        ax.set_title(f"{os.path.basename(p)}\nvolume {row.get('V_consensus_mm3', np.nan):.3f} mm$^3$"
                     f"   mat row Y = {row['baseline_y']:.0f}", fontsize=9, color=INK)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Two-photo measurement: outline measured (solid) and mat row (dashed)",
                 fontsize=11, color=INK)
    fig.tight_layout()
    save_fig(fig, out)
    plt.close(fig)


def run_pair(paths, cfg, outdir, quiet=False, why=None):
    """Measure two chosen photos on their own and save the result in outdir."""
    cfg2 = dict(cfg, PAIR_MODE=True, INTERVAL_S=None, TIME_REGEX=None)
    df, info = bp.analyse_folder(list(paths), cfg2, workers=2)
    if "V_consensus" in df.columns and cfg2.get("SCALE_PX_PER_UM"):
        df["V_consensus_mm3"] = df["V_consensus"] / cfg2["SCALE_PX_PER_UM"] ** 3 / 1e9
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, "per_image.csv"), index=False)
    head = ("  TWO-PHOTO MEASUREMENT\n"
            f"    initial  {paths[0]}\n"
            f"    final    {paths[1]}\n"
            + (why or "  Chosen by hand because the mat moved during the tracked run.")
            + "\n  Each photo is measured to its own mat edge, so nothing here is rebuilt.\n"
            "  The tracked run's own results are unchanged, in the folder beside this.\n\n")
    report = write_report(df, info, outdir)
    with open(os.path.join(outdir, "summary.txt"), "w") as f:
        f.write(head + report)
    try:
        plot_pair(paths, info["cfg"], df, os.path.join(outdir, "pair.png"))
    except Exception as e:
        with open(os.path.join(outdir, "summary.txt"), "a") as f:
            f.write(f"\n  pair.png would not save: {type(e).__name__}: {e}\n")
    with open(os.path.join(outdir, "settings.json"), "w") as f:
        json.dump({k: (list(v) if isinstance(v, tuple) else v)
                   for k, v in info["cfg"].items()}, f, indent=2)
    if not quiet:
        print(head + report)
    return df, info


def offer_pair(folder, info, cfg, out_name, pair=None, ask=True, quiet=False):
    """After a tracked run: if the mat moved a lot, say so and measure two photos.

    `pair` given (from --pair) skips the questions. Otherwise asks, when there
    is someone at the console to answer."""
    if pair is None:
        if not mat_moved_a_lot(info):
            return
        alt = info["mat_alt"]
        print("\n" + "!" * 72)
        print(f"  THE MAT MOVED {alt['travel_px']:.0f} px during this run, so part of the "
              f"bead was hidden\n  and the tracked strain ({alt['chosen_pct']:+.2f} %) rests "
              f"partly on a rebuild.\n  For an exact value, measure two photos where the mat "
              f"is flat: the first\n  image, and a final one (for example taken after "
              f"pressing the mat flat).")
        print("!" * 72)
        if not ask or not sys.stdin or not sys.stdin.isatty():
            print("  (run again with --pair <initial> <final> to do this)")
            return
        if not _ask_yes("  Choose the two photos now? [Y/n] "):
            return
        first = choose_image("Choose the INITIAL image (mat flat)", folder)
        if not first:
            return
        last = choose_image("Choose the FINAL image (mat flat)", folder)
        if not last:
            return
        pair = (first, last)
        if cfg.get("ROI") and not _ask_yes(
                "  Use the same crop as the tracked run? (say n if the bead moved "
                "when you flattened the mat) [Y/n] "):
            import pick_roi
            try:
                cfg = dict(cfg, ROI=pick_roi.pick(pair[1], cfg["ROI"]) or cfg["ROI"])
            except Exception as e:
                print(f"  the crop picker could not open ({e}); keeping the run's crop")
    missing = [p for p in pair if not os.path.isfile(p)]
    if missing:
        print(f"  not found: {', '.join(missing)} - pair skipped")
        return
    pdir = os.path.join(folder, (out_name or "analysis") + "_pair")
    print(f"\n######  two-photo measurement -> {pdir}")
    try:
        dfp, infop = run_pair(pair, cfg, pdir, quiet)
    except Exception as e:
        print(f"  pair FAILED: {type(e).__name__}: {e}")
        return
    u = dfp[dfp["use"]] if dfp["use"].any() else dfp
    line = (f"\n  TWO-PHOTO RESULT  {os.path.basename(pair[0])} -> {os.path.basename(pair[1])}: "
            f"volumetric strain {u['vol_strain_pct'].iloc[-1]:+.2f} %"
            f"  (full result in {os.path.basename(pdir)}/summary.txt)\n")
    main_summary = os.path.join(folder, out_name or "analysis", "summary.txt")
    try:
        with open(main_summary, "a") as f:
            f.write(line)
    except OSError:
        pass
    print(line)


# ------------------------------------------------------- one set, all three
def analyse_set(folder, cfg, out_name="analysis", pattern="*", skip=(),
                last_is_final=False, first_last=True, workers=None, quiet=True,
                progress=None, pair_roi=None):
    """Everything for one set, as the GUI shows it:

      1. the time-lapse, every image but the final photo (if there is one)
      2. how far the mat edge rose over the time-lapse
      3. the first image against the last image of the folder on their own,
         with the same crop, each measured to its own mat edge

    Writes <out>/ and <out>_pair/ as before, plus <out>/results.txt with the
    three side by side.  Returns a dict of the headline numbers.
    """
    df, info = run_folder(folder, cfg, pattern, workers, quiet, out_name,
                          skip=skip, last_is_final=last_is_final, progress=progress)
    outdir = os.path.join(folder, out_name or "analysis")
    res = dict(folder=folder, outdir=outdir, pairdir=None)
    u = df[df["use"]] if df["use"].any() else df
    res["series_strain"] = float(u["vol_strain_pct"].iloc[-1])
    res["series_span"] = (u["image"].iloc[0], u["image"].iloc[-1], len(u), len(df))
    to_mm3 = 1.0 / cfg["SCALE_PX_PER_UM"] ** 3 / 1e9
    res["series_v0_mm3"] = float(u["V_consensus"].iloc[0]) * to_mm3
    res["series_v1_mm3"] = float(u["V_consensus"].iloc[-1]) * to_mm3
    try:
        v = 100.0 * u["V_consensus"].to_numpy(float) / float(u["V_consensus"].iloc[0])
        res["drying"] = bp.drying_status(u["t_s"].to_numpy(float) / 60.0, v)["state"]
    except Exception:
        res["drying"] = "not judged"
    res["mat_rise"] = info.get("mat_rise")
    res["base_line"] = cfg.get("BASE_LINE")
    res["series_methods"] = method_table(df, info, cfg["SCALE_PX_PER_UM"])

    pair = None
    if first_last:
        first = info["series"][0]
        last = info["final_photo"] or info["series"][-1]
        pdir = outdir + "_pair"
        why = ("  The first and the last image of the folder, measured on their own with the\n"
               "  same crop as the time-lapse. A photo that is also a time-lapse frame uses\n"
               "  the same mat floor as the time-lapse; a separate final photo is measured\n"
               "  to its own mat edge. Both use the time-lapse's voting method(s).")
        floor = dict(zip(df["image"], df["baseline_y"]))
        cfg_pair = dict(cfg,
                        PAIR_BASELINES=[floor.get(os.path.basename(first)),
                                        None if info["final_photo"]
                                        else floor.get(os.path.basename(last))],
                        FORCE_DECIDERS=list(info["deciders"]),
                        FORCE_WEIGHTS=dict(info["med_conf"]))
        if pair_roi:
            # the last photo gets its own crop; the first keeps the time-lapse's,
            # so it is still the same measurement as step 1's first frame
            cfg_pair["ROI_PER_IMAGE"] = {os.path.basename(last): tuple(pair_roi)}
        if cfg.get("BASE_LINE") and (pair_roi or info["final_photo"]):
            # a separate photo, taken later and usually after the stage moved: the
            # run's hand-drawn base does not apply to it (on f95%_8hr_3 the base sat
            # 25 px lower, -27.8 % against -21.4 %), so it finds its own mat edge
            cfg_pair["PER_IMAGE"] = {os.path.basename(last): dict(
                BASE_LINE=None, MAT_CHROMA_MIN=bp.DEFAULTS["MAT_CHROMA_MIN"])}
        try:
            dfp, infop = run_pair((first, last), cfg_pair, pdir, quiet=True, why=why)
            pair = dict(first=os.path.basename(first), last=os.path.basename(last),
                        strain=float(dfp["vol_strain_pct"].iloc[-1]),
                        v0_mm3=float(dfp["V_consensus_mm3"].iloc[0]),
                        v1_mm3=float(dfp["V_consensus_mm3"].iloc[-1]),
                        ok=bool(dfp["use"].all()),
                        methods=method_table(dfp, infop, cfg["SCALE_PX_PER_UM"], forced=True),
                        crop_first=cfg.get("ROI"), crop_last=tuple(pair_roi) if pair_roi
                        else cfg.get("ROI"))
            # Without a separate final photo both ends are time-lapse frames,
            # measured exactly as in step 1, so step 3 can only repeat it.
            pair["same_as_series"] = info["final_photo"] is None
            res["pairdir"] = pdir
        except Exception as e:
            pair = dict(first=os.path.basename(first), last=os.path.basename(last),
                        error=f"{type(e).__name__}: {e}")
    res["pair"] = pair

    with open(os.path.join(outdir, "results.txt"), "w") as f:
        f.write(results_text(res))
    return res


# ---------------------------------------------------- before + after photos
def analyse_before_after(folder, cfg, roi_before, roi_after, out_name="analysis",
                         skip=(), quiet=True, progress=None):
    """A set of just two photos -- before and after, no time-lapse (the humidity
    sets).  Each photo gets its own crop, since the bead need not sit in the
    same place in both, and each is measured to its own mat edge.  Writes
    <out>/ (summary.txt, per_image.csv, pair.png, settings.json, results.txt)."""
    skip = {os.path.basename(x) for x in skip}
    paths = [p for p in bp.list_frames(folder) if os.path.basename(p) not in skip]
    if len(paths) != 2:
        raise SystemExit(f"{folder}: before + after needs exactly 2 images, found {len(paths)}")
    before, after = paths
    nb, na = os.path.basename(before), os.path.basename(after)
    per = {}
    if roi_before:
        per[nb] = tuple(int(v) for v in roi_before)
    if roi_after:
        per[na] = tuple(int(v) for v in roi_after)
    cfg2 = dict(cfg, ROI=tuple(roi_before) if roi_before else None, ROI_PER_IMAGE=per)
    outdir = os.path.join(folder, out_name or "analysis")
    why = ("  BEFORE + AFTER photos only (no time-lapse). Each photo has its own crop and\n"
           "  is measured to its own mat edge.\n")
    if progress:
        progress(0, 2)
    df, info = run_pair((before, after), cfg2, outdir, quiet=True, why=why)
    if progress:
        progress(2, 2)
    scale = cfg["SCALE_PX_PER_UM"]

    def end(col):
        return float(df[col].iloc[-1]) if col in df.columns else np.nan

    res = dict(mode="before_after", folder=folder, outdir=outdir, pairdir=outdir,
               before=nb, after=na, crop_before=per.get(nb), crop_after=per.get(na),
               strain=float(df["vol_strain_pct"].iloc[-1]),
               v0_mm3=float(df["V_consensus_mm3"].iloc[0]),
               v1_mm3=float(df["V_consensus_mm3"].iloc[-1]),
               ok=bool(df["use"].all()),
               methods=method_table(df, info, scale),
               vertical=end("height_strain_pct"), radial=end("radial_strain_pct"),
               linear=end("linear_strain_pct"),
               mat_rows=[float(v) for v in df["baseline_y"]] if "baseline_y" in df.columns
               else None,
               thresh_offset=cfg.get("THRESH_OFFSET", 0))
    with open(os.path.join(outdir, "results.txt"), "w") as f:
        f.write(results_text(res))
    if not quiet:
        print(results_text(res))
    return res


def before_after_text(res):
    L = ["=" * 72, f" RESULTS  {os.path.basename(res['folder'])}   (before + after photos)",
         "=" * 72, "",
         f"  {res['before']} -> {res['after']}",
         f"  crop                before {_crop_txt(res['crop_before'])}",
         f"                      after  {_crop_txt(res['crop_after'])}",
         f"  threshold offset    {res.get('thresh_offset', 0)}",
         "",
         f"  VOLUMETRIC STRAIN   {res['strain']:+.2f} %",
         f"  volume              {res['v0_mm3']:.3f} -> {res['v1_mm3']:.3f} mm^3",
         "  by method:",
         *method_lines(res.get("methods", {}), "    ")]
    if np.isfinite(res.get("vertical", np.nan)):
        L.append(f"  vertical (height)   {res['vertical']:+.2f} %")
    if np.isfinite(res.get("radial", np.nan)):
        L.append(f"  radial              {res['radial']:+.2f} %")
    if np.isfinite(res.get("linear", np.nan)):
        L.append(f"  linear (cube root)  {res['linear']:+.2f} %")
    if res.get("mat_rows"):
        L.append("  mat edge            " + "  ->  ".join(f"Y {y:.0f}" for y in res["mat_rows"])
                 + "   (each photo to its own)")
    if not res["ok"]:
        L.append("  WARNING: one of the two photos was marked broken - look at pair.png")
    L += ["", "  (full detail: summary.txt; outlines checked in pair.png)"]
    return "\n".join(L) + "\n"


def _crop_txt(roi):
    return ",".join(str(int(v)) for v in roi) if roi else "whole frame"


def results_text(res):
    if res.get("mode") == "before_after":
        return before_after_text(res)
    a, b, n_used, n = res["series_span"]
    L = ["=" * 72, f" RESULTS  {os.path.basename(res['folder'])}", "=" * 72,
         "",
         f"  1. TIME-LAPSE   {a} -> {b}   ({n_used} of {n} frames used)",
         f"     volumetric strain   {res['series_strain']:+.2f} %",
         f"     volume              {res['series_v0_mm3']:.3f} -> {res['series_v1_mm3']:.3f} mm^3",
         f"     drying              {res['drying']}",
         "     by method:",
         *method_lines(res.get("series_methods", {}), "       "),
         "     (full detail: summary.txt and the plots in this folder)",
         "",
         "  2. MAT HEIGHT"]
    mr = res["mat_rise"]
    bl = res.get("base_line")
    if bl:
        L += [f"     not measured - baseline drawn by hand at Y {bl[1]:.0f} -> {bl[3]:.0f}",
              f"     (x {bl[0]:.0f}-{bl[2]:.0f}), used as the floor for every frame; above it",
              "     the blurred blue of the mat is counted as bead"]
    elif mr:
        L += [f"     rise                {mr['rise_px']:+.0f} px = {mr['rise_um']:+,.0f} um",
              f"     mat edge            Y {mr['y_start']:.0f} -> {mr['y_end']:.0f}"
              f"   (highest {mr['max_rise_px']:+.0f} px)",
              "     (image rows count downwards, so a rising mat has a falling Y;",
              "      per frame: mat_rise_um in per_image.csv, and mat_height.png)"]
    else:
        L += ["     not read - no blue mat edge in the crop"]
    L += ["", "  3. FIRST + LAST IMAGE ONLY"]
    p = res["pair"]
    if not p:
        L += ["     not run"]
    elif "error" in p:
        L += [f"     {p['first']} -> {p['last']}: FAILED  {p['error']}"]
    else:
        L += [f"     {p['first']} -> {p['last']}",
              f"     crop                first {_crop_txt(p.get('crop_first'))}, "
              f"last {_crop_txt(p.get('crop_last'))}"
              + ("  (own crop)" if p.get("crop_last") != p.get("crop_first") else ""),
              f"     volumetric strain   {p['strain']:+.2f} %",
              f"     volume              {p['v0_mm3']:.3f} -> {p['v1_mm3']:.3f} mm^3",
              "     by method:",
              *method_lines(p.get("methods", {}), "       "),
              f"     (full detail: {os.path.basename(res['pairdir'] or '')}/summary.txt, pair.png)"]
        if not p["ok"]:
            L += ["     WARNING: one of the two photos was marked broken - look at pair.png"]
        if p.get("same_as_series"):
            L += ["     NOTE: there is no separate final photo, so both images are time-lapse",
                  "     frames measured exactly as in step 1 -- this repeats step 1 and is not",
                  "     an independent check. For one, end the run with a photo taken after",
                  "     pressing the mat flat, and tick 'last image is the final photo'."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------- interactive
# Run with no folder and it asks, the way the cantilever app does: choose the
# folder, confirm the interval, drag the crop.  The answers are remembered in
# app_settings.json beside this script so the next run starts where this one
# left off.
SETTINGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_settings.json")


def _moved(path, _cache={}):
    """The same folder on another drive letter, if the data was moved to a new
    drive (F: -> E:) and the old one is gone; otherwise None."""
    if not isinstance(path, str) or len(path) < 3 or path[1] != ":" or os.path.exists(path):
        return None
    if path not in _cache:
        found = None
        for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
            cand = letter + path[1:]
            if letter != path[0].upper() and os.path.isdir(cand):
                found = cand
                break
        _cache[path] = found
    return _cache[path]


def relocate_settings(d):
    """Remembered crops, baselines, offsets and folders are keyed by the folder's
    full path.  When the data moves to another drive, re-key each one whose
    folder now lives under another letter (an entry already saved under the new
    path wins).  Returns True if anything changed."""
    changed = False

    def rekey(m):
        nonlocal changed
        if not isinstance(m, dict):
            return m
        out = {}
        for k, v in m.items():
            new = _moved(k)
            if new and new not in m:
                out[new] = v
                changed = True
            else:
                out.setdefault(k, v)
        return out

    def repath(p):
        nonlocal changed
        new = _moved(p)
        if new:
            changed = True
            return new
        return p

    for key in ("rois", "rois_last", "thresh_offsets", "bases"):
        if key in d:
            d[key] = rekey(d[key])
    for key in ("last_dir", "master_out"):
        if key in d:
            d[key] = repath(d[key])
    if isinstance(d.get("master_roots"), list):
        d["master_roots"] = [repath(r) for r in d["master_roots"]]
    hum = d.get("humidity")
    if isinstance(hum, dict):
        if "sets" in hum:
            hum["sets"] = rekey(hum["sets"])
        if "last_dir" in hum:
            hum["last_dir"] = repath(hum["last_dir"])
    return changed


def load_settings():
    try:
        with open(SETTINGS) as f:
            d = json.load(f)
    except Exception:
        return {}
    if relocate_settings(d):
        save_settings(d)
    return d


def save_settings(d):
    try:
        with open(SETTINGS, "w") as f:
            json.dump(d, f, indent=2)
    except Exception:
        pass            # a read-only folder must not take the run down with it


def _tk_root():
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)      # else the dialog hides behind the console
    root.update()                          # without this the attribute is never applied
    return root                            # and the dialog opens behind, or not at all


def _ask_console(prompt):
    """Last resort when no dialog appears: take the answer on the console."""
    try:
        return input(prompt).strip().strip('"').strip("'")
    except (EOFError, KeyboardInterrupt):
        return ""


def choose_folder(start=None):
    """Folder picker, falling back to a typed path.  None if given up on."""
    print("  opening a folder picker - if you cannot see it, look in the taskbar or "
          "press Alt+Tab (it can open behind this window)", flush=True)
    try:
        from tkinter import filedialog
        root = _tk_root()
        try:
            d = filedialog.askdirectory(
                title="Choose the folder of bead images",
                initialdir=start if start and os.path.isdir(start) else os.path.expanduser("~"),
                mustexist=True, parent=root)
        finally:
            root.destroy()
        if d:
            return d
        print("  nothing chosen in the picker.")
    except Exception as e:
        print(f"  the folder picker could not open ({type(e).__name__}: {e}).")
    d = _ask_console("  type or paste the folder path, then Enter (blank to quit):\n  folder> ")
    return d or None


def ask_interval(default=60.0):
    """Seconds between frames, falling back to the console.  None = image number.

    `default` is whatever was remembered last time, and last time may have been
    "no interval", which comes back as None -- so it cannot be formatted or
    handed to a spinbox until it has been given a number to fall back on.
    """
    try:
        default = 60.0 if default is None else float(default)
    except (TypeError, ValueError):
        default = 60.0
    try:
        from tkinter import simpledialog
        root = _tk_root()
        try:
            v = simpledialog.askfloat(
                "Time between images",
                "Seconds between frames.\n\n"
                "Cancel = plot against image number instead of time.",
                initialvalue=default, minvalue=0.0, parent=root)
        finally:
            root.destroy()
        return v
    except Exception:
        pass
    raw = _ask_console(f"  seconds between frames [{default:g}] "
                       f"(or 'n' to use image number): ")
    if raw.lower().startswith("n"):
        return None
    try:
        return float(raw) if raw else float(default)
    except ValueError:
        return float(default)


def looks_like_parent(folder, pattern="*"):
    """True when the folder holds no images itself but its subfolders do."""
    if bp.list_frames(folder, pattern):
        return False
    try:
        subs = [d.path for d in os.scandir(folder) if d.is_dir() and d.name != "analysis"]
    except OSError:
        return False
    return any(bp.list_frames(sd, pattern) for sd in subs)


def parse_roi(s):
    if not s:
        return None
    parts = [int(float(v)) for v in s.replace(" ", "").split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--roi needs x0,x1,y0,y1")
    return tuple(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Measure bead volume and shrinkage strain from side-view images.")
    ap.add_argument("folder", nargs="?", default=None,
                    help="folder of images (or a parent, with --each). "
                         "Leave it out and you will be asked.")
    ap.add_argument("--each", action="store_true",
                    help="treat every immediate subfolder as its own experiment")
    ap.add_argument("--pattern", default="*", help="file pattern, e.g. '*.tif'")
    ap.add_argument("--roi", type=parse_roi, default=None, metavar="x0,x1,y0,y1",
                    help="crop, in full-image pixels; the same crop is used for every image")
    ap.add_argument("--scale", type=float, default=bp.DEFAULTS["SCALE_PX_PER_UM"],
                    help="px per um (default %(default)s)")
    ap.add_argument("--interval", type=float, default=None,
                    help="seconds between frames; without it the x axis is image number")
    ap.add_argument("--time-regex", default=None,
                    help=r"read the time out of the file name, e.g. '_(\d+)min'")
    ap.add_argument("--baseline", default="blue",
                    help="'blue' (read the mat off its colour), 'auto', or a row number")
    ap.add_argument("--baseline-tune", type=float, default=0.0)
    ap.add_argument("--mat", choices=("auto", "follow", "fixed"), default="auto",
                    help="when the mat edge moves: 'follow' if the bead rides on the mat, "
                         "'fixed' if the edge rises in front of the bead. 'auto' (default) "
                         "decides from whether the top of the bead moves with it.")
    ap.add_argument("--thresh-offset", type=int, default=0)
    ap.add_argument("--manual-thresh", type=int, default=None)
    ap.add_argument("--method", default="otsu", choices=["otsu", "adaptive", "edges"])
    ap.add_argument("--invert", action="store_true")
    ap.add_argument("--chroma-min", type=int, default=bp.DEFAULTS["MAT_CHROMA_MIN"])
    ap.add_argument("--no-clip", action="store_true",
                    help="do not cut silhouettes off at the mat row")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel worker processes (default: one per core)")
    ap.add_argument("--pick-roi", action="store_true",
                    help="drag the crop on the first image, then run with it")
    ap.add_argument("--one-roi", action="store_true",
                    help="with --each, draw ONE crop and use it for every subfolder "
                         "(default: you are asked for each, since the bead moves)")
    ap.add_argument("--out", default="analysis", metavar="NAME",
                    help="name of the results folder inside the image folder "
                         "(default 'analysis'). Use a different one to compare "
                         "settings without overwriting a good result.")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--pair", nargs=2, metavar=("INITIAL", "FINAL"), default=None,
                    help="also measure these two photos on their own (e.g. the first "
                         "image and one taken after pressing the mat flat); saved in "
                         "<out>_pair beside the tracked results")
    ap.add_argument("--skip", action="append", default=[], metavar="FILE",
                    help="leave this image out (repeat for more)")
    ap.add_argument("--last-is-final", action="store_true",
                    help="the last file is a separate final photo: keep it out of the "
                         "time-lapse and use it only for the first + last measurement")
    ap.add_argument("--first-last", action="store_true",
                    help="also measure the first and last image on their own (saved in "
                         "<out>_pair) and write <out>/results.txt with all three results")
    ap.add_argument("--pair-roi", type=parse_roi, default=None, metavar="x0,x1,y0,y1",
                    help="with --first-last: a separate crop for the LAST image (e.g. a "
                         "final photo taken after the stage moved); the first image keeps "
                         "--roi")
    ap.add_argument("--no-pair", action="store_true",
                    help="do not offer the two-photo measurement when the mat moves")
    a = ap.parse_args(argv)
    cfgsave = load_settings()

    # ---- no folder given: ask for everything, like the cantilever app ----
    interactive = a.folder is None
    if interactive:
        a.folder = choose_folder(cfgsave.get("last_dir"))
        if not a.folder:
            raise SystemExit("no folder chosen - nothing to do")
        if not os.path.isdir(a.folder):
            raise SystemExit(f"not a folder: {a.folder}")
        print(f"folder: {a.folder}")
        if a.interval is None and not a.time_regex:
            a.interval = ask_interval(cfgsave.get("interval", 60.0))
            print(f"interval: {a.interval} s" if a.interval else
                  "interval: none - plotting against image number")
        if not a.each and looks_like_parent(a.folder, a.pattern):
            a.each = True
            print("no images here but the subfolders have some - treating each as its "
                  "own experiment")
        a.pick_roi = a.pick_roi or a.roi is None

    baseline = a.baseline
    if baseline not in ("blue", "auto"):
        baseline = float(baseline)

    cfg = dict(SCALE_PX_PER_UM=a.scale, ROI=a.roi, INVERT=a.invert,
               MANUAL_THRESH=a.manual_thresh, THRESH_OFFSET=a.thresh_offset,
               SEGMENT_METHOD=a.method, MAT_CHROMA_MIN=a.chroma_min,
               BASELINE=baseline, BASELINE_TUNE=a.baseline_tune, MAT_MODE=a.mat,
               CLIP_AT_BASELINE=not a.no_clip, INTERVAL_S=a.interval,
               TIME_REGEX=a.time_regex)

    def ask_roi(folder, seed=None):
        """Draw the crop for one folder, falling back to a typed one."""
        import pick_roi
        print(f"  opening the first image of {os.path.basename(folder)} to draw the "
              f"crop on - check the taskbar if you cannot see it", flush=True)
        try:
            roi = pick_roi.pick_for_folder(folder, a.pattern, seed)
        except Exception as e:
            print(f"  the crop picker could not open ({e})")
            raw = _ask_console("  type the crop as x0,x1,y0,y1, or Enter for the "
                               "whole frame:\n  roi> ")
            roi = parse_roi(raw) if raw else None
        if roi:
            print(f"  using --roi {roi[0]},{roi[1]},{roi[2]},{roi[3]}")
        else:
            print("  no box drawn - using the whole frame")
        return roi

    if a.each:
        subs = sorted(d.path for d in os.scandir(a.folder)
                      if d.is_dir() and d.name != "analysis")
        if not subs:
            raise SystemExit(f"no subfolders in {a.folder}")

        # One crop per experiment, because the bead is not in the same place in
        # every set -- a crop carried over from the previous folder would be
        # wrong by however far the sample moved, and wrong quietly: it would
        # clip the bead rather than fail.  --one-roi is for a campaign that
        # really was framed identically throughout.
        per_folder = a.pick_roi and not a.one_roi and cfg["ROI"] is None
        shared = cfg["ROI"]
        if a.pick_roi and not per_folder and shared is None:
            shared = ask_roi(subs[0], cfgsave.get("roi") and tuple(cfgsave["roi"]))
        if per_folder:
            print(f"\n{len(subs)} experiment(s) - you will be asked for a crop on each "
                  f"one in turn (pass --one-roi to draw it once for all of them)")

        save_settings(dict(cfgsave, last_dir=a.folder, interval=a.interval))
        for sub in subs:
            print(f"\n######  {os.path.basename(sub)}")
            cfg_sub = dict(cfg)
            if per_folder:
                # no seed from the previous folder: the bead has moved, and a
                # box already drawn around where it used to be invites OK
                cfg_sub["ROI"] = ask_roi(sub)
            elif shared is not None:
                cfg_sub["ROI"] = shared
            try:
                if a.first_last:
                    print(results_text(analyse_set(sub, cfg_sub, a.out, a.pattern, a.skip,
                                                   a.last_is_final, True, a.workers, a.quiet)))
                    continue
                _, info_sub = run_folder(sub, cfg_sub, a.pattern, a.workers, a.quiet, a.out,
                                         skip=a.skip, last_is_final=a.last_is_final)
                if not a.no_pair:
                    offer_pair(sub, info_sub, cfg_sub, a.out, ask=True, quiet=a.quiet)
            except SystemExit as e:
                print(f"  skipped: {e}")
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}")
    else:
        if a.pick_roi and cfg["ROI"] is None:
            seed = cfgsave.get("roi") and tuple(cfgsave["roi"])
            cfg["ROI"] = ask_roi(a.folder, seed)
        save_settings(dict(cfgsave, last_dir=a.folder, interval=a.interval,
                           roi=list(cfg["ROI"]) if cfg["ROI"] else None))
        if a.first_last:
            res = analyse_set(a.folder, cfg, a.out, a.pattern, a.skip, a.last_is_final,
                              True, a.workers, a.quiet, pair_roi=a.pair_roi)
            print(results_text(res))
            return
        _, info = run_folder(a.folder, cfg, a.pattern, a.workers, a.quiet, a.out,
                             skip=a.skip, last_is_final=a.last_is_final)
        if a.pair or not a.no_pair:
            offer_pair(a.folder, info, cfg, a.out, pair=a.pair, quiet=a.quiet)


if __name__ == "__main__":
    main()
