#!/usr/bin/env python3
"""
One-command transient photometry: plate solve -> pick ref stars -> aperture photometry -> magnitudes.

Run inside the target directory:
    python3 /store1/schan/scripts/run_phot.py --ra 97.991138 --dec -64.088759

Keep run_phot.py, ABIRLv2_fixed.py and apiEx.py together in one folder.
The filter is read from the file name: at2026anfy_261215I.fits -> I

Makes:  solved/       plate-solved frames (*.new)
        all.reg       target + ref stars; edit in DS9 and rerun if you like (target stays first)
        phot_out/     phot-* and mags-* files from ABIRLv2
        results.csv   one line per frame
        ref_check.csv how well each ref star agrees with the others
"""
import argparse, contextlib, csv, glob, io, os, re, shutil, subprocess, sys, time, warnings
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

warnings.filterwarnings("ignore")
ASTROMETRY_BIN = "/store1/astrometry.net/astrometry/bin"
FILTERS = "BVRIgri"
LABEL = {"g": "sloan_g", "r": "sloan_r", "i": "sloan_i"}    # sloan filters with labels due to mac's file naming conventions
NAME = re.compile(r"_(\d{6})([A-Za-z]+)(?=[^A-Za-z]|$)")


# prints a message
def say(msg=""):
    print(msg, flush=True)


# stop with a clear error
def die(msg):
    sys.exit("\nSTOPPED: " + msg)


# reads command line arguments
def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", help="frames to use (default: every FITS file in this folder)")
    p.add_argument("--ra", required=True, help="target RA from TNS, degrees or hh:mm:ss.ss")
    p.add_argument("--dec", required=True, help="target Dec from TNS, degrees or dd:mm:ss.s")
    p.add_argument("--radius", type=float, help="aperture radius in arcsec (default: 1.5 x seeing FWHM)")
    p.add_argument("--sky-in", type=float, help="inner radius of the sky annulus in arcsec (default 1.5 x aperture)")
    p.add_argument("--sky-out", type=float, help="outer radius of the sky annulus in arcsec (default 2.5 x aperture)")
    p.add_argument("--nref", type=int, default=8, help="number of ref stars (default 8)")
    p.add_argument("--ref-min", type=float, default=0, help="only use ref stars at least this many arcmin from the target (big host galaxies)")
    p.add_argument("--use-wcs", action="store_true", help="skip plate solving and trust the coordinates already in the FITS header")
    p.add_argument("--new-refs", action="store_true", help="choose ref stars again (old all.reg is kept as a backup)")
    p.add_argument("--resolve", action="store_true", help="plate solve again even if already solved")
    p.add_argument("--gain", type=float, help="e-/ADU (default: header GAIN, else 1.444)")
    p.add_argument("--saturate", type=float, default=50000, help="peak ADU above which a ref is rejected (default 50000)")
    p.add_argument("--filter", choices=list(FILTERS), help="use this filter for every frame instead of the file name")
    p.add_argument("--scale-low", type=float, default=0.5, help="arcsec/pixel (default 0.5)")
    p.add_argument("--scale-high", type=float, default=0.7, help="arcsec/pixel (default 0.7)")
    # let "--dec -64:05:19" work without needing "="
    argv, out = sys.argv[1:], []
    while argv:
        a = argv.pop(0)
        out.append(a + "=" + argv.pop(0) if a in ("--ra", "--dec") and argv else a)
    return p.parse_args(out)


# turns coordinates into a sky object
def sky(ra, dec):
    unit = ("hourangle", "deg") if re.search(r"[:\sh]", str(ra).strip()) else ("deg", "deg")
    return SkyCoord(str(ra).strip(), str(dec).strip(), unit=unit)


# ---------------------------------------------------------------- 1 frames
# lists the FITS files and reads the date and filter from each name
# skips files without a valid filter
def find_frames(a):
    files = a.files or sorted(f for e in ("fits", "fit", "fts") for f in glob.glob("*." + e))
    frames = []
    for f in files:
        base = os.path.splitext(os.path.basename(f))[0]
        m = NAME.search(base)
        filt = a.filter or (m.group(2) if m else None)
        filt = {"b": "B", "v": "V"}.get(filt, filt)
        if filt is None or filt not in FILTERS:
            say("  skipped {}: no filter ({}) found after the date in the name".format(f, "/".join(FILTERS)))
            continue
        frames.append({"file": f, "base": base, "filter": filt, "date": m.group(1) if m else ""})
    if not frames:
        die("no usable frames. Names should look like at2026anfy_261215I.fits, or use --filter I")
    names = [f["base"] for f in frames]
    if len(set(names)) < len(names):
        die("two frames share the same name")
    return frames


# ---------------------------------------------------------------- 2 plate solve
# writes solved/*.new from the coordinates already in the FITS header (needs no index files)
def header_wcs(f, target):
    with fits.open(f["file"]) as h:
        head, data = h[0].header.copy(), h[0].data
    try:
        w = WCS(head)
        if data is None or data.ndim != 2 or not w.has_celestial:
            return False
        x, y = w.world_to_pixel(target)
        if not (0 < x < data.shape[1] and 0 < y < data.shape[0]):
            return False
        cd = w.pixel_scale_matrix                      # ABIRLv2 needs the CD keywords
    except Exception:
        return False
    for k in [k for k in head if re.match(r"(PC\d_\d|CDELT\d|CROTA\d)$", k)]:
        del head[k]
    for i in (0, 1):
        for j in (0, 1):
            head["CD{}_{}".format(i + 1, j + 1)] = cd[i, j]
    fits.writeto(f["new"], data, head, overwrite=True, output_verify="silentfix")
    return True


# runs solve-field on each unsolved frame
# if fails, tries again with a larger radius, wider pixel scale and less downsampling
# if that fails too, uses the coordinates already in the FITS header (if there are any)
def solve(frames, target, a):
    os.makedirs("solved", exist_ok=True)
    todo = []
    for f in frames:
        f["new"] = os.path.join("solved", f["base"] + ".new")
        fresh = os.path.exists(f["new"]) and os.path.getmtime(f["new"]) >= os.path.getmtime(f["file"])
        if a.resolve or not fresh:
            todo.append(f)
        else:
            say("  {}: already solved".format(f["file"]))
    if a.use_wcs:
        for f in frames:
            say("  {}: {}".format(f["file"], "using the coordinates in its header" if header_wcs(f, target)
                else "FAILED, no usable coordinates in its header"))
        return
    if todo:
        os.environ["PATH"] += os.pathsep + ASTROMETRY_BIN
        if not shutil.which("solve-field"):
            die("solve-field not found. Try: export PATH=$PATH:" + ASTROMETRY_BIN)
    for f in todo:
        if os.path.exists(f["new"]):
            os.remove(f["new"])
        t0 = time.time()
        for radius, down, wide in (("1", "4", 1), ("2", "2", 1.25)):      # second try is slower but more forgiving
            cmd = ["solve-field", f["file"], "--dir", "solved", "--overwrite", "--no-plots",
                   "--ra", str(target.ra.deg), "--dec=" + str(target.dec.deg), "--radius", radius,
                   "--scale-units", "arcsecperpix", "--scale-low", str(a.scale_low / wide),
                   "--scale-high", str(a.scale_high * wide), "--downsample", down, "--cpulimit", "120"]
            with open(os.path.join("solved", f["base"] + ".log"), "w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            if os.path.exists(f["new"]):
                break
        ok = os.path.exists(f["new"])
        backup = not ok and header_wcs(f, target)
        say("  {}: {} ({:.0f} s)".format(f["file"], "solved" if ok else
            "not solved, using the coordinates in its header instead" if backup else "FAILED, see solved/{}.log".format(f["base"]), time.time() - t0))


# opens the solved frames --> works out the pixel scale
# drops frames that don't contain the target or are not 2-D images
def load(frames, target):
    good = []
    for f in frames:
        if not os.path.exists(f["new"]):
            continue
        with fits.open(f["new"]) as h:
            f["head"], data = h[0].header, h[0].data
        if data is None or data.ndim != 2:
            say("  skipped {}: not a 2-D image".format(f["file"]))
            continue
        f["data"] = data.astype(float)
        f["wcs"] = WCS(f["head"])
        f["scale"] = float(np.sqrt(abs(np.linalg.det(f["wcs"].pixel_scale_matrix))) * 3600)
        if not inside(f, target, 20):
            say("  skipped {}: target is not inside this frame".format(f["file"]))
            continue
        good.append(f)
    if not good:
        die("no solved frame contains the target. Check --ra/--dec and solved/*.log")
    return good


# checks that a star is on the frame and not too close to the edge
def inside(f, coord, margin_arcsec):
    x, y = f["wcs"].world_to_pixel(coord)
    m = margin_arcsec / f["scale"]
    ny, nx = f["data"].shape
    return np.isfinite(x + y) & (x > m) & (x < nx - 1 - m) & (y > m) & (y < ny - 1 - m)


# ---------------------------------------------------------------- 3 regions
# cuts out the small patch of pixels around a star
def stamp(f, coord, r_arcsec):
    """pixels around coord -> values and distance (px) from it"""
    x, y = [float(v) for v in f["wcs"].world_to_pixel(coord)]
    n = int(r_arcsec / f["scale"]) + 2
    ny, nx = f["data"].shape
    y0, y1, x0, x1 = max(int(y) - n, 0), min(int(y) + n + 2, ny), max(int(x) - n, 0), min(int(x) + n + 2, nx)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return f["data"][y0:y1, x0:x1], xx, yy, x, y


# does quick photometry on a star
# used for choosing refs and setting limits
def measure(f, coord, r, rin, rout, gain):
    """quick aperture measurement, for choosing stars and for upper limits (radii in arcsec)"""
    d, xx, yy, x, y = stamp(f, coord, rout)
    rr = np.hypot(xx - x, yy - y) * f["scale"]
    ap, ring = rr <= r, (rr > rin) & (rr < rout)
    if ap.sum() < 3 or ring.sum() < 10 or not np.isfinite(d[ap | ring]).all():
        return None
    s, sd = np.median(d[ring]), 1.4826 * np.median(abs(d[ring] - np.median(d[ring])))
    flux = float((d[ap] - s).sum())
    err = float(np.sqrt(max(flux, 0) / gain + ap.sum() * sd ** 2))
    return {"flux": flux, "snr": flux / err if err > 0 else 0, "peak": float(d[ap].max()),
            "sky_noise": float(np.sqrt(ap.sum()) * sd), "sky": s, "sd": sd}


# measures how wide a star is and how far the aperture is from the star's centroid
def fwhm_and_shift(f, coord):
    """FWHM and centroid offset (arcsec), with a Gaussian-weighted moment fit"""
    d, xx, yy, x, y = stamp(f, coord, 9)
    if not np.isfinite(d).all():
        return None
    d = d - np.median(d)
    cx, cy, s = x, y, 1.5 / f["scale"]
    for _ in range(60):
        w = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s)) * d
        t = w.sum()
        if t <= 0:
            return None
        cx, cy = (w * xx).sum() / t, (w * yy).sum() / t
        m2 = (w * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / t / 2     # = s*s/2 when s matches the star
        if m2 <= 0:
            return None
        s = min(max(np.sqrt(2 * m2), 0.6), 6 / f["scale"])
    if np.hypot(cx - x, cy - y) * f["scale"] > 4:
        return None
    return 2.3548 * s * f["scale"], (cx - x) * f["scale"], (cy - y) * f["scale"]


# downloads Gaia stars around the target (position, Gmag, BP-RP)
def gaia(target, radius_deg):
    import apiEx
    t = apiEx.mast_json2table(apiEx.gaiaDR3_cone_search(target.ra.deg, target.dec.deg, radius_deg,
                                                        pgsize=50000, page=1))
    def col(name):
        return np.array([np.nan if v is None or v is np.ma.masked or v == "" else float(v) for v in t[name]])
    g, bp, rp, ra, dec = [col(c) for c in ("phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "ra", "dec")]
    ok = np.isfinite(g + ra + dec)
    return g[ok], (bp - rp)[ok], SkyCoord(ra[ok], dec[ok], unit="deg")


# picks the best reference stars
#   - isolated
#   - star-shaped (not a galaxy knot)
#   - unsaturated
#   - bright
#   - sensible colour
# (in every frame)
def pick_refs(frames, target, a):
    # each try: search radius (arcmin), then "isolated" = no star within SEP" that is less than DMAG fainter
    for radius, sep, dmag in ((5, 12, 4), (5, 7, 3), (10, 12, 4)):
        if radius == 10 or sep == 12:
            if radius == 10:
                if len(good) >= 3 and len(g) > 5000:         # crowded: a wider search is slow and won't help
                    break
                say("  only {} good ref stars so far, searching further out".format(len(good)))
            g, colour, pos = gaia(target, radius / 60)
            say("  {} Gaia stars within {}'".format(len(g), radius))
        else:
            say("  only {} good ref stars so far, allowing closer neighbours".format(len(good)))
        # colour range where the Gaia -> BVRI/gri relations are well behaved
        # (whole arrays at once, so crowded fields with thousands of stars stay fast)
        use = (colour >= 0.5) & (colour <= 1.8) & (g > 9) & (g < 19.5)
        use &= pos.separation(target).arcsec > max(20, 60 * a.ref_min)
        for f in frames:
            use &= inside(f, pos, max(25, (a.sky_out or 0) + 2))
        cand = [i for i in np.argsort(g) if use[i]]
        xyz = pos.cartesian.xyz.value.T                     # unit vectors: distance between two = separation
        iso = []
        for i in cand:
            near = (((xyz - xyz[i]) ** 2).sum(axis=1) < np.radians(sep / 3600) ** 2) & (g < g[i] + dmag)
            if near.sum() == 1:
                iso.append(i)
            if len(iso) >= 300:
                break
        # seeing, from isolated stars that are bright but not saturated
        for f in frames:
            w = []
            for i in iso:
                m = measure(f, pos[i], 4, 6, 10, f["gain"])
                if m and m["snr"] > 30 and m["peak"] < a.saturate:
                    s = fwhm_and_shift(f, pos[i])
                    if s:
                        w.append(s)
                if len(w) >= 25:
                    break
            f["fwhm"] = float(np.median([v[0] for v in w])) if len(w) >= 3 else np.nan
        seeing = np.nanmedian([f["fwhm"] for f in frames]) if any(np.isfinite(f["fwhm"]) for f in frames) else np.nan
        r = a.radius or (1.5 * seeing if np.isfinite(seeing) else 4.0)
        rin, rout = sky_ring(a, r)
        # must look like a star: knots and clusters in a host galaxy are wider than the seeing
        def pointlike(i):
            for f in frames:
                s = fwhm_and_shift(f, pos[i])
                if not s or (np.isfinite(f["fwhm"]) and abs(s[0] / f["fwhm"] - 1) > 0.25):
                    return False
            return True
        for min_snr in (50, 20, 10):
            good = []
            for i in iso:
                ms = [measure(f, pos[i], r, rin, rout, f["gain"]) for f in frames]
                if all(m and m["snr"] >= min_snr and m["peak"] < a.saturate for m in ms) and pointlike(i):
                    good.append(i)
            if len(good) >= a.nref:
                break
        if len(good) >= a.nref:
            break
    if len(good) < 3:
        die("only {} good ref stars found. Make all.reg by hand in DS9 (target first, fk5, degrees), then rerun.\n"
            "If the images are not in ordinary ADU, try --saturate with a higher value.".format(len(good)))
    good.sort(key=lambda i: pos[i].separation(target).arcsec)
    good = good[:a.nref]
    if len(good) < a.nref:
        say("  WARNING: only {} good ref stars found, wanted {}".format(len(good), a.nref))
    for n, i in enumerate(good, 1):
        say("  ref {}: {:.6f} {:.6f}  G={:.2f}  BP-RP={:.2f}  {:.1f}' away".format(
            n, pos[i].ra.deg, pos[i].dec.deg, g[i], colour[i], pos[i].separation(target).arcmin))
    return [target] + [pos[i] for i in good], (r, rin, rout)


# sets the inner and outer radius of the sky annulus
# stops if the radii overlap
def sky_ring(a, r, ring=None):
    """sky annulus (inner, outer): --sky-in/--sky-out first, then the one in all.reg, then 1.5r and 2.5r"""
    ring = ring or (1.5 * r, 2.5 * r)
    rin, rout = a.sky_in or ring[0], a.sky_out or ring[1]
    if not r <= rin < rout:
        die("radii must go aperture <= sky-in < sky-out, but they are {:.2f}\", {:.2f}\", {:.2f}\".\n"
            "Set them with --radius, --sky-in and --sky-out.".format(r, rin, rout))
    return rin, rout


# writes a ds9 region file
# target goes first
def write_reg(path, stars, radii, colours=False):
    with open(path, "w") as fh:
        fh.write("# Region file format: DS9 version 4.1\nfk5\n")
        for k, s in enumerate(stars):
            tag = " # color={} text={{{}}}".format("red" if k == 0 else "green", "TARGET" if k == 0 else "REF%d" % k) if colours else ""
            fh.write('circle({:.8f},{:.8f},{:.3f}"){}\n'.format(s.ra.deg, s.dec.deg, radii[0], tag))
            fh.write('annulus({:.8f},{:.8f},{:.3f}",{:.3f}"){}\n'.format(
                s.ra.deg, s.dec.deg, radii[1], radii[2], " # color=yellow" if colours else ""))


# reads all.reg and checks that the first circle is the target
def read_reg(path, target, a):
    def arcsec(v):
        v = v.strip()
        if v.endswith('"'): return float(v[:-1])
        if v.endswith("'"): return float(v[:-1]) * 60
        return float(v.rstrip("d")) * 3600
    stars, sizes, ring, frame = [], [], None, None
    for line in open(path):
        for part in line.split("#")[0].split(";"):
            part = part.strip()
            word = part.lower()
            if word in ("fk5", "icrs", "j2000", "image", "physical", "galactic", "fk4", "b1950", "detector", "amplifier"):
                frame = word
            m = re.match(r"(circle|annulus)\((.*)\)", part)
            if m:
                if frame not in ("fk5", "icrs", "j2000"):
                    die("{} is in '{}' coordinates. In DS9 save it as ds9 format, fk5, degrees.".format(path, frame))
                v = m.group(2).split(",")
                if m.group(1) == "circle":
                    stars.append(sky(v[0], v[1])); sizes.append(arcsec(v[2]))
                elif ring is None and len(stars) == 1:
                    ring = (arcsec(v[2]), arcsec(v[3]))
    if len(stars) < 4:
        die("{} needs the target plus at least 3 ref stars; found {} circles.".format(path, len(stars)))
    off = stars[0].separation(target).arcsec
    if off > 3:
        die("the first circle in {} is {:.1f}\" from --ra/--dec. The target must come first. "
            "Fix the file, or use --new-refs.".format(path, off))
    if max(sizes) - min(sizes) > 0.01 and not a.radius:
        say("  circles have different radii; using the target's ({:.2f}\") for every star".format(sizes[0]))
    r = a.radius or sizes[0]
    if a.radius or a.sky_in or a.sky_out:
        say("  radii from the command line replace those in all.reg for this run (the file is not changed)")
    return [target] + stars[1:], (r,) + sky_ring(a, r, ring)


# ---------------------------------------------------------------- 5-6 photometry with ABIRLv2
# sends ABIRL's printouts to phot_out/abirl.log
def quiet(fn, *args, log, **kw):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            return fn(*args, **kw)
    finally:
        with open(log, "a") as fh:
            fh.write(buf.getvalue())


# groups frames by filter and runs the two ABIRLv2 functions
def photometry(ab, frames, stars, radii):
    os.makedirs("phot_out", exist_ok=True)
    for old in glob.glob("phot_out/phot-*") + glob.glob("phot_out/mags-*") + glob.glob("phot_out/abirl.log"):
        os.remove(old)
    log = "phot_out/abirl.log"
    for filt in [c for c in FILTERS if any(f["filter"] == c for f in frames)]:
        lab = LABEL.get(filt, filt)
        group = [f for f in frames if f["filter"] == filt]
        for n, f in enumerate(group):
            # leave out refs that fall off this frame
            f["stars"] = [0] + [k for k in range(1, len(stars)) if inside(f, stars[k], radii[2] + 1)]
            write_reg("phot_out/used.reg", [stars[k] for k in f["stars"]], radii)
            with open("phot_out/one.list", "w") as fh:
                fh.write(f["new"] + "\n")
            quiet(ab.simpleApertureDeg, "phot_out/phot-" + lab, "phot_out/one.list", "phot_out/used.reg",
                  ifstart=n, gain=f["gain"], log=log)
        with open("phot_out/phot-{}.list".format(lab), "w") as fh:
            fh.writelines("phot_out/phot-{}-{:06d}\n".format(lab, n) for n in range(len(group)))
        quiet(ab.getMagsTransient, "phot_out/mags-" + lab, "phot_out/phot-{}.list".format(lab), fltr=filt, log=log)
        for n, f in enumerate(group):
            f["mags"] = "phot_out/mags-{}-{:06d}".format(lab, n)
        say("  {}: {} frame(s) done".format(filt, len(group)))
    for tmp in ("phot_out/one.list", "phot_out/used.reg"):
        os.remove(tmp)


# ---------------------------------------------------------------- 7 summary
# gets time and date from header or file name
def obs_time(f):
    h = f["head"]
    try:
        t = Time(h["MJD-OBS"], format="mjd") if "MJD-OBS" in h else Time(h["DATE-OBS"])
        return t.isot
    except Exception:
        d = f["date"]
        return "20{}-{}-{} (from file name)".format(d[:2], d[2:4], d[4:]) if d else ""


# writes results.csv and ref_check.csv, prints a summary to the screen
def summary(frames, stars, radii, a):
    results, checks = [], []
    for f in frames:
        rows = [l.split() for l in open(f["mags"]) if l.strip() and l[0] != "#"]
        zps = np.array([float(r[11]) for r in rows[1:]])
        ok = np.isfinite(zps)
        zp = np.median(zps[ok]) if ok.any() else np.nan
        # err = magErr (the target's own noise); total = totErr (also includes the ref star scatter)
        mag, err, total = float(rows[0][10]), float(rows[0][6]), float(rows[0][12])
        m = measure(f, stars[0], *radii, f["gain"])
        snr = m["snr"] if m else np.nan
        limit = zp - 2.5 * np.log10(3 * m["sky_noise"]) if m and m["sky_noise"] > 0 else np.nan
        notes, resid = [], np.full(len(zps), np.nan)
        for k in np.where(ok)[0]:                      # each ref against the median of the OTHERS
            others = ok.copy(); others[k] = False
            if others.any():
                resid[k] = zps[k] - np.median(zps[others])
        spread = 1.4826 * np.nanmedian(abs(resid)) if ok.any() else np.nan
        for k in range(len(zps)):
            bad = ok[k] and abs(resid[k]) > max(0.1, 3 * spread)
            peak = measure(f, stars[f["stars"][k + 1]], *radii, f["gain"])
            sat = bool(peak and peak["peak"] >= a.saturate)
            name = "REF%d" % f["stars"][k + 1]
            word = "SATURATED?" if sat else "NO MATCH" if not ok[k] else "OUTLIER" if bad else "ok"
            if word != "ok":
                notes.append(name + " " + word)
            checks.append([f["file"], f["filter"], name, rows[k + 1][2], rows[k + 1][3],
                           rows[k + 1][10], "%.3f" % resid[k], word])
        detected = np.isfinite(mag) and snr >= 3
        if not detected:
            notes.insert(0, "NOT DETECTED (<3 sigma), use limit")
        if m and m["peak"] >= a.saturate:
            notes.insert(0, "TARGET SATURATED?")
        if ok.sum() < 3:
            notes.insert(0, "FEWER THAN 3 REFS")
        # do the apertures sit on the stars?
        w = [s for s in (fwhm_and_shift(f, stars[k]) for k in f["stars"][1:]) if s]
        fw = np.median([s[0] for s in w]) if w else np.nan
        shift = np.hypot(np.median([s[1] for s in w]), np.median([s[2] for s in w])) if w else np.nan
        if shift > 0.4 * radii[0]:
            notes.append("apertures {:.1f}\" off the stars, check astrometry".format(shift))
        if fw > radii[0]:
            notes.append("poor seeing for this aperture")
        results.append([f["file"], obs_time(f), f["filter"], "%.3f" % mag if detected else "",
                        "%.3f" % err if detected else "", "%.3f" % total if detected else "", "%.1f" % snr, "%.2f" % limit, "%.3f" % zp,
                        "%.3f" % (np.std(zps[ok]) if ok.any() else np.nan), int(ok.sum()),
                        "%.2f" % fw, "%.2f" % radii[0], f["gain"], "; ".join(notes)])
    with open("results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("file time filter mag mag_err total_err snr limit_3sigma zero_point zp_scatter n_refs fwhm_arcsec aperture_arcsec gain notes".split())
        w.writerows(results)
    with open("ref_check.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("file filter ref ra dec catalogue_mag diff_from_other_refs status".split())
        w.writerows(checks)
    say("\n{:<34} {:<3} {:>7} {:>6} {:>6} {:>6} {:>5}  {}".format("file", "flt", "mag", "err", "snr", "limit", "refs", "notes"))
    for r in results:
        say("{:<34} {:<3} {:>7} {:>6} {:>6} {:>6} {:>5}  {}".format(r[0], r[2], r[3] or "-", r[4] or "-", r[6], r[7], r[10], r[14]))


# runs the whole pipeline in order
def main():
    a = get_args()
    try:
        target = sky(a.ra, a.dec)
    except Exception as e:
        die("could not read --ra/--dec: {}".format(e))
    sys.path.append(os.getcwd())
    try:
        import apiEx
        import ABIRLv2_fixed as ab
    except ImportError as e:
        die("{}. Keep apiEx.py and ABIRLv2_fixed.py in the same folder as run_phot.py".format(e))
    # ask Gaia once per star rather than once per star per frame, and retry network hiccups
    ask, cache = apiEx.gaiaDR3_cone_search, {}
    def cached(ra, dec, rad, **kw):
        key = (round(float(ra), 5), round(float(dec), 5), rad)
        for attempt in range(3):
            if key in cache:
                break
            try:
                cache[key] = ask(ra, dec, rad, **kw)
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(3)
        return cache[key]
    apiEx.gaiaDR3_cone_search = cached

    say("Target {:.6f} {:.6f}".format(target.ra.deg, target.dec.deg))
    say("\n[1/5] Frames")
    frames = find_frames(a)
    say("  " + ", ".join("{} x{}".format(c, sum(f["filter"] == c for f in frames))
                         for c in FILTERS if any(f["filter"] == c for f in frames)))
    say("\n[2/5] Plate solving")
    solve(frames, target, a)
    frames = load(frames, target)
    for f in frames:
        f["gain"] = a.gain or float(f["head"].get("GAIN", 0) or 0) or 1.444
    say("  gain used: " + ", ".join(sorted({str(f["gain"]) for f in frames})) + " e-/ADU")

    say("\n[3/5] Ref stars")
    if os.path.exists("all.reg") and not a.new_refs:
        say("  using your existing all.reg (--new-refs to choose again)")
        stars, radii = read_reg("all.reg", target, a)
    else:
        stars, radii = pick_refs(frames, target, a)
        if os.path.exists("all.reg"):
            backup = "all.reg." + time.strftime("%Y%m%d-%H%M%S")
            os.rename("all.reg", backup)
            say("  old all.reg kept as " + backup)
        write_reg("all.reg", stars, radii, colours=True)
        say("  wrote all.reg")
    say("  aperture {:.2f}\", sky ring {:.2f}\" to {:.2f}\"".format(*radii))

    say("\n[4/5] Photometry")
    photometry(ab, frames, stars, radii)
    say("\n[5/5] Results")
    summary(frames, stars, radii, a)
    say("\nSaved results.csv and ref_check.csv")
    say("Check the stars:  ds9 -fits {} -regions all.reg".format(frames[0]["new"]))


if __name__ == "__main__":
    main()
