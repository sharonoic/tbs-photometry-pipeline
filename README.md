# tbs-photometry-pipeline

A photometry pipeline designed for the [UBC Thunderbird South Telescope](https://thunderbirdsouth.phas.ubc.ca/) that utilizes ABIRLv2.py. It aims to shorten the original labour-intensive photometry process. Photometry measurements are then published to the Transient Name Server. 

All in one command: plate solving, reference star selection, measurement, and calibration against Gaia DR3.

## Files

Keep these together in one single folder (eg. `~/tbs/scripts/`):

- `run_phot.py`: script of the pipeline
- `ABIRLv2_fixed.py`: main photometry script file
- `apiEx.py`: Gaia lookup

## Needs

- Python 3 with `numpy` and `astropy`
- Internet connection (for Gaia)
- `solve-field` with index files for your part of the sky, unless you use `--use-wcs`
- DS9

## Image name requirement

The filter is read from the file name, straight after the date:
eg. 

    at2026anfy_261215I.fits   ->   I

`B V R I` are Johnson-Cousins and `g r i` are Sloan. Capitals matter for R/r and I/i.
(Note: TBS only utilizes BVRI; gri are useful for other telescopes such as the Plaskett)

## Run

In the folder with your images, using the TNS coordinates:
 
```bash
python3 ~/tbs/scripts/run_phot.py --ra 97.991138 --dec -64.088759
```
 
If the images already have sky coordinates in their headers, skip plate solving:
 
```bash
python3 ~/tbs/scripts/run_phot.py --ra 97.991138 --dec -64.088759 --use-wcs
```
 
To run only some images, put their names right after `run_phot.py`.

## Check the stars
 
```bash
/Applications/SAOImageDS9.app/Contents/MacOS/ds9 -fits solved/IMAGE_NAME.new -regions all.reg
```
 
Red is the target, green are the reference stars, yellow are the sky rings.
 
To change them, edit in DS9, save over `all.reg` (ds9 format, fk5, degrees, target first), and run the same command again.

## Output
 
| File | What it is |
|---|---|
| `results.csv` | One line per image: magnitude, errors, 3-sigma limit, notes |
| `ref_check.csv` | How well each reference star agrees with the others |
| `all.reg` | Target and reference stars |
| `solved/` | Images with sky coordinates, and the solve-field logs |
| `phot_out/` | Raw ABIRLv2 output |
 
Each run replaces `results.csv`, `ref_check.csv` and `phot_out/`.
 
**Errors:** `mag_err` is the target's own noise only. `total_err` also includes the scatter between reference stars.

## Options
 
| Option | What it does | Default |
|---|---|---|
| `--radius` | Aperture radius, arcsec | 1.5 x seeing |
| `--sky-in`, `--sky-out` | Sky ring, arcsec | 1.5 x and 2.5 x aperture |
| `--nref` | Number of reference stars | 8 |
| `--new-refs` | Pick reference stars again | off |
| `--ref-min` | Keep reference stars this far from the target, arcmin | 0 |
| `--use-wcs` | Use the coordinates in the image header | off |
| `--resolve` | Plate solve again | off |
| `--scale-low`, `--scale-high` | Pixel scale range, arcsec/pixel | 0.5, 0.7 |
| `--filter` | Set the filter for every image in the run | from file name |
| `--gain` | Gain, e-/ADU | image header, else 1.444 |
| `--saturate` | Saturation level, ADU | 50000 |
 
Once `all.reg` exists, it uses its aperture and sky ring unless you set them on the command line.

## Notes column
 
| Note | Meaning |
|---|---|
| `NOT DETECTED` | Below 3 sigma: report `limit_3sigma` |
| `TARGET SATURATED?` | Don't trust the magnitude |
| `REF# SATURATED?` or `OUTLIER` | Still used in the zero point: delete it from `all.reg` and rerun |
| `REF# NO MATCH` | No usable Gaia match or flux: ignored |
| `FEWER THAN 3 REFS` | Weak calibration: add reference stars |
| `apertures ... off the stars` | Coordinates are slightly off: plate solve again |
| `poor seeing for this aperture` | Use a bigger `--radius` |
 
The notes don't catch crowding or host galaxy light, so always look in DS9.
