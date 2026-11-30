# PlateWeave · Press bench

PlateWeave compares independently scanned spot-color films. Open the synthetic Night Garden sample or import a reference film, other color films and an optional photograph of a proof. Original byte streams are retained alongside EXIF-oriented working images. The proof photo and the films have different source roles.

1. Select an original tab and mark a frame, line or known ruler span on the image. The Pixel tool reads the clicked original.
2. Use **Registration marks** to inspect crosses, then **Paired registration fit** to mark the matching points yourself. The fit reports each supported source pair and its residual. Save and adopt the placement to use it in the composite and paired source tools.
3. Use the **Film** inspections to measure coverage, overlap, closed openings, thin strokes, bridges or clear edges. **Color plate composite** previews the registered layers and keeps unobserved pixels transparent by default.
4. Use the **Pressure wheel ticket** to sign one locked two-wheel carriage setting whose swept bands keep clear of every solid run on the Plate transfer line. Reopen the saved ticket and use **Verify returned photo** to read the first-piece wheel marks on the current Actual proof photo and check the second complete mark against the signed right wheel center.
5. Use the **Paper** and **Texture** tools to check a blank area, the control strip, actual luma transects and dot or screen structure. **Tone control strip**, **Paper base** and the screen examples have specific sample settings.
6. Save work to the job. The library can compare two saved inspections or make a ZIP of their original bytes, PNG evidence, tables and reading files.
7. Mark a ruler, then run **Press sheet** or **Matched film set**. Save the result to download the physical PDF or film bundle. Print at actual size and check the marked 25 mm span before relying on placement.

## Run locally

```sh
docker compose up -d --build
```

Open [127.0.0.1:19938](http://127.0.0.1:19938/). The named volume retains jobs, oriented images and original bytes. To stop the container use `docker compose stop`. To restart it use `docker compose up -d`. The install source can be set with the `PLATEWEAVE_PIP_INDEX` Docker build argument. The alternative host launch is `./start.sh` in Python 3.11 or 3.12 with the locked requirements installed.

## Input and interpretation

- The bench accepts single-frame PNG, JPEG, TIFF, WebP and BMP originals. Limits are 20 MiB, 24–3400 pixels on each side and 4.8 million pixels per original. Most high-memory operations require a smaller work frame.
- Calibrated physical readings assume a planar source at fixed magnification. The browser identifies sample assets as synthetic.
- Registered reads map from the reference through the currently selected transform. Interpolation requires original opaque support. An original pixel remains addressable by its oriented coordinates.
- Subtractive ink color is an RGB proofing preview. Camera-relative color and density are useful as comparative image measurements. Press profiles and ink calibration must be established separately.
- PDF crop lines and dimensions use the marked physical ruler. Unsupported PDF areas appear as paper white. The native PNG is the source for an evidence mask.
- A local library holds up to 96 jobs, 220 original files and 120 readings per job. Export packages can include up to 16 readings and 64 MiB of retained original data.
