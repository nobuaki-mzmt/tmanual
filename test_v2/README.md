# TManual v2 testing workspace

`test0` is a working copy of `test/test0`. Source images were copied, and the
original `tmanual/res.pickle` was imported without changing the source.
The original annotated images and CSV outputs remain in `test/test0/tmanual`
for comparison; they were not mixed into the new measurement session.

```text
test_v2/
  test0/
    images/                         # 25 copied input JPGs
    tmanual/
      measurement_001/
        measurements.tmanual.json  # 25 observations, 134 traced objects
        exports/
          pixels_001/
            observations.csv
            objects.csv
```

Keep JSON inside each numbered measurement session. Use `measurement_002`,
`measurement_003`, etc. for independent annotations or alternative measurements.
For an empty session, select a new output folder in the GUI. For a session based
on existing traces, copy its JSON into the new session first. Each session keeps
its own generated annotation images and exports.

Image paths in the imported document remain basenames for tracing compatibility.
Run metadata records `image_directory` as `../../../images`, relative to the
measurement session directory. This is descriptive metadata; the current GUI
uses the input image folder you select. Image dimensions and SHA-256 hashes
were populated from the copies. Physical calibration remains unset because
the pickle does not contain the real scale length or its unit.

## Open the tracing GUI

From the repository root:

```powershell
.\.venv-v2\Scripts\python.exe -c "import tmanual; tmanual.gui()"
```

Select these folders:

* Input: `C:\Users\nobua\projects_local\tmanual-v2\test_v2\test0\images`
* Output: `C:\Users\nobua\projects_local\tmanual-v2\test_v2\test0\tmanual\measurement_001`
* File extension: `jpg`
* Skip analyzed files: `false` to review the existing annotations.

Choose Measurement. Existing traces should appear. Use the current tracing
controls to review or edit them; subsequent saves update only this new session.
Annotated image outputs will be created in the selected session directory.

## Validate and export

```powershell
.\.venv-v2\Scripts\python.exe -m tmanual validate test_v2/test0/tmanual/measurement_001/measurements.tmanual.json
.\.venv-v2\Scripts\python.exe -m tmanual export test_v2/test0/tmanual/measurement_001/measurements.tmanual.json test_v2/test0/tmanual/measurement_001/exports/pixels_002
```

`pixels_001` contains the initial validated import. Use a new export directory
after editing so the initial export stays available for comparison. Physical
exports require the real scale length and unit to be assigned through the
storage API; no value was inferred from the old analysis CSVs.
