# TManual measurement schema 1.0

Milestone 1 uses UTF-8 JSON (`measurements.tmanual.json`) as the canonical
measurement document. This is a proposal implemented by `tmanual.storage` and
enforced at every save, load, import, and export boundary. Unsupported versions
are rejected; future migrations must be explicit and preserve the source.

## Record structure

* `schema_version`: exactly `"1.0"`.
* `document_id`: stable UUID; `created_at` and `updated_at`: timezone-aware ISO
  timestamps. `provenance`: ordered events with `action`, `at`, and `details`.
* `runs`: records with unique `run_id`, human-readable `label`, and JSON
  `metadata`. A legacy specimen ID becomes a run ID, without inferring an
  experiment, treatment, elapsed time, or NSF-specific meaning.
* `observations`: records with unique `observation_id`, a valid `run_id`,
  integer `sequence_index`, and `image` (`path`, optional `sha256`, optional
  positive integer `width`/`height`). Run/sequence pairs are unique. Paths are
  references, not embedded images; unknown dimensions/hashes remain null.
* Each observation has `reference_point` `[x,y]`, `annotation_status`, `notes`,
  `calibration`, and an ordered `objects` list. Coordinates are finite numbers
  in original-image pixels, x right/y down, before reference-point subtraction.
  No bounds assumption is made when dimensions are unknown.
* Each object has an observation-local unique `object_id`, `kind` (`polyline`),
  and ordered `points` (`[[x,y], ...]`). Order and separate tunnels survive
  round trips. A single-point trace is retained but rejected by length exports.
  IDs identify records, not inferred biological identities across images.
* `calibration` has exactly two `pixel_points`, plus `physical_length` and
  `unit`, either both null or a finite positive length and nonempty unit.
  Coincident endpoints with unknown physical length represent unset scaling;
  assigned physical calibration requires distinct endpoints. No default mm
  value is invented during import. Reference points and scale points are kept
  independently.

## Status and provenance

Statuses are `unannotated`, `in_progress`, `complete`, `skipped`, or
`needs_review`. A skipped observation has no objects. Empty complete observations
are valid measured absences. Legacy flags 0 and 1 map to unannotated and complete;
the old format cannot distinguish a skipped frame from a completed empty frame.
New GUI skips are recorded explicitly. Legacy 0 records containing traces map to
in_progress. Imports record source basename, SHA-256, adapter version, and the
fact that any obsolete node field was ignored. Import events persist across GUI
edits; saves append events and preserve existing notes/metadata/calibration.

## Persistence and compatibility

Writes validate first, then replace via a temporary file in the destination
directory. Loading never writes. The GUI prefers canonical JSON, otherwise
reads a legacy pickle into memory. On its next save it writes JSON only. No
legacy pickle is rewritten. Post-analysis also reads through this adapter; its
existing general-purpose network calculations remain available.

The importer accepts only the known three-list layout and seven-field image
records, or eight-field records with the obsolete node field at index 5.
Outer IDs/sequences must match the records. NumPy arrays are normalized to JSON
numbers. A restricted unpickler permits only the NumPy globals required by this
format, rejects arbitrary object constructors and object arrays, and validates
the resulting document (including the codec helper used by protocol-2 NumPy
pickles). Import trusted local measurement files only; the
restriction is not a resource-exhaustion sandbox. Source bytes are never changed,
and import destinations must not already exist or name the source.

## Validated exports

JSON export is a validated portable document. CSV exports provide one row per
observation (including empty/skipped frames) and one row per traced object,
linked by document/run/observation/object IDs and including status. Lengths are
computed from raw polylines, never stored as authoritative annotations. Default
lengths are pixels. Physical export requires a positive calibration with distinct
endpoints for every complete observation; units are explicit per row. Exports
reject incomplete observations and degenerate traces, report the observation
ID, validate the entire document before producing files, and refuse to overwrite
existing outputs. No network inference or project-specific analysis is part of
these exports. Existing legacy post-analysis remains a separate compatibility
feature with its original scaling semantics.

## Milestone limits

The click/zoom/undo/previous-frame workflow remains intact. Rich metadata and
physical calibration can be supplied through the storage API; this milestone
does not add GUI editors for them. Images are not copied or hashed implicitly.
There is no concurrent-writer locking, cross-frame tunnel identity inference,
or research-pipeline integration. The standalone legacy distribution is unchanged.
