"""Basic validated exports; no network or experiment-specific inference."""
import csv
import io
import json
import math
from pathlib import Path

from tmanual.storage import ValidationError, validate, _atomic_write


def _length(points):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def export_json(document, path):
    validate(document)
    content = (json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    _atomic_write(path, content, overwrite=False)
    return Path(path)


def export_csv(document, out_dir, *, physical=False):
    """Write observations.csv and objects.csv to a new directory.

    Refuse incomplete annotations, invalid lengths, missing physical calibration,
    and existing destinations before creating any export files.
    """
    validate(document)
    observations, objects = [], []
    common = ['document_id', 'run_id', 'observation_id', 'sequence_index', 'image_path', 'annotation_status']
    for obs in document['observations']:
        context = obs['observation_id']
        if obs['annotation_status'] not in {'complete', 'skipped'}:
            raise ValidationError(context + ': export requires complete or skipped annotation')
        factor, unit = 1.0, 'px'
        if physical and obs['annotation_status'] != 'skipped':
            cal = obs['calibration']
            if cal['physical_length'] is None:
                raise ValidationError(context + ': physical export requires calibration')
            span = _length(cal['pixel_points'])
            if not math.isfinite(span) or span <= 0:
                raise ValidationError(context + ': invalid calibration span')
            factor = cal['physical_length'] / span
            if not math.isfinite(factor) or factor <= 0:
                raise ValidationError(context + ': invalid physical scale')
            unit = cal['unit']
        elif physical:
            unit = ''  # skipped: no measurement, no invented physical unit
        base = [document['document_id'], obs['run_id'], context, obs['sequence_index'],
                obs['image']['path'], obs['annotation_status']]
        total = 0.0
        for index, obj in enumerate(obs['objects']):
            length_px = _length(obj['points'])
            if len(obj['points']) < 2 or length_px <= 0 or not math.isfinite(length_px):
                raise ValidationError(context + ': degenerate trace ' + obj['object_id'])
            length = length_px * factor
            if not math.isfinite(length):
                raise ValidationError(context + ': nonfinite exported length')
            total += length
            objects.append(base + [obj['object_id'], index, len(obj['points']), length, unit])
        if not math.isfinite(total):
            raise ValidationError(context + ': nonfinite total length')
        observations.append(base + [len(obs['objects']),
                                    '' if obs['annotation_status'] == 'skipped' else total, unit])
    tables = [('observations.csv', common + ['object_count', 'total_length', 'unit'], observations),
              ('objects.csv', common + ['object_id', 'object_index', 'point_count', 'length', 'unit'], objects)]
    contents = []
    for name, header, rows in tables:
        stream = io.StringIO(newline='')
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
        contents.append((name, stream.getvalue().encode('utf-8')))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        for name, content in contents:
            _atomic_write(out_dir / name, content, overwrite=False)
    except Exception:
        # Only this newly created export directory and our own files are removed.
        for name, _ in contents:
            (out_dir / name).unlink(missing_ok=True)
        out_dir.rmdir()
        raise
    return [out_dir / name for name, _ in contents]
