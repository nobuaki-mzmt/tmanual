"""Versioned, validated measurement persistence independent of the tracing UI."""
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import tempfile
from datetime import datetime, timezone
from uuid import uuid4, uuid5, NAMESPACE_URL

SCHEMA_VERSION = '1.0'
DOCUMENT_NAME = 'measurements.tmanual.json'
STATUSES = {'unannotated', 'in_progress', 'complete', 'skipped', 'needs_review'}


class ValidationError(ValueError):
    """Malformed or unsupported measurement data."""


def _require(condition, message):
    if not condition:
        raise ValidationError(message)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _point(value):
    return isinstance(value, list) and len(value) == 2 and all(_number(x) for x in value)


def _timestamp(value):
    try:
        return isinstance(value, str) and datetime.fromisoformat(value).utcoffset() is not None
    except (ValueError, TypeError):
        return False


def _json_value(value):
    if value is None or type(value) in (str, bool):
        return True
    if type(value) in (int, float):
        return _number(value)
    if isinstance(value, list):
        return all(_json_value(x) for x in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_value(v) for k, v in value.items())
    return False


def validate(document):
    """Validate without normalizing or changing the document; return it."""
    _require(isinstance(document, dict), 'document must be an object')
    _require(document.get('schema_version') == SCHEMA_VERSION, 'unsupported schema_version')
    _require(_text(document.get('document_id')), 'document_id is required')
    for key in ('created_at', 'updated_at'):
        _require(_timestamp(document.get(key)), key + ' must include a timezone')
    _require(isinstance(document.get('provenance'), list), 'provenance must be a list')
    for event in document['provenance']:
        _require(isinstance(event, dict) and _text(event.get('action'))
                 and _timestamp(event.get('at')) and isinstance(event.get('details'), dict)
                 and _json_value(event['details']), 'invalid provenance event')
    _require(isinstance(document.get('runs'), list), 'runs must be a list')
    run_ids = set()
    for run in document['runs']:
        _require(isinstance(run, dict) and _text(run.get('run_id')), 'invalid run_id')
        _require(run['run_id'] not in run_ids, 'duplicate run_id')
        run_ids.add(run['run_id'])
        _require(_text(run.get('label')) and isinstance(run.get('metadata'), dict)
                 and _json_value(run['metadata']), 'invalid run label/metadata')
    _require(isinstance(document.get('observations'), list), 'observations must be a list')
    observation_ids, pairs = set(), set()
    for obs in document['observations']:
        _require(isinstance(obs, dict) and _text(obs.get('observation_id')), 'invalid observation_id')
        context = obs['observation_id']
        _require(context not in observation_ids, 'duplicate observation_id: ' + context)
        observation_ids.add(context)
        _require(_text(obs.get('run_id')) and obs['run_id'] in run_ids, context + ': unknown run_id')
        _require(type(obs.get('sequence_index')) is int, context + ': sequence_index must be integer')
        pair = (obs['run_id'], obs['sequence_index'])
        _require(pair not in pairs, context + ': duplicate run/sequence pair')
        pairs.add(pair)
        image = obs.get('image')
        _require(isinstance(image, dict) and _text(image.get('path')), context + ': invalid image path')
        for key in ('width', 'height'):
            _require(key in image and (image[key] is None or
                     (type(image[key]) is int and image[key] > 0)), context + ': invalid image ' + key)
        digest = image.get('sha256')
        _require('sha256' in image and (digest is None or (isinstance(digest, str) and
                 len(digest) == 64 and all(c in '0123456789abcdef' for c in digest))), context + ': invalid image hash')
        _require(_point(obs.get('reference_point')), context + ': invalid reference_point')
        _require(isinstance(obs.get('annotation_status'), str) and obs['annotation_status'] in STATUSES,
                 context + ': invalid annotation_status')
        _require(isinstance(obs.get('notes'), str), context + ': notes must be text')
        cal = obs.get('calibration')
        _require(isinstance(cal, dict), context + ': invalid calibration')
        endpoints = cal.get('pixel_points')
        _require(isinstance(endpoints, list) and len(endpoints) == 2 and
                 all(_point(p) for p in endpoints), context + ': invalid calibration pixel_points')
        _require('physical_length' in cal and 'unit' in cal, context + ': incomplete calibration')
        length, unit = cal['physical_length'], cal['unit']
        _require((length is None and unit is None) or (_number(length) and length > 0 and
                 _text(unit) and endpoints[0] != endpoints[1]), context + ': invalid physical calibration')
        _require(isinstance(obs.get('objects'), list), context + ': objects must be a list')
        object_ids = set()
        for obj in obs['objects']:
            _require(isinstance(obj, dict) and _text(obj.get('object_id')), context + ': invalid object_id')
            _require(obj['object_id'] not in object_ids, context + ': duplicate object_id')
            object_ids.add(obj['object_id'])
            _require(obj.get('kind') == 'polyline', context + ': unsupported object kind')
            _require(isinstance(obj.get('points'), list) and len(obj['points']) >= 1 and
                     all(_point(p) for p in obj['points']), context + ': invalid polyline points')
        _require(obs['annotation_status'] != 'skipped' or not obs['objects'], context + ': skipped image has objects')
    _require(_json_value(document), 'document contains non-JSON or nonfinite values')
    return document


def _now():
    return datetime.now(timezone.utc).isoformat()


def new_document():
    now = _now()
    return dict(schema_version=SCHEMA_VERSION, document_id=str(uuid4()),
                created_at=now, updated_at=now, runs=[], observations=[], provenance=[])


def add_event(document, action, **details):
    document['provenance'].append(dict(action=action, at=_now(), details=details))


def _atomic_write(path, content, *, overwrite=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temp, path)
        else:
            # Hard-link creation is exclusive even when another writer races us.
            os.link(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def save_document(document, path, *, overwrite=True):
    """Atomic validated save; return saved copy including its new provenance event."""
    validate(document)
    saved = copy.deepcopy(document)
    saved['updated_at'] = _now()
    add_event(saved, 'save', schema_version=SCHEMA_VERSION)
    validate(saved)
    content = (json.dumps(saved, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    _atomic_write(path, content, overwrite=overwrite)
    return saved


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, 'duplicate JSON key: ' + key)
        result[key] = value
    return result


def load_document(path):
    with open(path, encoding='utf-8') as handle:
        try:
            document = json.load(handle, object_pairs_hook=_unique_keys)
        except (ValueError, UnicodeError) as exc:
            raise ValidationError('invalid measurement JSON: ' + str(exc)) from exc
    return validate(document)


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {('numpy', 'ndarray'), ('numpy', 'dtype'),
                   ('_codecs', 'encode'),
                   ('numpy.core.multiarray', '_reconstruct'), ('numpy.core.multiarray', 'scalar'),
                   ('numpy._core.multiarray', '_reconstruct'), ('numpy._core.multiarray', 'scalar'),
                   ('numpy.core.numeric', '_frombuffer'), ('numpy._core.numeric', '_frombuffer')}
        if (module, name) not in allowed:
            raise ValidationError('unsupported pickle global: ' + module + '.' + name)
        # NumPy 2 module aliases also work when importing into NumPy 1.
        return super().find_class(module.replace('numpy._core', 'numpy.core'), name)


def _plain(value):
    # NumPy is needed only for NumPy-based legacy data, not ordinary JSON work.
    if type(value).__module__.startswith('numpy'):
        if getattr(getattr(value, 'dtype', None), 'hasobject', False):
            raise ValidationError('object arrays are not supported')
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(x) for x in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValidationError('unsupported legacy value: ' + type(value).__name__)


def from_legacy(data):
    """Normalize the known legacy layout without mutating the supplied data."""
    data = _plain(data)
    _require(isinstance(data, list) and len(data) == 3 and all(isinstance(x, list) for x in data),
             'legacy document must contain three lists')
    _require(len(data[0]) == len(data[1]) == len(data[2]), 'legacy parallel lists differ in length')
    document = new_document()
    for run_id, sequence, row in zip(*data):
        _require(isinstance(row, list) and len(row) in (7, 8), 'unsupported legacy image record')
        if len(row) == 8:
            row = row[:5] + row[6:]
        name, inner_id, inner_seq, reference, tunnels, scale, flag = row
        _require(_text(run_id) and type(sequence) is int and run_id == inner_id and
                 type(inner_seq) is int and sequence == inner_seq, 'legacy outer/inner identity mismatch')
        _require(type(flag) is int and flag in (0, 1), 'unsupported legacy annotation flag')
        _require(isinstance(tunnels, list), 'legacy tunnels must be a list')
        if not any(run['run_id'] == run_id for run in document['runs']):
            document['runs'].append(dict(run_id=run_id, label=run_id, metadata={}))
        identity = json.dumps([run_id, sequence])
        document['observations'].append(dict(
            observation_id=str(uuid5(NAMESPACE_URL, 'tmanual:' + identity)), run_id=run_id,
            sequence_index=sequence, image=dict(path=name, sha256=None, width=None, height=None),
            reference_point=reference, annotation_status=('complete' if flag else
                ('in_progress' if tunnels else 'unannotated')), notes='',
            calibration=dict(pixel_points=scale, physical_length=None, unit=None),
            objects=[dict(object_id='tunnel-' + str(i), kind='polyline', points=points)
                     for i, points in enumerate(tunnels)]))
    return validate(document)


def read_legacy_pickle(path):
    """Read only; restricted constructor allowlist followed by layout validation."""
    content = Path(path).read_bytes()
    try:
        data = _LegacyUnpickler(io.BytesIO(content)).load()
    except (pickle.UnpicklingError, EOFError, AttributeError, TypeError, ValueError) as exc:
        raise ValidationError('invalid legacy pickle: ' + str(exc)) from exc
    document = from_legacy(data)
    add_event(document, 'legacy_import', source_name=Path(path).name,
              source_sha256=hashlib.sha256(content).hexdigest(), adapter_version=SCHEMA_VERSION,
              obsolete_node_field_ignored=any(len(row) == 8 for row in data[2]))
    return document


def import_legacy_pickle(source, destination):
    source, destination = Path(source), Path(destination)
    _require(source.resolve() != destination.resolve(), 'import destination must differ from source')
    if destination.exists():
        raise FileExistsError(destination)
    document = read_legacy_pickle(source)
    return save_document(document, destination, overwrite=False)


def to_legacy(document):
    """Fresh NumPy geometry for the existing GUI; JSON remains authoritative."""
    import numpy as np
    validate(document)
    result = [[], [], []]
    for obs in document['observations']:
        result[0].append(obs['run_id'])
        result[1].append(obs['sequence_index'])
        result[2].append([obs['image']['path'], obs['run_id'], obs['sequence_index'],
                          np.array(obs['reference_point']),
                          [np.array(obj['points']) for obj in obs['objects']],
                          [np.array(p) for p in obs['calibration']['pixel_points']],
                          int(obs['annotation_status'] in {'complete', 'skipped'})])
    return result


def load_output_document(out_dir):
    """Prefer JSON; legacy fallback never upgrades or writes during a read."""
    out_dir = Path(out_dir)
    if (out_dir / DOCUMENT_NAME).exists():
        return load_document(out_dir / DOCUMENT_NAME)
    if (out_dir / 'res.pickle').exists():
        return read_legacy_pickle(out_dir / 'res.pickle')
    return new_document()


def save_tracing_output(data, out_dir, *, status=None, identity=None):
    """Merge GUI geometry into the canonical document, retaining rich metadata."""
    incoming = from_legacy(data)
    document = load_output_document(out_dir)
    previous = {(o['run_id'], o['sequence_index']): o for o in document['observations']}
    run_ids = {r['run_id'] for r in document['runs']}
    for run in incoming['runs']:
        if run['run_id'] not in run_ids:
            document['runs'].append(run)
            run_ids.add(run['run_id'])
    for obs in incoming['observations']:
        key = (obs['run_id'], obs['sequence_index'])
        # The GUI saves all rows but only the active image was edited.
        if identity is not None and key != identity and key in previous:
            continue
        old = previous.get(key)
        if old:
            merged = copy.deepcopy(old)
            merged['reference_point'] = obs['reference_point']
            merged['objects'] = obs['objects']
            for i, obj in enumerate(merged['objects']):
                if i < len(old['objects']):
                    obj['object_id'] = old['objects'][i]['object_id']
            merged['image']['path'] = obs['image']['path']
            if merged['calibration']['pixel_points'] != obs['calibration']['pixel_points']:
                # Changing the scale invalidates the physical length assignment.
                merged['calibration'] = obs['calibration']
            obs = merged
        if key == identity and status is not None:
            obs['annotation_status'] = status
        if old:
            document['observations'][document['observations'].index(old)] = obs
        else:
            document['observations'].append(obs)
    return save_document(document, Path(out_dir) / DOCUMENT_NAME)
