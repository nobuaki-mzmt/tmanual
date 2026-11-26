"""Synthetic fixtures only: never update existing research measurements."""
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tmanual.storage import (DOCUMENT_NAME, ValidationError, from_legacy,
    import_legacy_pickle, load_document, load_output_document, new_document,
    read_legacy_pickle, save_document, save_tracing_output, to_legacy, validate)
from tmanual.exports import export_csv, export_json


def legacy(old=False):
    rows = [
        ['run_A_1.jpg', 'run_A', 1, np.array([2, 3]),
         [np.array([[0, 0], [3, 4]]), np.array([[3, 4], [3, 10]])],
         [np.array([0, 0]), np.array([10, 0])], 1],
        ['run_A_2.jpg', 'run_A', 2, np.array([2, 3]), [], [[0, 0], [0, 0]], 1],
        ['B_1.jpg', 'B', 1, np.array([0, 0]), [np.array([[1, 1], [4, 5]])], [[0, 0], [10, 0]], 1]]
    if old:
        for row in rows:
            row.insert(5, [np.array([[0, 0], [3, 4]])])
    return [['run_A', 'run_A', 'B'], [1, 2, 1], rows]


class MeasurementsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.document = from_legacy(legacy())

    def tearDown(self):
        self.temp.cleanup()

    def pickle_file(self, data=None, protocol=4):
        source = self.root / 'res.pickle'
        source.write_bytes(pickle.dumps(data if data is not None else legacy(), protocol=protocol))
        return source

    def test_roundtrip_metadata_geometry_and_multiple_runs(self):
        self.document['runs'][0]['metadata'] = {'observer': 'Example', 'nested': [None, True, 4]}
        self.document['observations'][0]['notes'] = 'two separate tunnels'
        before = copy.deepcopy(self.document)
        saved = save_document(self.document, self.root / DOCUMENT_NAME)
        self.assertEqual(self.document, before)
        self.assertEqual(load_document(self.root / DOCUMENT_NAME), saved)
        self.assertEqual([len(o['objects']) for o in saved['observations']], [2, 0, 1])
        self.assertEqual(len(saved['runs']), 2)
        adapted = to_legacy(saved)
        np.testing.assert_array_equal(adapted[2][0][4][1], legacy()[2][0][4][1])
        adapted[2][0][4][1][0][0] = 999
        self.assertEqual(saved['observations'][0]['objects'][1]['points'][0][0], 3)

    def test_invalid_document_does_not_replace_saved_file(self):
        destination = self.root / DOCUMENT_NAME
        save_document(self.document, destination)
        original = destination.read_bytes()
        bad = copy.deepcopy(self.document)
        bad['observations'][0]['objects'][0]['points'][0][0] = float('nan')
        with self.assertRaises(ValidationError):
            save_document(bad, destination)
        self.assertEqual(destination.read_bytes(), original)
        with patch('tmanual.storage.os.replace', side_effect=OSError('simulated interrupted replace')):
            with self.assertRaises(OSError):
                save_document(self.document, destination)
        self.assertEqual(destination.read_bytes(), original)
        self.assertEqual(list(self.root.iterdir()), [destination])

    def test_validation_rejects_versions_links_duplicates_and_bad_geometry(self):
        cases = [lambda d: d.update(schema_version='2.0'),
                 lambda d: d['observations'][0].update(run_id='missing'),
                 lambda d: d['observations'].append(copy.deepcopy(d['observations'][0])),
                 lambda d: d['observations'][0].update(sequence_index=True),
                 lambda d: d['observations'][0].update(annotation_status='unknown'),
                 lambda d: d['observations'][0]['objects'][0].update(points=[[1, 2, 3]]),
                 lambda d: d['observations'][0]['calibration'].update(physical_length=0, unit='mm'),
                 lambda d: d['observations'][0].update(annotation_status='skipped'),
                 lambda d: d['observations'][0]['objects'].append(copy.deepcopy(d['observations'][0]['objects'][0])),
                 lambda d: d.update(created_at='2026-10-07T00:00:00')]
        for change in cases:
            bad = copy.deepcopy(self.document)
            change(bad)
            with self.subTest(change=change), self.assertRaises(ValidationError):
                validate(bad)

    def test_load_rejects_duplicate_keys_and_nonfinite_json(self):
        destination = self.root / DOCUMENT_NAME
        destination.write_text('{"schema_version":"1.0","schema_version":"1.0"}')
        with self.assertRaises(ValidationError):
            load_document(destination)
        bad = copy.deepcopy(self.document)
        bad['observations'][0]['reference_point'] = [float('inf'), 0]
        destination.write_text(json.dumps(bad))
        with self.assertRaises(ValidationError):
            load_document(destination)

    def test_legacy_import_is_non_destructive_including_old_node_layout(self):
        for old in (False, True):
            for protocol in (2, 4, 5):
                with self.subTest(old=old, protocol=protocol):
                    source = self.pickle_file(legacy(old), protocol)
                    original, timestamp = source.read_bytes(), source.stat().st_mtime_ns
                    destination = self.root / ('import-%s-%s.json' % (old, protocol))
                    imported = import_legacy_pickle(source, destination)
                    self.assertEqual(source.read_bytes(), original)
                    self.assertEqual(source.stat().st_mtime_ns, timestamp)
                    self.assertEqual(imported['provenance'][0]['details']['source_sha256'], hashlib.sha256(original).hexdigest())
                    self.assertEqual(imported['provenance'][0]['details']['obsolete_node_field_ignored'], old)
                    self.assertIsNone(imported['observations'][0]['calibration']['physical_length'])
                    self.assertEqual(len(imported['observations'][0]['objects']), 2)
                    with self.assertRaises(FileExistsError):
                        import_legacy_pickle(source, destination)
                    with self.assertRaises(ValidationError):
                        import_legacy_pickle(source, source)

    def test_empty_import_and_malformed_layout(self):
        self.assertEqual(from_legacy([[], [], []])['observations'], [])
        bad = legacy()
        bad[0].pop()
        with self.assertRaises(ValidationError):
            from_legacy(bad)
        bad = legacy()
        bad[2][0][1] = 'wrong'
        with self.assertRaises(ValidationError):
            from_legacy(bad)
        source = self.pickle_file([[], [], []])
        self.assertEqual(read_legacy_pickle(source)['observations'], [])
        source.write_bytes(b'not a pickle')
        with self.assertRaises(ValidationError):
            read_legacy_pickle(source)

    def test_arbitrary_pickle_constructor_and_object_arrays_rejected(self):
        marker = self.root / 'executed.txt'
        class Dangerous:
            def __reduce__(self):
                return (eval, ("__import__('pathlib').Path(%r).write_text('executed')" % str(marker),))
        source = self.pickle_file(Dangerous())
        with self.assertRaises(ValidationError):
            read_legacy_pickle(source)
        self.assertFalse(marker.exists())
        bad = legacy()
        bad[2][0][3] = np.array([1, 2], dtype=object)
        source = self.pickle_file(bad)
        with self.assertRaises(ValidationError):
            read_legacy_pickle(source)

    def test_tracing_save_preserves_rich_records_and_skipped_status(self):
        self.document['observations'][0]['notes'] = 'keep me'
        self.document['observations'][0]['calibration'].update(physical_length=5, unit='mm')
        self.document['observations'][1]['annotation_status'] = 'skipped'
        self.document['observations'][0]['objects'][0]['object_id'] = 'custom-id'
        save_document(self.document, self.root / DOCUMENT_NAME)
        data = to_legacy(self.document)
        data[2][2][4].append(np.array([[4, 5], [6, 5]]))
        saved = save_tracing_output(data, self.root, status='complete', identity=('B', 1))
        self.assertEqual(saved['observations'][0], self.document['observations'][0])
        self.assertEqual(saved['observations'][1]['annotation_status'], 'skipped')
        self.assertEqual(len(saved['observations'][2]['objects']), 2)
        data = to_legacy(saved)
        data[2][0][4][0][1] = [6, 8]
        saved = save_tracing_output(data, self.root, status='complete', identity=('run_A', 1))
        self.assertEqual(saved['observations'][0]['objects'][0]['object_id'], 'custom-id')
        self.assertEqual(saved['observations'][0]['notes'], 'keep me')
        self.assertEqual(saved['observations'][0]['calibration']['physical_length'], 5)
        data[2][0][5] = [[0, 0], [20, 0]]
        saved = save_tracing_output(data, self.root, status='complete', identity=('run_A', 1))
        self.assertIsNone(saved['observations'][0]['calibration']['physical_length'])

    def test_gui_save_legacy_fallback_json_precedence_and_no_pickle_writes(self):
        from tmanual.measurement import output_measurement
        from tmanual.image import ImgData
        source = self.pickle_file(legacy(True))
        original = source.read_bytes()
        document = load_output_document(self.root)
        self.assertFalse((self.root / DOCUMENT_NAME).exists())
        data = to_legacy(document)
        image = ImgData(None, data[2][0])
        image.tunnel.append(np.array([[0, 0], [10, 0]]))
        with patch.object(ImgData, 'image_output'):
            output_measurement(image, None, data, str(self.root), 1, 1, False)
        self.assertEqual(source.read_bytes(), original)
        loaded = load_output_document(self.root)
        edited = next(o for o in loaded['observations'] if o['run_id'] == 'run_A' and o['sequence_index'] == 1)
        self.assertEqual(len(edited['objects']), 3)
        self.assertEqual(loaded['provenance'][0]['action'], 'legacy_import')
        source.write_bytes(b'broken legacy file: JSON must take precedence')
        self.assertEqual(load_output_document(self.root), loaded)
        skip = ImgData('C_1.jpg', file_extension='jpg')
        with patch.object(ImgData, 'image_output'):
            output_measurement(skip, None, data, str(self.root), 1, 1, False, annotation_status='skipped')
        self.assertEqual(load_output_document(self.root)['observations'][-1]['annotation_status'], 'skipped')

    def test_postanalysis_reads_old_pickle_and_json_without_rewriting(self):
        from tmanual.postanalysis import postanalysis
        source = self.pickle_file(legacy(True))
        original = source.read_bytes()
        for use_json in (False, True):
            if use_json:
                save_document(self.document, self.root / DOCUMENT_NAME)
            result = postanalysis(str(self.root) + os.sep, str(self.root) + os.sep,
                                  10, 10, False, False, 1, 1, False, False)
            self.assertEqual(result, 'Post-analysis finished')
            self.assertEqual(source.read_bytes(), original)
            with (self.root / 'df_tunnel.csv').open(newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual(float(rows[0]['tunnel_length']), 5)

    def test_reference_shift_preserves_multiple_tunnel_lengths(self):
        from tmanual.image import ImgData
        image = ImgData(None, to_legacy(self.document)[2][0])
        lengths_before, scale_before = image.measure_tunnel_length(10)
        image.change_ref(np.array([12, 13]))
        lengths_after, scale_after = image.measure_tunnel_length(10)
        self.assertEqual(lengths_before, [5, 6])
        self.assertEqual(lengths_after, lengths_before)
        self.assertEqual(scale_before, scale_after)
        self.assertEqual(len(image.tunnel), 2)

    def test_headless_api_does_not_load_ui_dependencies(self):
        result = subprocess.run([sys.executable, '-c',
            "import tmanual.storage, tmanual.exports, sys; "
            "assert not any(x in sys.modules for x in ('cv2', 'FreeSimpleGUI', 'pyautogui', 'numpy'))"],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_public_gui_entry_point_restores_callable_api(self):
        # Import the GUI on a fresh process without creating windows.
        result = subprocess.run([sys.executable, '-c',
            "import tmanual, importlib; entry = tmanual.gui; "
            "module = importlib.import_module('tmanual.gui'); module.gui = lambda: None; "
            "entry(); assert callable(tmanual.gui); assert callable(tmanual.measurement); "
            "assert callable(tmanual.postanalysis)"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_exports_pixel_physical_empty_and_skipped(self):
        self.document['observations'][1]['annotation_status'] = 'skipped'
        for obs in self.document['observations']:
            if obs['annotation_status'] == 'complete':
                obs['calibration'].update(physical_length=2, unit='mm')
        pixel = export_csv(self.document, self.root / 'pixels')
        physical = export_csv(self.document, self.root / 'physical', physical=True)
        with pixel[0].open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(float(rows[0]['total_length']), 11)
        self.assertEqual(rows[0]['unit'], 'px')
        self.assertEqual(rows[1]['total_length'], '')
        with physical[1].open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        self.assertAlmostEqual(float(rows[0]['length']), 1)
        self.assertAlmostEqual(float(rows[1]['length']), 1.2)
        self.assertEqual(rows[0]['unit'], 'mm')
        self.assertEqual(len(rows), 3)
        with self.assertRaises(FileExistsError):
            export_csv(self.document, self.root / 'physical')
        target = export_json(self.document, self.root / 'portable.json')
        self.assertEqual(load_document(target), self.document)
        with self.assertRaises(FileExistsError):
            export_json(self.document, target)
        empty_complete = from_legacy([['A'], [0], [['A_0.jpg', 'A', 0, [0, 0], [], [[0, 0], [0, 0]], 1]]])
        paths = export_csv(empty_complete, self.root / 'absence')
        with paths[0].open(newline='') as handle:
            self.assertEqual(next(csv.DictReader(handle))['total_length'], '0.0')

    def test_export_validation_prevents_partial_output(self):
        with self.assertRaises(ValidationError):
            export_csv(self.document, self.root / 'missing-scale', physical=True)
        self.assertFalse((self.root / 'missing-scale').exists())
        for status in ('unannotated', 'in_progress', 'needs_review'):
            bad = copy.deepcopy(self.document)
            bad['observations'][0]['annotation_status'] = status
            with self.assertRaises(ValidationError):
                export_csv(bad, self.root / status)
            self.assertFalse((self.root / status).exists())
        for points in ([[0, 0]], [[0, 0], [0, 0]]):
            bad = copy.deepcopy(self.document)
            bad['observations'][0]['objects'][0]['points'] = points
            with self.assertRaises(ValidationError):
                export_csv(bad, self.root / 'degenerate')
            self.assertFalse((self.root / 'degenerate').exists())

    def test_cli_import_validate_export(self):
        source = self.pickle_file()
        destination = self.root / DOCUMENT_NAME
        commands = [('import-legacy', str(source), str(destination)),
                    ('validate', str(destination)),
                    ('export', str(destination), str(self.root / 'cli-export'))]
        for args in commands:
            result = subprocess.run([sys.executable, '-m', 'tmanual', *args], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run([sys.executable, '-m', 'tmanual', 'export', str(destination),
                                 str(self.root / 'cli-physical'), '--physical'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn('requires calibration', result.stderr)


if __name__ == '__main__':
    unittest.main()
