"""The conversion of the old derivative rows, against values worked out by hand: python3 -m unittest discover scripts/tests"""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import convert_function_derivatives as c  # noqa: E402

LEGACY = (ROOT / 'test/fixtures/legacy/function_derivatives.xml').read_text(encoding='utf-8')
KINDS = {'*': 'computed', 'LEG_SPEED': 'measured'}


def curve(records, fid):
    """(header, [(sequence, vector, matrix id)]) of a new function."""
    header = next(r for n, r in records if n == 'ApproximatedFunction' and r['approximatedFunctionId'] == fid)
    vector = lambda vid: [float(r['realValue']) for n, r in records if n == 'VectorComponent' and r['vectorId'] == vid]
    samples = [(int(r['sequenceNum']), vector(r['sampleVectorId']), r.get('sampleMatrixId')) for n, r in records
               if n == 'ApproximatedFunctionSample' and r['approximatedFunctionId'] == fid]
    return header, samples


class Conversion(unittest.TestCase):
    def setUp(self):
        self.records, self.report = c.convert(LEGACY, KINDS)
        self.groups = {g['approximatedFunctionId']: g for g in self.report['groups']}

    def of(self, function):
        return curve(self.records, self.groups[function]['newFunctionId'])

    def test_every_row_is_accounted_for(self):
        rows = set(re.findall(r'approximatedFunctionDerivativeId="([^"]+)"', LEGACY))
        self.assertEqual(set(self.report['rows']), rows)
        self.assertEqual(self.report['summary'], {'rows': 16, 'converted': 9, 'refused': 7})

    def test_a_trajectory_keeps_its_times_order_and_errors_and_a_row_stored_twice_is_one_sample(self):
        header, samples = self.of('LEG_JOINTS')
        self.assertEqual(samples, [(1, [0, 0, -1], None), (2, [0.1, 0.2, -1], None), (3, [0.3, 0.6, -1], None)])
        self.assertEqual((header['parentFunctionId'], header['derivativeOrder'], header['approximatedFunctionTypeEnumId']),
                         ('LEG_JOINTS', '1', 'AftNumericalDerivative'))
        errors = {(r['rowIndex'], r['colIndex']): float(r['realValue']) for n, r in self.records
                  if n == 'MatrixComponent' and r['matrixId'] == header['errorMatrixId']}
        self.assertEqual(errors, {('0', '0'): .001, ('0', '1'): 0, ('1', '0'): .002, ('1', '1'): 0, ('2', '0'): .003, ('2', '1'): 0})
        self.assertEqual(self.report['rows']['LEG_D2'], self.report['rows']['LEG_D2B'])
        self.assertIn('LEN_m', self.groups['LEG_JOINTS']['unit'])

    def test_an_export_in_microseconds_gives_the_same_times(self):
        micros = re.sub(r'pointTimeOffsetMillis="(\d+)"', lambda m: f'pointTimeOffsetMicros="{int(m.group(1)) * 1000}"', LEGACY)
        self.assertNotIn('pointTimeOffsetMillis', micros)
        records, report = c.convert(micros, KINDS)
        self.assertEqual(report, self.report)

    def test_matrices_stay_matrices_with_their_meaning(self):
        header, samples = self.of('LEG_POSE')
        self.assertEqual(samples, [(1, [0], 'LEG_T1'), (2, [1], 'LEG_T2'), (3, [2], 'LEG_T3')])
        self.assertEqual(header['codomainTypeEnumId'], 'AfctMatrix')
        self.assertIn('AfdpTangentMatrix', header['description'])

    def test_the_order_is_with_respect_to_the_original_curve(self):
        header, samples = self.of('LEG_SPEED')
        self.assertEqual((header['parentFunctionId'], header['derivativeOrder'], header['approximatedFunctionTypeEnumId']),
                         ('LEG_JOINTS', '3', 'AftMeasuredDerivative'))
        self.assertEqual(samples, [(1, [0, 8], None), (2, [1, 9], None)])
        self.assertEqual(header['codomainTypeEnumId'], 'AfctVector')       # a list of one, not a number

    def test_what_the_rows_do_not_say_is_refused_with_the_reason(self):
        reasons = {f: g.get('reason', '') for f, g in self.groups.items()}
        for f, said in {'LEG_WIDE': 'not flattened', 'LEG_BOTH': 'several values', 'LEG_TWO': 'two different values', 'LEG_NO_ORDER': 'order is missing',
                        'LEG_COMPLEX': 'imaginary part', 'LEG_GAP': 'indices are not 0 to 0'}.items():
            self.assertIn(said, reasons[f])
        without = c.convert(LEGACY, {'LEG_SPEED': 'measured'})[1]
        self.assertIn('measured or computed?', next(g['reason'] for g in without['groups'] if g['approximatedFunctionId'] == 'LEG_JOINTS'))
        self.assertEqual(without['summary']['converted'], 2)

    def test_times_that_do_not_increase_or_are_partial_are_refused(self):
        for change, said in [(('pointTimeOffsetMillis="300"', 'pointTimeOffsetMillis="100"'), 'do not increase'),
                             ((' pointTimeOffsetMillis="300"', ''), 'has no time'), (('pointTimeOffsetMillis="300"', 'pointTimeOffsetMillis="NaN"'), 'not finite')]:
            self.assertEqual(LEGACY.count(change[0]), 1)
            report = c.convert(LEGACY.replace(*change), KINDS)[1]
            self.assertIn(said, next(g['reason'] for g in report['groups'] if g['approximatedFunctionId'] == 'LEG_JOINTS'))

    def test_another_run_gives_the_same_file_whatever_the_order_of_the_rows(self):
        head, *lines, end = re.sub(r'<!--.*?-->', '', LEGACY.split('<entity-facade-xml type="seed">')[1], flags=re.S).strip().splitlines()
        back = '<entity-facade-xml type="seed">' + '\n'.join(reversed([head, *lines])) + end
        rows = lambda records: sorted((n, sorted((k, v) for k, v in r.items() if v)) for n, r in records)
        self.assertEqual(rows(c.convert(back, KINDS)[0]), rows(self.records))
        # the file that test/MathLegacy.spec.js loads
        self.assertEqual((ROOT / 'test/fixtures/legacy/function_derivatives_converted.xml').read_text(encoding='utf-8'), c.seed(self.records))

    def test_an_export_names_entities_by_their_short_alias(self):
        exported = LEGACY
        for alias, name in {'approxFunctions': 'ApproximatedFunction', 'vectors': 'Vector', 'matrices': 'Matrix', 'tensors': 'Tensor'}.items():
            exported = exported.replace(f'<moqui.math.{name} ', f'<{alias} ')
        self.assertNotEqual(exported, LEGACY)
        self.assertEqual(c.convert(exported, KINDS), (self.records, self.report))

    def test_ids_are_unique_and_fit(self):
        keys = [(n, r.get({'Vector': 'vectorId', 'VectorComponent': 'vectorComponentId', 'Matrix': 'matrixId', 'MatrixComponent': 'matrixComponentId',
                           'ApproximatedFunction': 'approximatedFunctionId'}.get(n, '')) or (r['approximatedFunctionId'], r['approximatedFunctionSampleId']))
                for n, r in self.records]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all(len(k) <= 40 for _, k in keys if isinstance(k, str)))

    def test_the_command_previews_and_fails_while_something_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            run = subprocess.run([sys.executable, '-I', str(ROOT / 'scripts/convert_function_derivatives.py'),
                                  str(ROOT / 'test/fixtures/legacy/function_derivatives.xml'), '--kind', 'computed', '--kind', 'LEG_SPEED=measured',
                                  '--undo', d + '/undo.sql'], capture_output=True, text=True)
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertIn('16 rows: 9 converted, 7 refused', run.stdout)
            sql = Path(d + '/undo.sql').read_text()
            self.assertEqual(sql.count('DELETE FROM'), len(self.records))
            self.assertNotIn('LEG_T1', sql)        # an old matrix is used, and stays


if __name__ == '__main__':
    unittest.main()
