#!/usr/bin/env python3
"""Convert the rows of the removed entity ApproximatedFunctionDerivative (docs/DefinitionOwnership.md, Samples).

Input: the entity XML that the version with the entity exported: the derivative rows with their ApproximatedFunction,
ApproximatedFunctionSample, TrajectoryPoint, MathModelData, and the Vector, Matrix and Tensor records with components.
Output: a seed file for this version, a function per series. The input and the old rows are never changed.

    python3 -I convert_function_derivatives.py export.xml                                    # preview: what each group becomes
    python3 -I convert_function_derivatives.py export.xml --kind FN1=measured --kind FN2=computed --seed new.xml --report report.json
    ... --undo undo.sql                                                                      # the deletes that take the new records away

A group is one function, order, meaning (purposeEnumId) and shape. What the rows do not say is asked, never guessed: whether
a derivative was measured or computed (--kind), an order that is missing, two values in one row, a value that a series
cannot hold. Such a group is refused whole, with the reason, and the exit code is 1. The ids are computed from the group and
the sample, so that another run gives the same file and a second load changes nothing.
"""
import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from xml.sax.saxutils import quoteattr

P = 'moqui.math.'
KINDS = {'measured': 'AftMeasuredDerivative', 'computed': 'AftNumericalDerivative'}
COMPONENTS = {'Vector': ('VectorComponent', 'vectorId', ('dimensionIndex',)),
              'Matrix': ('MatrixComponent', 'matrixId', ('rowIndex', 'colIndex')),
              'Tensor': ('TensorElement', 'tensorId', ('linearIndex',))}
TABLES = {'VectorComponent': 'vector_component', 'Vector': 'vector', 'MatrixComponent': 'matrix_component', 'Matrix': 'matrix',
          'ApproximatedFunctionSample': 'approximated_function_sample', 'ApproximatedFunction': 'approximated_function'}

# the framework exports an entity under its short alias when it has one
ALIASES = {'approxFunctions': 'ApproximatedFunction', 'vectors': 'Vector', 'matrices': 'Matrix', 'tensors': 'Tensor'}


class Refused(Exception):
    pass


def read(text):
    """Records by short entity name: the attributes and the text elements of each."""
    if '<!DOCTYPE' in text or '<!ENTITY' in text:
        raise ValueError('a document type or entity declaration is not read')
    out = defaultdict(list)
    for e in ET.fromstring(text):
        name = e.tag.rsplit('}', 1)[-1].rsplit('.', 1)[-1]
        out[ALIASES.get(name, name)].append({**e.attrib, **{c.tag: c.text or '' for c in e if not len(c) and not c.attrib}})
    return out


def number(value, what):
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise Refused(f'{what} has no number') from None
    if x != x or x in (float('inf'), float('-inf')):
        raise Refused(f'{what} is not finite')
    return x


class Export:
    def __init__(self, records):
        self.records = records
        self.by_id = {n: {r[k]: r for r in records[n]} for n, k in
                      [('ApproximatedFunction', 'approximatedFunctionId'), ('Vector', 'vectorId'), ('Matrix', 'matrixId'), ('Tensor', 'tensorId')]}
        self.samples = {(r['approximatedFunctionId'], r['approximatedFunctionSampleId']): r for r in records['ApproximatedFunctionSample']}
        # (value, units per second): pointTimeOffsetMicros since 29 December 2026, pointTimeOffsetMillis in older exports.
        self.times = {(r['approximatedFunctionId'], r['approximatedFunctionSampleId']):
                      (r['pointTimeOffsetMicros'], 1e6) if r.get('pointTimeOffsetMicros') else (r['pointTimeOffsetMillis'], 1e3)
                      for r in records['TrajectoryPoint'] if r.get('pointTimeOffsetMicros') or r.get('pointTimeOffsetMillis')}
        self.parts = defaultdict(list)
        for entity, (component, key, _) in COMPONENTS.items():
            for r in records[component]:
                self.parts[entity, r[key]].append(r)
        self.files = {r['tensorId'] for r in records['TensorContent']}

    def components(self, entity, rid):
        """The components in order, whole: none missing, each a number."""
        if rid not in self.by_id[entity]:
            raise Refused(f'{entity} {rid} is not in the export')
        fields = COMPONENTS[entity][2]
        rows = sorted(self.parts[entity, rid], key=lambda r: [int(r[f]) for f in fields])
        if not rows:
            raise Refused(f'{entity} {rid} has no components' + (': its values are in a file' if rid in self.files else ''))
        if len({r.get('componentTypeEnumId') if entity != 'Tensor' else None for r in rows}) > 1:
            raise Refused(f'{entity} {rid} has components of several types')
        for r in rows:
            number(r.get('realValue'), f'a component of {entity} {rid}')
            if r.get('imaginaryValue') and float(r['imaginaryValue']) != 0:
                raise Refused(f'{entity} {rid} has an imaginary part')
        return rows

    def vector(self, rid):
        rows = self.components('Vector', rid)
        if [int(r['dimensionIndex']) for r in rows] != list(range(len(rows))):
            raise Refused(f'Vector {rid}: its indices are not 0 to {len(rows) - 1}')
        return rows

    def abscissa(self, function, sample):
        """The time of a trajectory's point in seconds, else the first component of the sample's vector."""
        if (function, sample) in self.times:
            value, per_second = self.times[function, sample]
            return number(value, f'the time of {function} {sample}') / per_second
        row = self.samples[function, sample]
        if any(f == function for f, _ in self.times):
            raise Refused(f'sample {sample} has no time, which other points have')
        if not row.get('sampleVectorId'):
            raise Refused(f'sample {sample} has no abscissa')
        rows = self.vector(row['sampleVectorId'])
        if len(rows) == 1 and not (row.get('sampleMatrixId') or row.get('sampleParameterId')):
            raise Refused(f'sample {sample} has no abscissa')
        return float(rows[0]['realValue'])

    def value(self, row):
        """The value of a derivative row: its shape and its components, of a vector or of a matrix."""
        given = [k for k in ('derivativeVectorId', 'derivativeMatrixId', 'derivativeTensorId') if row.get(k)]
        if len(given) != 1:
            raise Refused(f'row {row["approximatedFunctionDerivativeId"]} has ' + (f'several values ({", ".join(given)})' if given else 'no value'))
        rid = row[given[0]]
        if given[0] == 'derivativeVectorId':
            parts = self.vector(rid)
            return (len(parts),), parts, None
        if given[0] == 'derivativeMatrixId':
            parts, m = self.components('Matrix', rid), self.by_id['Matrix'][rid]
            shape = (int(m['rows']), int(m['cols']))
            if [(int(r['rowIndex']), int(r['colIndex'])) for r in parts] != [(i, j) for i in range(shape[0]) for j in range(shape[1])]:
                raise Refused(f'Matrix {rid}: its components are not those of {shape[0]} × {shape[1]}')
            return shape, parts, m
        tensor = self.by_id['Tensor'].get(rid, {})
        shape = [int(d) for d in tensor.get('shape', '').strip('[]').split(',') if d.strip()]
        if len(shape) != 1:
            raise Refused(f'Tensor {rid} of shape {tensor.get("shape")}: a sample holds a vector or a matrix, and it is not flattened')
        parts = self.components('Tensor', rid)
        if [int(r['linearIndex']) for r in parts] != list(range(shape[0])):
            raise Refused(f'Tensor {rid}: its elements are not those of its shape')
        return tuple(shape), parts, None


def new_id(prefix, *key):
    return prefix + hashlib.sha256('\x1f'.join(str(k) for k in key).encode()).hexdigest()[:30]


def convert(text, kinds):
    """(records, report). `kinds`: function id -> measured or computed; '*' for every function."""
    x, out, report = Export(read(text)), [], {'groups': [], 'rows': {}}
    groups = defaultdict(list)
    for r in x.records['ApproximatedFunctionDerivative']:
        groups[r['approximatedFunctionId'], r.get('derivativeOrder', ''), r.get('purposeEnumId', '')].append(r)
    for (function, order, purpose), rows in sorted(groups.items()):
        entry = {'approximatedFunctionId': function, 'derivativeOrder': order or None, 'purposeEnumId': purpose or None, 'rows': len(rows)}
        report['groups'].append(entry)
        try:
            made, entry_of_row = series(x, function, order, purpose, rows, kinds)
        except Refused as e:
            entry.update(status='refused', reason=str(e))
            report['rows'].update({r['approximatedFunctionDerivativeId']: {'refused': str(e)} for r in rows})
            continue
        out += made
        entry.update(status='converted', newFunctionId=made[0][1]['approximatedFunctionId'])
        uoms = sorted({d['uomId'] for d in x.records['MathModelData'] if d.get('approximatedFunctionId') == function and d.get('uomId')})
        if uoms:
            entry['unit'] = f'the original is in {", ".join(uoms)}: the unit of the derivative is for the MathModelData that will link it'
        report['rows'].update(entry_of_row)
    n = len(x.records['ApproximatedFunctionDerivative'])
    refused = sum('refused' in r for r in report['rows'].values())
    report['summary'] = {'rows': n, 'converted': n - refused, 'refused': refused}
    if len(report['rows']) != n:
        raise ValueError('approximatedFunctionDerivativeId is not unique in the export')
    return out, report


def series(x, function, order, purpose, rows, kinds):
    if function not in x.by_id['ApproximatedFunction']:
        raise Refused('the function is not in the export')
    original = x.by_id['ApproximatedFunction'][function]
    if not order or int(order) < 1:
        raise Refused('the order is missing')
    if int(original.get('parametrizationDegree') or 1) != 1:
        raise Refused('the function is of several variables')
    kind = kinds.get(function) or kinds.get('*')
    if not kind:
        raise Refused(f'measured or computed? give --kind {function}=measured or --kind {function}=computed')
    by_sample = {}
    report = {}
    for r in sorted(rows, key=lambda r: r['approximatedFunctionDerivativeId']):
        sample = r['approximatedFunctionSampleId']
        if (function, sample) not in x.samples:
            raise Refused(f'sample {sample} is not in the export')
        shape, parts, matrix = x.value(r)
        error = [float(c['realValue']) for c in x.vector(r['errorVectorId'])] if r.get('errorVectorId') else None
        what = (shape, [float(c['realValue']) for c in parts], error)
        if sample in by_sample:
            if by_sample[sample][0] != what:
                raise Refused(f'sample {sample} has two different values')
        else:
            by_sample[sample] = (what, r, parts, matrix)
        report[r['approximatedFunctionDerivativeId']] = sample
    if len({w[0][0] for w in by_sample.values()}) > 1:
        raise Refused('the values have several shapes')
    errors = [w[0][2] for w in by_sample.values()]
    if any(e is None for e in errors) and any(errors):
        raise Refused('some samples have an error and others none')
    if len({len(e) for e in errors if e is not None}) > 1:
        raise Refused('the errors have several sizes')
    ordered = sorted(by_sample.items(), key=lambda s: int(x.samples[function, s[0]]['sequenceNum']))
    at = [x.abscissa(function, s) for s, _ in ordered]
    if any(b <= a for a, b in zip(at, at[1:])):
        raise Refused('the abscissas do not increase')

    # the parent is the original curve, and the order is with respect to it
    root, absolute = original.get('parentFunctionId') or function, int(original.get('derivativeOrder') or 0) + int(order)
    key = (function, order, purpose)
    fid = new_id('AFD', *key)
    made = [('ApproximatedFunction', {
        'approximatedFunctionId': fid, 'interpolationEnumId': original.get('interpolationEnumId'), 'purposeEnumId': original.get('purposeEnumId'),
        'vectorSpaceEnumId': original['vectorSpaceEnumId'], 'codomainTypeEnumId': 'AfctMatrix' if ordered[0][1][3] else 'AfctVector',
        'parametrizationDegree': '1', 'dataStorageEnumId': 'AfdsPointTable', 'parentFunctionId': root,
        'approximatedFunctionTypeEnumId': KINDS[kind], 'derivativeOrder': str(absolute), 'name': original.get('name'),
        'description': f'From the point derivatives of {function}' + (f', {purpose}' if purpose else '')})]
    if errors[0] is not None:
        mid = new_id('AFE', *key)
        # a table of errors, a row per sample: no space (Language.md 8.3)
        made.insert(0, ('Matrix', {'matrixId': mid, 'rows': str(len(errors)), 'cols': str(len(errors[0])), 'name': 'errors, a row per sample'}))
        made[1:1] = [('MatrixComponent', {'matrixComponentId': new_id('AFE', mid, i, j), 'matrixId': mid, 'rowIndex': str(i), 'colIndex': str(j), 'realValue': repr(e)})
                     for i, (_, w) in enumerate(ordered) for j, e in enumerate(w[0][2])]
        next(r for n, r in made if n == 'ApproximatedFunction')['errorMatrixId'] = mid
    for (sample, (_, row, parts, matrix)), t in zip(ordered, at):
        vid = new_id('AFV', *key, sample)
        values = [] if matrix else [(c['realValue'], c.get('componentTypeEnumId')) for c in parts]
        made.append(('Vector', {'vectorId': vid, 'dimension': str(1 + len(values))}))
        made += [('VectorComponent', {'vectorComponentId': new_id('AFV', vid, i), 'vectorId': vid, 'dimensionIndex': str(i), 'realValue': v, 'componentTypeEnumId': c})
                 for i, (v, c) in enumerate([(repr(t), values[0][1] if values else None), *values])]
        sid = x.samples[function, sample]
        made.append(('ApproximatedFunctionSample', {
            'approximatedFunctionId': fid, 'approximatedFunctionSampleId': sample, 'sampleCode': sid['sampleCode'], 'sequenceNum': sid['sequenceNum'],
            'sampleTypeEnumId': 'AfstSampledPoint' if kind == 'measured' else 'AfstCalculatedPoint', 'sampleVectorId': vid,
            'sampleMatrixId': row.get('derivativeMatrixId')}))
    # the function first in the report, whatever the records it needs
    made.sort(key=lambda m: m[0] != 'ApproximatedFunction')
    return made, {r: {'approximatedFunctionId': fid, 'approximatedFunctionSampleId': s} for r, s in report.items()}


ORDER = ['Vector', 'VectorComponent', 'Matrix', 'MatrixComponent', 'ApproximatedFunction', 'ApproximatedFunctionSample']


def seed(records):
    lines = [f'    <{P}{n} ' + ' '.join(f'{k}={quoteattr(v)}' for k, v in r.items() if v not in (None, '')) + '/>'
             for n, r in sorted(records, key=lambda m: ORDER.index(m[0]))]
    return '<?xml version="1.0" encoding="UTF-8"?>\n<entity-facade-xml type="seed">\n' + '\n'.join(lines) + '\n</entity-facade-xml>\n'


def undo(records):
    key = {'Vector': ['vectorId'], 'VectorComponent': ['vectorComponentId'], 'Matrix': ['matrixId'], 'MatrixComponent': ['matrixComponentId'],
           'ApproximatedFunction': ['approximatedFunctionId'], 'ApproximatedFunctionSample': ['approximatedFunctionId', 'approximatedFunctionSampleId']}
    column = lambda f: ''.join('_' + c.lower() if c.isupper() else c for c in f)
    quote = lambda v: "'" + v.replace("'", "''") + "'"
    rows = sorted(records, key=lambda m: -ORDER.index(m[0]))
    return 'BEGIN;\n' + ''.join(f'DELETE FROM {TABLES[n]} WHERE ' + ' AND '.join(f'{column(f)} = {quote(r[f])}' for f in key[n]) + ';\n' for n, r in rows) + 'COMMIT;\n'


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('export')
    a.add_argument('--kind', action='append', default=[], metavar='FUNCTION=measured|computed', help='or only measured|computed, for every function')
    for f in ('--seed', '--report', '--undo'):
        a.add_argument(f)
    o = a.parse_args()
    kinds = {}
    for k in o.kind:
        function, _, kind = k.rpartition('=')
        if kind not in KINDS:
            a.error(f'--kind {k}: measured or computed')
        kinds[function or '*'] = kind
    with open(o.export, encoding='utf-8') as f:
        records, report = convert(f.read(), kinds)
    for g in report['groups']:
        print(f"{g['approximatedFunctionId']} order {g['derivativeOrder']} {g['purposeEnumId'] or ''}: {g['rows']} rows, {g['status']}"
              + (f": {g['reason']}" if 'reason' in g else f" to {g['newFunctionId']}" + (f" ({g['unit']})" if 'unit' in g else '')))
    print('{rows} rows: {converted} converted, {refused} refused'.format(**report['summary']))
    for path, content in [(o.seed, lambda: seed(records)), (o.undo, lambda: undo(records)), (o.report, lambda: json.dumps(report, indent=1, ensure_ascii=False))]:
        if path:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content())
    sys.exit(1 if report['summary']['refused'] else 0)


if __name__ == '__main__':
    main()
