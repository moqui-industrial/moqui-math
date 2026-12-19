#!/usr/bin/env python3
"""Rehearse the upgrade of docs/DefinitionOwnership.md on a database of its own, made and removed by this script.

    python3 -I scripts/rehearse_upgrade.py            # from the component, in an MR Moqui tree with target/release/moqui
    ... --moqui PATH   another binary        --old COMMIT   the version to start from        --keep   leave the directory

Processes of the server one after the other on the same database, with the specs of scripts/upgrade/:

1. old      the entities and the seed of the old version; the old rows are loaded and exported by it; then before_load.sql,
            twice: the NOT NULL stops a link without a model, and is dropped
   (this script then converts the export with convert_function_derivatives.py)
2. upgrade  `moqui load` of the seed of this version on the old tables, which adds the columns; then, in another process,
            the conversion is loaded, undone with undo.sql and loaded again; a definition alone, its instance and
            models with data files are stored; models are trained
3. restart  a new process reads and runs by id what the second wrote: no source text exists anywhere;
            it predicts with what the second learned

Only the files of the component that the commit has are used for the old version; the binary is the one of today, so what is
rehearsed is the schema, the records and the export, not the old engines. Nothing of the runtime of the tree is read
but its components and conf: no database, no .env.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

COMPONENT = Path(__file__).resolve().parent.parent
OLD = '501b703~1'       # the last version where MathModelData.mathModelId is NOT NULL; it has ApproximatedFunctionDerivative
KINDS = ['computed', 'LEG_SPEED=measured']      # as scripts/tests/test_convert_function_derivatives.py


def npy(descr, shape, data):
    header = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}"
    header += ' ' * (63 - (10 + len(header)) % 64) + '\n'
    return b'\x93NUMPY\x01\x00' + struct.pack('<H', len(header)) + header.encode() + data


def data_files(folder):
    """One file per dtype, with values each of them holds exactly, and the manifest of their checksums."""
    folder.mkdir(parents=True)
    halves = [1.5, -2.25, 0.5, 1024.0]
    files = {f'{name}.npy': npy(descr, (2, 2), struct.pack('<4' + code, *halves))
             for name, descr, code in (('f16', '<f2', 'e'), ('f32', '<f4', 'f'), ('f64', '<f8', 'd'))}
    edge = 2 ** 53 - 1
    files['i64.npy'] = npy('<i8', (2, 2), struct.pack('<4q', edge, -edge, 3, -4))
    for name, content in files.items():
        (folder / name).write_bytes(content)
    (folder / 'manifest.json').write_text(json.dumps({'checksums': {n: hashlib.sha256(c).hexdigest() for n, c in files.items()}}))


def same_conversion(path):
    """What the old version exported converts to the records of the fixture written by hand: ids, values and shapes."""
    def records(p):
        out = {}
        for e in ET.parse(p).getroot():
            row = {k: float(v) if k in ('realValue', 'sequenceNum', 'dimension') else v for k, v in e.attrib.items()}
            out[e.tag, row.get('approximatedFunctionId'), row.get('approximatedFunctionSampleId'),
                next((row[k] for k in ('vectorComponentId', 'matrixComponentId', 'vectorId', 'matrixId') if k in row), None)] = row
        if len(out) != len(ET.parse(p).getroot()):
            sys.exit(f'{p}: two records with one key')
        return out
    got, expected = records(path), records(COMPONENT / 'test/fixtures/legacy/function_derivatives_converted.xml')
    # parentFunctionId came after the version exported here: to it LEG_SPEED is a function of its own, not the first
    # derivative of LEG_JOINTS, so its second derivative is of order 2 of LEG_SPEED and not 3 of LEG_JOINTS
    speed = next(v for v in expected.values() if v.get('parentFunctionId') == 'LEG_JOINTS' and v['derivativeOrder'] == '3')
    speed.update(parentFunctionId='LEG_SPEED', derivativeOrder='2')
    differ = [k for k in got.keys() | expected.keys() if got.get(k) != expected.get(k)]
    if differ:
        sys.exit('the export converts to other records than the fixture: '
                 + '; '.join(f'{k}: {got.get(k)} / {expected.get(k)}' for k in differ[:5]))
    print(f'--- conversion: {len(got)} records, the same as the fixture')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = COMPONENT.parents[3]
    a.add_argument('--moqui', default=str(root / 'target/release/moqui'))
    a.add_argument('--old', default=OLD)
    a.add_argument('--keep', action='store_true')
    o = a.parse_args()
    work = Path(tempfile.mkdtemp(prefix='mathup-'))
    try:
        rehearse(o, root, work)
    finally:
        if o.keep:
            print(f'kept: {work}')
        else:
            shutil.rmtree(work, ignore_errors=True)


def rehearse(o, root, work):
    source, old, exchange = work / 'source', work / 'old' / 'moqui-math', work / 'exchange'
    addon = source / 'components/addon'
    for d in (addon, old, exchange):
        d.mkdir(parents=True)
    archive = subprocess.run(['git', '-C', str(COMPONENT), 'archive', o.old], check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as t:
        t.extractall(old, filter='data')
    shutil.copy(COMPONENT / 'test/fixtures/legacy/function_derivatives.xml', exchange / 'legacy.xml')
    shutil.copy(COMPONENT / 'scripts/upgrade/before_load.sql', exchange)
    (source / 'conf').symlink_to(root / 'runtime/conf')
    for name in ('components.xml', 'base'):
        (source / 'components' / name).symlink_to(root / 'runtime/components' / name)
    if (root / 'runtime/install').is_dir():
        (source / 'install').symlink_to(root / 'runtime/install')
    (addon / 'moqui-math').symlink_to(old)
    specs = addon / 'math-upgrade'
    (specs / 'test').mkdir(parents=True)
    (specs / 'component.xml').write_text('<component name="math-upgrade" version="1.0.0"><depends-on name="moqui-math"/></component>\n')

    def moqui(name, runtime, *arguments):
        env = {**os.environ, 'MOQUI_RUNTIME': str(runtime), 'MOQUI_CONF': str(root / 'runtime/conf/MoquiDevConf.xml')}
        r = subprocess.run([o.moqui, *arguments], cwd=work, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        # a load that skips a file it cannot store still ends with 0
        failed = r.returncode != 0 or 'data files failed to load' in r.stdout
        lines = [x for x in r.stdout.splitlines() if x.strip() and (failed or not (' WARN ' in x or ' INFO ' in x or x.startswith('     ')))]
        print(f'--- {name}: {"FAILED" if failed else "ok"}', *lines, sep='\n', flush=True)
        if failed:
            sys.exit(f'{name} failed')
        return r.stdout

    def stage(name, runtime, *options):
        spec = 'Upgrade' + name.capitalize()
        text = (COMPONENT / f'scripts/upgrade/{name}.js').read_text().replace('@EXCHANGE@', exchange.as_uri())
        (specs / f'test/{spec}.spec.js').write_text(text)
        out, features = moqui(name, runtime, 'test', 'math-upgrade', '--spec', spec, *options), text.count('\nfeature(')
        if f'{features} passed' not in out:
            sys.exit(f'{name}: {features} features expected')

    stage('old', source, '--db', 'fresh', '--keep')
    kept = [d for d in (source / 'tmp').iterdir() if d.name.startswith('mt-') and (d / 'db').is_dir()]
    if len(kept) != 1:
        sys.exit(f'expected one database, found {kept}')
    runtime = kept[0]
    shutil.copy(runtime / 'export/export.xml', exchange)

    command = [sys.executable, '-I', str(COMPONENT / 'scripts/convert_function_derivatives.py'), str(exchange / 'export.xml')]
    for k in KINDS:
        command += ['--kind', k]
    for n in ('seed', 'report', 'undo'):
        command += [f'--{n}', str(exchange / {'seed': 'converted.xml', 'report': 'report.json', 'undo': 'undo.sql'}[n])]
    if subprocess.run(command).returncode != 1:
        sys.exit('the fixture has rows that must be refused')
    same_conversion(exchange / 'converted.xml')

    link = runtime / 'components/addon/moqui-math'
    link.unlink()
    link.symlink_to(COMPONENT)
    data_files(runtime / 'math/data/upgrade')
    moqui('seed of this version', runtime, 'load', 'types=seed,seed-initial,install')
    stage('upgrade', runtime, '--db', 'existing')
    stage('restart', runtime, '--db', 'existing')
    print('upgrade rehearsed: old version, conversion, undo, new version, restart')


if __name__ == '__main__':
    main()
