#!/usr/bin/env python3
# The entities of moqui-math and the files that name them, by area (R003): python3 -I scripts/entity-inventory.py .
import re, sys, os, collections
root = sys.argv[1]
ent = open(os.path.join(root, 'entity/MathEntities.xml'), encoding='utf-8').read()
names = re.findall(r'<entity entity-name="([A-Za-z]+)" package="([a-z.]+)"', ent)
exts = re.findall(r'<extend-entity entity-name="([A-Za-z]+)"', ent)
views = re.findall(r'<view-entity entity-name="([A-Za-z]+)"', ent)
areas = {'Rust code': ['src', 'crates', 'worker/src'], 'services and scripts': ['service', 'screen'], 'seed data': ['data'], 'tests': ['test', 'crates/math-engines/tests', 'crates/math-lang/tests', 'worker/tests']}
files = collections.defaultdict(list)
for area, dirs in areas.items():
    for d in dirs:
        for dp, _, fs in os.walk(os.path.join(root, d)):
            if '/target' in dp or '/fixtures' in dp: continue
            for f in fs:
                if f.endswith(('.rs', '.xml', '.js', '.ftl', '.math')):
                    files[area].append(os.path.join(dp, f))
text = {a: [(p, open(p, encoding='utf-8', errors='ignore').read()) for p in fs] for a, fs in files.items()}
print('| Entity | Package | Rust code | Services and scripts | Seed data | Tests |')
print('| --- | --- | ---: | ---: | ---: | ---: |')
none = []
for n, pkg in names:
    pat = re.compile(r'(?<![A-Za-z])' + re.escape(n) + r'(?![A-Za-z])')
    counts = []
    for a in areas:
        counts.append(sum(1 for p, t in text[a] if pat.search(t)))
    if sum(counts[:3]) == 0: none.append(n)
    print(f'| {n} | {pkg} | ' + ' | '.join(str(c) for c in counts) + ' |')
print()
print('Extended:', ', '.join(exts) or 'none')
print('Views:', ', '.join(views) or 'none')
print('No reader or writer outside the tests:', ', '.join(none) or 'none')
