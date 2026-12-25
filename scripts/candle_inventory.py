"""The inventory of Candle's model modules (CandleReusePlan.md G4.0), as a Markdown table.

    python3 -I scripts/candle_inventory.py <candle checkout>/candle-transformers/src > table.md

It reads the source of the pinned revision and nothing else: every public module of models/mod.rs once, with what a
reader can see without building it. Every module is "discovered"; whether it builds, runs or is qualified is recorded
by hand in docs/CandleModels.md, never here.
"""
import os
import re
import sys


def module_source(models, name):
    files = []
    single = os.path.join(models, name + '.rs')
    if os.path.exists(single):
        files.append(single)
    folder = os.path.join(models, name)
    if os.path.isdir(folder):
        for here, _, names in os.walk(folder):
            files += [os.path.join(here, n) for n in names if n.endswith('.rs')]
    return [open(f, encoding='utf-8').read() for f in sorted(files)]


def row(models, name):
    parts = module_source(models, name)
    src = ''.join(parts)
    structs = set(re.findall(r'^pub struct (\w+)', src, re.M))
    ctors = sorted(set(re.findall(r'pub fn (new|load)\b', src)))
    forwards = len(re.findall(r'pub fn forward\w*\s*[<(]', src)) + len(re.findall(r'impl (?:candle::|candle_nn::)?Module for', src))
    config = bool(re.search(r'#\[derive\([^)]*Deserialize[^)]*\)\]\s*(?:#\[[^\]]*\]\s*)*pub struct \w*Config', src))
    quantized = name.startswith('quantized') or 'QMatMul' in src
    cache = bool(re.search(r'clear_kv_cache|KvCache|kv_cache', src))
    dropout = 'no-op' if re.search(r'impl Module for Dropout[^}]*Ok\(x\.clone\(\)\)', src, re.S) else (
        'candle-nn' if re.search(r'candle_nn::Dropout|Dropout::new', src) else '-')
    host = len(re.findall(r'\bto_vec[0-3]\b|\bto_scalar\b', src))
    return (name, len(parts), src.count('\n'), len(structs), '/'.join(ctors) or '-', forwards,
            'yes' if config else '-', 'yes' if quantized else '-', 'yes' if cache else '-', dropout, host)


def main():
    root = sys.argv[1]
    models = os.path.join(root, 'models')
    names = re.findall(r'^pub mod (\w+);', open(os.path.join(models, 'mod.rs'), encoding='utf-8').read(), re.M)
    rows = [row(models, n) for n in names]
    print('| Module | Files | Lines | Public structs | Constructors | Forwards | Config (serde) | Quantized | Cache | Dropout | Host reads |')
    print('|---|---:|---:|---:|---|---:|---|---|---|---|---:|')
    for r in rows:
        print('| `%s` | %d | %d | %d | %s | %d | %s | %s | %s | %s | %d |' % r)
    print()
    print('%d modules, %d quantized, %d with a cache, %d with a no-op dropout, %d reading values on the host.' % (
        len(rows), sum(r[7] == 'yes' for r in rows), sum(r[8] == 'yes' for r in rows),
        sum(r[9] == 'no-op' for r in rows), sum(r[10] > 0 for r in rows)))


if __name__ == '__main__':
    main()
