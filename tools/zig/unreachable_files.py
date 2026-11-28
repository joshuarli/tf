#!/usr/bin/env python3
"""Report files under zig/ that no build root reaches through imports, embeds or includes.

The check is deliberately over-inclusive: anything a build script names is a root, including
paths inside helpers the current build does not call. It never marks a named file as dead, so
a clean result means there is no unreferenced source left in the tree.
"""

import os
import re
import sys
from collections import Counter

ROOT = os.getcwd()
EXTENSIONS = ('.zig', '.zon', '.metal', '.h', '.c', '.json', '.jinja', '.txt')


def tree_files():
    found = set()
    for base in ('build.zig', 'build.zig.zon', '.zig-version', 'zig'):
        if os.path.isfile(base):
            found.add(base)
        if os.path.isdir(base):
            for directory, subdirs, files in os.walk(base):
                subdirs[:] = [d for d in subdirs if d not in ('.zig-cache', 'zig-out')]
                for name in files:
                    if name.endswith(EXTENSIONS) and not name.startswith('.'):
                        found.add(os.path.relpath(os.path.join(directory, name), ROOT))
    return found


def build_scripts():
    scripts = ['build.zig']
    directory = os.path.join('zig', 'build')
    if os.path.isdir(directory):
        scripts += [os.path.join(directory, name) for name in sorted(os.listdir(directory))]
    return [path for path in scripts if os.path.isfile(path)]


def module_roots(scripts):
    mods = {}
    for path in scripts:
        text = open(path, encoding='utf-8', errors='ignore').read()
        for name, root in re.findall(
            r'\.name\s*=\s*"([A-Za-z_][A-Za-z0-9_]*)"[\s\S]{0,240}?\.root_source_file\s*=\s*b\.path\("([^"]+)"\)', text
        ):
            mods.setdefault(name, set()).add(root)
        for name, root in re.findall(
            r'addModule\("([A-Za-z_][A-Za-z0-9_]*)"[\s\S]{0,240}?\.root_source_file\s*=\s*b\.path\("([^"]+)"\)', text
        ):
            mods.setdefault(name, set()).add(root)
    aliases = {
        'tensorfold': 'zig/src/tensorfold.zig',
        'core': 'zig/src/tensorfold.zig',
        'kernel_sources': 'zig/kernels/metal/sources.zig',
        'sys': 'zig/src/platform/sys.zig',
        'json': 'zig/src/server/json.zig',
        'native_engines': 'zig/src/native/metal.zig',
        'checkpoint_cli': 'zig/src/cli/cli.zig',
        'engine_api': 'zig/src/core/engine_api.zig',
        'lanes': 'zig/src/core/lanes/lanes.zig',
        'metal': 'zig/src/metal/metal.zig',
        'living': 'zig/src/living/living.zig',
        'tokenizer': 'zig/src/core/tokenizer/tokenizer.zig',
        'template': 'zig/src/core/template/template.zig',
        'inkling': 'zig/src/families/inkling2_loop/family.zig',
        'inkling2_config': 'zig/src/families/inkling2/config.zig',
        'inkling2_prompt': 'zig/src/families/inkling2/prompt.zig',
    }
    for name, root in aliases.items():
        mods.setdefault(name, set()).add(root)
    return mods


def roots(scripts, all_files):
    out = set(scripts)
    for path in scripts:
        text = open(path, encoding='utf-8', errors='ignore').read()
        for name in re.findall(r'"(zig/[A-Za-z0-9_./-]+)"', text):
            out.add(name)
        for name in re.findall(r'"(\.zig-version)"', text):
            out.add(name)
        # b.path(b.fmt("dir/{s}.ext", ...)) names a family of generated inputs.
        for prefix in re.findall(r'b\.path\(\s*b\.fmt\("([^"{]+)\{s\}', text):
            prefix = prefix.rstrip('/')
            out.update(name for name in all_files if name.startswith(prefix + '/'))
    return out


def closure(all_files, roots, mods):
    queue = list(roots)
    seen = set()
    while queue:
        current = queue.pop()
        if current in seen or current not in all_files:
            continue
        seen.add(current)
        try:
            text = open(os.path.join(ROOT, current), encoding='utf-8', errors='ignore').read()
        except OSError:
            continue
        directory = os.path.dirname(current)
        deps = []
        for name in re.findall(r'@import\("([^"]+)"\)', text):
            if name.endswith(('.zig', '.zon')) or '/' in name:
                deps.append(os.path.normpath(os.path.join(directory, name)))
            else:
                deps.extend(mods.get(name, ()))
        for name in re.findall(r'@embedFile\("([^"]+)"\)', text):
            deps.append(os.path.normpath(os.path.join(directory, name)))
        for name in re.findall(r'#include\s+"([^"]+)"', text):
            deps.append(os.path.normpath(os.path.join(directory, name)))
        queue.extend(dep for dep in deps if dep not in seen)
    return seen


def main():
    os.chdir(ROOT)
    all_files = tree_files()
    scripts = build_scripts()
    unreachable = sorted(all_files - closure(all_files, roots(scripts, all_files), module_roots(scripts)))
    print(f'checked {len(all_files)} files; {len(unreachable)} unreachable')
    for path in unreachable:
        print(path)
    if unreachable:
        print('unreachable files by directory:', dict(Counter(p.split('/')[1] if p.startswith('zig/') else p for p in unreachable)))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
