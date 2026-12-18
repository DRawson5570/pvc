#!/usr/bin/env python3
"""Identify a local Linux inference process by its executable and mapped libraries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def digest(path, device=None, inode=None):
    with path.open('rb') as stream:
        st = os.fstat(stream.fileno())
        if inode is not None and (st.st_dev, st.st_ino) != (device, inode):
            raise RuntimeError(f'{path} was replaced. Inspect the running process before updating.')
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
        after = os.fstat(stream.fileno())
        if (after.st_size, after.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
            raise RuntimeError(f'{path} changed during inspection')
        return h.hexdigest()


def mappings(proc):
    files = {}
    for line in (proc / 'maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith('/'):
            continue
        path = Path(fields[5])
        if not path.name.startswith(('libllama', 'libggml', 'libcalc.', 'libpvc-turbo-')):
            continue
        if path.name.endswith(' (deleted)'):
            raise RuntimeError(f'Stale library mapping {path}')
        major, minor = (int(x, 16) for x in fields[3].split(':'))
        files[path] = os.makedev(major, minor), int(fields[4])
    return files


def inspect(pid):
    proc = Path('/proc') / str(pid)
    exe = proc / 'exe'
    executable = os.readlink(exe)
    if executable.endswith(' (deleted)'):
        raise RuntimeError('The executable was removed while still running')
    files = mappings(proc)
    if not files and 'llama-server' not in Path(executable).name:
        raise RuntimeError('No llama libraries found. Select the server PID, not its supervisor.')
    hashes = {executable: digest(exe)}
    for path, key in sorted(files.items()):
        hashes[str(path)] = digest(path, *key)
    if executable != os.readlink(exe) or files != mappings(proc):
        raise RuntimeError('Mappings changed during inspection. Retry with a stable process.')
    return hashes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pid', type=int)
    args = parser.parse_args()
    try:
        print(json.dumps(inspect(args.pid), indent=2))
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
