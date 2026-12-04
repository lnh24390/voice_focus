"""ARM64 MediaPipe installation with base-package protection; --check-base is read-only."""
import importlib.metadata as md
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

PROTECTED = {
    'numpy', 'torch', 'torchvision', 'ultralytics', 'onnxruntime-gpu',
    'tensorrt', 'opencv-python', 'opencv-python-headless',
    'opencv-contrib-python', 'opencv-contrib-python-headless', 'matplotlib',
}


def pip(*args):
    subprocess.run([sys.executable, '-m', 'pip', *args], check=True)


def installed():
    # md.version selects the first distribution on the Python search path.
    # Do not overwrite a pip NumPy with a later apt NumPy (e.g. 1.21.5).
    names = {canonicalize_name(d.metadata['Name']) for d in md.distributions()
             if d.metadata.get('Name')}
    return {name: md.version(name) for name in sorted(names)}


def requirements(name):
    for raw in md.requires(name) or []:
        req = Requirement(raw)
        if not req.marker or req.marker.evaluate({'extra': ''}):
            yield req


def check_numpy(packages):
    # A fresh process avoids reusing an already imported NumPy after pip install.
    result = subprocess.check_output([sys.executable, '-c',
        'import json, numpy as np; print(json.dumps([np.__version__, np.__file__]))'],
        text=True)
    version, path = json.loads(result.strip().splitlines()[-1])
    print(f'Active NumPy: {version} ({path})', flush=True)
    print(f'NumPy metadata: {packages.get("numpy")}', flush=True)
    for dist in md.distributions():
        if canonicalize_name(dist.metadata.get('Name') or '') == 'numpy':
            print(f'NumPy distribution: {dist.version} at {dist.locate_file("")}', flush=True)
    if Version(version) != Version(packages['numpy']):
        raise RuntimeError('Active NumPy and preferred metadata differ. Inspect paths; do not upgrade blindly.')
    if 'matplotlib' in packages:
        for req in requirements('matplotlib'):
            if canonicalize_name(req.name) == 'numpy' and not req.specifier.contains(version, prereleases=True):
                raise RuntimeError(f'Active NumPy {version} conflicts with matplotlib: {req}. Base image requires repair before MediaPipe installation.')
    return version, path


def main():
    print(f'Python {platform.python_version()} / {platform.machine()}', flush=True)
    if platform.machine() != 'aarch64' or sys.version_info[:2] != (3, 10):
        raise SystemExit('Expected Linux ARM64 and Python 3.10.x')
    before = installed()
    active_before = check_numpy(before)
    print('Base packages:', {n: before[n] for n in sorted(PROTECTED) if n in before}, flush=True)
    if sys.argv[1] == '--check-base':
        print('[PASS] Base NumPy metadata and matplotlib requirement', flush=True)
        return
    version = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        constraints = Path(tmp) / 'constraints.txt'
        lines = []
        for name, current in sorted(before.items()):
            if name == 'mediapipe':
                continue
            try:
                Version(current)
            except InvalidVersion:
                continue
            lines.append(f'{name}=={current}')
        constraints.write_text('\n'.join(lines) + '\n')
        pip('cache', 'dir')
        pip('install', '--no-deps', '--only-binary=:all:', f'mediapipe=={version}')
        missing = []
        for req in requirements('mediapipe'):
            name = canonicalize_name(req.name)
            if name.startswith('opencv-'):
                print(f'Reusing base cv2 instead of {req}', flush=True)
                continue
            current = before.get(name)
            if current is not None:
                if not req.specifier.contains(current, prereleases=True):
                    raise RuntimeError(f'Existing {name}=={current} conflicts with {req}; no automatic upgrade.')
                print(f'Reusing {name}=={current}', flush=True)
            else:
                missing.append(str(req))
        if missing:
            print('Installing only missing MediaPipe dependencies:', missing, flush=True)
            pip('install', '--only-binary=:all:', '-c', str(constraints), *missing)
    after = installed()
    if check_numpy(after) != active_before:
        raise RuntimeError('Active NumPy version/path changed unexpectedly')
    changes = {name: (before.get(name), after.get(name)) for name in PROTECTED
               if before.get(name) != after.get(name)}
    if changes:
        raise RuntimeError(f'Protected packages changed: {changes}')
    if md.version('mediapipe') != version:
        raise RuntimeError('Unexpected MediaPipe version')
    for req in requirements('mediapipe'):
        if canonicalize_name(req.name).startswith('opencv-'):
            continue
        actual = md.version(req.name)
        if not req.specifier.contains(actual, prereleases=True):
            raise RuntimeError(f'{req} not satisfied by {actual}')
    print('[PASS] MediaPipe installed; protected packages preserved', flush=True)


if __name__ == '__main__':
    main()
