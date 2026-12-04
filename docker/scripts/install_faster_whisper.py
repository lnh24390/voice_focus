"""ARM64 Faster-Whisper installation with base-package version protection."""
import importlib.metadata as md
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version


WHEEL_DIR = Path('/tmp/ct2-wheel')


def pip(*args):
    subprocess.run([sys.executable, '-m', 'pip', *args], check=True)


def installed():
    # Match install_mediapipe.py: select the first distribution on the search path.
    names = {canonicalize_name(d.metadata['Name']) for d in md.distributions()
             if d.metadata.get('Name')}
    return {name: md.version(name) for name in sorted(names)}


def requirements(name):
    for raw in md.requires(name) or []:
        req = Requirement(raw)
        if not req.marker or req.marker.evaluate({'extra': ''}):
            yield req


def write_constraints(packages, path):
    lines = []
    for name, version in sorted(packages.items()):
        # CTranslate2 is deliberately replaced with the locally built CUDA wheel.
        if name == 'ctranslate2':
            continue
        try:
            Version(version)
        except InvalidVersion as exc:
            raise RuntimeError(f'Cannot safely constrain {name}=={version}') from exc
        lines.append(f'{name}=={version}')
    path.write_text('\n'.join(lines) + '\n')


def faster_whisper_dependencies(before, ct2_version):
    reqs = []
    for req in requirements('faster-whisper'):
        name = canonicalize_name(req.name)
        if name == 'ctranslate2':
            if not req.specifier.contains(ct2_version):
                raise RuntimeError(f'CTranslate2 {ct2_version} conflicts with {req}')
            continue
        if name == 'onnxruntime' and 'onnxruntime-gpu' in before:
            if 'onnxruntime' in before:
                raise RuntimeError('Both onnxruntime and onnxruntime-gpu are installed; resolve overlap first')
            if not req.specifier.contains(before['onnxruntime-gpu']):
                raise RuntimeError('Existing ORT GPU version incompatible')
            print(f'Reusing onnxruntime-gpu=={before["onnxruntime-gpu"]}', flush=True)
            continue
        reqs.append(str(req))
    return reqs


def main():
    if len(sys.argv) != 3:
        raise SystemExit('Usage: install_faster_whisper.py FW_VERSION CT2_VERSION')
    fw_version, ct2_version = sys.argv[1:]
    print(f'Python {platform.python_version()} / {platform.machine()}', flush=True)
    if platform.machine() != 'aarch64' or sys.version_info[:2] != (3, 10):
        raise SystemExit('Expected Linux ARM64 and Python 3.10.x')

    before = installed()
    wheels = sorted(WHEEL_DIR.glob('ctranslate2-*.whl'))
    if len(wheels) != 1:
        raise RuntimeError(f'Expected exactly one CTranslate2 wheel: {wheels}')

    with tempfile.TemporaryDirectory() as tmp:
        constraints = Path(tmp) / 'constraints.txt'
        write_constraints(before, constraints)
        if 'ctranslate2' in before:
            pip('uninstall', '-y', 'ctranslate2')

        # Install Faster-Whisper separately to avoid overlaying Jetson's ORT GPU.
        pip('install', '--no-deps', '--only-binary=:all:', '-c', str(constraints),
            f'faster-whisper=={fw_version}')
        reqs = faster_whisper_dependencies(before, ct2_version)

        # PyAV 19 removed an argument used by Faster-Whisper 1.2.1.
        pip('install', '--only-binary=:all:', '-c', str(constraints),
            str(wheels[0]), 'av<19', *reqs)

    # Preserve the original Dockerfile's post-install checks.
    after = installed()
    changed = {n: (v, after.get(n)) for n, v in before.items()
               if n != 'ctranslate2' and after.get(n) != v}
    if changed:
        raise RuntimeError(f'Existing packages changed: {changed}')
    if md.version('ctranslate2') != ct2_version:
        raise RuntimeError('Unexpected CTranslate2 version')
    if md.version('faster-whisper') != fw_version:
        raise RuntimeError('Unexpected Faster-Whisper version')

    import numpy, torch, torchvision, cv2, mediapipe, onnxruntime, av, ctranslate2
    from faster_whisper import WhisperModel
    if 'CPUExecutionProvider' not in onnxruntime.get_available_providers():
        raise RuntimeError('ONNX Runtime CPUExecutionProvider is unavailable')
    print('[PASS] AV imports and Faster-Whisper imports; existing package versions unchanged', flush=True)


if __name__ == '__main__':
    main()
