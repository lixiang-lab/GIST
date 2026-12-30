"""Check file order, CLI compatibility, input protection and dimension errors."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


with tempfile.TemporaryDirectory() as directory:
    def run(*args, reject=False):
        p = subprocess.run([sys.argv[1], *args], cwd=directory, capture_output=True)
        if (p.returncode != 0) != reject:
            raise RuntimeError((args, p.returncode, p.stderr))

    root = Path(directory)
    for name, h, seed in [('a', 11, 2), ('b', 11, 13), ('c', 12, 17)]:
        (root/name).write_bytes(f'P5\n17 {h}\n255\n'.encode() +
                               bytes((i*seed) % 256 for i in range(17*h)))
    raw = (root/'a').read_bytes()
    run('a', 'v1')
    run('b', 'v2', '31', '4', 'maps')
    assert (root/'maps').stat().st_size == 17*11*32*4
    run('--method', 'streamed', '--batch', 'both', 'b', 'a')
    expect = (root/'v2').read_bytes() + (root/'v1').read_bytes()
    assert (root/'v1').read_bytes() != (root/'v2').read_bytes()
    x, y = [struct.unpack('=1024f', s) for s in (expect, (root/'both').read_bytes())]
    assert all(abs(i-j) <= .1 for i, j in zip(x, y))
    run('--kernel', '8x13', '--scales', '2', '--batch', 'rect', 'a', 'b')
    assert (root/'rect').stat().st_size == 2*256*4
    run('--batch', 'bad', 'a', 'c', reject=True)
    run('a', 'bad', '0', reject=True)
    run('a', 'bad', '31', '4', './bad', reject=True)
    run('--batch', 'a', 'b', 'a', reject=True)
    assert not (root/'bad').exists() and (root/'a').read_bytes() == raw
