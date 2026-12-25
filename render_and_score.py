"""Same labelled PHerc1447 papyrus rendered from three volumes, at one physical sampling (8.64 um grid).

three.py render            write render/<window>-<volume>.zarr (28 layers) + label/mask crops
three.py score             AUC per window and volume, both layer orders, paired block bootstrap vs old
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, tifffile, zarr
from PIL import Image

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE / 'scroll-relink')]
from scroll_relink import segments, transform_file
import check, pair

Image.MAX_IMAGE_PIXELS = None
OLD = '20250521151220'
VOLS = {  # name -> (zarr, voxel um)
    'old': (OLD + '-8.640um-1.2m-116keV-masked.zarr', 8.64),
    'vctomo': ('20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr', 8.64),
    'new99': ('20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr', 8.139),
}
WIN = {'w058a': ('w058', 2816, 640, 1568, 1920), 'w058b': ('w058', 2816, 2560, 1568, 1920),
       'w060a': ('w060', 640, 2304, 1408, 1920), 'w060b': ('w060', 2560, 1280, 1536, 1920)}
LAYERS, TILE = 28, 256


def rect(g, r, c, h, wd):
    g = np.where((g > 0).all(-1, keepdims=True), g, np.nan)
    y, x = (r + np.arange(h)) / 4, (c + np.arange(wd)) / 4
    i, j = np.minimum(y.astype(int), g.shape[0] - 2), np.minimum(x.astype(int), g.shape[1] - 2)
    u, v = (y - i)[:, None, None], (x - j)[None, :, None]
    return (g[i][:, j] * (1 - v) + g[i][:, j + 1] * v) * (1 - u) + (g[i + 1][:, j] * (1 - v) + g[i + 1][:, j + 1] * v) * u


def render():
    (HERE / 'render').mkdir(exist_ok=True)
    for name, (w, r, c, h, wd) in WIN.items():
        g = np.stack([tifffile.imread(HERE / f'yn/{w}/tifxyz/{a}.tif') for a in 'xyz'], -1).astype(float)
        p = rect(g, r, c, h, wd)
        for f in ('inklabels', 'mask'):
            np.save(HERE / f'render/{name}-{f}.npy', np.array(Image.open(HERE / f'yn/{w}/labels/{f}.png').convert('L'))[r:r + h, c:c + wd])
        for v, (z, um) in VOLS.items():
            out = HERE / f'render/{name}-{v}.zarr'
            if (out / 'done').exists():
                continue
            q = p
            if v != 'old':
                t = transform_file.read(next((HERE / 'scroll-relink/transforms').glob(f'PHerc1447-{z[:14]}-to-*')) / 'transform.json')
                q = segments.carry(p[..., ::-1], t)[..., ::-1]
            n = np.cross(np.gradient(q, axis=0), np.gradient(q, axis=1))
            n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
            d = (np.arange(LAYERS) - (LAYERS - 1) / 2) * 8.64 / um
            vol = check.volume('PHerc1447', z)
            ct = np.zeros((LAYERS, h, wd), np.uint8)

            def tile(a):
                y, x = a
                s = np.s_[y:y + TILE, x:x + TILE]
                if np.isfinite(q[s]).all(-1).any():
                    ct[(slice(None),) + s] = pair.sample(vol, q[s] + d[:, None, None, None] * n[s])
            with ThreadPoolExecutor(4) as ex:
                list(ex.map(tile, [(y, x) for y in range(0, h, TILE) for x in range(0, wd, TILE)]))
            root = zarr.open_group(str(out), mode='w', zarr_format=2)
            root.create_array('0', shape=ct.shape, chunks=(LAYERS, 256, 256), dtype='u1')[:] = ct
            root.attrs['multiscales'] = [{'version': '0.4', 'axes': [{'name': a, 'type': 'space', 'unit': 'micrometer'} for a in 'zyx'],
                                          'datasets': [{'path': '0', 'coordinateTransformations': [{'type': 'scale', 'scale': [8.64] * 3}]}]}]
            (out / 'done').touch()
            print(name, v, ct.shape, 'mean by layer', ct.mean((1, 2)).round().astype(int).tolist(), flush=True)


def auc(y, s):
    h1, h0 = np.bincount(s[y], minlength=256), np.bincount(s[~y], minlength=256)
    below = np.cumsum(h0) - h0
    return ((below + h0 / 2) * h1).sum() / max(1, h1.sum() * h0.sum())


def score(model='rv3', B=128, N=1000):
    rng, res = np.random.default_rng(0), {}
    for name in WIN:
        L, M = np.load(HERE / f'render/{name}-inklabels.npy') > 127, np.load(HERE / f'render/{name}-mask.npy') > 0
        for v in VOLS:
            for o in ('', '_reverse'):
                f = HERE / f'maps/{name}-{v}-{model}{o}.tif'
                if f.exists():
                    m = tifffile.imread(f)
                    res[name, v, o] = auc(L[M], m[M]), m, L, M
        print(name, {(v + o): round(res[name, v, o][0], 4) for v in VOLS for o in ('', '_reverse') if (name, v, o) in res})
    for name in WIN:
        o = max(('', '_reverse'), key=lambda o: res[name, 'old', o][0])
        _, base, L, M = res[name, 'old', o]
        bl = [np.s_[i:i + B, j:j + B] for i in range(0, M.shape[0], B) for j in range(0, M.shape[1], B) if M[i:i + B, j:j + B].any()]
        def hist(m):
            return np.array([[np.bincount(m[s][M[s] & k[s]], minlength=256) for k in (~L, L)] for s in bl])
        def a(h):
            h0, h1 = h
            return ((np.cumsum(h0) - h0 / 2) * h1).sum() / (h0.sum() * h1.sum())
        H0 = hist(base); draws = rng.integers(0, len(bl), (N, len(bl)))
        for v in ('vctomo', 'new99'):
            if (name, v, o) not in res: continue
            H = hist(res[name, v, o][1])
            d = [a(H[k].sum(0)) - a(H0[k].sum(0)) for k in draws]
            print(f'{name} {v} - old {a(H.sum(0)) - a(H0.sum(0)):+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] blocks {len(bl)}')


if __name__ == '__main__':
    {'render': render, 'score': score}[sys.argv[1]](*sys.argv[2:])
