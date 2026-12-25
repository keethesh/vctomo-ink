"""Render the public clean patches of still-eligible scrolls on their December 2026 reconstructions (28 layers, native voxels)."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, tifffile, zarr

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE / 'scroll-relink')]
from scroll_relink import segments, transform_file
import check, pair
from render_and_score import LAYERS, TILE

ELIGIBLE = ['PHerc0813', 'PHerc1203', 'PHerc0191', 'PHerc0125', 'PHerc0257']
VOLUMES = {
    'PHerc0813': '20261223203449-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr',
    'PHerc1203': '20261223201356-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr',
    'PHerc0191': '20261223220531-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr',
    'PHerc0125': '20261223220532-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr',
    'PHerc0257': '20261223202814-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr',
}


def raster(g, step):
    g = np.where((g > 0).all(-1, keepdims=True), g, np.nan)
    h, w = int((g.shape[0] - 1) * step), int((g.shape[1] - 1) * step)
    y, x = np.arange(h) / step, np.arange(w) / step
    i, j = np.minimum(y.astype(int), g.shape[0] - 2), np.minimum(x.astype(int), g.shape[1] - 2)
    u, v = (y - i)[:, None, None], (x - j)[None, :, None]
    return (g[i][:, j] * (1 - v) + g[i][:, j + 1] * v) * (1 - u) + (g[i + 1][:, j] * (1 - v) + g[i + 1][:, j + 1] * v) * u


def main():
    out = HERE / 'reread'; out.mkdir(exist_ok=True)
    for scroll in ELIGIBLE:
        tf = next((HERE / 'scroll-relink/transforms').glob(f'{scroll}-20261223*-to-*'))
        new = tf.name.split('-')[1]
        t, vol = transform_file.read(tf / 'transform.json'), check.volume(scroll, VOLUMES[scroll])
        for d in sorted((HERE / 'clean/data' / scroll).glob('*.tifxyz')):
            dst = out / f'{d.stem}.zarr'
            if (dst / 'done').exists():
                continue
            meta = json.loads((d / 'meta.json').read_text())
            assert tf.name.endswith(str(meta['volume_id'])[:14]), (d.name, meta['volume_id'], tf.name)
            g = np.stack([tifffile.imread(d / f'{a}.tif') for a in 'xyz'], -1).astype(float)
            # ship the mesh nodes, then interpolate: the transform is smooth at node spacing
            bad = ~(g > 0).all(-1)
            q = segments.carry(np.where(bad[..., None], np.nan, g)[..., ::-1], t)[..., ::-1]
            p = raster(np.where(np.isfinite(q), q, -1), 1 / meta['scale'][0])
            n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
            off = (np.arange(LAYERS) - (LAYERS - 1) / 2)[:, None, None, None]
            ct = np.zeros((LAYERS,) + p.shape[:2], np.uint8)

            def tile(a):
                s = np.s_[a[0]:a[0] + TILE, a[1]:a[1] + TILE]
                if np.isfinite(p[s]).all(-1).any():
                    ct[(slice(None),) + s] = pair.sample(vol, p[s] + off * n[s])
            with ThreadPoolExecutor(4) as ex:
                list(ex.map(tile, [(y, x) for y in range(0, p.shape[0], TILE) for x in range(0, p.shape[1], TILE)]))
            root = zarr.open_group(str(dst), mode='w', zarr_format=2)
            root.create_array('0', shape=ct.shape, chunks=(LAYERS, 256, 256), dtype='u1')[:] = ct
            root.attrs['multiscales'] = [{'version': '0.4', 'axes': [{'name': a, 'type': 'space', 'unit': 'micrometer'} for a in 'zyx'],
                                          'datasets': [{'path': '0', 'coordinateTransformations': [{'type': 'scale', 'scale': [9.362] * 3}]}]}]
            (dst / 'done').touch()
            print(d.stem, ct.shape, round(float(ct.mean()), 1), flush=True)


if __name__ == '__main__':
    main()
