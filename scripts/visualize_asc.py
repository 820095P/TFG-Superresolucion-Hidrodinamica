#!/usr/bin/env python3
"""Lee cuadrículas ASCII .asc y .out, y genera PNG y un GIF por carpeta.

Uso básico:
  python scripts/visualize_asc.py --input outputs --output outputs_visualized --step 3

Busca recursivamente el patrón en los nombres de archivo, selecciona un fotograma
de cada `step` y guarda imágenes PNG y un GIF por cada carpeta con archivos válidos.
"""
import argparse
from io import StringIO
import os

import numpy as np
import matplotlib.pyplot as plt
import imageio


def read_asc(path):
    """Lee una cuadrícula ASCII sin depender de rasterio.

    Args:
        path: Ruta del archivo .asc o .out.

    Returns:
        Una matriz 2D y el encabezado con claves en minúsculas.
    """
    header = {}
    header_keys = ['ncols', 'nrows', 'xllcorner', 'yllcorner', 'cellsize', 'nodata_value']
    # Usa una codificación permisiva para admitir archivos .out que no sean UTF-8.
    with open(path, 'r', encoding='latin-1', errors='replace') as f:
        # Lee las líneas del encabezado (normalmente las seis primeras).
        # Puede haber menos; continúa hasta encontrar datos o llegar al final.
        head_lines = []
        while len(head_lines) < 6:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0].lower() in [k.lower() for k in header_keys]:
                head_lines.append(line)
            else:
                # Puede que ya hayan empezado los datos; vuelve a esa posición.
                f.seek(pos)
                break
        for hl in head_lines:
            parts = hl.strip().split()
            key = parts[0].lower()
            val = parts[1]
            try:
                if key in ['ncols', 'nrows']:
                    header[key] = int(val)
                else:
                    header[key] = float(val)
            except Exception:
                header[key] = float('nan')
        # Lee el resto como datos y elimina nulos que impedirían usar loadtxt.
        rest = f.read()
        rest = rest.replace('\x00', ' ')
        if not rest.strip():
            raise ValueError('No se encontraron datos numéricos')
        try:
            data = np.loadtxt(StringIO(rest))
        except Exception as e:
            raise ValueError(f'No se pudo interpretar la cuadrícula numérica: {e}')
    # Si las dimensiones del encabezado no coinciden con la matriz, intenta reajustarla.
    if 'nrows' in header and 'ncols' in header:
        expected = (header['nrows'], header['ncols'])
        if data.size == expected[0] * expected[1] and data.shape != expected:
            data = data.reshape(expected)
    return data, header


def find_simulations(root, pattern='H'):
    """Agrupa por carpeta los archivos .asc y .out cuyo nombre contiene el patrón.

    Args:
        root: Carpeta raíz que se recorrerá.
        pattern: Texto que debe aparecer en el nombre del archivo.

    Returns:
        Diccionario de rutas de carpeta y listas ordenadas de archivos.
    """
    sims = {}
    for dirpath, dirnames, filenames in os.walk(root):
        if any(part.lower() == 'bin' for part in dirpath.split(os.sep)):
            continue
        asc_files = [os.path.join(dirpath, f) for f in filenames if f.lower().endswith(('.asc', '.out')) and pattern in f]
        if asc_files:
            # group by the simulation root: take the path up to '/output/asc' or the parent dir
            sims.setdefault(dirpath, []).extend(sorted(asc_files))
    return sims


def ensure_dir(path):
    """Crea una carpeta y sus directorios superiores si no existen."""
    os.makedirs(path, exist_ok=True)


def plot_and_save(data, header, outpath, vmin=None, vmax=None, cmap='viridis', contours=False, dpi=150, threshold=0.0):
    """Guarda un fotograma de cuadrícula con la escala indicada."""
    fig, ax = plt.subplots(figsize=(6,5))
    if vmin is None:
        vmin = np.nanmin(data)
    if vmax is None:
        vmax = np.nanmax(data)
    extent = None
    if header:
        try:
            x0 = header.get('xllcorner', 0)
            y0 = header.get('yllcorner', 0)
            cs = header.get('cellsize', 1)
            ncols = int(header.get('ncols', data.shape[1]))
            nrows = int(header.get('nrows', data.shape[0]))
            extent = (x0, x0 + ncols*cs, y0, y0 + nrows*cs)
        except Exception:
            extent = None
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad('white')
    masked = np.ma.masked_invalid(data)
    if threshold > 0:
        masked = np.ma.masked_less(masked, threshold)
    im = ax.imshow(masked, origin='upper', cmap=cmap_obj, vmin=vmin, vmax=vmax, extent=extent)
    ax.set_xticks([])
    ax.set_yticks([])
    if contours:
        levels = np.linspace(vmin, vmax, 6)
        ax.contour(masked, levels=levels, colors='k', linewidths=0.4, extent=extent)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)


def make_gif(image_paths, out_gif, duration=0.5):
    """Crea un GIF a partir de las imágenes en el orden recibido."""
    imgs = []
    for p in image_paths:
        imgs.append(imageio.v2.imread(p))
    imageio.mimsave(out_gif, imgs, duration=duration)


def process_simulation(asc_list, outroot, relpath, step=3, cmap='viridis', contours=False, duration=0.5, threshold=0.0):
    """Procesa una carpeta y genera sus PNG y GIF."""
    # Selecciona un fotograma de cada `step`.
    selected = asc_list[::step]
    if not selected:
        return
    # Calcula una escala común con los fotogramas que tengan celdas visibles.
    vmin = None
    vmax = None
    headers = {}
    datas = {}
    for p in selected:
        try:
            data, header = read_asc(p)
        except Exception as e:
            print(f'Se omite el archivo (no es una cuadrícula ASCII válida): {p} -> {e}')
            continue
        # Enmascara NoData y, si corresponde, los valores inferiores al umbral.
        nod = header.get('nodata_value')
        if nod is not None:
            data = np.where(data == nod, np.nan, data)
        if threshold > 0:
            data = np.where(data < threshold, np.nan, data)
        datas[p] = data
        headers[p] = header
        if np.all(np.isnan(data)):
            continue
        mi = np.nanmin(data)
        ma = np.nanmax(data)
        if vmin is None or mi < vmin:
            vmin = mi
        if vmax is None or ma > vmax:
            vmax = ma
    if vmin is None or vmax is None:
        print(f'No hay fotogramas seleccionados con celdas visibles en {relpath}')
        return
    # Prepara las carpetas de salida.
    images_dir = os.path.join(outroot, relpath, 'images')
    gifs_dir = os.path.join(outroot, relpath, 'gifs')
    ensure_dir(images_dir)
    ensure_dir(gifs_dir)
    image_paths = []
    for i, p in enumerate(selected):
        if p not in datas:
            continue
        fname = os.path.splitext(os.path.basename(p))[0]
        outimg = os.path.join(images_dir, f"{i:03d}_{fname}.png")
        plot_and_save(datas[p], headers[p], outimg, vmin=vmin, vmax=vmax, cmap=cmap, contours=contours, threshold=threshold)
        image_paths.append(outimg)
    if not image_paths:
        print('No se encontraron fotogramas válidos para', relpath)
        return
    # Crea el GIF.
    gif_name = os.path.join(gifs_dir, f"evolution_{os.path.basename(os.path.normpath(relpath))}.gif")
    make_gif(image_paths, gif_name, duration=duration)


def main():
    parser = argparse.ArgumentParser(
        description='Lee cuadrículas ASCII .asc y .out y genera PNG y un GIF por carpeta (1 de cada N).'
    )
    parser.add_argument('--input', '-i', default='outputs', help='Carpeta raíz de entrada')
    parser.add_argument('--output', '-o', default='outputs_visualized', help='Carpeta raíz de salida')
    parser.add_argument('--pattern', '-p', default='H', help="Patrón en los nombres de archivo (por defecto: 'H')")
    parser.add_argument('--step', '-s', type=int, default=3, help='Selecciona 1 de cada N fotogramas')
    parser.add_argument('--threshold', type=float, default=0.01, help='Oculta valores inferiores al umbral (por defecto: 0.01 = 1 cm)')
    parser.add_argument('--cmap', default='viridis', help='Mapa de colores de Matplotlib')
    parser.add_argument('--contours', action='store_true', help='Dibuja contornos sobre la cuadrícula')
    parser.add_argument('--duration', type=float, default=0.5, help='Duración de cada fotograma del GIF (segundos)')
    args = parser.parse_args()

    if args.step < 1:
        parser.error('--step debe ser un entero mayor o igual que 1')

    sims = find_simulations(args.input, pattern=args.pattern)
    if not sims:
        print('No se encontraron archivos .asc o .out con el patrón en', args.input)
        return
    print(f'Encontradas {len(sims)} carpetas con archivos .asc o .out. Procesando...')
    for dirpath, asc_list in sims.items():
        # Calcula la ruta relativa para conservar la estructura de carpetas.
        rel = os.path.relpath(dirpath, args.input)
        print('Procesando', rel)
        process_simulation(asc_list, args.output, rel, step=args.step, cmap=args.cmap, contours=args.contours, duration=args.duration, threshold=args.threshold)
    print('Listo. Archivos generados en:', args.output)


if __name__ == '__main__':
    main()
