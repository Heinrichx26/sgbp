"""Report text-text, text-line and legend-data collisions for the paper figures.

Builds each figure from results/data (no experiment is run) and checks pixel boxes
after drawing. Usage: py -3.11 src/check_figure_layout.py [--results DIR]
"""
import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import paper_figures as pf  # noqa: E402

PAD = 1.0


def _visible_texts(figure):
    hidden = set()
    for axis in figure.axes:
        for ruler in (axis.xaxis, axis.yaxis):
            low, high = sorted(ruler.get_view_interval())
            span = high - low
            for tick in ruler.get_major_ticks() + ruler.get_minor_ticks():
                location = tick.get_loc()
                if location is None or not (low - 1e-9 * span <= location <= high + 1e-9 * span):
                    hidden.update((tick.label1, tick.label2))
                if not tick.label2.get_visible() or not tick.tick2line.get_visible():
                    hidden.add(tick.label2)
    texts = []
    for artist in figure.findobj(Text):
        if artist in hidden or not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent()
        if box.width < 1 or box.height < 1:
            continue
        texts.append((artist, box))
    return texts


def _line_pixels(line):
    data = line.get_xydata()
    if data.size == 0:
        return np.empty((0, 2)), False
    pixels = line.get_transform().transform(data)
    pixels = pixels[np.isfinite(pixels).all(axis=1)]
    drawn = line.get_linestyle() not in ("None", "none", "", " ")
    if drawn and len(pixels) > 1:
        dense = [pixels[0]]
        for start, stop in zip(pixels[:-1], pixels[1:]):
            count = int(np.hypot(*(stop - start)) // 1.5) + 2
            dense.extend(np.linspace(start, stop, count)[1:])
        pixels = np.asarray(dense)
    return pixels, drawn


def _hits(box, pixels, radius):
    if len(pixels) == 0:
        return False
    inside = (
        (pixels[:, 0] >= box.x0 - radius) & (pixels[:, 0] <= box.x1 + radius)
        & (pixels[:, 1] >= box.y0 - radius) & (pixels[:, 1] <= box.y1 + radius)
    )
    return bool(inside.any())


def check(figure, name):
    figure.canvas.draw()
    dpi_scale = figure.dpi / 72.0
    problems = []
    texts = _visible_texts(figure)
    for (first, box_a), (second, box_b) in itertools.combinations(texts, 2):
        if box_a.padded(PAD).overlaps(box_b.padded(PAD)):
            problems.append(f"text/text: {first.get_text()!r} x {second.get_text()!r}")
    owners = {}
    for axis in figure.axes:
        for line in axis.get_lines():
            owners[line] = axis
    legend_boxes = []
    for axis in figure.axes:
        legend = axis.get_legend()
        if legend is not None:
            legend_boxes.append((legend.get_window_extent(), axis))
    for legend in figure.legends:
        legend_boxes.append((legend.get_window_extent(), None))
    for line, axis in owners.items():
        if not line.get_visible():
            continue
        pixels, _ = _line_pixels(line)
        clip = axis.get_window_extent()
        if len(pixels):
            keep = (pixels[:, 0] >= clip.x0 - 2) & (pixels[:, 0] <= clip.x1 + 2) & (pixels[:, 1] >= clip.y0 - 2) & (pixels[:, 1] <= clip.y1 + 2)
            pixels = pixels[keep]
        radius = max(line.get_markersize(), line.get_linewidth()) * dpi_scale / 2.0
        for box, _ in legend_boxes:
            if _hits(box, pixels, radius):
                problems.append(f"legend/data: line {line.get_label()!r} in {axis.get_title()!r}")
        for artist, box in texts:
            if artist.axes is axis and artist in axis.texts + [axis.title]:
                if _hits(box, pixels, radius):
                    problems.append(f"text/data: {artist.get_text()!r} x line {line.get_label()!r}")
            if artist is axis.title or artist.get_text() == axis.get_title(loc="left"):
                if _hits(box, pixels, radius):
                    problems.append(f"title/data: {artist.get_text()!r}")
    for axis in figure.axes:
        for collection in axis.collections:
            offsets = collection.get_offsets()
            if len(offsets) == 0:
                continue
            pixels = collection.get_offset_transform().transform(offsets)
            for box, _ in legend_boxes:
                if _hits(box, pixels, 3 * dpi_scale):
                    problems.append(f"legend/scatter in {axis.get_title(loc='left')!r}")
    for index, legend_a in enumerate(legend_boxes):
        for artist, box in texts:
            if box.overlaps(legend_a[0]) and not legend_a[0].fully_contains(box.x0 + 0.5, box.y0 + 0.5):
                problems.append(f"legend/text: {artist.get_text()!r}")
    for axis in figure.axes:
        bars = [patch.get_window_extent() for patch in axis.patches if patch.get_visible()]
        for box, _ in legend_boxes:
            if any(box.overlaps(bar) for bar in bars):
                problems.append(f"legend/bar in {axis.get_title(loc='left')!r}")
        for collection in axis.collections:
            for path in collection.get_paths():
                pixels = collection.get_transform().transform(path.vertices)
                for box, _ in legend_boxes:
                    if _hits(box, pixels, 1.0):
                        problems.append(f"legend/collection in {axis.get_title(loc='left')!r}")
    for axis in figure.axes:
        legend = axis.get_legend()
        grid_lines = [line for line in axis.get_xgridlines() + axis.get_ygridlines() if line.get_visible()]
        if not grid_lines:
            continue
        masked = legend is not None and legend.get_frame_on() and legend.get_frame().get_alpha() in (None, 1.0) \
            and legend.get_frame().get_facecolor()[3] == 1.0
        candidates = [] if masked else [text for text in (legend.get_texts() if legend else [])]
        candidates += [text for text in axis.texts if text.get_visible()]
        for text in candidates:
            box = text.get_window_extent()
            for grid in grid_lines:
                pixels, _ = _line_pixels(grid)
                if _hits(box, pixels, 0.5):
                    problems.append(f"text/grid: {text.get_text()!r}")
                    break
    for axis in figure.axes:
        frame = axis.get_window_extent()
        edges = []
        if axis.spines["left"].get_visible():
            edges.append((0, frame.x0))
        if axis.spines["bottom"].get_visible():
            edges.append((1, frame.y0))
        markers = []
        for line in axis.get_lines():
            if line.get_visible() and line.get_marker() not in (None, "None", "none", "", " "):
                points = line.get_transform().transform(line.get_xydata())
                markers.append((points, line.get_markersize() * dpi_scale / 2.0, line.get_label()))
        for collection in axis.collections:
            offsets = collection.get_offsets()
            if len(offsets) and hasattr(collection, "get_sizes") and len(collection.get_sizes()):
                radius = np.sqrt(collection.get_sizes().max()) * dpi_scale / 2.0
                markers.append((collection.get_offset_transform().transform(offsets), radius, "scatter"))
        for points, radius, label in markers:
            inside = (points[:, 0] >= frame.x0 - radius) & (points[:, 0] <= frame.x1 + radius) \
                & (points[:, 1] >= frame.y0 - radius) & (points[:, 1] <= frame.y1 + radius)
            points = points[inside]
            for column, edge in edges:
                if len(points) and (np.abs(points[:, column] - edge) < radius + 0.5).any():
                    problems.append(f"marker/spine: {label!r} in {axis.get_title(loc='left')!r}")
    print(f"{name}: {'OK' if not problems else ''}")
    for problem in dict.fromkeys(problems):
        print("   ", problem)
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=pf.DEFAULT_RESULTS)
    args = parser.parse_args()
    total = 0
    with plt.rc_context(pf.RC):
        for name, (renderer, *inputs) in pf.PLOTS.items():
            figure = renderer(*(pd.read_csv(args.results / "data" / f"{source}.csv") for source in inputs))
            total += len(check(figure, name))
            plt.close(figure)
    print("collisions:", total)


if __name__ == "__main__":
    main()
