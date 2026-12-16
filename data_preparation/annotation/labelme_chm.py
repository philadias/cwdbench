"""LabelMe with toggleable CHM overlays for annotation review.

Adds a height-model overlay to LabelMe WITHOUT modifying the installed package:
this launcher imports labelme, monkeypatches MainWindow, and runs. Annotations
stay in RGB pixel coordinates -- the CHM is display-only.

Keys:
  C        cycle view:  RGB  ->  RGB+CHM blend  ->  CHM only  ->  RGB
  ] / [    increase / decrease CHM opacity (blend mode)
  X        switch between two CHM sources
  V        cycle all shapes, polygons and boxes

The overlay reuses LabelMe's own brightness/contrast pixmap-swap path
(canvas.load_pixmap(clear_shapes=False)), so shapes and zoom are preserved and
no annotation coordinate ever moves.

CHM tiles: for an RGB image <stem>.<ext>, the overlay is looked up as
  <chm_dir>/<stem>.png   (a pre-aligned, same-size, COLOUR-MAPPED CHM image)
Generate them with make_chm_overlays.py. Alignment must be exact (same pixel
grid) -- matching dimensions alone is not enough if the geotransforms differ.

  python bench.py labelme --tiles-dir work/site/labels/review --chm-dir work/site/chm
"""
import sys, os
try:
    import numpy as np
    from PyQt5 import QtGui
    from PyQt5.QtGui import QKeySequence
    from PyQt5.QtWidgets import QShortcut
except ImportError as exc:
    raise SystemExit(f"{exc}. Run with the desktop environment in docs/annotation.md") from exc

# --chm-dir is the primary overlay; --chm-dir2 (optional) adds a second,
# EXPERIMENTAL overlay source you can flip to in-app with the X key.
CHM_DIRS = []; CHM_NAMES = []
for flag, nm in (('--chm-dir', 'CHM'), ('--chm-dir2', 'CHM-2')):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        CHM_DIRS.append(sys.argv[i + 1]); CHM_NAMES.append(nm)
        del sys.argv[i:i + 2]
CHM_DIR = CHM_DIRS[0] if CHM_DIRS else None

# labelme/__init__.py does `import onnxruntime` at startup but NEVER uses it in its
# own code (only AI-assisted annotation would, which this tool doesn't). On Windows
# onnxruntime's native DLL frequently fails to initialise ("DLL load failed ...",
# usually a missing MSVC runtime), which crashes labelme's import. If it won't load,
# stub it so labelme imports cleanly. No-op wherever onnxruntime imports fine.
import types
try:
    import onnxruntime  # noqa: F401
except Exception:
    _stub = types.ModuleType('onnxruntime')
    _stub.__getattr__ = lambda name: None          # any attr access -> harmless None
    sys.modules['onnxruntime'] = _stub

try:
    import labelme.app as A
    from labelme.utils import img_qt_to_arr
except ImportError as exc:
    raise SystemExit(f"{exc}. Install LabelMe 6.3.1 as described in docs/annotation.md") from exc

_MODES = ['RGB', 'RGB + CHM', 'CHM only']


def _find_chm(main):
    """Path to the active CHM overlay matching the current RGB image, or None."""
    ipath = getattr(main, '_image_path', None) or getattr(main, 'imagePath', None)
    src = getattr(main, '_chm_src', 0)
    if not CHM_DIRS or not ipath:
        return None
    d = CHM_DIRS[src % len(CHM_DIRS)]
    stem = os.path.splitext(os.path.basename(ipath))[0]
    p = os.path.join(d, stem + '.png')
    return p if os.path.exists(p) else None


def _compose(main):
    """Build the display pixmap for the current mode and push it to the canvas."""
    rgb = getattr(main, '_chm_rgb_arr', None)
    if rgb is None:
        return
    canvas = main._canvas_widgets.canvas
    mode = main._chm_mode
    if mode == 0 or getattr(main, '_chm_arr', None) is None:      # RGB
        out = rgb[..., :3].copy()
    else:
        chm = main._chm_arr[..., :3]
        if mode == 2:                                             # CHM only
            out = chm.copy()
        else:                                                     # blend
            al = main._chm_opacity
            out = ((1 - al) * rgb[..., :3] + al * chm).astype(np.uint8)
    h, w = out.shape[:2]
    out = np.ascontiguousarray(out.astype(np.uint8))
    qimg = QtGui.QImage(out.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
    canvas.load_pixmap(QtGui.QPixmap.fromImage(qimg.copy()), clear_shapes=False)
    have = getattr(main, '_chm_arr', None) is not None
    msg = f'CHM view: {_MODES[mode]}' if have else 'CHM view: (no CHM overlay for this tile)'
    if have and mode == 1:
        msg += f'   opacity {main._chm_opacity:.2f}'
    try:
        main.statusBar().showMessage(msg, 4000)
    except Exception:
        pass


def _cycle(main):
    main._chm_mode = (getattr(main, '_chm_mode', 0) + 1) % 3
    _compose(main)


def _opacity(main, d):
    if getattr(main, '_chm_arr', None) is None:
        return
    main._chm_opacity = float(np.clip(getattr(main, '_chm_opacity', 0.45) + d, 0.0, 1.0))
    if main._chm_mode == 0:
        main._chm_mode = 1
    _compose(main)


# ---- box / polygon display filter -------------------------------------------
_SHAPE_MODES = ['all shapes', 'polygons only (masks)', 'boxes only (OBB)']
_BOX_TYPES = {'rectangle', 'oriented_rectangle'}


def _apply_shape_filter(main):
    """Show/hide shapes by type (display only -- never touches the saved JSON)."""
    canvas = getattr(main, '_canvas_widgets', None)
    canvas = canvas.canvas if canvas else None
    if canvas is None:
        return
    mode = getattr(main, '_shape_filter', 0)
    for sh in list(canvas.shapes):
        st = getattr(sh, 'shape_type', None)
        vis = True if mode == 0 else (st == 'polygon' if mode == 1 else st in _BOX_TYPES)
        canvas.set_shape_visible(sh, vis)
    canvas.update()
    try:
        main.statusBar().showMessage(f'Showing: {_SHAPE_MODES[mode]}', 4000)
    except Exception:
        pass


def _cycle_shapes(main):
    main._shape_filter = (getattr(main, '_shape_filter', 0) + 1) % 3
    _apply_shape_filter(main)


def _load_overlay(main):
    """Load the active-source CHM overlay for the current image into _chm_arr."""
    cp = _find_chm(main)
    arr = None
    if cp and not (image := QtGui.QImage(cp)).isNull():
        arr = img_qt_to_arr(image)
        if main._chm_rgb_arr is not None and arr.shape[:2] != main._chm_rgb_arr.shape[:2]:
            arr = None                                            # refuse a misaligned overlay
    main._chm_arr = arr


def _switch_src(main):
    """Flip between the primary and experimental CHM overlay sources (X key)."""
    if len(CHM_DIRS) < 2:
        return
    main._chm_src = (getattr(main, '_chm_src', 0) + 1) % len(CHM_DIRS)
    _load_overlay(main)
    if main._chm_mode == 0:
        main._chm_mode = 1                                        # show it so the switch is visible
    _compose(main)
    try:
        main.statusBar().showMessage(f'CHM source: {CHM_NAMES[main._chm_src]}', 4000)
    except Exception:
        pass


def apply_patches():
    if getattr(A.MainWindow, '_chm_patched', False):
        return
    orig_init = A.MainWindow.__init__
    orig_load = A.MainWindow._load_file

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        self._chm_mode = 0
        self._chm_opacity = 0.45
        # LabelMe may already have loaded the first image during initialization.
        self._chm_arr = getattr(self, "_chm_arr", None)
        self._chm_rgb_arr = getattr(self, "_chm_rgb_arr", None)
        self._shape_filter = 0
        self._chm_src = 0
        # QShortcuts fire regardless of whether canvas or window holds focus,
        # unlike a keyPressEvent override (key events go to the focused canvas).
        QShortcut(QKeySequence('C'), self, activated=lambda: _cycle(self))
        QShortcut(QKeySequence(']'), self, activated=lambda: _opacity(self, +0.1))
        QShortcut(QKeySequence('['), self, activated=lambda: _opacity(self, -0.1))
        QShortcut(QKeySequence('V'), self, activated=lambda: _cycle_shapes(self))
        if len(CHM_DIRS) > 1:                                     # X: flip CHM source
            QShortcut(QKeySequence('X'), self, activated=lambda: _switch_src(self))

    def load_file(self, image_or_label_path=None):
        result = orig_load(self, image_or_label_path=image_or_label_path)
        pm = self._canvas_widgets.canvas.pixmap
        self._chm_rgb_arr = img_qt_to_arr(pm.toImage()) if pm and not pm.isNull() else None
        _load_overlay(self)
        if getattr(self, '_chm_mode', 0) != 0:                    # keep view across images
            _compose(self)
        if getattr(self, '_shape_filter', 0) != 0:                # re-apply box/poly filter
            _apply_shape_filter(self)
        return result

    A.MainWindow.__init__ = init
    A.MainWindow._load_file = load_file
    A.MainWindow._chm_patched = True


def main():
    apply_patches()
    # labelme's CLI entry is labelme.__main__:main (it constructs the same
    # app.MainWindow we patched above -- method patches on the class apply there).
    import labelme.__main__ as entry
    entry.main()


if __name__ == '__main__':
    main()
