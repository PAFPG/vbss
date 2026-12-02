# Third-party notices for the Windows applications

VBSS's `LICENSE` covers project code, not every file in a frozen distribution. Keep each application's `_internal` folder with its executable. It contains this notice, the project license, the build interpreter's `CPython/LICENSE.txt`, and upstream wheel notices in versioned `*.dist-info` directories.

| Component | Where to check the build's terms and credits |
| --- | --- |
| [CPython](https://www.python.org/) and its bundled components | `CPython/LICENSE.txt`. Windows builds also carry runtime DLLs; check the interpreter distribution and the terms for the actual Microsoft Visual C++ redistributables. The decoder includes Tcl/Tk for its GUI. |
| [NumPy](https://numpy.org/) | `numpy-*.dist-info`: NumPy's wheel notices include individual components; Windows wheels may include OpenBLAS and associated runtime libraries. |
| [Pillow](https://python-pillow.org/) | `pillow-*.dist-info`: PIL/Pillow and its bundled image libraries. |
| [opencv-python](https://github.com/opencv/opencv-python) | `opencv_python-*.dist-info`: `LICENSE.txt` covers packaging; `LICENSE-3RD-PARTY.txt` covers OpenCV and other components, including the bundled FFmpeg video backend. This is separate from the optional external `ffmpeg` executable used for video splitting. |
| [backports.zstd](https://pypi.org/project/backports.zstd/) | The backport's wheel notices apply to builds using it (Python before 3.14); newer builds use CPython's `compression.zstd`. |
| [PyInstaller](https://pyinstaller.org/) | Its bootloader is part of the executable. See `pyinstaller-*.dist-info` for the upstream license and bootloader exception. |

Cython is used to generate the native MFM extension. Other Python distributions pulled in by the freezer can depend on the build environment. Before distributing a changed build, review the actual DLLs, frozen module inventory and the upstream notices (including any source-availability requirements); this list is not a clearance of redistribution rights.

The decoder's TOSEC lookup cache has separate provenance in `databases/TOSEC/README.md`. No license for external database material is granted here. For source-tree test data, see `FIXTURES-LICENSE.md`: only the entries explicitly listed in `fixtures-public-manifest.json` are covered by that dedication. The Windows specs do not collect capture fixtures.
