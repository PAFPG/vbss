# -*- mode: python ; coding: utf-8 -*-

import sys
from pathlib import Path

sys.path.insert(0, str(Path(SPECPATH) / 'src'))
sys.path.insert(0, SPECPATH)
from bundle_notices import notice_data

bundled_database_assets = [
    ('databases/TOSEC/README.md', 'databases/TOSEC'),
    ('databases/ADF-W/README.md', 'databases/ADF-W'),
]

a = Analysis(
    ['vbss.py'],
    pathex=['src'],
    binaries=[],
    datas=notice_data() + bundled_database_assets + [('media/logo-filled-128x128.png', 'media')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    noarchive=False,
	excludes=[
        'unittest',
        'pydoc',
        'doctest',
    ],
    optimize=2,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    [],
    exclude_binaries=True,
    name='vbss',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=['_mfm_accel*.pyd'],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=['_mfm_accel*.pyd'],
    name='vbs',
)
