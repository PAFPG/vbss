# TOSEC database

`../tosec.cache` is a generated lookup cache for offline disk identification. It is not tracked or bundled with the executable; install the separate database archive or generate it from local DAT files.

Place TOSEC DAT files in this directory.

It will allow `--id` to identify restored backups and properly name your ADF files

Expected files:
- `*.dat` (only those related to Commodore Amiga ADF files - not IPF/EXE/ROM/CD/ISO/etc.)

Download source:
- https://www.tosecdev.org/
- https://www.tosecdev.org/downloads/category/22-datfiles

Huge thanks to the TOSEC team for their tremendous effort in providing a public database of Amiga ADF checksums and metadata.