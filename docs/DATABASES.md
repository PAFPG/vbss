# Identification Databases

The standard VBSS package contains no database caches. Extract the optional
`databases.zip` (TOSEC) or `databases-full.zip` (TOSEC and ADF-W) next to
`vbss.exe` to install the caches under `_internal/databases`.
The archives contain no DAT or DB sources. See [building releases](DIST.md)
for how to package local caches you are permitted to redistribute.

## TOSEC

`_internal/databases/tosec.cache` is a generated lookup cache for exact disk-name identification. It is not tracked in the source repository.

If you want to provide latest TOSEC source files, place them in `_internal/databases/TOSEC/`.

Expected files:
- `Commodore Amiga*.dat` (only those related to Commodore Amiga ADF files - not IPF/EXE/ROM/CD/ISO/etc.)

Download sources:
- https://www.tosecdev.org/
- https://www.tosecdev.org/downloads/category/22-datfiles

## ADF-W

The standard VBSS package does not bundle ADF-W source files or `_internal/databases/adfw.cache`. Install the optional database archive or place your own source files under `_internal/databases/ADF-W/`.

The application creates a local ADF-W cache only from those user-provided sources.

Expected files:
- `*.db`

Download sources:
- https://ftp2.grandis.nu/turran/FTP/Non%20Amiga/Tools%20for%20Amiga/ADF-Workshop/
- https://ftp2.grandis.nu/turran/FTP/~Uploads/Crashdisk/ (0Dayz)
- https://eab.abime.net/showthread.php?t=71922 (EAB Thread)
- 
## Identification Behavior

Database loading occurs only for workflows that request disk identification. TOSEC exact matching takes precedence; ADF-W is considered only when TOSEC has no exact match.

See [ADF-NAME-RESOLUTION.md](ADF-NAME-RESOLUTION.md) for matching and output-name selection, and the [TOSEC](../databases/TOSEC/README.md) and [ADF-W](../databases/ADF-W/README.md) directories for supported source files.
