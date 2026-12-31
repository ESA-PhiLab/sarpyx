# Prepare Sentinel-1 precise orbits

On an online host, with the sarpyx environment active:

```bash
python -m sarpyx.utils.sentinel1_orbits \
  --orbit-root /path/to/snap-seed/auxdata/Orbits --download \
  /data/product1.SAFE /data/product2.zip
```

Only covering POEORB files are fetched from ESA STEP. Files are stored under
`Sentinel-1/POEORB/<satellite>/<sensing-year>/<sensing-month>/`, as SNAP expects.
The original SAFE annotation times and a 120-second interpolation margin are
included. Archive integrity and state-vector coverage are checked before atomic
publication. Valid cached files are reused; invalid files fail, not repaired.

Omit `--download` for a read-only, offline cache check. Missing or unavailable
orbits and network failures exit unsuccessfully. Use the same cache as the
processing SNAP seed; offline compute nodes do not prepare it themselves.

This replaces the bulk mirror `sarpyx.utils.peorb`; its year/month filters and
missing-file reports are retired. There is no compatibility alias.
