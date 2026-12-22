# Input data

Run `python ../../fetch_data.py` from the benchmark directory (after installing
`rdata`), or run `python fetch_data.py` from the repository root.
The downloader retrieves the exact upstream Git blobs used in the benchmark,
checks their Git object IDs, converts the Cavari R data, and writes both CSVs
into all three benchmark data directories. See the repository README for provenance.
