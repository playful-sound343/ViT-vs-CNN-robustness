# Sample tiles

One 13-band Sentinel-2 tile per EuroSAT class (64×64, uint16, `EuroSAT_MS` format). They're used by the API's
`/api/v1/samples`, the web UI and the tests.

Each tile is taken from the **held-out test split** of `robustness.multiseed`, so the models never trained on it. It is
the first test tile of its class that both seed-42 models classify correctly. The file name is the true class.

Source: EuroSAT, Helber et al., IEEE JSTARS 2019 (https://github.com/phelber/EuroSAT).
