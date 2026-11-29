# Data

Datasets are not stored in the repository. Download them and extract them here so the layout matches:

```text
data/
├── EuroSAT/2750/<class>/*.jpg                         RGB EuroSAT
├── EuroSAT_MS/EuroSAT_MS/<class>/*.tif                13-band EuroSAT (Sentinel-2)
└── UCmerced/UCMerced_LandUse/Images/<class>/*.tif     UC Merced Land Use
```

| Dataset | Source |
| --- | --- |
| EuroSAT RGB | https://zenodo.org/records/7711810 (`EuroSAT_RGB.zip`) |
| EuroSAT 13-band | https://zenodo.org/records/7711810 (`EuroSAT_MS.zip`) |
| UC Merced Land Use | http://weegee.vision.ucmerced.edu/datasets/landuse.html |

To keep the data somewhere else, point the code at it with `ROBUSTNESS_DATA_DIR`:

```bash
export ROBUSTNESS_DATA_DIR=/path/to/data      # PowerShell: $env:ROBUSTNESS_DATA_DIR = "D:\data"
```

If an archive extracts under a different folder name, rename it so each class folder sits at the path above.

Check each dataset's license before redistributing it.
