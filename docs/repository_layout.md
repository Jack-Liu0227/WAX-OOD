# Repository layout

The repository separates reusable calculations from dataset-specific workflows.

```text
WAX/
├─ src/
│  ├─ wax/                 # transport, attribution, U-WaX, decomposition
│  ├─ regression.py        # regression and variance decomposition
│  ├─ density_confidence.py # retrieved-sample density confidence
│  └─ training_size_ood/   # training-size OOD primitives
├─ scripts/
│  ├─ _shared/             # contracts, specifications, hashing, atomic I/O
│  ├─ data_processing/     # data preparation and result summaries
│  ├─ analysis/            # workflow and paper-table adapters
│  ├─ plotting/            # PNG renderers
│  └─ reproduce/            # release verification and paper reproduction
├─ configs/                # active dataset, WaX, paper, and figure settings
├─ Model_Results/
│  ├─ summary/             # active compact summaries
│  ├─ v1/                  # immutable released inputs
│  └─ releases/            # local ZIP inputs, ignored by Git
├─ datasets/               # source research data
├─ models/                 # active model namespace and README
├─ docs/                   # usage and workflow documentation
```

Retired code and historical research assets are maintained outside the active
layout described above.

## Module boundaries

`src/` is the reusable calculation surface. It does not load dataset paths,
paper registries, or manuscript files implicitly.

`scripts/` supplies dataset paths, split strategies, model-result locations,
paper table contracts, and figure renderers. A script can use the reusable
modules, but a reusable module must not import a paper-specific script.

`configs/` supplies versioned choices. `configs/datasets.yaml` defines the
active catalog. `configs/wax.yaml` defines transport and analysis defaults.
`configs/paper.yaml` defines the publication registry and source-table modes.
`configs/figures/` defines figure presentation settings synchronized by
`figure_id` with the current manuscript plot sources.

## Active result namespaces

`Model_Results/summary/` stores compact summaries for active workflows.
`Model_Results/v1/` stores immutable release inputs and reference tables.
`Model_Results/releases/` may remain on the local machine for verification, but
Git ignores it.

Historical planning, prepared, and validation artifacts are kept in the retired
model-results area. The retired Wz/Z-space implementation, models, caches, and
tests are kept in its retired asset area. A checksum manifest is retained for
those Wz assets.

## Data protection rules

Do not overwrite source datasets, models, manuscript inputs, or `v1/`. Write new
artifacts to an explicit output root. Keep generated figures as PNG files at
600 dpi for publication workflows.
