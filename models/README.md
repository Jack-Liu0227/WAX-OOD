# Model artifacts

`models/` contains only model artifacts required by active workflows. Each
active model directory must retain a manifest describing its task identity,
feature order, training configuration, and input hashes.

The retired Z-space coordinate models were moved to
the retired Wz/Z-space model area and are not loaded by current scripts.

Legacy causal-discovery model bundles were moved to
the retired legacy-model area; the active `models/` namespace contains no retired
workflow artifacts.
