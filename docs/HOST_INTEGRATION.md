# Integrating dataset assembly

IO proposes and validates dataset structure, resolves declared inputs, and
materializes sources, targets, metadata and partitions. Hosts authorize access
to files, choose resource budgets, and decide which downstream operations can
consume the result. Formats decodes vendor records. The modelling runtime
owns training, scoring and cross-validation.

## Review and materialize an explicit specification

Use the native Python wheel to inspect a local input, present the recommendations,
and materialize the reviewed DatasetSpec. Inference scores are ordinal signals
for review. A host should show the evidence and ambiguity alongside a score.

```python
import json
from pathlib import Path

import nirs4all_io as nio

plan = nio.infer("data/mango", conventions=["nirs4all-classic"])
print(plan.recommendations, plan.warnings)

spec = plan.resolved_spec
if spec is None:
    raise ValueError("Choose the dataset sources and roles explicitly")
nio.validate(spec)
Path("dataset.nirs4all.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
package = nio.to_dataset_package(spec, limits={"max_rows": 200_000})
```

Keep the user's specification when a diagnostic operation uses different
missing-value or aggregation settings. Save the original inputs alongside a
file-backed declaration and preserve their logical paths. For an explicit
specification with relative file names, pass a host-authorized `base_dir`
when reopening it. A fresh materialization checks the supplied inputs against
the recipe. A path alone cannot establish byte identity. Other document types
and browser readers are listed in [Saving and reopening datasets](DATASET_EXCHANGE.md).

## Choose the output for the consuming host

| Output | Use |
| --- | --- |
| `load(spec)` | Structural summary for previews and inspection. |
| `to_dataset_package(spec)` | Target-agnostic package with the materialized data and manifest. |
| `load(spec, target="spectrodataset")` | Explicit Python adaptation to the installed modelling SDK. Importing IO alone requires no SDK. |
| `to_dag_ml_data` or `emit-dagml` | Rust IO–DMD bridge for the declared {ref}`identity and envelope contract <rust-dataset-bridge>`. |

### SpectroDataset projection

The adapter passes features, targets, metadata, fold assignments and configured
repetition or aggregation settings to the SDK. Spectra and numeric
targets are the exact float64 values of the package, or float32 values after an
explicit `float32` request. The partitions come in the order `train`, `val`,
`test`, `predict`. Each one has the columns of the training, found by their names
or their positions on the axis; a warning counts the columns that are left out,
and a missing band is refused. The unit is the declared one, or `None`.

`set_identity_columns` receives the metadata columns that `sample_index` names:
`sample_id`, `observation_id`, `group_id` and `repetition_id`.

A SpectroDataset has one matrix for each source. A source with several
processings is refused: read it with `target="dataset_package"`.

`read_targets`, `target_cells`, `band_positions` and `bands_in` give a host the
rules for its own arrays: the task and the numbers of the classes, the missing
cells of a target, and the bands of an axis in another unit.

Declared weights appear as the `__sample_weight__` metadata column in the
SpectroDataset projection. A consuming operation must explicitly use the weights.

### Host file and memory policy

The native file-backed API supports [host read and shape limits](API.md#native-resource-budgets-published-wheel-and-rust-facade).
The Rust [role-tagged adapter](API.md#rust-host-adapter-for-role-tagged-studio-configs)
can use a capability-rooted directory with tighter constraints for its specific
input profile. Hosts remain responsible for authorizing inputs and allocating
memory. The filesystem-free browser API operates on supplied named buffers.
