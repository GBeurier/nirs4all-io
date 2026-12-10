# Public dataset producer identity

`nirs4all_io.producer_evidence.dataset_identity_facts(dataset_or_envelope)`
projects a validated public Dataset to content identities and small descriptors,
without retaining raw arrays or row/group labels. Call it once at a host fit
boundary while the actual inputs are available.

The full `dataset_fingerprint` is SHA-256 of existing
`public_content.dataset_content_bytes`, profile
`nirs4all.io.dataset-content.v1`. It includes logical values, masks, units,
axes, identities, targets, groups, origins, repetitions and declared partitions.
The target and sample-manifest component fingerprints use the same tagged
canonical encoding with namespaces `nirs4all.io.target-content.v1` and
`nirs4all.io.sample-manifest.v1`. These are content identities, not DatasetSpec
canonical JSON or DMD schema/plan/relation identities. Existing masked storage
and signed-zero content policies apply without a new numerical interpretation.
All three identities share `public_content.dataset_content_record` normalization:
Unicode storage widths and all-string object columns become the same logical
string dtype before hashing. Thus equal labels/groups do not split identities
solely because one host used object storage and another used a Unicode array.

Returned descriptors are `n_samples`, `n_features` (null when no scalar dense
matrix feature count applies), `task_type`, `target_names`, `source_ids` and
`partition_counts`. The helper makes no ML folds, safety attestations, task
selection, parser or model execution. It changes no Rust, C ABI or wire schema.
The Python binding accepts the public V1 and V2 dataset records supported by
its `Dataset` entry point. The parity oracle accepts its V1 dataset records.
