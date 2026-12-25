// SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
use std::collections::BTreeMap;

use dag_ml_data::{GroupId, RepetitionId, SampleId, SampleRelation, SourceId};
use nirs4all_io::materialize::EnviRegionSource;
use nirs4all_io_core::materialize::envi_region::EnviRegionRecipe;
use nirs4all_io_core::public_dataset::metadata_row;
use nirs4all_io_core::spec::SpecError;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::packed_dataset::{public_dataset_targets, PublicTargets};
use crate::{err, SourceProvider};

pub(super) struct EnviAuthority {
    pub recipe_sha256: String,
    pub cohort: Option<Value>,
}

impl SourceProvider {
    /// Project the selected ENVI source from an admitted portable declaration.
    ///
    /// The optional public IO v2 or v3 cohort supplies the exact sample
    /// identities, grouping, origin labels, declared partitions, fold labels,
    /// repetitions and masked targets. Its other measurement sources stay in
    /// the portable declaration. Fold labels are retained as relation metadata.
    pub fn from_envi_source(source: EnviRegionSource) -> Result<Self, SpecError> {
        let recipe: EnviRegionRecipe = serde_json::from_str(source.recipe_json()).map_err(err)?;
        let authority = EnviAuthority {
            recipe_sha256: format!("{:x}", Sha256::digest(source.recipe_json().as_bytes())),
            cohort: recipe.cohort,
        };
        let source_id = SourceId::new(source.source_id()).map_err(err)?;
        let regions = source
            .into_regions()
            .into_iter()
            .map(|sample| Ok((SampleId::new(sample.sample_id).map_err(err)?, sample.region)))
            .collect::<Result<Vec<_>, SpecError>>()?;
        Self::project_envi_regions(&source_id, regions, Some(authority))
    }
}

/// Attach IO's declared cohort roles to the already aligned cube rows.
pub(super) fn project_envi_cohort(
    cohort: &Value,
    samples: &[SampleId],
    relations: &mut [SampleRelation],
) -> Result<PublicTargets, SpecError> {
    let raw = &cohort["dataset"];
    let ids = raw["sample_ids"]
        .as_array()
        .ok_or_else(|| err("ENVI cohort is missing its sample IDs"))?;
    if samples.len() != ids.len()
        || !samples
            .iter()
            .zip(ids)
            .all(|(sample, id)| id.as_str() == Some(sample.as_str()))
    {
        return Err(err(
            "ENVI regions do not match the admitted cohort sample identities",
        ));
    }

    let targets = public_dataset_targets(raw, samples)?;
    let single_target = match targets.1.as_slice() {
        [id] => Some(id),
        _ => None,
    };
    let groups = raw["groups"]["values"].as_array();
    let units = raw["independent_unit_ids"].as_array();
    let mut origin_groups = BTreeMap::new();
    let mut unit_groups = BTreeMap::new();
    for (index, relation) in relations.iter_mut().enumerate() {
        let origin = &cohort["origin_ids"][index];
        let unit = units.map(|rows| &rows[index]);
        let group = groups.map(|rows| &rows[index]).or(unit).unwrap_or(origin);
        let group_id = GroupId::new(
            group
                .as_str()
                .map_or_else(|| group.to_string(), str::to_owned),
        )
        .map_err(err)?;
        // A single provider group must be able to keep every repeated
        // input origin and independent unit together.
        check_group(&mut origin_groups, origin, &group_id)?;
        if let Some(unit) = unit {
            check_group(&mut unit_groups, unit, &group_id)?;
            relation
                .metadata
                .insert("independent_unit_id".into(), unit.clone());
        }
        let partition = &raw["partitions"]["values"][index];
        relation.metadata.extend([
            ("partition".into(), partition.clone()),
            ("io.partition".into(), partition.clone()),
            ("input_origin_id".into(), origin.clone()),
            ("group_id".into(), json!(group_id)),
        ]);
        relation.metadata.extend(metadata_row(raw, index));
        if let Some(fold) = cohort["fold_ids"][index].as_str() {
            relation.metadata.insert("fold_id".into(), json!(fold));
        }
        relation.group_id = Some(group_id);
        relation.repetition_id = raw["repetition_ids"][index]
            .as_str()
            .map(RepetitionId::new)
            .transpose()
            .map_err(err)?;
        relation.target_id = single_target.cloned();
    }
    Ok(targets)
}

fn check_group(
    groups: &mut BTreeMap<String, GroupId>,
    unit: &Value,
    group: &GroupId,
) -> Result<(), SpecError> {
    if groups
        .insert(unit.to_string(), group.clone())
        .is_some_and(|previous| previous != *group)
    {
        return Err(err(format!(
            "ENVI cohort origin or independent unit {unit} crosses provider groups"
        )));
    }
    Ok(())
}
