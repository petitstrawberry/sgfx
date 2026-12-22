//! Incremental Vulkan push-constant state, snapshotted at each draw/dispatch.
use ash::vk;
use sgfx::ir;

const STAGES: [ir::ShaderStages; 3] = [
    ir::ShaderStages::VERTEX,
    ir::ShaderStages::FRAGMENT,
    ir::ShaderStages::COMPUTE,
];
const LENGTH: usize = ir::MAX_PUSH_CONSTANT_BYTES as usize;
const WORDS: usize = LENGTH / 4;
/// No update has written this word yet.
const UNSET: u16 = 0;

/// Vulkan updates and ranges are four-byte aligned, so ownership is tracked per
/// word. Resolving a recording copies this state; keep it small.
#[derive(Clone)]
pub(crate) struct PushConstants {
    bytes: [[u8; LENGTH]; 3],
    /// One more than the index in `layouts`, or `UNSET`.
    owners: [[u16; WORDS]; 3],
    layouts: Vec<Vec<ir::PushConstantRange>>,
}
impl Default for PushConstants {
    fn default() -> Self {
        Self {
            bytes: [[0; LENGTH]; 3],
            owners: [[UNSET; WORDS]; 3],
            layouts: Vec::new(),
        }
    }
}
impl PushConstants {
    fn owner(&self, ranges: &[ir::PushConstantRange]) -> Option<u16> {
        let index = self.layouts.iter().position(|stored| stored == ranges)?;
        u16::try_from(index + 1).ok()
    }

    /// Validate and update the bytes, returning whether their values or layout
    /// ownership changed. Repeating an identical update needs no new snapshot.
    pub fn update(
        &mut self,
        layout: &ir::PipelineLayoutDesc,
        stages: ir::ShaderStages,
        offset: u32,
        data: &[u8],
    ) -> Result<bool, vk::Result> {
        layout
            .validate_push_constants(stages, offset, data)
            .map_err(crate::resources::failure)?;
        let ranges = layout.push_constant_ranges();
        let owner = match self.owner(ranges) {
            Some(owner) => owner,
            None => {
                let owner = u16::try_from(self.layouts.len() + 1)
                    .map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;
                self.layouts.push(ranges.to_vec());
                owner
            }
        };
        let range = offset as usize..offset as usize + data.len();
        let words = range.start / 4..range.end / 4;
        let mut changed = false;
        for (index, stage) in STAGES.into_iter().enumerate() {
            if stages.contains(stage) {
                let bytes = &mut self.bytes[index][range.clone()];
                let owners = &mut self.owners[index][words.clone()];
                changed |= *bytes != *data || owners.iter().any(|previous| *previous != owner);
                bytes.copy_from_slice(data);
                owners.fill(owner);
            }
        }
        Ok(changed)
    }

    /// Split overlapping ranges at their boundaries so each update provides
    /// every stage declaring those bytes, as required by Vulkan and WGPU.
    pub fn snapshot(
        &self,
        layout: &ir::PipelineLayoutDesc,
    ) -> Result<Vec<ir::OwnedCommand>, vk::Result> {
        let ranges = layout.push_constant_ranges();
        // Stored layouts are unique, so one index identifies compatible words.
        let compatible = self.owner(ranges);
        let mut boundaries = ranges
            .iter()
            .flat_map(|range| [range.offset(), range.offset() + range.size()])
            .collect::<Vec<_>>();
        boundaries.sort_unstable();
        boundaries.dedup();
        let mut commands = Vec::new();
        for window in boundaries.windows(2) {
            let start = window[0];
            let end = window[1];
            let mut stages = ir::ShaderStages::empty();
            for range in ranges {
                if range.offset() <= start && end <= range.offset() + range.size() {
                    stages |= range.stages();
                }
            }
            if stages.is_empty() {
                continue;
            }
            let mut bytes = vec![0; (end - start) as usize];
            let mut known = [false; WORDS];
            for (index, stage) in STAGES.into_iter().enumerate() {
                if !stages.contains(stage) {
                    continue;
                }
                let words = start as usize / 4..end as usize / 4;
                let source = self.bytes[index][start as usize..end as usize].chunks_exact(4);
                for (((word, owner), source), destination) in words
                    .clone()
                    .zip(&self.owners[index][words])
                    .zip(source)
                    .zip(bytes.chunks_exact_mut(4))
                {
                    if *owner == UNSET {
                        continue;
                    }
                    if Some(*owner) != compatible || (known[word] && *destination != *source) {
                        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
                    }
                    destination.copy_from_slice(source);
                    known[word] = true;
                }
            }
            commands.push(ir::OwnedCommand::SetPushConstants {
                stages,
                offset: start,
                data: bytes,
            });
        }
        Ok(commands)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn layout(ranges: &[(ir::ShaderStages, u32, u32)]) -> ir::PipelineLayoutDesc {
        ir::PipelineLayoutDesc::new(vec![])
            .unwrap()
            .with_push_constant_ranges(
                ranges
                    .iter()
                    .map(|&(stage, offset, size)| {
                        ir::PushConstantRange::new(stage, offset, size).unwrap()
                    })
                    .collect(),
            )
            .unwrap()
    }
    fn values(commands: &[ir::OwnedCommand]) -> Vec<(ir::ShaderStages, u32, Vec<u8>)> {
        commands
            .iter()
            .map(|command| match command {
                ir::OwnedCommand::SetPushConstants {
                    stages,
                    offset,
                    data,
                } => (*stages, *offset, data.clone()),
                _ => panic!("push-constant snapshot contains another command"),
            })
            .collect()
    }
    #[test]
    fn repeated_values_still_track_stage_and_layout_ownership_changes() {
        let first = layout(&[(STAGES[0], 0, 4)]);
        let second = layout(&[(STAGES[0], 0, 8)]);
        let mut state = PushConstants::default();
        assert!(state.update(&first, STAGES[0], 0, &[0; 4]).unwrap());
        assert!(!state.update(&first, STAGES[0], 0, &[0; 4]).unwrap());
        assert!(state.update(&first, STAGES[0], 0, &[7; 4]).unwrap());
        assert!(!state.update(&first, STAGES[0], 0, &[7; 4]).unwrap());
        assert!(state.update(&second, STAGES[0], 0, &[7; 4]).unwrap());
        assert!(state.snapshot(&first).is_err());
        assert!(state.update(&first, STAGES[0], 0, &[7; 4]).unwrap());
        assert!(state.snapshot(&first).is_ok());
    }

    #[test]
    fn snapshots_own_incremental_bytes_and_split_overlapping_stage_ranges() {
        let layout = layout(&[(STAGES[0], 0, 32), (STAGES[1], 0, 16)]);
        let mut state = PushConstants::default();
        state
            .update(&layout, STAGES[0] | STAGES[1], 0, &[1; 16])
            .unwrap();
        state.update(&layout, STAGES[0], 16, &[2; 16]).unwrap();
        let first = state.snapshot(&layout).unwrap();
        state
            .update(&layout, STAGES[0] | STAGES[1], 4, &[3; 4])
            .unwrap();
        assert_eq!(
            values(&first),
            vec![
                (STAGES[0] | STAGES[1], 0, vec![1; 16]),
                (STAGES[0], 16, vec![2; 16])
            ]
        );
        let mut updated = vec![1; 16];
        updated[4..8].fill(3);
        assert_eq!(
            values(&state.snapshot(&layout).unwrap()),
            vec![
                (STAGES[0] | STAGES[1], 0, updated),
                (STAGES[0], 16, vec![2; 16])
            ]
        );
        assert!(state.update(&layout, STAGES[0], 0, &[9; 4]).is_err());
    }
    #[test]
    fn the_full_range_is_tracked_with_compact_state() {
        let limit = ir::MAX_PUSH_CONSTANT_BYTES;
        let layout = layout(&[(STAGES[0] | STAGES[1], 0, limit)]);
        let mut state = PushConstants::default();
        let data = (0..limit).map(|byte| byte as u8).collect::<Vec<_>>();
        let stages = STAGES[0] | STAGES[1];
        assert!(state.update(&layout, stages, 0, &data).unwrap());
        assert!(!state.update(&layout, stages, 0, &data).unwrap());
        assert!(state.update(&layout, stages, limit - 4, &[9; 4]).unwrap());
        let mut expected = data;
        expected[limit as usize - 4..].fill(9);
        assert_eq!(
            values(&state.snapshot(&layout).unwrap()),
            vec![(stages, 0, expected)]
        );
        assert!(state.update(&layout, stages, limit, &[0; 4]).is_err());
        assert!(size_of::<PushConstants>() <= 5 * 1024);
    }

    #[test]
    fn incompatible_layouts_do_not_disturb_old_bytes_but_cannot_supply_active_ranges() {
        let first = layout(&[(STAGES[1], 0, 16)]);
        let second = layout(&[(STAGES[1], 16, 16)]);
        let conflicting = layout(&[(STAGES[1], 0, 32)]);
        let mut state = PushConstants::default();
        state.update(&first, STAGES[1], 0, &[4; 16]).unwrap();
        state.update(&second, STAGES[1], 16, &[5; 16]).unwrap();
        assert_eq!(
            values(&state.snapshot(&first).unwrap()),
            vec![(STAGES[1], 0, vec![4; 16])]
        );
        assert_eq!(
            values(&state.snapshot(&second).unwrap()),
            vec![(STAGES[1], 16, vec![5; 16])]
        );
        assert!(state.snapshot(&conflicting).is_err());
        assert!(state.snapshot(&layout(&[])).unwrap().is_empty());
    }
}
