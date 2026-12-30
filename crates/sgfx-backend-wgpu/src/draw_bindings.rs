//! The uniforms and bind groups of fixed-function draws.
//!
//! One buffer holds the uniforms of every draw of a submission, and its writes
//! are ordered with the submissions around it. Draws that sample the same
//! texture therefore share a bind group, across submissions too, and differ
//! only by a dynamic offset.

use crate::{GpuTexture, Uniforms, raw};
use std::sync::Arc;

/// A bind group is dropped after going unused for this many submissions.
const MAX_IDLE_SUBMISSIONS: u64 = 8;
const MIN_DRAWS: u64 = 64;

pub(super) const UNIFORM_SIZE: u64 = core::mem::size_of::<Uniforms>() as u64;

type Sampled = (Arc<GpuTexture>, Arc<raw::Sampler>);

struct Group {
    /// What it samples, kept so that neither address can be used again.
    sampled: Option<Sampled>,
    group: raw::BindGroup,
    last_used: u64,
}

#[derive(Default)]
pub(super) struct DrawBindings {
    buffer: Option<raw::Buffer>,
    /// Distance between the uniforms of two draws.
    stride: u32,
    submission: u64,
    /// The bytes of this submission.
    staged: Vec<u8>,
    last: Option<(Uniforms, u32)>,
    groups: Vec<Group>,
}

impl DrawBindings {
    /// Make room for this many more draws in the submission.
    pub fn reserve(&mut self, device: &raw::Device, queue: &raw::Queue, draws: usize) {
        if draws == 0 {
            return;
        }
        self.stride = (UNIFORM_SIZE as u32)
            .next_multiple_of(device.limits().min_uniform_buffer_offset_alignment);
        let size = self.staged.len() as u64 + draws as u64 * u64::from(self.stride);
        if self
            .buffer
            .as_ref()
            .is_none_or(|buffer| buffer.size() < size)
        {
            // The draws so far keep the buffer that they are bound to.
            self.write(queue);
            self.groups.clear();
            self.buffer = Some(
                device.create_buffer(&raw::BufferDescriptor {
                    label: Some("sgfx wgpu draw uniforms"),
                    size: size
                        .next_power_of_two()
                        .max(MIN_DRAWS * u64::from(self.stride)),
                    usage: raw::BufferUsages::UNIFORM | raw::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            );
        }
    }

    /// The index of the bind group of a draw and the offset of its uniforms. The
    /// index stands for that group until the next call of `reserve` or `finish`.
    pub fn bind(
        &mut self,
        device: &raw::Device,
        layout: &raw::BindGroupLayout,
        uniforms: Uniforms,
        sampled: Option<Sampled>,
    ) -> Option<(usize, u32)> {
        let offset = match self.last {
            Some((last, offset)) if last == uniforms => offset,
            _ => {
                let offset = self.staged.len() as u32;
                self.staged.extend_from_slice(bytemuck::bytes_of(&uniforms));
                self.staged.resize((offset + self.stride) as usize, 0);
                self.last = Some((uniforms, offset));
                offset
            }
        };
        let same = |group: &Group| match (&group.sampled, &sampled) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(&a.0, &b.0) && Arc::ptr_eq(&a.1, &b.1),
            _ => false,
        };
        let index = match self.groups.iter().position(same) {
            Some(index) => index,
            None => {
                let group = create_group(device, layout, self.buffer.as_ref()?, &sampled);
                self.groups.push(Group {
                    sampled,
                    group,
                    last_used: 0,
                });
                self.groups.len() - 1
            }
        };
        self.groups[index].last_used = self.submission;
        Some((index, offset))
    }

    pub fn group(&self, index: usize) -> &raw::BindGroup {
        &self.groups[index].group
    }

    fn write(&mut self, queue: &raw::Queue) {
        if let Some(buffer) = self.buffer.as_ref().filter(|_| !self.staged.is_empty()) {
            queue.write_buffer(buffer, 0, &self.staged);
        }
        self.staged.clear();
        self.last = None;
    }

    /// Hand the uniforms over, right before the draws are submitted.
    pub fn finish(&mut self, queue: &raw::Queue) {
        self.write(queue);
        self.submission += 1;
        let oldest = self.submission.saturating_sub(MAX_IDLE_SUBMISSIONS);
        self.groups.retain(|group| group.last_used >= oldest);
    }

    /// Let go of a texture that is released or replaced.
    pub fn forget(&mut self, texture: &Arc<GpuTexture>) {
        self.groups.retain(|group| {
            group
                .sampled
                .as_ref()
                .is_none_or(|(sampled, _)| !Arc::ptr_eq(sampled, texture))
        });
    }
}

fn create_group(
    device: &raw::Device,
    // Pipelines that sample alike have equivalent layouts.
    layout: &raw::BindGroupLayout,
    buffer: &raw::Buffer,
    sampled: &Option<Sampled>,
) -> raw::BindGroup {
    let mut entries = Vec::with_capacity(3);
    entries.push(raw::BindGroupEntry {
        binding: 0,
        resource: raw::BindingResource::Buffer(raw::BufferBinding {
            buffer,
            offset: 0,
            size: raw::BufferSize::new(UNIFORM_SIZE),
        }),
    });
    if let Some((texture, sampler)) = sampled {
        entries.push(raw::BindGroupEntry {
            binding: 1,
            resource: raw::BindingResource::TextureView(&texture.sampled_view),
        });
        entries.push(raw::BindGroupEntry {
            binding: 2,
            resource: raw::BindingResource::Sampler(sampler.as_ref()),
        });
    }
    device.create_bind_group(&raw::BindGroupDescriptor {
        label: Some("sgfx wgpu draw bind group"),
        layout,
        entries: &entries,
    })
}
