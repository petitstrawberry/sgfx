//! Upload memory for the writes of one submission.

use crate::{Error, Result, UnsupportedFeature, programmable, raw};
use core::ops::Range;

/// Enough for every copy that this backend records.
const ALIGNMENT: u64 = 16;

/// Hands out parts of buffers that are mapped at creation, so that many small
/// writes need one allocation. The encoder retains the buffers until the
/// submitted copies retire.
pub(super) struct Staging {
    /// What the writes still to come take.
    expected: u64,
    current: Option<(raw::Buffer, u64)>,
    full: Vec<raw::Buffer>,
}

impl Staging {
    /// `sizes` are those of the writes to come. They are only an estimate.
    pub fn new(sizes: impl Iterator<Item = u64>) -> Self {
        Self {
            expected: sizes
                .map(|size| size.next_multiple_of(ALIGNMENT))
                .fold(0, u64::saturating_add),
            current: None,
            full: Vec::new(),
        }
    }

    /// Reserve and fill a part. Return its buffer and offset.
    pub fn write(
        &mut self,
        device: &raw::Device,
        size: u64,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<(&raw::Buffer, u64)> {
        let size = size.next_multiple_of(ALIGNMENT);
        let fits = self
            .current
            .as_ref()
            .is_some_and(|(buffer, used)| buffer.size() - used >= size);
        if !fits {
            let limit = device.limits().max_buffer_size;
            if size > limit {
                return Err(Error::Unsupported(UnsupportedFeature::ResourceSize));
            }
            let buffer = programmable::validated(device, || {
                Ok(device.create_buffer(&raw::BufferDescriptor {
                    label: Some("sgfx ordered upload staging"),
                    size: self.expected.clamp(size, limit),
                    usage: raw::BufferUsages::COPY_SRC,
                    mapped_at_creation: true,
                }))
            })?;
            self.full
                .extend(self.current.replace((buffer, 0)).map(|(full, _)| full));
        }
        self.expected = self.expected.saturating_sub(size);
        let (buffer, used) = self.current.as_mut().ok_or(Error::InvalidState)?;
        let range: Range<u64> = *used..*used + size;
        *used = range.end;
        fill(&mut buffer.slice(range.clone()).get_mapped_range_mut());
        Ok((buffer, range.start))
    }

    /// Unmap everything, before the copies are submitted.
    pub fn finish(self) {
        for buffer in self
            .full
            .iter()
            .chain(self.current.iter().map(|(buffer, _)| buffer))
        {
            buffer.unmap();
        }
    }
}
