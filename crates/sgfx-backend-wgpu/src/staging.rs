//! Upload memory for the writes of a submission.

use crate::{Error, Result, UnsupportedFeature, programmable, raw};
use core::ops::Range;
use std::sync::{Arc, Mutex};

/// Enough for every copy that this backend records.
const ALIGNMENT: u64 = 16;
/// Smaller buffers are not worth it for memory that is used again.
const MIN_SIZE: u64 = 1 << 16;
/// Memory is given back after going unused for this many submissions.
const MAX_IDLE_SUBMISSIONS: u64 = 8;

struct Idle {
    buffer: raw::Buffer,
    last_used: u64,
}

/// Hands out parts of mapped buffers, so that many small writes need one
/// allocation. The buffers are mapped again after the copies from them, because
/// new ones have to be cleared, which takes longer than to fill them.
#[derive(Default)]
pub(super) struct Staging {
    /// What the writes still to come take.
    expected: u64,
    current: Option<(raw::Buffer, u64)>,
    full: Vec<raw::Buffer>,
    /// Mapped, with nothing in them that is needed. They arrive here when the
    /// device is done with them.
    idle: Arc<Mutex<Vec<Idle>>>,
    submission: u64,
}

impl Staging {
    /// `sizes` are those of the writes to come. They are only an estimate.
    pub fn expect(&mut self, sizes: impl Iterator<Item = u64>) {
        self.expected = sizes
            .map(|size| size.next_multiple_of(ALIGNMENT))
            .fold(0, u64::saturating_add);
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
            let wanted = self.expected.clamp(size, limit);
            let buffer = match self.take_idle(wanted) {
                Some(buffer) => buffer,
                None => programmable::validated(device, || {
                    Ok(device.create_buffer(&raw::BufferDescriptor {
                        label: Some("sgfx ordered upload staging"),
                        // The next frame may need a little more.
                        size: (wanted.max(MIN_SIZE).checked_next_power_of_two())
                            .map_or(wanted, |rounded| rounded.min(limit).max(wanted)),
                        usage: raw::BufferUsages::COPY_SRC | raw::BufferUsages::MAP_WRITE,
                        mapped_at_creation: true,
                    }))
                })?,
            };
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

    /// The smallest idle buffer that is large enough.
    fn take_idle(&self, size: u64) -> Option<raw::Buffer> {
        let mut idle = self.idle.lock().ok()?;
        let (index, _) = (idle.iter().enumerate())
            .filter(|(_, idle)| idle.buffer.size() >= size)
            .min_by_key(|(_, idle)| idle.buffer.size())?;
        Some(idle.swap_remove(index).buffer)
    }

    /// Unmap everything, before the copies are submitted. Return the buffers.
    pub fn finish(&mut self) -> Vec<raw::Buffer> {
        self.expected = 0;
        let mut used = core::mem::take(&mut self.full);
        used.extend(self.current.take().map(|(buffer, _)| buffer));
        for buffer in &used {
            buffer.unmap();
        }
        used
    }

    /// Get buffers back once the copies from them, now submitted, are done.
    pub fn recall(&mut self, used: Vec<raw::Buffer>) {
        self.submission += 1;
        let submission = self.submission;
        if let Ok(mut idle) = self.idle.lock() {
            idle.retain(|idle| submission - idle.last_used <= MAX_IDLE_SUBMISSIONS);
        }
        for buffer in used {
            let mapped = buffer.clone();
            let idle = Arc::downgrade(&self.idle);
            buffer
                .slice(..)
                .map_async(raw::MapMode::Write, move |result| {
                    let Some(idle) = idle.upgrade().filter(|_| result.is_ok()) else {
                        return;
                    };
                    if let Ok(mut idle) = idle.lock() {
                        idle.push(Idle {
                            buffer: mapped,
                            last_used: submission,
                        });
                    }
                });
        }
    }

    #[cfg(test)]
    pub fn idle(&self) -> Vec<raw::Buffer> {
        let idle = self.idle.lock().unwrap();
        idle.iter().map(|idle| idle.buffer.clone()).collect()
    }
}
