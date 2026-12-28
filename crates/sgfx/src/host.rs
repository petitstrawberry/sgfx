//! Window-surface integration for host SGFX backends.

use core::time::Duration;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use sgfx_core::backend::{
    CommandExecutor, CommandSubmitter, Completion, CompletionStatus, SubmitError,
};

use crate::{BackendKind, Error, Instance, Result, ir};

/// Selected host window context and presentation surface.
pub struct WindowContext {
    backend: sgfx_backend_wgpu::WindowContext,
}

impl WindowContext {
    /// Create mapped physical targets for one logical resource table.
    ///
    /// # Arguments
    ///
    /// * `resources` - Logical SGFX resource table.
    /// * `targets` - Presentation texture identities to materialize.
    ///
    /// # Returns
    ///
    /// A backend-owned mapped target session.
    pub fn create_mapped_target_session(
        &self,
        resources: alloc::rc::Rc<ir::ResourceTable>,
        targets: &[ir::TextureId],
    ) -> Result<MappedTargetSession> {
        self.backend
            .create_mapped_target_session(resources, targets)
            .map(|backend| MappedTargetSession { backend })
            .map_err(Error::Wgpu)
    }

    /// Reconfigure the presentation surface after a physical resize.
    ///
    /// # Arguments
    ///
    /// * `width` - New non-zero physical width.
    /// * `height` - New non-zero physical height.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.backend.resize(width, height);
    }

    /// Present one mapped target through the selected host backend.
    ///
    /// # Arguments
    ///
    /// * `session` - Session that owns the mapped image.
    /// * `target` - Logical texture identity to present.
    ///
    /// # Returns
    ///
    /// Success after queuing and presenting the surface frame.
    pub fn present(&mut self, session: &MappedTargetSession, target: ir::TextureId) -> Result<()> {
        self.backend
            .present(&session.backend, target)
            .map_err(Error::Wgpu)
    }

    /// Return whether the selected backend supports depth attachments.
    ///
    /// # Returns
    ///
    /// `true` when depth-enabled SGFX canvas passes are available.
    pub const fn supports_depth(&self) -> bool {
        true
    }
}

impl Instance {
    /// Create a host presentation context from borrowed native window handles.
    ///
    /// # Arguments
    ///
    /// * `raw_display_handle` - Display handle retained by the platform window.
    /// * `raw_window_handle` - Window handle retained by the platform window.
    /// * `width` - Initial physical surface width.
    /// * `height` - Initial physical surface height.
    ///
    /// # Returns
    ///
    /// A selected SGFX host window context.
    ///
    /// # Safety
    ///
    /// Both raw handles must remain valid until the returned context is
    /// dropped. The platform must therefore drop its SGFX renderer before the
    /// native window and display objects.
    pub unsafe fn create_window_context(
        &self,
        raw_display_handle: RawDisplayHandle,
        raw_window_handle: RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<WindowContext> {
        // SAFETY: forwarded unchanged from this method's contract.
        unsafe {
            self.create_window_context_with_transparency(
                raw_display_handle,
                raw_window_handle,
                width,
                height,
                false,
            )
        }
    }

    /// Create a host presentation context with an explicit alpha requirement.
    ///
    /// When `transparent` is true, the selected backend must preserve the
    /// alpha channel presented to the platform compositor.
    ///
    /// # Safety
    ///
    /// Both raw handles must remain valid until the returned context is
    /// dropped. The platform must therefore drop its SGFX renderer before the
    /// native window and display objects.
    pub unsafe fn create_window_context_with_transparency(
        &self,
        raw_display_handle: RawDisplayHandle,
        raw_window_handle: RawWindowHandle,
        width: u32,
        height: u32,
        transparent: bool,
    ) -> Result<WindowContext> {
        match self.backend() {
            BackendKind::Wgpu => {
                // SAFETY: the caller upholds the raw-handle lifetime contract.
                unsafe {
                    sgfx_backend_wgpu::WindowContext::new_with_transparency(
                        raw_display_handle,
                        raw_window_handle,
                        width,
                        height,
                        transparent,
                    )
                }
                .map(|backend| WindowContext { backend })
                .map_err(Error::Wgpu)
            }
            backend => Err(Error::BackendUnavailable(backend)),
        }
    }
}

/// Backend-owned host mapped-target session.
pub struct MappedTargetSession {
    backend: sgfx_backend_wgpu::MappedTargetSession,
}

impl MappedTargetSession {
    /// Bind the selected backend queue and resources for command execution.
    ///
    /// # Returns
    ///
    /// A frontend executor delegating complete command buffers to WGPU.
    pub fn executor(&mut self) -> Executor<'_> {
        Executor {
            backend: self.backend.executor(),
        }
    }

    /// Collect command buffers for one submission.
    ///
    /// # Returns
    ///
    /// An executor whose work reaches the queue with [`Batch::finish`].
    pub fn batch(&mut self) -> Batch<'_> {
        Batch {
            backend: self.backend.batch(),
        }
    }
}

/// Host command executor selected by the SGFX frontend.
pub struct Executor<'a> {
    backend: sgfx_backend_wgpu::Executor<'a>,
}

impl CommandExecutor for Executor<'_> {
    type Error = Error;

    fn execute<'r, 'data>(&mut self, commands: &ir::CommandBuffer<'r, 'data>) -> Result<()> {
        self.backend.execute(commands).map_err(Error::Wgpu)
    }
}

/// Host executor that submits all of its command buffers together.
///
/// Dropping it without [`Self::finish`] submits too, but hides a failure.
pub struct Batch<'a> {
    backend: sgfx_backend_wgpu::Batch<'a>,
}

impl Batch<'_> {
    /// Submit what was executed so far.
    ///
    /// # Returns
    ///
    /// Success after queue submission, or a backend error.
    pub fn finish(self) -> Result<()> {
        self.backend.finish().map_err(Error::Wgpu)
    }
}

impl CommandExecutor for Batch<'_> {
    type Error = Error;

    fn execute<'r, 'data>(&mut self, commands: &ir::CommandBuffer<'r, 'data>) -> Result<()> {
        self.backend.execute(commands).map_err(Error::Wgpu)
    }
}

/// Owned host submission receipt, independent of its mapped session/executor.
///
/// Observe it through [`Completion`]; dropping it neither waits nor cancels.
#[derive(Clone, Debug)]
pub struct Submission {
    backend: sgfx_backend_wgpu::Submission,
}

impl Completion for Submission {
    type Error = Error;

    fn poll(&self) -> Result<CompletionStatus> {
        self.backend.poll().map_err(Error::Wgpu)
    }

    fn wait(&self, timeout: Option<Duration>) -> Result<CompletionStatus> {
        self.backend.wait(timeout).map_err(Error::Wgpu)
    }
}

impl CommandSubmitter for Executor<'_> {
    type Submission = Submission;

    fn submit<'r, 'data>(
        &mut self,
        commands: &ir::CommandBuffer<'r, 'data>,
    ) -> core::result::Result<Submission, SubmitError<Error, Submission>> {
        self.backend
            .submit(commands)
            .map(|backend| Submission { backend })
            .map_err(|error| error.map(Error::Wgpu, |backend| Submission { backend }))
    }
}
