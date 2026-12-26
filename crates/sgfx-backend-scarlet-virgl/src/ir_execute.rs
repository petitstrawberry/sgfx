//! Ordered lowering of portable logical IR to the Scarlet VirGL adapter.

use alloc::{borrow::Cow, rc::Rc, vec::Vec};
#[cfg(feature = "programmable")]
use core::cell::RefCell;
#[cfg(all(feature = "std", feature = "programmable"))]
#[path = "compute_ir.rs"]
mod compute;
#[path = "programmable.rs"]
mod programmable;
pub use programmable::ShaderCompileError;
use sgfx_core::backend::SubmitError;

use crate::completion::SubmitMode;
use crate::driver::{
    self, IrAddressMode, IrBlendComponent, IrBlendFactor, IrBlendOp, IrBlendState, IrBufferOverlay,
    IrBufferSource, IrBufferSpec, IrCompareFunction, IrCullMode, IrDepthState, IrDraw,
    IrFilterMode, IrFragmentProgram, IrFrontFace, IrPipelineState, IrRect, IrSamplerState,
    IrSubmission, IrTextureFormat, IrTextureUpload, IrUniforms, IrVertex, IrVertexBufferBinding,
    MAX_IR_VERTICES,
};
use crate::ir::{
    self, AddressMode, BlendComponent, BlendFactor, BlendOp, BlendState, BufferRef, BufferUsage,
    Command, CommandBuffer, CompareFunction, DepthLoadOp, DrawUniforms, FilterMode,
    FragmentProgram, IndexFormat, LoadOp, MAX_BUFFERS, MAX_TEXTURES, PrimitiveTopology,
    RenderPipelineRef, ResourceTable, SamplerDesc, SamplerRef, TextureDesc, TextureFormat,
    TextureId, TextureRef, TextureSampleMode, TextureUsage, TextureWrite, VertexAttribute,
    VertexFormat,
};
use crate::{Context, HandleError, Image, Queue, Submission, Texture};

const MAX_PUSH_CONSTANTS: usize = ir::MAX_PUSH_CONSTANT_BYTES as usize;
/// Vertex and fragment push-constant bytes.
type GraphicsPushConstants = [[u8; MAX_PUSH_CONSTANTS]; 2];

/// An IR feature that the active backend facade cannot lower faithfully yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsupportedIrFeature {
    /// Mip storage, uploads and GPU blits are not implemented by native VirGL yet.
    Mipmaps,
    /// Shader push-constant blocks have not been lowered by this native backend.
    PushConstants,
    /// The command sequence cannot be lowered in its recorded order.
    CommandSequence,
    /// More than one buffer upload was recorded.
    MultipleBufferUploads,
    /// More than one render pass was recorded.
    MultipleRenderPasses,
    /// More than one draw was recorded.
    MultipleDraws,
    /// Texture upload is unavailable through an older lowering path.
    TextureUpload,
    /// Texture-to-texture copies are not available through this lowering path.
    TextureCopy,
    /// Index buffers and indexed draws are not available through this lowering path.
    IndexedDrawing,
    /// Texture sampling is unavailable through an older lowering path.
    TextureSampling,
    /// Sampler objects are unavailable through an older lowering path.
    Sampler,
    /// Scissor state is unavailable through an older lowering path.
    Scissor,
    /// The presentation target format is unsupported.
    TargetFormat,
    /// The presentation target usage combination is unsupported.
    TargetUsage,
    /// The render area is unsupported.
    RenderArea,
    /// The attachment load operation is unsupported.
    LoadOperation,
    /// The attachment store operation is unsupported.
    StoreOperation,
    /// The clear color is unsupported.
    ClearColor,
    /// The pipeline target format is unsupported.
    PipelineTargetFormat,
    /// The pipeline primitive topology is unsupported.
    PrimitiveTopology,
    /// The pipeline vertex layout is unsupported.
    VertexLayout,
    /// The pipeline fragment program is unsupported.
    FragmentProgram,
    /// The pipeline blend state is unsupported.
    BlendState,
    /// The logical vertex buffer usage or upload layout is unsupported.
    VertexBuffer,
    /// Draw uniforms are unsupported.
    DrawUniforms,
    /// Arbitrary shader programs and compute execution are not implemented.
    ProgrammableExecution,
    /// Programmable resource bind groups are not implemented.
    ResourceBindings,
    /// Explicit programmable resource dependencies are not implemented.
    ExplicitBarrier,
    /// Logical buffer-to-buffer copies are not implemented.
    BufferCopy,
}

/// Failure while mapping or submitting a logical IR command buffer.
#[derive(Debug)]
pub enum IrSubmitError {
    /// A logical resource reference or descriptor failed validation.
    InvalidIr(ir::Error),
    /// A shader could not be validated or lowered to the supported native subset.
    ShaderCompile(ShaderCompileError),
    /// The command buffer and resource cache use different resource tables.
    ResourceTableMismatch,
    /// A context or queue differs from the context that created the resource cache.
    ContextMismatch,
    /// The logical target extent differs from the physical presentation image.
    TargetExtentMismatch,
    /// The active render-pass texture has no mapped physical image.
    ImageNotMapped,
    /// A logical texture was already mapped to an image.
    TextureAlreadyMapped,
    /// A physical image was already mapped to a different logical texture.
    ImageAlreadyMapped,
    /// A valid IR feature is not implemented by the active lowering path.
    Unsupported(UnsupportedIrFeature),
    /// Uploaded vertex bytes are malformed, non-finite, or outside the supported color range.
    InvalidVertexData,
    /// Allocation for persistent shadow data or decoded backend data failed.
    OutOfMemory,
    /// The lowered stream exceeds the queue's 512 MiB exclusive-stream budget.
    SubmissionTooLarge,
    /// The active graphics backend rejected resource creation, upload, or submission.
    Backend(HandleError),
    /// A native chunk failed; the value is its `GPU_COMPLETION_FAILURE_*` reason.
    CompletionFailed(u32),
    /// Possibly accepted work has no trustworthy completion observation.
    CompletionUnavailable,
    /// Earlier accepted work failed; recreate the context and resource cache before reuse.
    SubmissionFailed,
}

impl From<ir::Error> for IrSubmitError {
    fn from(error: ir::Error) -> Self {
        Self::InvalidIr(error)
    }
}

impl From<HandleError> for IrSubmitError {
    fn from(error: HandleError) -> Self {
        Self::Backend(error)
    }
}

/// Owning persistent association between one resource table, mapped images,
/// CPU buffer shadows, and private backend materialization.
///
/// The cache retains shared ownership of its table and every mapped image, so
/// it can live in the same renderer object without self-references or leaked
/// allocations. Command buffers remain frame-local and borrow a caller-held
/// clone of the same resource table.
pub struct IrResources {
    resources: Rc<ResourceTable>,
    context: driver::Context,
    context_id: i32,
    backend: driver::IrResources,
    images: Vec<ImageMapping>,
    buffer_shadows: Vec<BufferShadow>,
    // Revision and whether texture coordinates were validated as well as color/position.
    canonical_buffer_revisions: Vec<Option<(u64, bool)>>,
    submission_failed: bool,
    cleanup_complete: bool,
    #[cfg(feature = "programmable")]
    programmable_pipelines: RefCell<
        Vec<(
            ir::ProgrammableRenderPipelineId,
            Rc<driver::IrProgrammablePipeline>,
        )>,
    >,
}

struct ImageMapping {
    texture: TextureId,
    image: Rc<Image>,
    backend_registered: bool,
}

impl Drop for IrResources {
    fn drop(&mut self) {
        if let Err(error) = self.cleanup() {
            self.abandon_cleanup();
            #[cfg(feature = "std")]
            std::eprintln!("[SGFX teardown] stage=ir_resources error={error:?}");
        }
    }
}

impl IrResources {
    pub(crate) fn abandon_cleanup(&mut self) {
        self.submission_failed = true;
        self.context.abandon_cleanup();
    }

    pub(crate) fn cleanup(&mut self) -> Result<(), IrSubmitError> {
        if self.cleanup_complete {
            return Ok(());
        }
        self.ensure_usable()?;
        while let Some(mapping) = self.images.first() {
            self.unmap_image(mapping.texture)?;
        }
        let result = run_retirement(&mut self.submission_failed, || {
            self.context.retire_ir_resources(&mut self.backend)
        });
        if result.is_err() {
            self.context.abandon_cleanup();
        }
        result?;
        self.cleanup_complete = true;
        Ok(())
    }

    pub(crate) fn retire_owned_image(
        &mut self,
        context: &Context,
        image: Image,
    ) -> Result<(), IrSubmitError> {
        let result = run_retirement(&mut self.submission_failed, || context.release_image(image));
        if result.is_err() {
            self.context.abandon_cleanup();
        }
        result
    }

    pub(crate) fn ensure_usable(&self) -> Result<(), IrSubmitError> {
        ensure_submission_usable(self.submission_failed || self.context.cleanup_failed())
    }

    pub(crate) fn retire_imported_texture(
        &mut self,
        context: &Context,
        image: Texture,
    ) -> Result<(), IrSubmitError> {
        let result = run_retirement(&mut self.submission_failed, || {
            context.release_texture(image)
        });
        if result.is_err() {
            self.context.abandon_cleanup();
        }
        result
    }

    pub(crate) fn new(
        resources: Rc<ResourceTable>,
        context: &driver::Context,
    ) -> Result<Self, IrSubmitError> {
        let mut images = Vec::new();
        images
            .try_reserve_exact(MAX_TEXTURES)
            .map_err(|_| IrSubmitError::OutOfMemory)?;
        let mut buffer_shadows = Vec::new();
        buffer_shadows
            .try_reserve_exact(MAX_BUFFERS)
            .map_err(|_| IrSubmitError::OutOfMemory)?;
        let mut canonical_buffer_revisions = Vec::new();
        canonical_buffer_revisions
            .try_reserve_exact(MAX_BUFFERS)
            .map_err(|_| IrSubmitError::OutOfMemory)?;
        for _ in 0..MAX_BUFFERS {
            buffer_shadows.push(BufferShadow::default());
            canonical_buffer_revisions.push(None);
        }
        Ok(Self {
            resources,
            context: context.clone(),
            context_id: context.context_id(),
            backend: context.create_ir_resources()?,
            images,
            buffer_shadows,
            canonical_buffer_revisions,
            submission_failed: false,
            cleanup_complete: false,
            #[cfg(feature = "programmable")]
            programmable_pipelines: RefCell::new(Vec::new()),
        })
    }

    /// Return the resource table that owns this cache's logical references.
    ///
    /// # Returns
    ///
    /// The table retained by the cache when it was created.
    pub fn resources(&self) -> &ResourceTable {
        self.resources.as_ref()
    }

    /// Release an unmapped texture after all submissions using it complete.
    /// The caller separately retires the logical identity in its table.
    pub fn release_texture(&mut self, id: TextureId) -> Result<(), IrSubmitError> {
        self.ensure_usable()?;
        let slot = self.resources.texture_ref(id)?.slot();
        if self.images.iter().any(|mapping| mapping.texture == id) {
            return Err(ir::Error::InvalidDescriptor.into());
        }
        run_retirement(&mut self.submission_failed, || {
            self.backend.release_texture(&self.context, slot)
        })
        .inspect_err(|_| self.context.abandon_cleanup())?;
        Ok(())
    }

    /// Forget a retired logical buffer and its physical VirGL allocation.
    /// Callers must ensure previously submitted work has completed first.
    pub fn release_buffer(&mut self, id: ir::BufferId) -> Result<(), IrSubmitError> {
        self.ensure_usable()?;
        let slot = self.resources.buffer_ref(id)?.slot();
        run_retirement(&mut self.submission_failed, || {
            self.backend.release_buffer(&self.context, slot)
        })
        .inspect_err(|_| self.context.abandon_cleanup())?;
        // A mirrored table can append and retire a buffer before its first
        // submission has grown these materialization caches.
        if let Some(shadow) = self.buffer_shadows.get_mut(slot) {
            shadow.clear();
        }
        if let Some(revision) = self.canonical_buffer_revisions.get_mut(slot) {
            *revision = None;
        }
        Ok(())
    }

    /// Remove a shader's cached validation metadata before retiring its table ID.
    pub fn release_shader_module(&mut self, id: ir::ShaderModuleId) -> Result<(), IrSubmitError> {
        self.ensure_usable()?;
        self.resources.shader_module_ref(id)?;
        // Native stages belong to compiled pipelines, not standalone modules.
        Ok(())
    }

    /// Remove a compute pipeline cache (native compute execution is unsupported).
    pub fn release_compute_pipeline(
        &mut self,
        id: ir::ComputePipelineId,
    ) -> Result<(), IrSubmitError> {
        self.ensure_usable()?;
        self.resources.compute_pipeline_ref(id)?;
        Ok(())
    }

    /// Retire native pipeline objects only after all accepted submissions finish.
    pub fn release_programmable_render_pipeline(
        &mut self,
        id: ir::ProgrammableRenderPipelineId,
    ) -> Result<(), IrSubmitError> {
        self.ensure_usable()?;
        let slot = self.resources.programmable_render_pipeline_ref(id)?.slot();
        run_retirement(&mut self.submission_failed, || {
            self.backend
                .release_programmable_render_pipeline(&self.context, slot)
        })
        .inspect_err(|_| self.context.abandon_cleanup())?;
        #[cfg(feature = "programmable")]
        self.programmable_pipelines
            .borrow_mut()
            .retain(|(candidate, _)| *candidate != id);
        Ok(())
    }

    /// Forget materialization of a bind group after its recorded commands have
    /// been consumed. Native lowering copies all bindings into owned packets,
    /// so there is no persistent group cache or GPU completion wait here.
    /// The caller separately retires the identity in the resource table.
    pub fn release_bind_group(&mut self, id: ir::BindGroupId) -> Result<(), IrSubmitError> {
        self.resources.bind_group_ref(id)?;
        Ok(())
    }

    /// Map a logical render target or sampled texture to a physical image.
    ///
    /// # Arguments
    ///
    /// * `texture` - Persistent identity owned by this cache's resource table.
    /// * `image` - Physical image created by this cache's creating context.
    ///
    /// # Returns
    ///
    /// Success after retaining shared ownership of the image, or an error for a
    /// table/context mismatch, an unsupported target descriptor, extent
    /// mismatch, or a conflicting mapping.
    pub fn map_image(&mut self, texture: TextureId, image: Rc<Image>) -> Result<(), IrSubmitError> {
        if image.as_ref().backend.context_id() != self.context_id {
            return Err(IrSubmitError::ContextMismatch);
        }
        let texture_ref = self.resources.texture_ref(texture)?;
        let descriptor = self.resources.texture(texture_ref)?;
        if descriptor.format() != TextureFormat::Bgra8Unorm {
            return Err(IrSubmitError::Unsupported(
                UnsupportedIrFeature::TargetFormat,
            ));
        }
        if !mappable_image_usage(descriptor.usage()) {
            return Err(IrSubmitError::Unsupported(
                UnsupportedIrFeature::TargetUsage,
            ));
        }
        let extent = descriptor.extent();
        if extent.width() != image.as_ref().width || extent.height() != image.as_ref().height {
            return Err(IrSubmitError::TargetExtentMismatch);
        }
        if self.images.iter().any(|mapping| mapping.texture == texture) {
            return Err(IrSubmitError::TextureAlreadyMapped);
        }
        if self
            .images
            .iter()
            .any(|mapping| Rc::ptr_eq(&mapping.image, &image))
        {
            return Err(IrSubmitError::ImageAlreadyMapped);
        }
        self.images.push(ImageMapping {
            texture,
            image,
            backend_registered: false,
        });
        Ok(())
    }

    /// Remove a logical presentation mapping and release the cache's image owner.
    pub fn unmap_image(&mut self, texture: TextureId) -> Result<(), IrSubmitError> {
        self.ensure_usable()?;
        let index = self
            .images
            .iter()
            .position(|mapping| mapping.texture == texture)
            .ok_or(IrSubmitError::ImageNotMapped)?;
        let texture_ref = self.resources.texture_ref(texture)?;
        let descriptor = self.resources.texture(texture_ref)?;
        let image = Rc::clone(&self.images[index].image);
        if self.images[index].backend_registered {
            let spec = texture_spec(texture_ref, descriptor)?;
            run_retirement(&mut self.submission_failed, || {
                self.backend
                    .unmap_ir_image(&self.context, spec, &image.as_ref().backend)
            })
            .inspect_err(|_| self.context.abandon_cleanup())?;
        }
        self.images.remove(index);
        Ok(())
    }

    pub(crate) fn map_texture(
        &mut self,
        context: &Context,
        texture: TextureId,
        image: &Texture,
    ) -> Result<(), IrSubmitError> {
        self.ensure_usable()?;
        let texture_ref = self.resources.texture_ref(texture)?;
        let descriptor = self.resources.texture(texture_ref)?;
        if descriptor.format() != TextureFormat::Bgra8Unorm
            || !descriptor.usage().contains(TextureUsage::SAMPLED)
            || descriptor.usage().contains(TextureUsage::PRESENT)
        {
            #[cfg(feature = "std")]
            std::eprintln!(
                "[SGFX import] stage=map_logical_texture texture={texture:?} descriptor={descriptor:?}"
            );
            return Err(IrSubmitError::Unsupported(
                UnsupportedIrFeature::TargetUsage,
            ));
        }
        let extent = descriptor.extent();
        if extent.width() != image.width() || extent.height() != image.height() {
            return Err(IrSubmitError::TargetExtentMismatch);
        }
        context.backend.map_ir_texture(
            &mut self.backend,
            texture_spec(texture_ref, descriptor)?,
            &image.backend,
        )?;
        Ok(())
    }

    pub(crate) fn unmap_texture(
        &mut self,
        context: &Context,
        texture: TextureId,
        image: &Texture,
    ) -> Result<(), IrSubmitError> {
        self.ensure_usable()?;
        let texture_ref = self.resources.texture_ref(texture)?;
        let descriptor = self.resources.texture(texture_ref)?;
        let spec = texture_spec(texture_ref, descriptor)?;
        run_retirement(&mut self.submission_failed, || {
            context
                .backend
                .unmap_ir_texture(&mut self.backend, spec, &image.backend)
        })
        .inspect_err(|_| self.context.abandon_cleanup())?;
        Ok(())
    }

    pub(super) fn mapped_image(&self, texture: TextureRef<'_>) -> Result<Rc<Image>, IrSubmitError> {
        if !texture.belongs_to(self.resources.as_ref()) {
            return Err(IrSubmitError::ResourceTableMismatch);
        }
        self.resources.texture(texture)?;
        self.images
            .iter()
            .find(|mapping| mapping.texture == texture.id())
            .map(|mapping| Rc::clone(&mapping.image))
            .ok_or(IrSubmitError::ImageNotMapped)
    }

    fn shadow(&self, buffer: BufferRef<'_>) -> Result<Option<&[u8]>, IrSubmitError> {
        self.resources.buffer(buffer)?;
        Ok(self
            .buffer_shadows
            .get(buffer.slot())
            .and_then(|shadow| shadow.bytes.as_deref()))
    }

    fn buffer_revision(&self, slot: usize) -> Result<u64, IrSubmitError> {
        self.buffer_shadows
            .get(slot)
            .map(|shadow| shadow.revision)
            .ok_or(IrSubmitError::InvalidVertexData)
    }

    fn canonical_buffer_revision(&self, slot: usize) -> Option<(u64, bool)> {
        self.canonical_buffer_revisions.get(slot).copied().flatten()
    }

    fn commit_canonical_validations(&mut self, validations: Vec<(usize, u64, bool)>) {
        for (slot, revision, uv) in validations {
            if let Some(validated) = self.canonical_buffer_revisions.get_mut(slot) {
                *validated = Some((
                    revision,
                    uv || validated.is_some_and(|(old, old_uv)| old == revision && old_uv),
                ));
            }
        }
    }
}

fn ensure_submission_usable(failed: bool) -> Result<(), IrSubmitError> {
    if failed {
        Err(IrSubmitError::SubmissionFailed)
    } else {
        Ok(())
    }
}

fn validate_ir_submission_state(
    usable: Result<(), IrSubmitError>,
    same_table: bool,
    resource_context_id: i32,
    context_id: i32,
    queue_context_id: i32,
) -> Result<(), IrSubmitError> {
    usable?;
    if !same_table {
        return Err(IrSubmitError::ResourceTableMismatch);
    }
    if resource_context_id != context_id || queue_context_id != resource_context_id {
        return Err(IrSubmitError::ContextMismatch);
    }
    Ok(())
}

// A failed fenced cleanup may have destroyed an accepted prefix. Never
// restore cached CREATE flags or retry its object ids in the same resources.
fn run_retirement(
    failed: &mut bool,
    retire: impl FnOnce() -> Result<(), HandleError>,
) -> Result<(), IrSubmitError> {
    ensure_submission_usable(*failed)?;
    retire().map_err(|error| {
        *failed = true;
        IrSubmitError::Backend(error)
    })
}

/// Accepted CPU contents and all changes since the last accepted preparation.
/// The retained base must exactly match physical storage for a partial upload.
#[derive(Default)]
struct BufferShadow {
    bytes: Option<Vec<u8>>,
    revision: u64,
    upload: Option<driver::IrBufferUpdate>,
}

impl BufferShadow {
    fn replace(&mut self, bytes: Vec<u8>, revision: u64, upload: Option<driver::IrBufferUpdate>) {
        let upload = upload.map(|update| self.merged_upload(update));
        *self = Self {
            bytes: Some(bytes),
            revision,
            upload,
        };
    }

    fn merged_upload(&self, mut update: driver::IrBufferUpdate) -> driver::IrBufferUpdate {
        if let Some(previous) = &self.upload
            && update.previous_revision == self.revision
            && previous.previous_revision < self.revision
        {
            update.merge_previous(previous);
        }
        update
    }

    fn clear(&mut self) {
        *self = Self::default();
    }

    #[cfg(test)]
    fn for_draw<'a>(
        &'a self,
        _pending: Option<&'a BufferRangeUpdate>,
    ) -> Result<(&'a [u8], Option<driver::IrBufferUpdate>), IrSubmitError> {
        Ok((
            self.bytes
                .as_deref()
                .ok_or(IrSubmitError::InvalidVertexData)?,
            PreparedBufferOnlyPlan(BufferOnlyPlan::default()).upload_for_slot(self, 0),
        ))
    }
}

#[cfg(test)]
fn commit_buffer_updates(
    shadows: &mut [BufferShadow],
    plan: BufferOnlyPlan<'_>,
    acceptance: Result<(), IrSubmitError>,
) -> Result<(), IrSubmitError> {
    plan.reserve(shadows)?.publish(shadows, acceptance)
}

#[cfg(test)]
fn commit_prepared_buffer_updates(
    shadows: &mut [BufferShadow],
    plan: BufferOnlyPlan<'_>,
    prepared: &[usize],
    acceptance: Result<(), IrSubmitError>,
) -> Result<(), IrSubmitError> {
    plan.reserve(shadows)?.publish(shadows, acceptance)?;
    // Preparation only staged packets. Clear the accumulated range after the
    // final checkpoint accepts them, including when preparation skipped an
    // already-current physical buffer. Busy/rejection retain the entire chain.
    for &slot in prepared {
        if let Some(shadow) = shadows.get_mut(slot) {
            shadow.upload = None;
        }
    }
    Ok(())
}

#[derive(Default)]
struct PendingBuffers<'a> {
    plan: BufferOnlyPlan<'a>,
    canonical_validations: Vec<(usize, u64, bool)>,
    #[cfg(feature = "programmable")]
    index_bounds: RefCell<programmable::IndexBoundsCache>,
    #[cfg(all(test, feature = "programmable"))]
    index_scan_stats: RefCell<programmable::IndexScanStats>,
}

#[path = "buffer_ranges.rs"]
pub(crate) mod buffer_ranges;

struct BufferRangeWrite<'a> {
    slot: usize,
    start: usize,
    data: Cow<'a, [u8]>,
    range: core::ops::Range<usize>,
}

impl BufferRangeWrite<'_> {
    fn bytes(&self) -> &[u8] {
        &self.data[self.range.clone()]
    }
}

struct BufferRangeUpdate {
    slot: usize,
    revision: u64,
    length: usize,
    upload: driver::IrBufferUpdate,
    fresh: Option<Vec<u8>>,
    ranges: buffer_ranges::RangeIndex,
    frozen: bool,
}

/// Ordered writes layered over accepted shadows. The base stays immutable until
/// publication, so both buffer-only and drawing streams can avoid copying the
/// complete resource for a tiny update.
#[derive(Default)]
struct BufferOnlyPlan<'a> {
    // Sorted by slot; each range index describes only that buffer's latest bytes.
    updates: Vec<BufferRangeUpdate>,
    // Publication retains command order independently of the normalized view.
    writes: Vec<BufferRangeWrite<'a>>,
}

struct PreparedBufferOnlyPlan<'a>(BufferOnlyPlan<'a>);

impl<'a> BufferOnlyPlan<'a> {
    fn update_for_slot(&self, slot: usize) -> Option<&BufferRangeUpdate> {
        self.updates
            .binary_search_by_key(&slot, |update| update.slot)
            .ok()
            .map(|index| &self.updates[index])
    }

    fn from_commands(
        table: &ResourceTable,
        shadows: &[BufferShadow],
        commands: &CommandBuffer<'_, 'a>,
    ) -> Result<Option<Self>, IrSubmitError> {
        if commands.command_count() == 0 {
            return Ok(None);
        }
        let mut plan = Self::default();
        // Preflight before staging anything. The fast path is selected only for
        // pure buffer streams; mixed streams carry this overlay through the
        // general render plan instead of copying their persistent shadows.
        for preflight in [true, false] {
            #[cfg(feature = "backend-abi")]
            let mut sequence = commands.command_reader();
            #[cfg(not(feature = "backend-abi"))]
            let mut sequence = commands.commands().iter();
            while let Some(command) = {
                #[cfg(feature = "backend-abi")]
                let command = sequence.next_command()?;
                #[cfg(not(feature = "backend-abi"))]
                let command = sequence.next();
                command
            } {
                match command {
                    Command::WriteBuffer {
                        buffer,
                        offset,
                        data,
                    } => {
                        if !preflight {
                            let start = Self::write_start(table, *buffer, *offset, data.len())?;
                            plan.write(shadows, buffer.slot(), start, Cow::Borrowed(*data))?;
                        }
                    }
                    Command::CopyBufferToBuffer {
                        source,
                        source_offset,
                        destination,
                        destination_offset,
                        size,
                    } => {
                        if !preflight {
                            let descriptor = table.buffer(*source)?;
                            if !descriptor.usage().contains(BufferUsage::COPY_SRC) {
                                return Err(ir::Error::InvalidUsage.into());
                            }
                            let end = source_offset
                                .checked_add(*size)
                                .ok_or(ir::Error::Overflow)?;
                            if end > descriptor.size() {
                                return Err(ir::Error::OutOfBounds.into());
                            }
                            let size = usize::try_from(*size).map_err(|_| ir::Error::Overflow)?;
                            let source_start =
                                usize::try_from(*source_offset).map_err(|_| ir::Error::Overflow)?;
                            let start =
                                Self::write_start(table, *destination, *destination_offset, size)?;
                            plan.copy(
                                shadows,
                                source.slot(),
                                source_start,
                                destination.slot(),
                                start,
                                size,
                            )?;
                        }
                    }
                    _ => return Ok(None),
                }
            }
        }
        Ok(Some(plan))
    }

    fn write_start(
        table: &ResourceTable,
        buffer: BufferRef<'_>,
        offset: u64,
        length: usize,
    ) -> Result<usize, IrSubmitError> {
        let descriptor = table.buffer(buffer)?;
        if !descriptor.usage().contains(BufferUsage::COPY_DST) {
            return Err(ir::Error::InvalidUsage.into());
        }
        let length = u64::try_from(length).map_err(|_| IrSubmitError::InvalidVertexData)?;
        let end = offset
            .checked_add(length)
            .ok_or(IrSubmitError::InvalidVertexData)?;
        if end > descriptor.size() {
            return Err(IrSubmitError::InvalidVertexData);
        }
        usize::try_from(offset).map_err(|_| IrSubmitError::InvalidVertexData)
    }

    fn read_range(&self, shadows: &[BufferShadow], slot: usize, start: usize, bytes: &mut [u8]) {
        bytes.fill(0);
        if let Some(previous) = shadows.get(slot).and_then(|s| s.bytes.as_deref())
            && start < previous.len()
        {
            let count = bytes.len().min(previous.len() - start);
            bytes[..count].copy_from_slice(&previous[start..start + count]);
        }
        let end = start + bytes.len();
        if let Some(update) = self.update_for_slot(slot) {
            for segment in update.ranges.query(start..end) {
                let write = &self.writes[segment.write];
                let source = write.bytes();
                let first = start.max(segment.start);
                let last = end.min(segment.end);
                bytes[first - start..last - start]
                    .copy_from_slice(&source[first - write.start..last - write.start]);
            }
        }
    }

    fn length(&self, shadows: &[BufferShadow], slot: usize) -> Result<usize, IrSubmitError> {
        let shadow_len = shadows
            .get(slot)
            .and_then(|shadow| shadow.bytes.as_ref())
            .map_or(0, Vec::len);
        Ok(self
            .update_for_slot(slot)
            .map_or(shadow_len, |update| update.length.max(shadow_len)))
    }

    #[cfg(test)]
    fn source<'s>(
        &'s self,
        shadow: &'s BufferShadow,
        slot: usize,
        overlays: &'s mut Vec<IrBufferOverlay<'s>>,
    ) -> Result<IrBufferSource<'s>, IrSubmitError> {
        let shadow_len = shadow.bytes.as_ref().map_or(0, Vec::len);
        let length = self
            .update_for_slot(slot)
            .map_or(shadow_len, |update| update.length.max(shadow_len));
        let overlays_start = overlays.len();
        if let Some(update) = self.update_for_slot(slot) {
            overlays
                .try_reserve(update.ranges.all().len())
                .map_err(|_| IrSubmitError::OutOfMemory)?;
            for segment in update.ranges.all() {
                let write = &self.writes[segment.write];
                let bytes = write.bytes();
                overlays.push(IrBufferOverlay {
                    range: segment.start..segment.end,
                    bytes: &bytes[segment.start - write.start..segment.end - write.start],
                });
            }
        }
        if overlays.len() == overlays_start && length == shadow_len {
            return shadow
                .bytes
                .as_deref()
                .map(IrBufferSource::Contiguous)
                .ok_or(IrSubmitError::InvalidVertexData);
        }
        Ok(IrBufferSource::Sparse {
            base: shadow.bytes.as_deref(),
            overlays: &overlays[overlays_start..],
            len: length,
        })
    }

    fn copy(
        &mut self,
        shadows: &[BufferShadow],
        source: usize,
        source_start: usize,
        destination: usize,
        start: usize,
        size: usize,
    ) -> Result<(), IrSubmitError> {
        source_start.checked_add(size).ok_or(ir::Error::Overflow)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| IrSubmitError::OutOfMemory)?;
        bytes.resize(size, 0);
        // Snapshot before adding the destination write: self-copies overlap
        // safely, and reads observe earlier writes and zero-filled growth gaps.
        self.read_range(shadows, source, source_start, &mut bytes);
        self.write(shadows, destination, start, Cow::Owned(bytes))
    }

    fn changed_range(
        &self,
        shadows: &[BufferShadow],
        slot: usize,
        start: usize,
        data: &'a [u8],
    ) -> Result<Option<core::ops::Range<usize>>, IrSubmitError> {
        let end = start
            .checked_add(data.len())
            .ok_or(IrSubmitError::InvalidVertexData)?;
        let shadow = shadows.get(slot).ok_or(IrSubmitError::InvalidVertexData)?;
        let Some(update) = self.update_for_slot(slot) else {
            let previous = shadow.bytes.as_deref();
            let changed = changed_buffer_bytes(previous, start, data)?;
            // The diff already proves equality; a separate slice comparison
            // would scan every unchanged byte a second time.
            return Ok((!changed.is_empty()).then_some(changed));
        };
        let overlap = update.length.saturating_sub(start).min(data.len());
        let mut scratch = [0; 256];
        let mut prefix = 0;
        while prefix < overlap {
            let count = scratch.len().min(overlap - prefix);
            self.read_range(shadows, slot, start + prefix, &mut scratch[..count]);
            let new = &data[prefix..prefix + count];
            let equal = if equal_buffer_chunk(&scratch[..count], new) {
                count
            } else {
                scratch[..count]
                    .iter()
                    .zip(new)
                    .take_while(|(a, b)| a == b)
                    .count()
            };
            prefix += equal;
            if equal != count {
                break;
            }
        }
        if prefix == data.len() && end <= update.length {
            return Ok(None);
        }
        let mut suffix = 0;
        if end <= update.length {
            while suffix < data.len() - prefix {
                let count = scratch.len().min(data.len() - prefix - suffix);
                let offset = data.len() - suffix - count;
                self.read_range(shadows, slot, start + offset, &mut scratch[..count]);
                let new = &data[offset..offset + count];
                let equal = if equal_buffer_chunk(&scratch[..count], new) {
                    count
                } else {
                    scratch[..count]
                        .iter()
                        .rev()
                        .zip(new.iter().rev())
                        .take_while(|(a, b)| a == b)
                        .count()
                };
                suffix += equal;
                if equal != count {
                    break;
                }
            }
        }
        Ok(Some((start + prefix).min(update.length)..end - suffix))
    }

    fn write(
        &mut self,
        shadows: &[BufferShadow],
        slot: usize,
        start: usize,
        data: Cow<'a, [u8]>,
    ) -> Result<(), IrSubmitError> {
        let Some(changed) = self.changed_range(shadows, slot, start, &data)? else {
            return Ok(());
        };
        let end = start + data.len(); // checked by changed_range
        self.writes
            .try_reserve(1)
            .map_err(|_| IrSubmitError::OutOfMemory)?;
        let first = start.max(changed.start);
        let write_range = first..changed.end;
        if let Ok(index) = self
            .updates
            .binary_search_by_key(&slot, |update| update.slot)
        {
            let update = &mut self.updates[index];
            if update.frozen {
                update.revision = update
                    .revision
                    .checked_add(1)
                    .ok_or(IrSubmitError::OutOfMemory)?;
                update.frozen = false;
            }
            update
                .ranges
                .insert(write_range, self.writes.len())
                .map_err(|_| IrSubmitError::OutOfMemory)?;
            update.length = update.length.max(end);
            update.upload.include_range(changed.clone());
        } else {
            let shadow = &shadows[slot];
            let revision = shadow
                .revision
                .checked_add(1)
                .ok_or(IrSubmitError::OutOfMemory)?;
            self.updates
                .try_reserve(1)
                .map_err(|_| IrSubmitError::OutOfMemory)?;
            let mut ranges = buffer_ranges::RangeIndex::default();
            ranges
                .insert(write_range, self.writes.len())
                .map_err(|_| IrSubmitError::OutOfMemory)?;
            let index = self.updates.partition_point(|update| update.slot < slot);
            self.updates.insert(
                index,
                BufferRangeUpdate {
                    slot,
                    revision,
                    length: end.max(shadow.bytes.as_ref().map_or(0, Vec::len)),
                    upload: driver::IrBufferUpdate::sparse(shadow.revision, changed.clone()),
                    fresh: None,
                    ranges,
                    frozen: false,
                },
            );
        }
        self.writes.push(BufferRangeWrite {
            slot,
            start: first,
            range: first - start..changed.end - start,
            data,
        });
        Ok(())
    }

    fn reserve(
        mut self,
        shadows: &mut [BufferShadow],
    ) -> Result<PreparedBufferOnlyPlan<'a>, IrSubmitError> {
        for update in &mut self.updates {
            if let Some(bytes) = shadows[update.slot].bytes.as_mut() {
                // Capacity may move, but accepted length/bytes/revision/delta
                // remain unchanged even if a later reserve or admission fails.
                bytes
                    .try_reserve(update.length - bytes.len())
                    .map_err(|_| IrSubmitError::OutOfMemory)?;
            } else {
                let mut bytes = Vec::new();
                bytes
                    .try_reserve(update.length)
                    .map_err(|_| IrSubmitError::OutOfMemory)?;
                update.fresh = Some(bytes);
            }
        }
        Ok(PreparedBufferOnlyPlan(self))
    }
}

impl PreparedBufferOnlyPlan<'_> {
    #[cfg(test)]
    fn update_for_slot(&self, slot: usize) -> Option<&BufferRangeUpdate> {
        self.0.update_for_slot(slot)
    }

    #[cfg(test)]
    fn source<'s>(
        &'s self,
        shadow: &'s BufferShadow,
        slot: usize,
        overlays: &'s mut Vec<IrBufferOverlay<'s>>,
    ) -> Result<IrBufferSource<'s>, IrSubmitError> {
        self.0.source(shadow, slot, overlays)
    }

    #[cfg(test)]
    fn upload_for_slot(
        &self,
        shadow: &BufferShadow,
        slot: usize,
    ) -> Option<driver::IrBufferUpdate> {
        self.update_for_slot(slot)
            .map(|update| shadow.merged_upload(update.upload.clone()))
            .or_else(|| shadow.upload.clone())
    }

    fn publish(
        self,
        shadows: &mut [BufferShadow],
        acceptance: Result<(), IrSubmitError>,
    ) -> Result<(), IrSubmitError> {
        acceptance?;
        let BufferOnlyPlan {
            mut updates,
            writes,
        } = self.0;
        for update in &mut updates {
            let shadow = &mut shadows[update.slot];
            if shadow.bytes.is_none() {
                shadow.bytes = update.fresh.take();
            }
            let bytes = shadow.bytes.as_mut().expect("reserved shadow storage");
            debug_assert!(bytes.capacity() >= update.length);
            bytes.resize(update.length, 0);
        }
        for write in writes {
            let bytes = shadows[write.slot]
                .bytes
                .as_mut()
                .expect("reserved shadow storage");
            bytes[write.start..write.start + write.bytes().len()].copy_from_slice(write.bytes());
        }
        for update in updates {
            let shadow = &mut shadows[update.slot];
            shadow.upload = Some(shadow.merged_upload(update.upload));
            shadow.revision = update.revision;
        }
        // Canonical validation tags stay at their old revisions. Any changed
        // shadow therefore requires validation when a later draw consumes it.
        Ok(())
    }
}

use sgfx_core::backend::support::buffer_diff::equal_buffer_chunk;

fn changed_buffer_bytes(
    previous: Option<&[u8]>,
    start: usize,
    data: &[u8],
) -> Result<core::ops::Range<usize>, IrSubmitError> {
    sgfx_core::backend::support::buffer_diff::changed_buffer_bytes(previous, start, data)
        .map_err(|_| IrSubmitError::InvalidVertexData)
}

impl<'a> PendingBuffers<'a> {
    fn new() -> Self {
        Self::default()
    }

    fn invalidate_canonical_validation(&mut self, slot: usize) {
        // Upload revisions cover the entire stream, but a validation only
        // proves the pending bytes present at the draw that performed it.
        self.canonical_validations
            .retain(|(candidate, _, _)| *candidate != slot);
        // A pending upload revision can cover several different byte states
        // within this plan. Every write/copy must discard their index proof.
        #[cfg(feature = "programmable")]
        self.index_bounds.get_mut().invalidate(slot);
    }

    fn write(
        &mut self,
        table: &ResourceTable,
        shadows: &[BufferShadow],
        buffer: BufferRef<'_>,
        offset: u64,
        data: &'a [u8],
    ) -> Result<(), IrSubmitError> {
        let descriptor = table.buffer(buffer)?;
        if !descriptor.usage().contains(BufferUsage::COPY_DST) {
            return Err(IrSubmitError::InvalidIr(ir::Error::InvalidUsage));
        }
        let length = u64::try_from(data.len()).map_err(|_| IrSubmitError::InvalidVertexData)?;
        let end = offset
            .checked_add(length)
            .ok_or(IrSubmitError::InvalidVertexData)?;
        if end > descriptor.size() {
            return Err(IrSubmitError::InvalidVertexData);
        }
        let start = usize::try_from(offset).map_err(|_| IrSubmitError::InvalidVertexData)?;
        let slot = buffer.slot();
        self.plan.write(shadows, slot, start, Cow::Borrowed(data))?;
        self.invalidate_canonical_validation(slot);
        Ok(())
    }

    fn copy(
        &mut self,
        table: &ResourceTable,
        shadows: &[BufferShadow],
        source: (BufferRef<'_>, u64),
        destination: (BufferRef<'_>, u64),
        size: u64,
    ) -> Result<(), IrSubmitError> {
        let (source, source_offset) = source;
        let (destination, destination_offset) = destination;
        let descriptor = table.buffer(source)?;
        if !descriptor.usage().contains(BufferUsage::COPY_SRC) {
            return Err(ir::Error::InvalidUsage.into());
        }
        let end = source_offset.checked_add(size).ok_or(ir::Error::Overflow)?;
        if end > descriptor.size() {
            return Err(ir::Error::OutOfBounds.into());
        }
        let source_start = usize::try_from(source_offset).map_err(|_| ir::Error::Overflow)?;
        let destination_start =
            usize::try_from(destination_offset).map_err(|_| ir::Error::Overflow)?;
        let size = usize::try_from(size).map_err(|_| ir::Error::Overflow)?;
        self.plan.copy(
            shadows,
            source.slot(),
            source_start,
            destination.slot(),
            destination_start,
            size,
        )?;
        self.invalidate_canonical_validation(destination.slot());
        Ok(())
    }

    fn range<'resources, 'r, R: PlanResourceAccess + ?Sized>(
        &'resources self,
        resources: &'resources R,
        buffer: BufferRef<'r>,
        range: core::ops::Range<usize>,
    ) -> Result<Cow<'resources, [u8]>, IrSubmitError> {
        let slot = buffer.slot();
        let length = self.plan.length(resources.buffer_shadows(), slot)?;
        if range.start > range.end || range.end > length {
            return Err(IrSubmitError::InvalidVertexData);
        }
        resources.table().buffer(buffer)?;
        let base = resources
            .buffer_shadows()
            .get(slot)
            .and_then(|shadow| shadow.bytes.as_deref());
        let overlaps = self
            .plan
            .update_for_slot(slot)
            .is_some_and(|update| update.ranges.query(range.clone()).next().is_some());
        if !overlaps && let Some(bytes) = base.and_then(|bytes| bytes.get(range.clone())) {
            return Ok(Cow::Borrowed(bytes));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(range.len())
            .map_err(|_| IrSubmitError::OutOfMemory)?;
        bytes.resize(range.len(), 0);
        self.plan
            .read_range(resources.buffer_shadows(), slot, range.start, &mut bytes);
        Ok(Cow::Owned(bytes))
    }

    fn revision<R: PlanResourceAccess + ?Sized>(
        &self,
        resources: &R,
        buffer: BufferRef<'_>,
    ) -> Result<u64, IrSubmitError> {
        self.plan
            .update_for_slot(buffer.slot())
            .map(|update| update.revision)
            .map(Ok)
            .unwrap_or_else(|| {
                resources
                    .buffer_shadows()
                    .get(buffer.slot())
                    .map(|shadow| shadow.revision)
                    .ok_or(IrSubmitError::InvalidVertexData)
            })
    }

    fn canonical_needs_validation(
        &self,
        accepted: Option<(u64, bool)>,
        slot: usize,
        revision: u64,
        uv: bool,
    ) -> bool {
        !accepted.is_some_and(|(old, old_uv)| old == revision && (!uv || old_uv))
            && !self
                .canonical_validations
                .iter()
                .any(|&(key, old, old_uv)| key == slot && old == revision && (!uv || old_uv))
    }

    fn mark_canonical_validated(
        &mut self,
        slot: usize,
        revision: u64,
        uv: bool,
    ) -> Result<(), IrSubmitError> {
        if let Some((_, _, validated_uv)) = self
            .canonical_validations
            .iter_mut()
            .find(|(key, old, _)| *key == slot && *old == revision)
        {
            *validated_uv |= uv;
        } else {
            self.canonical_validations
                .try_reserve(1)
                .map_err(|_| IrSubmitError::OutOfMemory)?;
            self.canonical_validations.push((slot, revision, uv));
        }
        Ok(())
    }

    fn validate_canonical(
        &self,
        resources: &IrResources,
        buffer: BufferRef<'_>,
        uv: bool,
    ) -> Result<bool, IrSubmitError> {
        let slot = buffer.slot();
        let length = self.plan.length(&resources.buffer_shadows, slot)?;
        if length == 0 || !length.is_multiple_of(40) {
            return Err(IrSubmitError::InvalidVertexData);
        }
        // Resolve sparse overlays in bounded blocks rather than querying the
        // range index for every vertex. No whole-buffer snapshot is allocated.
        let mut block = [0u8; 40 * 128];
        let mut valid_uv = true;
        for start in (0..length).step_by(block.len()) {
            let count = block.len().min(length - start);
            self.plan
                .read_range(&resources.buffer_shadows, slot, start, &mut block[..count]);
            for record in block[..count].chunks_exact(40) {
                valid_uv &= validate_canonical_record(record, uv)?;
            }
        }
        Ok(valid_uv)
    }
}

struct ExecutionPlan<'a> {
    has_content_preserving_pass: bool,
    events: Vec<ExecutionEvent<'a>>,
    buffer_updates: BufferOnlyPlan<'a>,
    canonical_validations: Vec<(usize, u64, bool)>,
}

#[cfg(feature = "profile-submissions")]
mod submission_profile {
    use super::{BufferOnlyPlan, BufferShadow, ExecutionEvent, ExecutionPlan};
    use std::io::Write;
    use std::time::{Duration, Instant};

    #[derive(Clone, Copy)]
    pub(super) enum Phase {
        Snapshot,
        Plan,
        Materialize,
        PrepareBuffers,
        EventsCheckpoint,
        Retire,
        WaitIdle,
    }

    /// CPU submission service time, including local cleanup on rejection/Busy.
    /// Retire measures CPU publication/cleanup, never asynchronous GPU completion.
    pub(super) struct Profile {
        started: Instant,
        stage_started: Instant,
        phase: Phase,
        stages: [Duration; 7],
        kind: &'static str,
        pub(super) outcome: &'static str,
        commands: usize,
        buffer_only: bool,
        staged_bytes: u128,
        updates: usize,
        update_bytes: u128,
        pub(super) shadow_clone_bytes: u128,
        dirty_bytes: u128,
        largest_update_bytes: usize,
        passes: usize,
        draws: usize,
        prepared_buffers: usize,
        prepared_shadow_bytes: u128,
        largest_prepared_bytes: usize,
    }

    impl Profile {
        pub(super) fn new(commands: usize, tracked: bool) -> Self {
            let started = Instant::now();
            Self {
                started,
                stage_started: started,
                phase: if tracked {
                    Phase::Snapshot
                } else {
                    Phase::WaitIdle
                },
                stages: [Duration::ZERO; 7],
                kind: if tracked { "async" } else { "sync" },
                outcome: "rejected",
                commands,
                buffer_only: false,
                staged_bytes: 0,
                updates: 0,
                update_bytes: 0,
                shadow_clone_bytes: 0,
                dirty_bytes: 0,
                largest_update_bytes: 0,
                passes: 0,
                draws: 0,
                prepared_buffers: 0,
                prepared_shadow_bytes: 0,
                largest_prepared_bytes: 0,
            }
        }

        fn advance_at(&mut self, phase: Phase, now: Instant) {
            self.stages[self.phase as usize] += now.saturating_duration_since(self.stage_started);
            self.stage_started = now;
            self.phase = phase;
        }

        pub(super) fn enter(&mut self, phase: Phase) {
            self.advance_at(phase, Instant::now());
        }

        pub(super) fn record_plan(&mut self, plan: &ExecutionPlan<'_>, _shadows: &[BufferShadow]) {
            self.updates = plan.buffer_updates.updates.len();
            for update in &plan.buffer_updates.updates {
                self.update_bytes += update.length as u128;
                self.dirty_bytes += update.upload.range.len() as u128;
                self.largest_update_bytes = self.largest_update_bytes.max(update.length);
            }
            for event in &plan.events {
                if let ExecutionEvent::Pass(pass) = event {
                    self.passes += 1;
                    self.draws += pass.submission.draws.len();
                }
            }
        }

        pub(super) fn record_buffer_only(&mut self, plan: &BufferOnlyPlan<'_>) {
            self.buffer_only = true;
            self.updates = plan.updates.len();
            for update in &plan.updates {
                self.update_bytes += update.length as u128;
                self.dirty_bytes += update.upload.range.len() as u128;
                self.largest_update_bytes = self.largest_update_bytes.max(update.length);
            }
            self.staged_bytes = plan
                .writes
                .iter()
                .map(|write| write.bytes().len() as u128)
                .sum();
            // No persistent shadow is cloned; growth may reallocate capacity.
        }

        pub(super) fn record_prepared(&mut self, bytes: usize) {
            // Available CPU bytes, not actual upload bytes: the physical backend
            // may skip, use a delta, or fall back to the complete shadow.
            self.prepared_buffers += 1;
            self.prepared_shadow_bytes += bytes as u128;
            self.largest_prepared_bytes = self.largest_prepared_bytes.max(bytes);
        }

        fn should_log(total: Duration) -> bool {
            total >= Duration::from_millis(50)
        }
    }

    impl Drop for Profile {
        fn drop(&mut self) {
            let now = Instant::now();
            self.advance_at(self.phase, now);
            let total = now.saturating_duration_since(self.started);
            record_window(self, now, total);
            if !Self::should_log(total) {
                return;
            }
            let us = |phase: Phase| self.stages[phase as usize].as_micros();
            // A diagnostic I/O failure must not change submission acceptance.
            let _ = writeln!(
                std::io::stderr().lock(),
                "SGFX_VIRGL_SUBMIT_PROFILE kind={} outcome={} total_us={} snapshot_us={} plan_us={} materialize_us={} prepare_buffers_us={} events_checkpoint_us={} retire_us={} wait_idle_us={} commands={} updates={} update_bytes={} shadow_clone_bytes={} dirty_bytes={} largest_update_bytes={} passes={} draws={} prepared_buffers={} prepared_shadow_bytes={} largest_prepared_bytes={} buffer_only={} staged_bytes={}",
                self.kind,
                self.outcome,
                total.as_micros(),
                us(Phase::Snapshot),
                us(Phase::Plan),
                us(Phase::Materialize),
                us(Phase::PrepareBuffers),
                us(Phase::EventsCheckpoint),
                us(Phase::Retire),
                us(Phase::WaitIdle),
                self.commands,
                self.updates,
                self.update_bytes,
                self.shadow_clone_bytes,
                self.dirty_bytes,
                self.largest_update_bytes,
                self.passes,
                self.draws,
                self.prepared_buffers,
                self.prepared_shadow_bytes,
                self.largest_prepared_bytes,
                u8::from(self.buffer_only),
                self.staged_bytes,
            );
        }
    }

    // Small submissions can dominate a frame even when none crosses the spike
    // threshold. Aggregate every submission without logging once per draw.
    fn record_window(profile: &Profile, now: Instant, total: Duration) {
        use std::sync::{Mutex, OnceLock};
        struct Window {
            started: Instant,
            calls: u64,
            busy: u64,
            total_us: u128,
            phases: [u128; 7],
            commands: usize,
            draws: usize,
            update_bytes: u128,
            dirty_bytes: u128,
        }
        impl Window {
            fn new(now: Instant) -> Self {
                Self {
                    started: now,
                    calls: 0,
                    busy: 0,
                    total_us: 0,
                    phases: [0; 7],
                    commands: 0,
                    draws: 0,
                    update_bytes: 0,
                    dirty_bytes: 0,
                }
            }
        }
        static WINDOW: OnceLock<Mutex<Window>> = OnceLock::new();
        let Ok(mut window) = WINDOW.get_or_init(|| Mutex::new(Window::new(now))).lock() else {
            return;
        };
        window.calls += 1;
        window.busy += u64::from(profile.outcome == "busy");
        window.total_us += total.as_micros();
        for (sum, duration) in window.phases.iter_mut().zip(profile.stages) {
            *sum += duration.as_micros();
        }
        window.commands += profile.commands;
        window.draws += profile.draws;
        window.update_bytes += profile.update_bytes;
        window.dirty_bytes += profile.dirty_bytes;
        let period = now.saturating_duration_since(window.started);
        if period < Duration::from_secs(1) {
            return;
        }
        let _ = writeln!(
            std::io::stderr().lock(),
            "SGFX_VIRGL_SUBMIT_WINDOW period_us={} calls={} busy={} total_us={} snapshot_us={} plan_us={} materialize_us={} prepare_buffers_us={} events_checkpoint_us={} retire_us={} wait_idle_us={} commands={} draws={} update_bytes={} dirty_bytes={}",
            period.as_micros(),
            window.calls,
            window.busy,
            window.total_us,
            window.phases[0],
            window.phases[1],
            window.phases[2],
            window.phases[3],
            window.phases[4],
            window.phases[5],
            window.phases[6],
            window.commands,
            window.draws,
            window.update_bytes,
            window.dirty_bytes,
        );
        *window = Window::new(now);
    }

    #[cfg(test)]
    mod tests {
        use super::super::PendingBuffers;
        use super::{Profile, *};
        use alloc::borrow::Cow;

        #[test]
        fn mixed_plan_keeps_sparse_ranges_without_cloning_shadow() {
            let shadows = vec![
                BufferShadow {
                    bytes: Some(vec![1; 4096]),
                    revision: 1,
                    upload: None,
                },
                BufferShadow::default(),
            ];
            let mut pending = PendingBuffers::new();
            pending
                .plan
                .write(&shadows, 0, 1024, Cow::Borrowed(&[2; 2]))
                .unwrap();
            pending
                .plan
                .write(&shadows, 0, 2048, Cow::Borrowed(&[2]))
                .unwrap();
            pending
                .plan
                .write(&shadows, 1, 4, Cow::Borrowed(&[9; 4]))
                .unwrap();
            let plan = ExecutionPlan {
                has_content_preserving_pass: false,
                events: Vec::new(),
                buffer_updates: pending.plan,
                canonical_validations: Vec::new(),
            };
            let mut profile = Profile::new(3, true);
            profile.record_plan(&plan, &shadows);
            assert_eq!(profile.commands, 3);
            assert_eq!(profile.updates, 2);
            assert_eq!(profile.update_bytes, 4104);
            assert_eq!(profile.shadow_clone_bytes, 0);
            assert_eq!(profile.dirty_bytes, 1025 + 8);
            assert_eq!(profile.largest_update_bytes, 4096);
            assert_eq!((profile.passes, profile.draws), (0, 0));
            profile.record_prepared(128);
            profile.record_prepared(256);
            assert_eq!(profile.prepared_buffers, 2);
            assert_eq!(profile.prepared_shadow_bytes, 384);
            assert_eq!(profile.largest_prepared_bytes, 256);
        }

        #[test]
        fn phases_accumulate_and_threshold_is_inclusive() {
            let mut profile = Profile::new(7, true);
            let start = profile.started;
            profile.advance_at(Phase::Plan, start + Duration::from_micros(10));
            profile.advance_at(Phase::Retire, start + Duration::from_micros(30));
            profile.advance_at(Phase::Plan, start + Duration::from_micros(35));
            profile.advance_at(Phase::Retire, start + Duration::from_micros(50));
            assert_eq!(profile.stages[Phase::Snapshot as usize].as_micros(), 10);
            assert_eq!(profile.stages[Phase::Plan as usize].as_micros(), 35);
            assert_eq!(profile.stages[Phase::Retire as usize].as_micros(), 5);
            assert_eq!(profile.stages.iter().sum::<Duration>().as_micros(), 50);
            assert!(!Profile::should_log(Duration::from_micros(49_999)));
            assert!(Profile::should_log(Duration::from_micros(50_000)));
        }

        #[test]
        fn buffer_only_profile_reports_zero_cloned_shadow_bytes() {
            let shadows = [BufferShadow {
                bytes: Some(vec![3; 4096]),
                revision: 7,
                upload: None,
            }];
            let mut plan = BufferOnlyPlan::default();
            plan.write(&shadows, 0, 8, std::borrow::Cow::Borrowed(&[9; 4]))
                .unwrap();
            let mut profile = Profile::new(1, true);
            profile.record_buffer_only(&plan);
            assert!(profile.buffer_only);
            assert_eq!(profile.update_bytes, 4096);
            assert_eq!(profile.shadow_clone_bytes, 0);
            assert_eq!(profile.staged_bytes, 4);
            assert_eq!(profile.dirty_bytes, 4);
        }
    }
}

#[cfg(feature = "profile-submissions")]
use submission_profile::{Phase as SubmissionPhase, Profile as SubmissionProfile};

enum ExecutionEvent<'data> {
    Buffer(BufferVersion<'data>),
    Upload(driver::IrTextureSpec, driver::IrTextureUpload<'data>),
    Copy(driver::IrTextureCopy),
    Pass(ExecutionPass<'data>),
}

/// A draw's exact sparse buffer revision over the still-accepted CPU shadow.
/// Later writes can change the plan without changing this upload's payload.
struct BufferVersion<'data> {
    spec: IrBufferSpec,
    length: usize,
    ranges: Vec<(core::ops::Range<usize>, Cow<'data, [u8]>)>,
    upload: Option<driver::IrBufferUpdate>,
}

impl<'data> BufferVersion<'data> {
    fn capture(
        pending: &mut BufferOnlyPlan<'data>,
        shadows: &[BufferShadow],
        spec: IrBufferSpec,
    ) -> Result<Self, IrSubmitError> {
        let shadow = shadows
            .get(spec.slot)
            .ok_or(IrSubmitError::InvalidVertexData)?;
        let length = pending.length(shadows, spec.slot)?;
        let mut ranges = Vec::new();
        let update = pending.update_for_slot(spec.slot);
        if let Some(update) = update {
            ranges
                .try_reserve_exact(update.ranges.all().len())
                .map_err(|_| IrSubmitError::OutOfMemory)?;
            for segment in update.ranges.all() {
                let write = &pending.writes[segment.write];
                let start = write.range.start + segment.start - write.start;
                let end = start + segment.end - segment.start;
                let bytes = match &write.data {
                    Cow::Borrowed(bytes) => Cow::Borrowed(&bytes[start..end]),
                    Cow::Owned(bytes) => {
                        let mut copy = Vec::new();
                        copy.try_reserve_exact(end - start)
                            .map_err(|_| IrSubmitError::OutOfMemory)?;
                        copy.extend_from_slice(&bytes[start..end]);
                        Cow::Owned(copy)
                    }
                };
                ranges.push((segment.start..segment.end, bytes));
            }
        }
        let upload = update
            .map(|update| shadow.merged_upload(update.upload.clone()))
            .or_else(|| shadow.upload.clone());
        if let Ok(index) = pending
            .updates
            .binary_search_by_key(&spec.slot, |update| update.slot)
        {
            pending.updates[index].frozen = true;
        }
        Ok(Self {
            spec,
            length,
            ranges,
            upload,
        })
    }

    fn source<'s>(
        &'s self,
        shadow: &'s BufferShadow,
        overlays: &'s mut Vec<IrBufferOverlay<'s>>,
    ) -> Result<IrBufferSource<'s>, IrSubmitError> {
        if self.ranges.is_empty()
            && let Some(bytes) = shadow.bytes.as_deref()
            && bytes.len() == self.length
        {
            return Ok(IrBufferSource::Contiguous(bytes));
        }
        overlays
            .try_reserve_exact(self.ranges.len())
            .map_err(|_| IrSubmitError::OutOfMemory)?;
        for (range, bytes) in &self.ranges {
            overlays.push(IrBufferOverlay {
                range: range.clone(),
                bytes,
            });
        }
        Ok(IrBufferSource::Sparse {
            base: shadow.bytes.as_deref(),
            overlays,
            len: self.length,
        })
    }
}

fn draw_buffers(draw: &IrDraw) -> impl Iterator<Item = IrBufferSpec> + '_ {
    draw.vertex_buffers
        .iter()
        .flatten()
        .map(|binding| binding.buffer)
        .chain(draw.vertex_buffer.map(|binding| binding.buffer))
        .chain(
            draw.programmable
                .as_ref()
                .and_then(|p| p.index_buffer)
                .map(|binding| binding.buffer),
        )
        .chain(
            draw.programmable
                .iter()
                .flat_map(|p| p.storage_buffers.iter().map(|binding| binding.buffer)),
        )
}

fn clear_prepared_uploads(events: &[ExecutionEvent<'_>], shadows: &mut [BufferShadow]) {
    for event in events {
        if let ExecutionEvent::Buffer(version) = event
            && let Some(shadow) = shadows.get_mut(version.spec.slot)
            && shadow.revision == version.spec.revision
        {
            shadow.upload = None;
        }
    }
}

struct ExecutionPass<'data> {
    target: ExecutionTarget,
    submission: IrSubmission<'data>,
}

#[derive(Clone)]
enum ExecutionTarget {
    Mapped(Rc<Image>),
    Internal(driver::IrTextureSpec),
}

struct ActivePass<'r> {
    draw_index: u32,
    preserves_contents: bool,
    attachment: TextureRef<'r>,
    additional_attachments: Vec<TextureRef<'r>>,
    target: ExecutionTarget,
    depth_attachment: Option<TextureRef<'r>>,
    submission: IrSubmission<'static>,
    pipeline: Option<RenderPipelineRef<'r>>,
    programmable: Option<ir::ProgrammableRenderPipelineRef<'r>>,
    programmable_cache: Option<ProgrammableDrawCache<'r>>,
    #[cfg(feature = "programmable")]
    constants_scratch: Vec<driver::IrConstantBuffer>,
    #[cfg(feature = "programmable")]
    textures_scratch: Vec<driver::IrTextureBinding>,
    bind_groups: [Option<ir::BindGroupRef<'r>>; ir::MAX_BIND_GROUPS],
    vertex_buffer: Option<(BufferRef<'r>, u64)>,
    vertex_buffers: [Option<(BufferRef<'r>, u64)>; 8],
    index_buffer: Option<(BufferRef<'r>, u64, IndexFormat)>,
    texture: Option<TextureRef<'r>>,
    sampler: Option<SamplerRef<'r>>,
    uniforms: Option<DrawUniforms>,
    scissor: Option<ir::PixelRect>,
    viewport: Option<ir::Viewport>,
    blend_constant: [f32; 4],
    push_constants: GraphicsPushConstants,
}

/// Resource operations needed while lowering commands. This remains separate
/// from GPU ownership so replay planning can be tested without constructing a
/// native context.
trait PlanResourceAccess {
    fn table(&self) -> &ResourceTable;
    fn buffer_shadows(&self) -> &[BufferShadow];
    fn mapped_image(&self, texture: TextureRef<'_>) -> Result<Rc<Image>, IrSubmitError>;
    fn is_image_mapped(&self, texture: TextureId) -> bool;
    fn supports_anisotropy_16(&self) -> bool;
    fn compiled_pipeline(
        &self,
        id: ir::ProgrammableRenderPipelineId,
    ) -> Result<Rc<driver::IrProgrammablePipeline>, IrSubmitError>;
    fn decode_draw_vertices(
        &self,
        pending: &mut PendingBuffers<'_>,
        pass: &ActivePass<'_>,
        first_vertex: u32,
        vertex_count: u32,
    ) -> Result<DecodedDraw, IrSubmitError>;
    fn decode_indexed_draw_vertices(
        &self,
        pending: &PendingBuffers<'_>,
        pass: &ActivePass<'_>,
        first_index: u32,
        index_count: u32,
        base_vertex: i32,
    ) -> Result<DecodedDraw, IrSubmitError>;
    #[cfg(feature = "programmable")]
    fn decode_programmable_draw(
        &self,
        pending: &PendingBuffers<'_>,
        pass: &mut ActivePass<'_>,
        parameters: programmable::DrawParameters,
    ) -> Result<IrDraw, IrSubmitError>;
}

impl PlanResourceAccess for IrResources {
    fn table(&self) -> &ResourceTable {
        self.resources.as_ref()
    }

    fn buffer_shadows(&self) -> &[BufferShadow] {
        &self.buffer_shadows
    }

    fn mapped_image(&self, texture: TextureRef<'_>) -> Result<Rc<Image>, IrSubmitError> {
        IrResources::mapped_image(self, texture)
    }

    fn is_image_mapped(&self, texture: TextureId) -> bool {
        self.images.iter().any(|mapping| mapping.texture == texture)
    }

    fn supports_anisotropy_16(&self) -> bool {
        self.context.capabilities().supports_anisotropy_16()
    }

    fn compiled_pipeline(
        &self,
        id: ir::ProgrammableRenderPipelineId,
    ) -> Result<Rc<driver::IrProgrammablePipeline>, IrSubmitError> {
        IrResources::compiled_pipeline(self, id)
    }

    fn decode_draw_vertices(
        &self,
        pending: &mut PendingBuffers<'_>,
        pass: &ActivePass<'_>,
        first_vertex: u32,
        vertex_count: u32,
    ) -> Result<DecodedDraw, IrSubmitError> {
        decode_draw_vertices(self, pending, pass, first_vertex, vertex_count)
    }

    fn decode_indexed_draw_vertices(
        &self,
        pending: &PendingBuffers<'_>,
        pass: &ActivePass<'_>,
        first_index: u32,
        index_count: u32,
        base_vertex: i32,
    ) -> Result<DecodedDraw, IrSubmitError> {
        decode_indexed_draw_vertices(self, pending, pass, first_index, index_count, base_vertex)
    }

    #[cfg(feature = "programmable")]
    fn decode_programmable_draw(
        &self,
        pending: &PendingBuffers<'_>,
        pass: &mut ActivePass<'_>,
        parameters: programmable::DrawParameters,
    ) -> Result<IrDraw, IrSubmitError> {
        programmable::decode_draw(self, pending, pass, parameters)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ProgrammableDrawKey<'r> {
    pipeline: ir::ProgrammableRenderPipelineRef<'r>,
    bind_groups: [Option<ir::BindGroupRef<'r>>; ir::MAX_BIND_GROUPS],
    push_constants: GraphicsPushConstants,
}

struct ProgrammableDrawCache<'r> {
    key: ProgrammableDrawKey<'r>,
    draw: Rc<driver::IrProgrammableDraw>,
}

impl ProgrammableDrawCache<'_> {
    fn get(&self, key: &ProgrammableDrawKey<'_>) -> Option<Rc<driver::IrProgrammableDraw>> {
        (self.key == *key).then(|| Rc::clone(&self.draw))
    }

    /// Texture changes need not rebuild uniform banks. Definitions and buffer
    /// contents are immutable within this pass, so compare the effective
    /// uniform ranges independently of the descriptor groups containing them.
    #[cfg(feature = "programmable")]
    fn constants(
        &self,
        resources: &ResourceTable,
        key: &ProgrammableDrawKey<'_>,
        layout: &ir::PipelineLayoutDesc,
    ) -> Result<Option<Rc<[driver::IrConstantBuffer]>>, IrSubmitError> {
        if self.key.pipeline != key.pipeline || self.key.push_constants != key.push_constants {
            return Ok(None);
        }
        if self.key.bind_groups != key.bind_groups {
            for shader in [&self.draw.pipeline.vertex, &self.draw.pipeline.fragment] {
                if !shader.image_query_levels.is_empty() {
                    return Ok(None);
                }
                if shader.srgb_view_flags_register.is_none() {
                    continue;
                }
                for texture in &shader.textures {
                    let format = |groups: &[Option<ir::BindGroupRef<'_>>; ir::MAX_BIND_GROUPS]| {
                        let group = groups
                            .get(texture.image_group as usize)
                            .copied()
                            .flatten()
                            .ok_or(ir::Error::BindingLayoutMismatch)?;
                        let group = resources.bind_group_shared(group)?;
                        let entry = group
                            .entries()
                            .iter()
                            .find(|entry| entry.binding() == texture.image_binding)
                            .ok_or(ir::Error::BindingLayoutMismatch)?;
                        match entry.resource() {
                            ir::BindingResource::Texture(image) => {
                                Ok(resources.texture(resources.texture_ref(image)?)?.format())
                            }
                            ir::BindingResource::TextureView { view, .. } => Ok(view.format()),
                            _ => Err(ir::Error::BindingLayoutMismatch),
                        }
                    };
                    let is_srgb = |format| {
                        matches!(
                            format,
                            ir::TextureFormat::Bgra8UnormSrgb | ir::TextureFormat::Rgba8UnormSrgb
                        )
                    };
                    if is_srgb(format(&self.key.bind_groups)?) != is_srgb(format(&key.bind_groups)?)
                    {
                        return Ok(None);
                    }
                }
            }
        }
        for shader in [&self.draw.pipeline.vertex, &self.draw.pipeline.fragment] {
            for (group, binding) in shader
                .uniform_buffers
                .iter()
                .map(|b| (b.group, b.binding))
                .chain(shader.storage_buffers.iter().map(|b| (b.group, b.binding)))
            {
                let group_index = group as usize;
                let previous = self
                    .key
                    .bind_groups
                    .get(group_index)
                    .copied()
                    .flatten()
                    .ok_or(ir::Error::BindingLayoutMismatch)?;
                let current = key
                    .bind_groups
                    .get(group_index)
                    .copied()
                    .flatten()
                    .ok_or(ir::Error::BindingLayoutMismatch)?;
                if current == previous {
                    continue;
                }
                let current = resources.bind_group_shared(current)?;
                if layout.bind_groups().get(group_index) != Some(current.layout()) {
                    return Err(ir::Error::BindingLayoutMismatch.into());
                }
                let previous = resources.bind_group_shared(previous)?;
                let entry = |group: &ir::BindGroupDesc| {
                    group
                        .entries()
                        .iter()
                        .find(|entry| entry.binding() == binding)
                        .map(|entry| entry.resource())
                };
                let current = entry(&current).ok_or(ir::Error::BindingLayoutMismatch)?;
                if !matches!(current, ir::BindingResource::Buffer { .. }) {
                    return Err(ir::Error::BindingLayoutMismatch.into());
                }
                if Some(current) != entry(&previous) {
                    return Ok(None);
                }
            }
        }
        Ok(Some(Rc::clone(&self.draw.constants)))
    }
}

#[derive(Clone, Copy)]
struct PipelineInfo {
    state: IrPipelineState,
    stride: u32,
    position: VertexAttribute,
    secondary: Option<VertexAttribute>,
    tertiary: Option<VertexAttribute>,
}

impl Queue {
    fn validate_ir_submission<'r, 'data>(
        &self,
        context: &Context,
        resources: &IrResources,
        commands: &CommandBuffer<'r, 'data>,
    ) -> Result<(), IrSubmitError> {
        validate_ir_submission_state(
            resources.ensure_usable(),
            core::ptr::eq(resources.resources(), commands.resources()),
            resources.context_id,
            context.backend.context_id(),
            self.backend.context_id(),
        )
    }

    /// Validate, materialize new resources, and asynchronously submit logical IR.
    ///
    /// New physical resources are created using Scarlet's existing synchronous
    /// resource API before any upload or draw from this call is sent. This cold
    /// setup may wait for earlier GPU work. Once materialized, uploads, copies,
    /// draws, and empty checkpoints use only the bounded async queue operation;
    /// graphics submission never waits for their completion or admission capacity.
    /// The optional compute-buffer profile uses fenced dispatch and readback;
    /// its receipt is already retired on return. Mixed graphics/compute streams
    /// are rejected before admission.
    /// Native packets are batched within the advertised transport limit; a
    /// bounded context-owned worker dispatches them after one logical admission.
    /// Busy/Rejected restore CPU
    /// initialization/revision bookkeeping and do not send an uploaded prefix.
    /// Ordinary logical admission is bounded to 16 streams / 64 MiB. A larger
    /// stream (at most 512 MiB) requires an empty queue and remains exclusive
    /// until every native chunk retires. Larger streams are rejected explicitly;
    /// consumers do not partition meshes or uploads to fit native request sizes.
    ///
    /// # Arguments
    ///
    /// * `context` - Context that created this queue and `resources`.
    /// * `resources` - Persistent resource cache, retained across submissions.
    /// * `commands` - Finished logical stream and borrowed upload bytes.
    ///
    /// # Returns
    ///
    /// An owned receipt, or a rejection, capacity limit, or partial-failure
    /// receipt. Partial failure invalidates the dispatcher and cache: do not replay
    /// the stream or reuse the context/cache, even after its accepted prefix completes.
    /// Completion errors likewise require recovery rather than replay. The
    /// kernel retains in-flight resources independently of these owners.
    pub fn submit_ir_async<'r, 'data>(
        &self,
        context: &Context,
        resources: &mut IrResources,
        commands: &CommandBuffer<'r, 'data>,
    ) -> Result<Submission, SubmitError<IrSubmitError, Submission>> {
        #[cfg(all(feature = "std", feature = "programmable"))]
        if compute::contains_compute(commands).map_err(SubmitError::Rejected)? {
            return self.submit_compute_async(context, resources, commands);
        }
        self.validate_ir_submission(context, resources, commands)
            .map_err(SubmitError::Rejected)?;
        #[cfg(feature = "profile-submissions")]
        let mut profile = SubmissionProfile::new(commands.command_count(), true);
        let limit = self
            .backend
            .check_async_support()
            .map_err(|error| SubmitError::Rejected(IrSubmitError::Backend(error)))?;
        let mut mode = SubmitMode::tracked();
        mode.set_limit(limit);
        if let Some(plan) = BufferOnlyPlan::from_commands(
            resources.resources(),
            &resources.buffer_shadows,
            commands,
        )
        .map_err(SubmitError::Rejected)?
        {
            #[cfg(feature = "profile-submissions")]
            profile.record_buffer_only(&plan);
            let result = (|| {
                let prepared = plan.reserve(&mut resources.buffer_shadows)?;
                #[cfg(feature = "profile-submissions")]
                profile.enter(SubmissionPhase::EventsCheckpoint);
                let acceptance = self
                    .backend
                    .checkpoint(&mut mode)
                    .map_err(IrSubmitError::Backend);
                #[cfg(feature = "profile-submissions")]
                profile.enter(SubmissionPhase::Retire);
                prepared.publish(&mut resources.buffer_shadows, acceptance)
            })();
            let result = mode.finish(result);
            #[cfg(feature = "profile-submissions")]
            {
                profile.outcome = match &result {
                    Ok(_) => "accepted",
                    Err(SubmitError::Busy) => "busy",
                    Err(SubmitError::Rejected(_)) => "rejected",
                    Err(SubmitError::Failed { .. }) => "failed",
                    Err(_) => "error",
                };
            }
            return result;
        }
        let snapshot = resources
            .backend
            .snapshot()
            .map_err(|error| SubmitError::Rejected(IrSubmitError::Backend(error)))?;
        let mut surfaces = Vec::new();
        surfaces
            .try_reserve_exact(resources.images.len())
            .map_err(|_| SubmitError::Rejected(IrSubmitError::OutOfMemory))?;
        surfaces.extend(
            resources
                .images
                .iter()
                .map(|mapping| mapping.image.backend.ir_surface_initialized()),
        );
        let result = self.submit_ir_with(
            context,
            resources,
            commands,
            &mut mode,
            #[cfg(feature = "profile-submissions")]
            &mut profile,
        );
        #[cfg(feature = "profile-submissions")]
        profile.enter(SubmissionPhase::Retire);
        if result.is_err() {
            if mode.accepted() {
                resources.submission_failed = true;
            } else {
                resources.backend.restore(snapshot);
                for (mapping, initialized) in resources.images.iter().zip(surfaces) {
                    mapping.image.backend.restore_ir_surface(initialized);
                }
            }
        }
        let result = mode.finish(result);
        #[cfg(feature = "profile-submissions")]
        {
            profile.outcome = match &result {
                Ok(_) => "accepted",
                Err(SubmitError::Busy) => "busy",
                Err(SubmitError::Rejected(_)) => "rejected",
                Err(SubmitError::Failed { .. }) => "failed",
                Err(_) => "error",
            };
        }
        result
    }

    /// Validate, lower, and synchronously submit one logical IR command buffer.
    ///
    /// The supported subset contains buffer and texture uploads, compatible
    /// texture copies, and one or more render passes targeting either mapped
    /// presentation images or backend-materialized offscreen textures. Each
    /// pass may contain ordered indexed and non-indexed triangle draws.
    ///
    /// # Arguments
    ///
    /// * `context` - Context that created `resources` and this queue.
    /// * `resources` - Persistent logical-resource cache created by `context`.
    /// * `commands` - Finished logical command buffer to execute.
    ///
    /// # Returns
    ///
    /// Success after synchronous texture upload and ordered backend queue
    /// submissions, or a validation, unsupported-feature, allocation, or
    /// backend error. The entire command stream, including every resolved index,
    /// is validated before the first backend submission.
    pub fn submit_ir<'r, 'data>(
        &self,
        context: &Context,
        resources: &mut IrResources,
        commands: &CommandBuffer<'r, 'data>,
    ) -> Result<(), IrSubmitError> {
        #[cfg(all(feature = "std", feature = "programmable"))]
        if compute::contains_compute(commands)? {
            return self
                .submit_compute_async(context, resources, commands)
                .map(|_| ())
                .map_err(|error| match error {
                    SubmitError::Rejected(error) | SubmitError::Failed { error, .. } => error,
                    _ => IrSubmitError::SubmissionFailed,
                });
        }
        #[cfg(feature = "profile-submissions")]
        let mut profile = SubmissionProfile::new(commands.command_count(), false);
        self.backend.wait_idle()?;
        let result = self.submit_ir_with(
            context,
            resources,
            commands,
            &mut SubmitMode::Synchronous,
            #[cfg(feature = "profile-submissions")]
            &mut profile,
        );
        #[cfg(feature = "profile-submissions")]
        {
            profile.enter(SubmissionPhase::Retire);
            profile.outcome = if result.is_ok() { "accepted" } else { "error" };
        }
        result
    }

    fn submit_ir_with<'r, 'data>(
        &self,
        context: &Context,
        resources: &mut IrResources,
        commands: &CommandBuffer<'r, 'data>,
        mode: &mut SubmitMode,
        #[cfg(feature = "profile-submissions")] profile: &mut SubmissionProfile,
    ) -> Result<(), IrSubmitError> {
        #[cfg(feature = "profile-submissions")]
        profile.enter(SubmissionPhase::Plan);
        self.validate_ir_submission(context, resources, commands)?;
        let plan = ExecutionPlan::from_commands(
            resources,
            commands,
            context
                .backend
                .capabilities()
                .supports_native_narrow_color(),
        )?;
        #[cfg(feature = "profile-submissions")]
        profile.record_plan(&plan, &resources.buffer_shadows);
        if !mode.is_tracked() && plan.events.is_empty() && !plan.has_content_preserving_pass {
            return Err(IrSubmitError::Unsupported(
                UnsupportedIrFeature::CommandSequence,
            ));
        }
        plan.validate_transport_chunks()?;
        let ExecutionPlan {
            has_content_preserving_pass: _,
            events,
            buffer_updates,
            mut canonical_validations,
        } = plan;
        let prepared_buffer_updates = buffer_updates.reserve(&mut resources.buffer_shadows)?;
        #[cfg(feature = "profile-submissions")]
        profile.enter(SubmissionPhase::Materialize);
        register_mapped_images(context, resources)?;
        if mode.is_tracked() {
            // First-use allocation is explicitly synchronous. Do it for the
            // whole stream before sending anything, so later lazy resources
            // cannot drain uploads/draws accepted earlier in this same call.
            for event in &events {
                match event {
                    ExecutionEvent::Buffer(_) => {}
                    ExecutionEvent::Upload(texture, _) => self.backend.materialize_ir_texture(
                        &context.backend,
                        &mut resources.backend,
                        *texture,
                    )?,
                    ExecutionEvent::Copy(copy) => {
                        self.backend.materialize_ir_texture(
                            &context.backend,
                            &mut resources.backend,
                            copy.source,
                        )?;
                        self.backend.materialize_ir_texture(
                            &context.backend,
                            &mut resources.backend,
                            copy.destination,
                        )?;
                    }
                    ExecutionEvent::Pass(pass) => {
                        if let ExecutionTarget::Internal(texture) = pass.target {
                            self.backend.materialize_ir_texture(
                                &context.backend,
                                &mut resources.backend,
                                texture,
                            )?;
                        }
                        self.backend.materialize_ir_pass(
                            &context.backend,
                            &mut resources.backend,
                            &pass.submission,
                        )?;
                    }
                }
            }
        }
        // Keep accepted shadows untouched until every synchronous preparation
        // succeeded, or until the tracked native/logical checkpoint accepted
        // the complete stream. Preparation storage was reserved above, before
        // either path could mutate backend resource state.
        #[cfg(feature = "profile-submissions")]
        profile.enter(SubmissionPhase::EventsCheckpoint);
        for event in &events {
            #[cfg(feature = "profile-submissions")]
            profile.enter(if matches!(event, ExecutionEvent::Buffer(_)) {
                SubmissionPhase::PrepareBuffers
            } else {
                SubmissionPhase::EventsCheckpoint
            });
            match event {
                ExecutionEvent::Buffer(version) => {
                    let shadow = resources
                        .buffer_shadows
                        .get(version.spec.slot)
                        .ok_or(IrSubmitError::InvalidVertexData)?;
                    let mut overlays = Vec::new();
                    let source = version.source(shadow, &mut overlays)?;
                    #[cfg(feature = "profile-submissions")]
                    profile.record_prepared(source.len());
                    self.backend.prepare_ir_buffer(
                        &context.backend,
                        &mut resources.backend,
                        version.spec,
                        &source,
                        version.upload.as_ref(),
                        mode,
                    )
                }
                ExecutionEvent::Upload(texture, upload) => self.backend.upload_ir_texture(
                    &context.backend,
                    &mut resources.backend,
                    *texture,
                    upload,
                    mode,
                ),
                ExecutionEvent::Copy(copy) => self.backend.copy_ir_texture(
                    &context.backend,
                    &mut resources.backend,
                    *copy,
                    mode,
                ),
                ExecutionEvent::Pass(pass) => match &pass.target {
                    ExecutionTarget::Mapped(image) => self.backend.submit_ir(
                        &context.backend,
                        &mut resources.backend,
                        &image.as_ref().backend,
                        &pass.submission,
                        mode,
                    ),
                    ExecutionTarget::Internal(target) => self.backend.submit_ir_internal(
                        &context.backend,
                        &mut resources.backend,
                        *target,
                        &pass.submission,
                        mode,
                    ),
                },
            }
            .map_err(IrSubmitError::Backend)?;
        }
        if mode.is_tracked() {
            // Publish the complete stream to the bounded logical scheduler,
            // including a real checkpoint for empty/CPU-shadow-only streams.
            // Busy cannot strand an uploaded prefix. The worker owns future
            // packet dispatch; acceptance commits this ordered stream's state.
            let acceptance = self
                .backend
                .checkpoint(mode)
                .map_err(IrSubmitError::Backend);
            #[cfg(feature = "profile-submissions")]
            profile.enter(SubmissionPhase::Retire);
            prepared_buffer_updates.publish(&mut resources.buffer_shadows, acceptance)?;
            clear_prepared_uploads(&events, &mut resources.buffer_shadows);
            resources.commit_canonical_validations(canonical_validations);
        } else {
            // All synchronous preparations and events succeeded. A later error
            // cannot make the CPU contents newer, so publish only at this point.
            // If an earlier synchronous attempt failed after preparing some buffers,
            // their physical revision is newer than this retained base; the next
            // preparation detects that mismatch and performs a full bounded repair.
            prepared_buffer_updates.publish(&mut resources.buffer_shadows, Ok(()))?;
            clear_prepared_uploads(&events, &mut resources.buffer_shadows);
            resources.commit_canonical_validations(core::mem::take(&mut canonical_validations));
        }
        #[cfg(feature = "profile-submissions")]
        profile.enter(SubmissionPhase::Retire);
        Ok(())
    }
}

/// A mapped image is drawn to or sampled; presentation needs a render target.
fn mappable_image_usage(usage: TextureUsage) -> bool {
    let target = usage.contains(TextureUsage::RENDER_ATTACHMENT);
    let allowed = TextureUsage::RENDER_ATTACHMENT
        | TextureUsage::PRESENT
        | TextureUsage::SAMPLED
        | TextureUsage::COPY_SRC
        | TextureUsage::COPY_DST;
    allowed.contains(usage)
        && (target
            || usage.contains(TextureUsage::SAMPLED) && !usage.contains(TextureUsage::PRESENT))
}

fn register_mapped_images(
    context: &Context,
    resources: &mut IrResources,
) -> Result<(), IrSubmitError> {
    let resource_table = Rc::clone(&resources.resources);
    for index in 0..resources.images.len() {
        let (texture, image, registered) = {
            let mapping = resources
                .images
                .get(index)
                .ok_or(IrSubmitError::ImageNotMapped)?;
            (
                mapping.texture,
                Rc::clone(&mapping.image),
                mapping.backend_registered,
            )
        };
        if !registered {
            let texture = resource_table.texture_ref(texture)?;
            let descriptor = resource_table.texture(texture)?;
            context.backend.map_ir_image(
                &mut resources.backend,
                texture_spec(texture, descriptor)?,
                &image.as_ref().backend,
            )?;
            if let Some(mapping) = resources.images.get_mut(index) {
                mapping.backend_registered = true;
            }
        }
    }
    Ok(())
}

impl<'plan> ExecutionPlan<'plan> {
    fn validate_transport_chunks(&self) -> Result<(), IrSubmitError> {
        for event in &self.events {
            let ExecutionEvent::Pass(pass) = event else {
                continue;
            };
            let submission = &pass.submission;
            if submission.draws.is_empty() && !submission_has_clear(submission)
                || submission.vertices.len() > MAX_IR_VERTICES
                || submission.draws.len() > MAX_IR_DRAWS_PER_SUBMISSION
                || !chunk_fits_transport(submission.vertices.len(), submission.draws.len())
                || submission.draws.len() > 1
                    && submission
                        .draws
                        .first()
                        .is_some_and(|draw| draw.programmable.is_some())
                    && programmable_chunk_bytes(&submission.draws)
                        .is_none_or(|bytes| bytes > IR_COMMAND_TRANSPORT_BYTES)
            {
                return Err(IrSubmitError::InvalidVertexData);
            }
            for draw in &submission.draws {
                if !driver::draw_count_valid(draw) {
                    return Err(IrSubmitError::InvalidVertexData);
                }
                if draw.programmable.is_none()
                    && draw.vertex_buffer.is_none()
                    && draw
                        .start_vertex
                        .checked_add(draw.vertex_count)
                        .is_none_or(|end| end > submission.vertices.len())
                {
                    return Err(IrSubmitError::InvalidVertexData);
                }
            }
        }
        Ok(())
    }

    fn from_commands<'r, 'data, R: PlanResourceAccess + ?Sized>(
        resources: &R,
        commands: &CommandBuffer<'r, 'data>,
        native_narrow: bool,
    ) -> Result<ExecutionPlan<'plan>, IrSubmitError>
    where
        'data: 'plan,
    {
        // Reject the complete unsupported stream before resolving images,
        // building buffer shadows, materializing resources, or submitting work.
        // A valid programmable stream is not malformed fixed-function IR.
        #[cfg(feature = "backend-abi")]
        if commands.has_compute_commands()? {
            return Err(IrSubmitError::Unsupported(
                UnsupportedIrFeature::ProgrammableExecution,
            ));
        }
        #[cfg(not(feature = "backend-abi"))]
        for command in commands.commands() {
            let unsupported = match command {
                Command::BeginComputePass
                | Command::EndComputePass
                | Command::SetComputePipeline(_)
                | Command::Dispatch { .. } => UnsupportedIrFeature::ProgrammableExecution,

                _ => continue,
            };
            return Err(IrSubmitError::Unsupported(unsupported));
        }
        let table = resources.table();
        let buffer_shadows = resources.buffer_shadows();
        let mut pending_buffers: PendingBuffers<'plan> = PendingBuffers::new();
        let mut events = Vec::new();
        let mut active = None;
        let mut prepared_revisions = [None; MAX_BUFFERS];
        let mut has_content_preserving_pass = false;

        #[cfg(feature = "backend-abi")]
        let mut sequence = commands.command_reader();
        #[cfg(not(feature = "backend-abi"))]
        let mut sequence = commands.commands().iter();
        loop {
            #[cfg(feature = "backend-abi")]
            let Some(command) = sequence.next_command()? else {
                break;
            };
            #[cfg(not(feature = "backend-abi"))]
            let Some(command) = sequence.next() else {
                break;
            };
            match command {
                Command::BlitTexture {
                    source,
                    source_mip,
                    destination,
                    destination_mip,
                    source_rect,
                    destination_rect,
                    filter,
                    flips,
                } if active.is_none() => {
                    let source_desc = table.texture(*source)?;
                    let destination_desc = table.texture(*destination)?;
                    let source_extent = source_desc.mip_extent(*source_mip)?;
                    let destination_extent = destination_desc.mip_extent(*destination_mip)?;
                    if !source_desc.usage().contains(TextureUsage::COPY_SRC)
                        || !destination_desc.usage().contains(TextureUsage::COPY_DST)
                        || !source_desc
                            .format()
                            .blit_compatible(destination_desc.format())
                        || !matches!(
                            source_desc.format(),
                            TextureFormat::Bgra8Unorm
                                | TextureFormat::Rgba8Unorm
                                | TextureFormat::R8Unorm
                                | TextureFormat::Rg8Unorm
                                | TextureFormat::Rgba16Float
                                | TextureFormat::Rgba32Float
                        )
                        || !source_rect.is_within(source_extent)
                        || !destination_rect.is_within(destination_extent)
                        || source.id() == destination.id() && source_mip == destination_mip
                    {
                        return Err(ir::Error::InvalidUsage.into());
                    }
                    events
                        .try_reserve(1)
                        .map_err(|_| IrSubmitError::OutOfMemory)?;
                    events.push(ExecutionEvent::Copy(driver::IrTextureCopy {
                        source: texture_spec(*source, source_desc)?,
                        source_rect: IrRect {
                            x: source_rect.x(),
                            y: source_rect.y(),
                            width: source_rect.width(),
                            height: source_rect.height(),
                        },
                        destination: texture_spec(*destination, destination_desc)?,
                        destination_rect: IrRect {
                            x: destination_rect.x(),
                            y: destination_rect.y(),
                            width: destination_rect.width(),
                            height: destination_rect.height(),
                        },
                        source_mip: *source_mip,
                        destination_mip: *destination_mip,
                        filter: Some(match filter {
                            FilterMode::Nearest => IrFilterMode::Nearest,
                            FilterMode::Linear => IrFilterMode::Linear,
                        }),
                        flips: *flips,
                    }));
                }
                Command::CopyTextureToTexture {
                    source,
                    source_rect,
                    destination,
                    destination_rect,
                } if active.is_none() => {
                    let source_desc = table.texture(*source)?;
                    let destination_desc = table.texture(*destination)?;
                    if !source_desc.usage().contains(TextureUsage::COPY_SRC)
                        || !destination_desc.usage().contains(TextureUsage::COPY_DST)
                        || source_desc.format() != destination_desc.format()
                        || !source_rect.same_extent(*destination_rect)
                        || !source_rect.is_within(source_desc.extent())
                        || !destination_rect.is_within(destination_desc.extent())
                    {
                        return Err(IrSubmitError::InvalidIr(ir::Error::InvalidUsage));
                    }
                    let source_spec = texture_spec(*source, source_desc)?;
                    let destination_spec = texture_spec(*destination, destination_desc)?;
                    if !materializable_texture(source_spec)
                        || !materializable_texture(destination_spec)
                    {
                        return Err(IrSubmitError::Unsupported(
                            UnsupportedIrFeature::TargetUsage,
                        ));
                    }
                    events
                        .try_reserve(1)
                        .map_err(|_| IrSubmitError::OutOfMemory)?;
                    events.push(ExecutionEvent::Copy(driver::IrTextureCopy {
                        source_mip: 0,
                        destination_mip: 0,
                        filter: None,
                        flips: [false; 2],
                        source: source_spec,
                        source_rect: ir_rect(*source_rect),
                        destination: destination_spec,
                        destination_rect: ir_rect(*destination_rect),
                    }));
                }
                Command::WriteBuffer {
                    buffer,
                    offset,
                    data,
                } if active.is_none() => {
                    pending_buffers.write(table, buffer_shadows, *buffer, *offset, data)?;
                }
                Command::WriteTexture { texture, write } if active.is_none() => {
                    let descriptor = table.texture(*texture)?;
                    if !descriptor.usage().contains(TextureUsage::COPY_DST) {
                        return Err(IrSubmitError::InvalidIr(ir::Error::InvalidUsage));
                    }
                    let spec = texture_spec(*texture, descriptor)?;
                    if !materializable_texture(spec) {
                        return Err(IrSubmitError::Unsupported(
                            UnsupportedIrFeature::TargetUsage,
                        ));
                    }
                    if resources.is_image_mapped(texture.id()) {
                        return Err(IrSubmitError::Unsupported(
                            UnsupportedIrFeature::TextureUpload,
                        ));
                    }
                    events
                        .try_reserve(1)
                        .map_err(|_| IrSubmitError::OutOfMemory)?;
                    events.push(ExecutionEvent::Upload(
                        spec,
                        convert_texture_upload(spec, *write, native_narrow)?,
                    ));
                }
                Command::BeginRenderPass(desc) if active.is_none() => {
                    let descriptor = table.texture(desc.target())?;
                    if !matches!(
                        descriptor.format(),
                        TextureFormat::Bgra8Unorm
                            | TextureFormat::Rgba8Unorm
                            | TextureFormat::R8Unorm
                            | TextureFormat::Rg8Unorm
                            | TextureFormat::Rgba16Float
                            | TextureFormat::Rgba32Float
                    ) {
                        return Err(IrSubmitError::Unsupported(
                            UnsupportedIrFeature::TargetFormat,
                        ));
                    }
                    let target = match resources.mapped_image(desc.target()) {
                        Ok(image) => {
                            if !descriptor.usage().contains(TextureUsage::RENDER_ATTACHMENT) {
                                return Err(IrSubmitError::InvalidIr(ir::Error::InvalidUsage));
                            }
                            if !area_within_image(desc.area(), &image) {
                                return Err(IrSubmitError::InvalidIr(ir::Error::OutOfBounds));
                            }
                            ExecutionTarget::Mapped(image)
                        }
                        Err(IrSubmitError::ImageNotMapped) => {
                            let spec = texture_spec(desc.target(), descriptor)?;
                            if spec.present || !spec.render_attachment {
                                return Err(IrSubmitError::ImageNotMapped);
                            }
                            ExecutionTarget::Internal(spec)
                        }
                        Err(error) => return Err(error),
                    };
                    if !desc.area().is_within(descriptor.extent()) {
                        return Err(IrSubmitError::InvalidIr(ir::Error::OutOfBounds));
                    }
                    let mut additional_attachments = Vec::new();
                    let mut additional_colors = Vec::new();
                    for attachment in desc.color_attachments().skip(1) {
                        let descriptor = table.texture(attachment.target())?;
                        if !matches!(
                            descriptor.format(),
                            TextureFormat::Bgra8Unorm
                                | TextureFormat::Rgba8Unorm
                                | TextureFormat::R8Unorm
                                | TextureFormat::Rg8Unorm
                                | TextureFormat::Rgba16Float
                                | TextureFormat::Rgba32Float
                        ) {
                            return Err(IrSubmitError::Unsupported(
                                UnsupportedIrFeature::TargetFormat,
                            ));
                        }
                        additional_attachments
                            .try_reserve(1)
                            .map_err(|_| IrSubmitError::OutOfMemory)?;
                        additional_colors
                            .try_reserve(1)
                            .map_err(|_| IrSubmitError::OutOfMemory)?;
                        additional_attachments.push(attachment.target());
                        additional_colors.push(driver::IrColorAttachment {
                            texture: texture_spec(attachment.target(), descriptor)?,
                            clear: match attachment.load() {
                                LoadOp::Clear(color) => Some(color.components()),
                                LoadOp::Load | LoadOp::DontCare => None,
                            },
                        });
                    }
                    let depth_attachment = desc.depth_attachment();
                    let depth_spec = if let Some(depth) = depth_attachment {
                        let depth_descriptor = table.texture(depth.target())?;
                        Some(texture_spec(depth.target(), depth_descriptor)?)
                    } else {
                        None
                    };
                    active = Some(ActivePass {
                        draw_index: 0,
                        preserves_contents: pass_preserves_contents(*desc),
                        attachment: desc.target(),
                        additional_attachments,
                        target,
                        depth_attachment: depth_attachment.map(|depth| depth.target()),
                        submission: IrSubmission {
                            clear_color: match desc.load() {
                                LoadOp::Clear(color) => Some(color.components()),
                                LoadOp::Load | LoadOp::DontCare => None,
                            },
                            additional_colors,
                            depth_attachment: depth_spec,
                            depth_read_only: depth_attachment
                                .is_some_and(|depth| depth.read_only()),
                            clear_depth: depth_attachment.and_then(|depth| match depth.load() {
                                DepthLoadOp::Clear(value) => Some(value),
                                DepthLoadOp::Load | DepthLoadOp::DontCare => None,
                            }),
                            render_area: IrRect {
                                x: desc.area().x(),
                                y: desc.area().y(),
                                width: desc.area().width(),
                                height: desc.area().height(),
                            },
                            vertices: Vec::new(),
                            draws: Vec::new(),
                            texture_uploads: Vec::new(),
                        },
                        pipeline: None,
                        programmable: None,
                        programmable_cache: None,
                        #[cfg(feature = "programmable")]
                        constants_scratch: Vec::new(),
                        #[cfg(feature = "programmable")]
                        textures_scratch: Vec::new(),
                        push_constants: [[0; MAX_PUSH_CONSTANTS]; 2],
                        bind_groups: [None; ir::MAX_BIND_GROUPS],
                        vertex_buffer: None,
                        vertex_buffers: [None; 8],
                        index_buffer: None,
                        texture: None,
                        sampler: None,
                        uniforms: None,
                        scissor: None,
                        viewport: None,
                        blend_constant: [0.0; 4],
                    });
                }
                Command::EndRenderPass => {
                    let pass = active.take().ok_or(IrSubmitError::Unsupported(
                        UnsupportedIrFeature::CommandSequence,
                    ))?;
                    let chunks = finish_pass(
                        ExecutionPass {
                            target: pass.target,
                            submission: pass.submission,
                        },
                        pass.preserves_contents,
                    )?;
                    has_content_preserving_pass |= chunks.is_empty();
                    events
                        .try_reserve(chunks.len())
                        .map_err(|_| IrSubmitError::OutOfMemory)?;
                    for chunk in chunks {
                        for spec in chunk.submission.draws.iter().flat_map(draw_buffers) {
                            let prepared = prepared_revisions
                                .get_mut(spec.slot)
                                .ok_or(IrSubmitError::InvalidVertexData)?;
                            if *prepared == Some(spec.revision) {
                                continue;
                            }
                            let version = BufferVersion::capture(
                                &mut pending_buffers.plan,
                                buffer_shadows,
                                spec,
                            )?;
                            events
                                .try_reserve(1)
                                .map_err(|_| IrSubmitError::OutOfMemory)?;
                            events.push(ExecutionEvent::Buffer(version));
                            *prepared = Some(spec.revision);
                        }
                        events
                            .try_reserve(1)
                            .map_err(|_| IrSubmitError::OutOfMemory)?;
                        events.push(ExecutionEvent::Pass(chunk));
                    }
                }
                Command::SetPushConstants {
                    stages,
                    offset,
                    data,
                } => {
                    let pass = active.as_mut().ok_or(ir::Error::RenderPassNotActive)?;
                    if stages.contains(ir::ShaderStages::COMPUTE) {
                        return Err(IrSubmitError::Unsupported(
                            UnsupportedIrFeature::ProgrammableExecution,
                        ));
                    }
                    let start = *offset as usize;
                    let end = start
                        .checked_add(data.len())
                        .filter(|&end| end <= MAX_PUSH_CONSTANTS)
                        .ok_or(ir::Error::OutOfBounds)?;
                    for (stage, flag) in [ir::ShaderStages::VERTEX, ir::ShaderStages::FRAGMENT]
                        .into_iter()
                        .enumerate()
                    {
                        if stages.contains(flag) {
                            pass.push_constants[stage][start..end].copy_from_slice(data);
                        }
                    }
                }
                Command::SetPipeline(reference) => {
                    let pass = active_pass_mut(&mut active)?;
                    pass.pipeline = Some(*reference);
                    pass.programmable = None;
                }
                Command::SetProgrammablePipeline(reference) => {
                    resources.compiled_pipeline(reference.id())?;
                    let pass = active_pass_mut(&mut active)?;
                    pass.programmable = Some(*reference);
                    pass.pipeline = None;
                }
                Command::SetBindGroup { index, bind_group } => {
                    active_pass_mut(&mut active)?.bind_groups[*index as usize] = Some(*bind_group);
                }
                Command::ResourceBarrier(barrier) if active.is_none() => {
                    programmable::validate_barrier(*barrier)?;
                }
                Command::CopyBufferToBuffer {
                    source,
                    source_offset,
                    destination,
                    destination_offset,
                    size,
                } if active.is_none() => {
                    pending_buffers.copy(
                        table,
                        buffer_shadows,
                        (*source, *source_offset),
                        (*destination, *destination_offset),
                        *size,
                    )?;
                }
                Command::SetVertexBuffer { buffer, offset } => {
                    let pass = active_pass_mut(&mut active)?;
                    pass.vertex_buffer = Some((*buffer, *offset));
                    pass.vertex_buffers[0] = Some((*buffer, *offset));
                }
                Command::SetVertexBufferSlot {
                    slot,
                    buffer,
                    offset,
                } => {
                    let pass = active_pass_mut(&mut active)?;
                    *pass
                        .vertex_buffers
                        .get_mut(*slot as usize)
                        .ok_or(ir::Error::OutOfBounds)? = Some((*buffer, *offset));
                    if *slot == 0 {
                        pass.vertex_buffer = Some((*buffer, *offset));
                    }
                }
                Command::SetIndexBuffer {
                    buffer,
                    offset,
                    format,
                } => {
                    active_pass_mut(&mut active)?.index_buffer = Some((*buffer, *offset, *format));
                }
                Command::SetTexture(reference) => {
                    active_pass_mut(&mut active)?.texture = Some(*reference)
                }
                Command::SetSampler(reference) => {
                    if table.sampler(*reference)?.anisotropy() > 1
                        && !resources.supports_anisotropy_16()
                    {
                        return Err(IrSubmitError::Unsupported(UnsupportedIrFeature::Sampler));
                    }
                    active_pass_mut(&mut active)?.sampler = Some(*reference)
                }
                Command::SetDrawIndex(index) => {
                    active_pass_mut(&mut active)?.draw_index = *index;
                }
                Command::SetUniforms(value) => {
                    active_pass_mut(&mut active)?.uniforms = Some(*value)
                }
                Command::SetScissor(value) => {
                    let pass = active_pass_mut(&mut active)?;
                    if let Some(rectangle) = value
                        && !rect_within(*rectangle, pass.submission.render_area)
                    {
                        return Err(IrSubmitError::InvalidIr(ir::Error::OutOfBounds));
                    }
                    pass.scissor = *value;
                }
                Command::SetBlendConstant(value) => {
                    active_pass_mut(&mut active)?.blend_constant = *value;
                }
                Command::SetViewport(value) => {
                    let pass = active_pass_mut(&mut active)?;
                    pass.viewport = Some(*value);
                }
                Command::DrawInstanced {
                    vertex_count,
                    first_vertex,
                    instance_count,
                    first_instance,
                } => {
                    let pass = active_pass_mut(&mut active)?;
                    let draw = resources.decode_programmable_draw(
                        &pending_buffers,
                        pass,
                        programmable::DrawParameters {
                            first: *first_vertex,
                            count: *vertex_count,
                            base_vertex: None,
                            instance_count: *instance_count,
                            first_instance: *first_instance,
                        },
                    )?;
                    pass.submission.draws.push(draw);
                }
                Command::DrawIndexedInstanced {
                    index_count,
                    first_index,
                    base_vertex,
                    instance_count,
                    first_instance,
                } => {
                    let pass = active_pass_mut(&mut active)?;
                    let draw = resources.decode_programmable_draw(
                        &pending_buffers,
                        pass,
                        programmable::DrawParameters {
                            first: *first_index,
                            count: *index_count,
                            base_vertex: Some(*base_vertex),
                            instance_count: *instance_count,
                            first_instance: *first_instance,
                        },
                    )?;
                    pass.submission.draws.push(draw);
                }
                Command::Draw {
                    vertex_count,
                    first_vertex,
                } => {
                    let pass = active_pass_mut(&mut active)?;
                    if pass.programmable.is_some() {
                        let draw = resources.decode_programmable_draw(
                            &pending_buffers,
                            pass,
                            programmable::DrawParameters {
                                first: *first_vertex,
                                count: *vertex_count,
                                base_vertex: None,
                                instance_count: 1,
                                first_instance: 0,
                            },
                        )?;
                        pass.submission.draws.push(draw);
                        continue;
                    }
                    let decoded = resources.decode_draw_vertices(
                        &mut pending_buffers,
                        pass,
                        *first_vertex,
                        *vertex_count,
                    )?;
                    append_draw(pass, decoded)?;
                }
                Command::DrawIndexed {
                    index_count,
                    first_index,
                    base_vertex,
                } => {
                    let pass = active_pass_mut(&mut active)?;
                    if pass.programmable.is_some() {
                        let draw = resources.decode_programmable_draw(
                            &pending_buffers,
                            pass,
                            programmable::DrawParameters {
                                first: *first_index,
                                count: *index_count,
                                base_vertex: Some(*base_vertex),
                                instance_count: 1,
                                first_instance: 0,
                            },
                        )?;
                        pass.submission.draws.push(draw);
                        continue;
                    }
                    let decoded = resources.decode_indexed_draw_vertices(
                        &pending_buffers,
                        pass,
                        *first_index,
                        *index_count,
                        *base_vertex,
                    )?;
                    append_draw(pass, decoded)?;
                }
                _ => {
                    return Err(IrSubmitError::Unsupported(
                        UnsupportedIrFeature::CommandSequence,
                    ));
                }
            }
        }
        if active.is_some() {
            return Err(IrSubmitError::Unsupported(
                UnsupportedIrFeature::CommandSequence,
            ));
        }
        Ok(Self {
            has_content_preserving_pass,
            events,
            buffer_updates: pending_buffers.plan,
            canonical_validations: pending_buffers.canonical_validations,
        })
    }
}

use sgfx_core::backend::support::passes::pass_preserves_contents;

fn finish_pass<'data>(
    pass: ExecutionPass<'data>,
    preserves_contents: bool,
) -> Result<Vec<ExecutionPass<'data>>, IrSubmitError> {
    if pass.submission.draws.is_empty() && !submission_has_clear(&pass.submission) {
        return if preserves_contents {
            Ok(Vec::new())
        } else {
            Err(IrSubmitError::Unsupported(
                UnsupportedIrFeature::CommandSequence,
            ))
        };
    }
    split_pass(pass)
}

/// Return whether a draw-free pass still changes an attachment.
fn submission_has_clear(submission: &IrSubmission<'_>) -> bool {
    submission.clear_color.is_some()
        || submission.clear_depth.is_some()
        || submission
            .additional_colors
            .iter()
            .any(|attachment| attachment.clear.is_some())
}

struct DecodedDraw {
    vertices: DecodedVertices,
    pipeline: IrPipelineState,
    texture: Option<driver::IrTextureSpec>,
    sampler: Option<IrSamplerState>,
    uniforms: IrUniforms,
    scissor: IrRect,
}

enum DecodedVertices {
    Inline(Vec<IrVertex>),
    Persistent {
        binding: IrVertexBufferBinding,
        first_vertex: usize,
        vertex_count: usize,
    },
}

fn active_pass_mut<'pass, 'r>(
    active: &'pass mut Option<ActivePass<'r>>,
) -> Result<&'pass mut ActivePass<'r>, IrSubmitError> {
    active.as_mut().ok_or(IrSubmitError::Unsupported(
        UnsupportedIrFeature::CommandSequence,
    ))
}

fn area_within_image(area: ir::PixelRect, image: &Image) -> bool {
    area.x()
        .checked_add(area.width())
        .is_some_and(|right| right <= image.width)
        && area
            .y()
            .checked_add(area.height())
            .is_some_and(|bottom| bottom <= image.height)
}

fn decode_draw_vertices(
    resources: &IrResources,
    pending_buffers: &mut PendingBuffers,
    pass: &ActivePass<'_>,
    first_vertex: u32,
    vertex_count: u32,
) -> Result<DecodedDraw, IrSubmitError> {
    let (info, buffer, offset, uniforms, texture, sampler) = draw_state(resources, pass)?;
    let descriptor = resources.resources().buffer(buffer)?;
    let persistent_supported = is_canonical_persistent_layout(info)
        && descriptor.size() <= u64::from(u32::MAX)
        && offset <= u64::from(u32::MAX);
    let persistent_revision = if persistent_supported {
        let revision = pending_buffers.revision(resources, buffer)?;
        let uv = !matches!(info.state.fragment, IrFragmentProgram::VertexColor);
        let needs_validation = pending_buffers.canonical_needs_validation(
            resources.canonical_buffer_revision(buffer.slot()),
            buffer.slot(),
            revision,
            uv,
        );
        let length = pending_buffers
            .plan
            .length(&resources.buffer_shadows, buffer.slot())?;
        validate_canonical_vertex_range(
            resources.resources(),
            length,
            buffer,
            offset,
            first_vertex,
            vertex_count,
        )?;
        let valid = if needs_validation {
            match pending_buffers.validate_canonical(resources, buffer, uv) {
                Ok(valid_uv) => {
                    pending_buffers.mark_canonical_validated(buffer.slot(), revision, valid_uv)?;
                    true
                }
                // The new color-only path used to decode only the referenced
                // range. Unused records may contain invalid values; preserve
                // that behavior by validating/repacking just this draw below.
                Err(IrSubmitError::InvalidVertexData) if !uv => false,
                Err(error) => return Err(error),
            }
        } else {
            true
        };
        valid.then_some(revision)
    } else {
        None
    };
    let vertices = if let Some(revision) = persistent_revision {
        let offset = u32::try_from(offset).map_err(|_| IrSubmitError::InvalidVertexData)?;
        DecodedVertices::Persistent {
            binding: IrVertexBufferBinding {
                buffer: IrBufferSpec {
                    slot: buffer.slot(),
                    size: descriptor.size(),
                    revision,
                },
                offset,
            },
            first_vertex: usize::try_from(first_vertex)
                .map_err(|_| IrSubmitError::InvalidVertexData)?,
            vertex_count: usize::try_from(vertex_count)
                .map_err(|_| IrSubmitError::InvalidVertexData)?,
        }
    } else {
        let stride = usize::try_from(info.stride).map_err(|_| IrSubmitError::InvalidVertexData)?;
        let first = usize::try_from(first_vertex).map_err(|_| IrSubmitError::InvalidVertexData)?;
        let count = usize::try_from(vertex_count).map_err(|_| IrSubmitError::InvalidVertexData)?;
        let start = usize::try_from(offset)
            .ok()
            .and_then(|offset| first.checked_mul(stride)?.checked_add(offset))
            .ok_or(IrSubmitError::InvalidVertexData)?;
        let end = count
            .checked_mul(stride)
            .and_then(|length| start.checked_add(length))
            .ok_or(IrSubmitError::InvalidVertexData)?;
        let bytes = pending_buffers.range(resources, buffer, start..end)?;
        DecodedVertices::Inline(decode_vertices(
            resources.resources(),
            &bytes,
            buffer,
            // The range has already been sliced at the absolute source start.
            // Decode coordinates are relative to that bounded slice.
            0,
            0,
            vertex_count,
            info,
        )?)
    };
    Ok(DecodedDraw {
        vertices,
        pipeline: info.state,
        texture,
        sampler,
        uniforms,
        scissor: pass_scissor(pass),
    })
}

fn is_canonical_persistent_layout(info: PipelineInfo) -> bool {
    info.stride == 40
        && info.position == VertexAttribute::new(0, VertexFormat::Float32x4, 0)
        && info.secondary == Some(VertexAttribute::new(1, VertexFormat::Float32x4, 16))
        // Color-only draws never consume UVs. Their unused trailing bytes do
        // not require an attribute declaration or repacking the whole mesh.
        && match info.state.fragment {
            IrFragmentProgram::VertexColor => true,
            IrFragmentProgram::TextureVertexColorRgba
            | IrFragmentProgram::TextureVertexColorRgbIgnoreAlpha
            | IrFragmentProgram::TextureVertexColorAlphaMask =>
                info.tertiary == Some(VertexAttribute::new(2, VertexFormat::Float32x2, 32)),
            _ => false,
        }
}

fn validate_canonical_vertex_range(
    resources: &ResourceTable,
    logical_len: usize,
    buffer: BufferRef<'_>,
    vertex_offset: u64,
    first_vertex: u32,
    vertex_count: u32,
) -> Result<(), IrSubmitError> {
    let descriptor = resources.buffer(buffer)?;
    if !descriptor.usage().contains(BufferUsage::VERTEX)
        || vertex_count == 0
        || !vertex_count.is_multiple_of(3)
    {
        return Err(IrSubmitError::InvalidVertexData);
    }
    let start = usize::try_from(vertex_offset)
        .ok()
        .and_then(|offset| {
            usize::try_from(first_vertex)
                .ok()
                .and_then(|first| first.checked_mul(40))
                .and_then(|first| offset.checked_add(first))
        })
        .ok_or(IrSubmitError::InvalidVertexData)?;
    let byte_count = usize::try_from(vertex_count)
        .ok()
        .and_then(|count| count.checked_mul(40))
        .ok_or(IrSubmitError::InvalidVertexData)?;
    let end = start
        .checked_add(byte_count)
        .ok_or(IrSubmitError::InvalidVertexData)?;
    if end > logical_len {
        return Err(IrSubmitError::InvalidVertexData);
    }
    Ok(())
}

fn validate_canonical_record(record: &[u8], uv: bool) -> Result<bool, IrSubmitError> {
    for offset in [0, 4, 8, 12] {
        if !read_f32(record, offset)?.is_finite() {
            return Err(IrSubmitError::InvalidVertexData);
        }
    }
    for offset in [16, 20, 24, 28] {
        let component = read_f32(record, offset)?;
        if !component.is_finite() || !(0.0..=1.0).contains(&component) {
            return Err(IrSubmitError::InvalidVertexData);
        }
    }
    // A color-only draw can also establish the texture proof opportunistically,
    // but ignored UV bytes must never reject it or prove a later texture read.
    let valid_uv = read_f32(record, 32)?.is_finite() && read_f32(record, 36)?.is_finite();
    if uv && !valid_uv {
        return Err(IrSubmitError::InvalidVertexData);
    }
    Ok(valid_uv)
}

fn decode_indexed_draw_vertices(
    resources: &IrResources,
    pending_buffers: &PendingBuffers,
    pass: &ActivePass<'_>,
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
) -> Result<DecodedDraw, IrSubmitError> {
    if index_count == 0 || !index_count.is_multiple_of(3) {
        return Err(IrSubmitError::InvalidVertexData);
    }
    let (info, vertex_buffer, vertex_offset, uniforms, texture, sampler) =
        draw_state(resources, pass)?;
    let (index_buffer, index_offset, index_format) = pass
        .index_buffer
        .ok_or(IrSubmitError::InvalidIr(ir::Error::IndexBufferNotSet))?;
    let index_descriptor = resources.resources().buffer(index_buffer)?;
    if !index_descriptor.usage().contains(BufferUsage::INDEX) {
        return Err(IrSubmitError::InvalidIr(ir::Error::InvalidUsage));
    }
    let index_size =
        usize::try_from(index_format.byte_size()).map_err(|_| IrSubmitError::InvalidVertexData)?;
    let first = usize::try_from(first_index).map_err(|_| IrSubmitError::InvalidVertexData)?;
    let count = usize::try_from(index_count).map_err(|_| IrSubmitError::InvalidVertexData)?;
    let start = usize::try_from(index_offset)
        .ok()
        .and_then(|offset| {
            first
                .checked_mul(index_size)
                .and_then(|value| offset.checked_add(value))
        })
        .ok_or(IrSubmitError::InvalidVertexData)?;
    let end = start
        .checked_add(
            count
                .checked_mul(index_size)
                .ok_or(IrSubmitError::InvalidVertexData)?,
        )
        .ok_or(IrSubmitError::InvalidVertexData)?;
    let encoded = pending_buffers.range(resources, index_buffer, start..end)?;
    let mut vertices = Vec::new();
    vertices
        .try_reserve_exact(count)
        .map_err(|_| IrSubmitError::OutOfMemory)?;
    let mut resolved_indices = Vec::new();
    resolved_indices
        .try_reserve_exact(count)
        .map_err(|_| IrSubmitError::OutOfMemory)?;
    for item in encoded.chunks_exact(index_size) {
        let index = match index_format {
            IndexFormat::Uint16 => u32::from(read_u16(item, 0)?),
            IndexFormat::Uint32 => read_u32(item, 0)?,
        };
        let resolved = i64::from(index) + i64::from(base_vertex);
        if resolved < 0 {
            return Err(IrSubmitError::InvalidVertexData);
        }
        let vertex_index =
            usize::try_from(resolved).map_err(|_| IrSubmitError::InvalidVertexData)?;
        resolved_indices.push(vertex_index);
    }
    let minimum = resolved_indices.iter().copied().min();
    let maximum = resolved_indices.iter().copied().max();
    let (vertex_slice, minimum) = match (minimum, maximum) {
        (Some(minimum), Some(maximum)) => {
            let stride =
                usize::try_from(info.stride).map_err(|_| IrSubmitError::InvalidVertexData)?;
            let byte_start = usize::try_from(vertex_offset)
                .ok()
                .and_then(|offset| minimum.checked_mul(stride)?.checked_add(offset))
                .ok_or(IrSubmitError::InvalidVertexData)?;
            let byte_end = maximum
                .checked_add(1)
                .and_then(|end| end.checked_mul(stride))
                .and_then(|end| usize::try_from(vertex_offset).ok()?.checked_add(end))
                .ok_or(IrSubmitError::InvalidVertexData)?;
            (
                Some(pending_buffers.range(resources, vertex_buffer, byte_start..byte_end)?),
                minimum,
            )
        }
        _ => (None, 0),
    };
    for vertex_index in resolved_indices {
        let vertex_bytes = vertex_slice
            .as_deref()
            .ok_or(IrSubmitError::InvalidVertexData)?;
        vertices.push(decode_vertex(
            resources.resources(),
            vertex_bytes,
            vertex_buffer,
            // Source offsets were applied when taking vertex_slice.
            0,
            vertex_index - minimum,
            info,
        )?);
    }
    if vertices.len() != count {
        return Err(IrSubmitError::InvalidVertexData);
    }
    Ok(DecodedDraw {
        vertices: DecodedVertices::Inline(vertices),
        pipeline: info.state,
        texture,
        sampler,
        uniforms,
        scissor: pass_scissor(pass),
    })
}

#[allow(clippy::type_complexity)]
fn draw_state<'r>(
    resources: &IrResources,
    pass: &ActivePass<'r>,
) -> Result<
    (
        PipelineInfo,
        BufferRef<'r>,
        u64,
        IrUniforms,
        Option<driver::IrTextureSpec>,
        Option<IrSamplerState>,
    ),
    IrSubmitError,
> {
    let pipeline = pass
        .pipeline
        .ok_or(IrSubmitError::InvalidIr(ir::Error::PipelineNotSet))?;
    let info = pipeline_info(resources.resources(), pipeline)?;
    if info.state.depth.is_some() != pass.depth_attachment.is_some() {
        return Err(IrSubmitError::InvalidIr(ir::Error::InvalidDescriptor));
    }
    let (buffer, offset) = pass
        .vertex_buffer
        .ok_or(IrSubmitError::InvalidIr(ir::Error::VertexBufferNotSet))?;
    let uniforms = pass
        .uniforms
        .ok_or(IrSubmitError::InvalidIr(ir::Error::UniformsNotSet))?;
    let (texture, sampler) =
        texture_binding(resources.resources(), info, pass.texture, pass.sampler)?;
    if pass
        .texture
        .is_some_and(|texture| texture == pass.attachment)
    {
        return Err(IrSubmitError::InvalidIr(ir::Error::AttachmentFeedback));
    }
    Ok((
        info,
        buffer,
        offset,
        uniform_state(uniforms),
        texture,
        sampler,
    ))
}

fn pass_scissor(pass: &ActivePass<'_>) -> IrRect {
    match pass.scissor {
        Some(value) => IrRect {
            x: value.x(),
            y: value.y(),
            width: value.width(),
            height: value.height(),
        },
        None => pass.submission.render_area,
    }
}

fn append_draw(pass: &mut ActivePass<'_>, draw: DecodedDraw) -> Result<(), IrSubmitError> {
    let (start_vertex, vertex_count, vertex_buffer) = match draw.vertices {
        DecodedVertices::Inline(vertices) => {
            let start_vertex = pass.submission.vertices.len();
            let new_len = start_vertex
                .checked_add(vertices.len())
                .ok_or(IrSubmitError::OutOfMemory)?;
            pass.submission
                .vertices
                .try_reserve(vertices.len())
                .map_err(|_| IrSubmitError::OutOfMemory)?;
            pass.submission.vertices.extend(vertices);
            (start_vertex, new_len - start_vertex, None)
        }
        DecodedVertices::Persistent {
            binding,
            first_vertex,
            vertex_count,
        } => (first_vertex, vertex_count, Some(binding)),
    };
    pass.submission
        .draws
        .try_reserve(1)
        .map_err(|_| IrSubmitError::OutOfMemory)?;
    pass.submission.draws.push(IrDraw {
        draw_index: 0,
        instance_count: 1,
        first_instance: 0,
        vertex_buffers: [None; 8],
        programmable: None,
        start_vertex,
        vertex_count,
        vertex_buffer,
        pipeline: draw.pipeline,
        texture: draw.texture,
        sampler: draw.sampler,
        uniforms: draw.uniforms,
        scissor: draw.scissor,
        viewport: pass.viewport.map(ir::Viewport::components),
        blend_constant: None,
    });
    Ok(())
}

const IR_COMMAND_TRANSPORT_BYTES: usize = 64 * 1024;
const IR_COMMAND_FIXED_BUDGET: usize = 6 * 1024;
const IR_DRAW_COMMAND_BUDGET: usize = 256;
// First-use blend, rasterizer and depth-stencil objects plus binding them, the
// shaders and the vertex elements.
const IR_PIPELINE_SWITCH_BUDGET: usize = 256;
const IR_INLINE_VERTEX_BYTES: usize = 10 * core::mem::size_of::<f32>();

// This draw-count guard complements the byte budget and bounds planner work
// for persistent buffers, whose vertices do not occupy the command stream.
const MAX_IR_DRAWS_PER_SUBMISSION: usize = 64;

fn chunk_fits_transport(vertex_count: usize, draw_count: usize) -> bool {
    vertex_count
        .checked_mul(IR_INLINE_VERTEX_BYTES)
        .and_then(|bytes| bytes.checked_add(IR_COMMAND_FIXED_BUDGET))
        .and_then(|bytes| {
            draw_count
                .checked_mul(IR_DRAW_COMMAND_BUDGET)
                .and_then(|draw_bytes| bytes.checked_add(draw_bytes))
        })
        .is_some_and(|bytes| bytes <= IR_COMMAND_TRANSPORT_BYTES)
}

fn inline_vertex_capacity(vertex_count: usize, draw_count: usize) -> usize {
    let draw_bytes = match draw_count.checked_mul(IR_DRAW_COMMAND_BUDGET) {
        Some(bytes) => bytes,
        None => return 0,
    };
    let used = match vertex_count
        .checked_mul(IR_INLINE_VERTEX_BYTES)
        .and_then(|bytes| bytes.checked_add(IR_COMMAND_FIXED_BUDGET))
        .and_then(|bytes| bytes.checked_add(draw_bytes))
    {
        Some(bytes) => bytes,
        None => return 0,
    };
    let transport_capacity = IR_COMMAND_TRANSPORT_BYTES
        .saturating_sub(used)
        .checked_div(IR_INLINE_VERTEX_BYTES)
        .unwrap_or(0);
    transport_capacity.min(MAX_IR_VERTICES.saturating_sub(vertex_count))
}

fn programmable_draw_bytes(draw: &driver::IrProgrammableDraw) -> Option<usize> {
    let mut constant_words = [0usize; 2];
    for constant in draw.constants.iter() {
        let stage = match constant.stage {
            ir::ShaderStage::Vertex => 0,
            ir::ShaderStage::Fragment => 1,
            _ => return None,
        };
        // The encoder fills register gaps before writing each stage's bank.
        let end = usize::try_from(constant.first_register)
            .ok()?
            .checked_mul(4)?
            .checked_add(constant.words.len())?;
        constant_words[stage] = constant_words[stage].max(end);
    }
    constant_words[0]
        .checked_add(constant_words[1])?
        .checked_mul(core::mem::size_of::<u32>())?
        .checked_add(IR_DRAW_COMMAND_BUDGET)?
        // Includes first-use sampler/view creation and both stage bindings.
        .checked_add(draw.textures.len().checked_mul(160)?)?
        .checked_add(draw.storage_buffers.len().checked_mul(80)?)
}

/// Worst-case command bytes of consecutive programmable draws in one packet.
///
/// Draws may use different pipelines: a renderer that alternates between a few
/// of them must not pay for a complete pass setup at every draw.
#[derive(Default)]
struct ProgrammableChunkBudget {
    bytes: usize,
    pipeline: Option<Rc<driver::IrProgrammablePipeline>>,
}

impl ProgrammableChunkBudget {
    /// Bytes needed once `draw` follows the draws already pushed.
    fn bytes_with(&self, draw: &IrDraw) -> Option<usize> {
        let programmable = draw.programmable.as_ref()?;
        // Shader creation is staged separately using VirGL continuation packets.
        // Reserve surfaces, pipeline state and vertex elements once per chunk.
        let (used, switched) = match &self.pipeline {
            None => (2 * IR_COMMAND_FIXED_BUDGET + 128, false),
            Some(pipeline) => (self.bytes, !Rc::ptr_eq(pipeline, &programmable.pipeline)),
        };
        used.checked_add(programmable_draw_bytes(programmable)?)?
            .checked_add(if switched {
                IR_PIPELINE_SWITCH_BUDGET
            } else {
                0
            })
    }

    fn push(&mut self, draw: &IrDraw) -> Option<()> {
        self.bytes = self.bytes_with(draw)?;
        self.pipeline = Some(Rc::clone(&draw.programmable.as_ref()?.pipeline));
        Some(())
    }
}

fn programmable_chunk_bytes<'draw>(
    draws: impl IntoIterator<Item = &'draw IrDraw>,
) -> Option<usize> {
    let mut budget = ProgrammableChunkBudget::default();
    for draw in draws {
        budget.push(draw)?;
    }
    budget.pipeline.is_some().then_some(budget.bytes)
}

fn split_pass<'data>(
    pass: ExecutionPass<'data>,
) -> Result<Vec<ExecutionPass<'data>>, IrSubmitError> {
    let IrSubmission {
        clear_color,
        additional_colors,
        depth_attachment,
        depth_read_only,
        clear_depth,
        render_area,
        vertices,
        draws,
        mut texture_uploads,
    } = pass.submission;
    let mut chunks = Vec::new();
    let mut chunk_vertices = Vec::new();
    let mut chunk_draws: Vec<IrDraw> = Vec::new();
    let mut first_chunk = true;
    let mut programmable_budget = ProgrammableChunkBudget::default();

    for draw in draws {
        let flush = !chunk_draws.is_empty()
            && if draw.programmable.is_some() {
                chunk_draws.len() >= MAX_IR_DRAWS_PER_SUBMISSION
                    || chunk_draws[0].programmable.is_none()
                    || programmable_budget
                        .bytes_with(&draw)
                        .is_none_or(|bytes| bytes > IR_COMMAND_TRANSPORT_BYTES)
            } else {
                chunk_draws[0].programmable.is_some()
            };
        if flush {
            push_pass_chunk(
                &mut chunks,
                &pass.target,
                clear_color,
                &additional_colors,
                depth_attachment,
                depth_read_only,
                clear_depth,
                render_area,
                core::mem::take(&mut chunk_vertices),
                core::mem::take(&mut chunk_draws),
                if first_chunk {
                    core::mem::take(&mut texture_uploads)
                } else {
                    Vec::new()
                },
                first_chunk,
            )?;
            first_chunk = false;
            programmable_budget = ProgrammableChunkBudget::default();
        }
        if draw.programmable.is_some() {
            // A conservative first-use estimate may exceed the budget for an
            // already materialized pipeline. Keep the original single-draw
            // path; the packet encoder still checks its actual byte length.
            programmable_budget
                .push(&draw)
                .ok_or(IrSubmitError::InvalidVertexData)?;
            chunk_draws
                .try_reserve(1)
                .map_err(|_| IrSubmitError::OutOfMemory)?;
            chunk_draws.push(draw);
        } else if draw.vertex_buffer.is_none() {
            let end = draw
                .start_vertex
                .checked_add(draw.vertex_count)
                .ok_or(IrSubmitError::InvalidVertexData)?;
            if end > vertices.len() || !draw.vertex_count.is_multiple_of(3) {
                return Err(IrSubmitError::InvalidVertexData);
            }
            let mut source_start = draw.start_vertex;
            while source_start < end {
                let mut capacity = inline_vertex_capacity(
                    chunk_vertices.len(),
                    chunk_draws.len().saturating_add(1),
                );
                capacity -= capacity % 3;
                if chunk_draws.len() >= MAX_IR_DRAWS_PER_SUBMISSION || capacity == 0 {
                    push_pass_chunk(
                        &mut chunks,
                        &pass.target,
                        clear_color,
                        &additional_colors,
                        depth_attachment,
                        depth_read_only,
                        clear_depth,
                        render_area,
                        core::mem::take(&mut chunk_vertices),
                        core::mem::take(&mut chunk_draws),
                        if first_chunk {
                            core::mem::take(&mut texture_uploads)
                        } else {
                            Vec::new()
                        },
                        first_chunk,
                    )?;
                    first_chunk = false;
                    continue;
                }
                let count = (end - source_start).min(capacity);
                let mut segment = draw.clone();
                segment.start_vertex = chunk_vertices.len();
                segment.vertex_count = count;
                chunk_vertices
                    .try_reserve_exact(count)
                    .map_err(|_| IrSubmitError::OutOfMemory)?;
                chunk_vertices.extend_from_slice(&vertices[source_start..source_start + count]);
                chunk_draws
                    .try_reserve(1)
                    .map_err(|_| IrSubmitError::OutOfMemory)?;
                chunk_draws.push(segment);
                source_start += count;
                if source_start < end {
                    push_pass_chunk(
                        &mut chunks,
                        &pass.target,
                        clear_color,
                        &additional_colors,
                        depth_attachment,
                        depth_read_only,
                        clear_depth,
                        render_area,
                        core::mem::take(&mut chunk_vertices),
                        core::mem::take(&mut chunk_draws),
                        if first_chunk {
                            core::mem::take(&mut texture_uploads)
                        } else {
                            Vec::new()
                        },
                        first_chunk,
                    )?;
                    first_chunk = false;
                }
            }
        } else {
            if chunk_draws.len() >= MAX_IR_DRAWS_PER_SUBMISSION
                || !chunk_fits_transport(chunk_vertices.len(), chunk_draws.len() + 1)
            {
                push_pass_chunk(
                    &mut chunks,
                    &pass.target,
                    clear_color,
                    &additional_colors,
                    depth_attachment,
                    depth_read_only,
                    clear_depth,
                    render_area,
                    core::mem::take(&mut chunk_vertices),
                    core::mem::take(&mut chunk_draws),
                    if first_chunk {
                        texture_uploads.clone()
                    } else {
                        Vec::new()
                    },
                    first_chunk,
                )?;
                first_chunk = false;
            }
            chunk_draws
                .try_reserve(1)
                .map_err(|_| IrSubmitError::OutOfMemory)?;
            chunk_draws.push(draw);
        }
    }
    if !first_chunk && chunk_vertices.is_empty() && chunk_draws.is_empty() {
        return Ok(chunks);
    }
    push_pass_chunk(
        &mut chunks,
        &pass.target,
        clear_color,
        &additional_colors,
        depth_attachment,
        depth_read_only,
        clear_depth,
        render_area,
        chunk_vertices,
        chunk_draws,
        if first_chunk {
            texture_uploads
        } else {
            Vec::new()
        },
        first_chunk,
    )?;
    Ok(chunks)
}

#[allow(clippy::too_many_arguments)]
fn push_pass_chunk<'data>(
    chunks: &mut Vec<ExecutionPass<'data>>,
    target: &ExecutionTarget,
    clear_color: Option<[f32; 4]>,
    additional_colors: &[driver::IrColorAttachment],
    depth_attachment: Option<driver::IrTextureSpec>,
    depth_read_only: bool,
    clear_depth: Option<f32>,
    render_area: IrRect,
    vertices: Vec<IrVertex>,
    draws: Vec<IrDraw>,
    texture_uploads: Vec<IrTextureUpload<'data>>,
    first: bool,
) -> Result<(), IrSubmitError> {
    let mut colors = Vec::new();
    colors
        .try_reserve_exact(additional_colors.len())
        .map_err(|_| IrSubmitError::OutOfMemory)?;
    colors.extend(
        additional_colors
            .iter()
            .map(|color| driver::IrColorAttachment {
                texture: color.texture,
                clear: if first { color.clear } else { None },
            }),
    );
    chunks
        .try_reserve(1)
        .map_err(|_| IrSubmitError::OutOfMemory)?;
    chunks.push(ExecutionPass {
        target: target.clone(),
        submission: IrSubmission {
            clear_color: first.then_some(clear_color).flatten(),
            additional_colors: colors,
            depth_attachment,
            depth_read_only,
            clear_depth: first.then_some(clear_depth).flatten(),
            render_area,
            vertices,
            draws,
            texture_uploads,
        },
    });
    Ok(())
}

fn pipeline_info(
    resources: &ResourceTable,
    reference: RenderPipelineRef<'_>,
) -> Result<PipelineInfo, IrSubmitError> {
    let (target, topology, fragment, blend, raster, depth, stride, position, secondary, tertiary) = {
        let descriptor = resources.render_pipeline(reference)?;
        let layout = descriptor.vertex_buffer();
        let position = layout
            .attributes()
            .iter()
            .find(|attribute| attribute.location() == 0)
            .copied();
        let secondary = layout
            .attributes()
            .iter()
            .find(|attribute| attribute.location() == 1)
            .copied();
        let tertiary = layout
            .attributes()
            .iter()
            .find(|attribute| attribute.location() == 2)
            .copied();
        (
            descriptor.target_format(),
            descriptor.topology(),
            descriptor.fragment(),
            descriptor.blend(),
            descriptor.raster(),
            descriptor.depth_state(),
            layout.stride(),
            position,
            secondary,
            tertiary,
        )
    };
    if !matches!(
        target,
        TextureFormat::Bgra8Unorm
            | TextureFormat::R8Unorm
            | TextureFormat::Rg8Unorm
            | TextureFormat::Rgba16Float
            | TextureFormat::Rgba32Float
    ) {
        return Err(IrSubmitError::Unsupported(
            UnsupportedIrFeature::PipelineTargetFormat,
        ));
    }
    let (blend, color_write_mask) = color_target_blend(ir::ColorTargetState::new(
        target,
        blend,
        ir::ColorWriteMask::ALL,
    )?);
    if topology != PrimitiveTopology::TriangleList {
        return Err(IrSubmitError::Unsupported(
            UnsupportedIrFeature::PrimitiveTopology,
        ));
    }
    let position = position.ok_or(IrSubmitError::Unsupported(
        UnsupportedIrFeature::VertexLayout,
    ))?;
    if !matches!(
        position.format(),
        VertexFormat::Float32x2 | VertexFormat::Float32x3 | VertexFormat::Float32x4
    ) {
        return Err(IrSubmitError::Unsupported(
            UnsupportedIrFeature::VertexLayout,
        ));
    }
    let secondary_valid = match fragment {
        FragmentProgram::Solid => true,
        FragmentProgram::VertexColor => matches!(
            secondary.map(VertexAttribute::format),
            Some(VertexFormat::Float32x3 | VertexFormat::Float32x4 | VertexFormat::Unorm8x4)
        ),
        FragmentProgram::Texture(_) => matches!(
            secondary.map(VertexAttribute::format),
            Some(VertexFormat::Float32x2)
        ),
        FragmentProgram::TextureVertexColor(_) => {
            matches!(
                secondary.map(VertexAttribute::format),
                Some(VertexFormat::Float32x3 | VertexFormat::Float32x4 | VertexFormat::Unorm8x4)
            ) && matches!(
                tertiary.map(VertexAttribute::format),
                Some(VertexFormat::Float32x2)
            )
        }
    };
    if !secondary_valid {
        return Err(IrSubmitError::Unsupported(
            UnsupportedIrFeature::VertexLayout,
        ));
    }
    Ok(PipelineInfo {
        state: IrPipelineState {
            depth_bias: raster.depth_bias().map(f32::to_bits),
            depth_clamp: false,
            polygon_mode: crate::ir::PolygonMode::Fill,
            logic_op: None,
            slot: reference.slot(),
            fragment: fragment_program(fragment),
            blend,
            color_write_mask,
            additional_color_blends: [None; 7],
            cull_mode: match raster.cull_mode() {
                ir::CullMode::None => IrCullMode::None,
                ir::CullMode::Front => IrCullMode::Front,
                ir::CullMode::Back => IrCullMode::Back,
            },
            front_face: match raster.front_face() {
                ir::FrontFace::Clockwise => IrFrontFace::Clockwise,
                ir::FrontFace::CounterClockwise => IrFrontFace::CounterClockwise,
            },
            depth: depth.map(|depth| IrDepthState {
                compare: match depth.compare() {
                    CompareFunction::Never => IrCompareFunction::Never,
                    CompareFunction::Less => IrCompareFunction::Less,
                    CompareFunction::Equal => IrCompareFunction::Equal,
                    CompareFunction::LessEqual => IrCompareFunction::LessEqual,
                    CompareFunction::Greater => IrCompareFunction::Greater,
                    CompareFunction::NotEqual => IrCompareFunction::NotEqual,
                    CompareFunction::GreaterEqual => IrCompareFunction::GreaterEqual,
                    CompareFunction::Always => IrCompareFunction::Always,
                },
                write_enabled: depth.write_enabled(),
            }),
        },
        stride,
        position,
        secondary,
        tertiary,
    })
}

fn texture_binding(
    resources: &ResourceTable,
    pipeline: PipelineInfo,
    texture: Option<TextureRef<'_>>,
    sampler: Option<SamplerRef<'_>>,
) -> Result<(Option<driver::IrTextureSpec>, Option<IrSamplerState>), IrSubmitError> {
    if !matches!(
        pipeline.state.fragment,
        IrFragmentProgram::TextureRgba
            | IrFragmentProgram::TextureRgbIgnoreAlpha
            | IrFragmentProgram::TextureAlphaMask
            | IrFragmentProgram::TextureVertexColorRgba
            | IrFragmentProgram::TextureVertexColorRgbIgnoreAlpha
            | IrFragmentProgram::TextureVertexColorAlphaMask
    ) {
        return Ok((None, None));
    }
    let texture = texture.ok_or(IrSubmitError::InvalidIr(ir::Error::TextureBindingNotSet))?;
    let sampler = sampler.ok_or(IrSubmitError::InvalidIr(ir::Error::TextureBindingNotSet))?;
    let descriptor = resources.texture(texture)?;
    if !descriptor.usage().contains(TextureUsage::SAMPLED) {
        return Err(IrSubmitError::InvalidIr(ir::Error::InvalidUsage));
    }
    if descriptor.format() == TextureFormat::R8Unorm
        && !matches!(
            pipeline.state.fragment,
            IrFragmentProgram::TextureAlphaMask | IrFragmentProgram::TextureVertexColorAlphaMask
        )
    {
        return Err(IrSubmitError::Unsupported(
            UnsupportedIrFeature::FragmentProgram,
        ));
    }
    let sampler_descriptor = resources.sampler(sampler)?;
    Ok((
        Some(texture_spec(texture, descriptor)?),
        Some(sampler_state(sampler_descriptor, sampler.slot())),
    ))
}

fn sampler_state(descriptor: SamplerDesc, slot: usize) -> IrSamplerState {
    IrSamplerState {
        slot,
        mip_filter: match descriptor.mip_filter() {
            FilterMode::Nearest => IrFilterMode::Nearest,
            FilterMode::Linear => IrFilterMode::Linear,
        },
        min_lod: descriptor.min_lod(),
        max_lod: descriptor.max_lod(),
        compare: descriptor.compare(),
        anisotropy: descriptor.anisotropy(),
        lod_bias: descriptor.lod_bias(),
        border_color: descriptor.border_color(),
        seamless_cube: descriptor.seamless_cube(),
        min_filter: match descriptor.min_filter() {
            FilterMode::Nearest => IrFilterMode::Nearest,
            FilterMode::Linear => IrFilterMode::Linear,
        },
        mag_filter: match descriptor.mag_filter() {
            FilterMode::Nearest => IrFilterMode::Nearest,
            FilterMode::Linear => IrFilterMode::Linear,
        },
        address_u: match descriptor.address_u() {
            AddressMode::ClampToEdge => IrAddressMode::ClampToEdge,
            AddressMode::Repeat => IrAddressMode::Repeat,
            AddressMode::MirrorRepeat => IrAddressMode::MirrorRepeat,
            AddressMode::ClampToBorder => IrAddressMode::ClampToBorder,
        },
        address_v: match descriptor.address_v() {
            AddressMode::ClampToEdge => IrAddressMode::ClampToEdge,
            AddressMode::Repeat => IrAddressMode::Repeat,
            AddressMode::MirrorRepeat => IrAddressMode::MirrorRepeat,
            AddressMode::ClampToBorder => IrAddressMode::ClampToBorder,
        },
    }
}

fn decode_vertices(
    resources: &ResourceTable,
    bytes: &[u8],
    buffer: BufferRef<'_>,
    vertex_offset: u64,
    first_vertex: u32,
    vertex_count: u32,
    pipeline: PipelineInfo,
) -> Result<Vec<IrVertex>, IrSubmitError> {
    let count = usize::try_from(vertex_count).map_err(|_| IrSubmitError::InvalidVertexData)?;
    let first = usize::try_from(first_vertex).map_err(|_| IrSubmitError::InvalidVertexData)?;
    if vertex_count == 0 || !vertex_count.is_multiple_of(3) {
        return Err(IrSubmitError::InvalidVertexData);
    }
    let mut vertices = Vec::new();
    vertices
        .try_reserve_exact(count)
        .map_err(|_| IrSubmitError::OutOfMemory)?;
    for relative in 0..count {
        let vertex_index = first
            .checked_add(relative)
            .ok_or(IrSubmitError::InvalidVertexData)?;
        vertices.push(decode_vertex(
            resources,
            bytes,
            buffer,
            vertex_offset,
            vertex_index,
            pipeline,
        )?);
    }
    if vertices.len() != count {
        return Err(IrSubmitError::InvalidVertexData);
    }
    Ok(vertices)
}

fn decode_vertex(
    resources: &ResourceTable,
    bytes: &[u8],
    buffer: BufferRef<'_>,
    vertex_offset: u64,
    vertex_index: usize,
    pipeline: PipelineInfo,
) -> Result<IrVertex, IrSubmitError> {
    let descriptor = resources.buffer(buffer)?;
    if !descriptor.usage().contains(BufferUsage::VERTEX) {
        return Err(IrSubmitError::InvalidIr(ir::Error::InvalidUsage));
    }
    let stride = usize::try_from(pipeline.stride).map_err(|_| IrSubmitError::InvalidVertexData)?;
    let start = usize::try_from(vertex_offset)
        .ok()
        .and_then(|offset| {
            vertex_index
                .checked_mul(stride)
                .and_then(|value| offset.checked_add(value))
        })
        .ok_or(IrSubmitError::InvalidVertexData)?;
    let end = start
        .checked_add(stride)
        .ok_or(IrSubmitError::InvalidVertexData)?;
    let record = bytes
        .get(start..end)
        .ok_or(IrSubmitError::InvalidVertexData)?;
    let position = decode_position(record, pipeline.position)?;
    let secondary = decode_secondary(record, pipeline.secondary, pipeline.state.fragment)?;
    let tertiary = decode_tertiary(
        record,
        pipeline.tertiary,
        pipeline.secondary,
        pipeline.state.fragment,
    )?;
    Ok(IrVertex {
        position,
        secondary,
        tertiary,
    })
}

fn decode_position(record: &[u8], attribute: VertexAttribute) -> Result<[f32; 4], IrSubmitError> {
    let offset =
        usize::try_from(attribute.offset()).map_err(|_| IrSubmitError::InvalidVertexData)?;
    let position = match attribute.format() {
        VertexFormat::Float32x2 => [
            read_f32(record, offset)?,
            read_f32(record, offset + 4)?,
            0.0,
            1.0,
        ],
        VertexFormat::Float32x3 => [
            read_f32(record, offset)?,
            read_f32(record, offset + 4)?,
            read_f32(record, offset + 8)?,
            1.0,
        ],
        VertexFormat::Float32x4 => [
            read_f32(record, offset)?,
            read_f32(record, offset + 4)?,
            read_f32(record, offset + 8)?,
            read_f32(record, offset + 12)?,
        ],
        _ => return Err(IrSubmitError::InvalidVertexData),
    };
    if !position.iter().all(|value| value.is_finite()) {
        return Err(IrSubmitError::InvalidVertexData);
    }
    Ok(position)
}

fn decode_secondary(
    record: &[u8],
    attribute: Option<VertexAttribute>,
    fragment: IrFragmentProgram,
) -> Result<[f32; 4], IrSubmitError> {
    let Some(attribute) = attribute else {
        return Ok([1.0; 4]);
    };
    let offset =
        usize::try_from(attribute.offset()).map_err(|_| IrSubmitError::InvalidVertexData)?;
    match fragment {
        IrFragmentProgram::Solid => Ok([1.0; 4]),
        IrFragmentProgram::VertexColor => {
            let color = match attribute.format() {
                VertexFormat::Float32x3 => [
                    read_f32(record, offset)?,
                    read_f32(record, offset + 4)?,
                    read_f32(record, offset + 8)?,
                    1.0,
                ],
                VertexFormat::Float32x4 => [
                    read_f32(record, offset)?,
                    read_f32(record, offset + 4)?,
                    read_f32(record, offset + 8)?,
                    read_f32(record, offset + 12)?,
                ],
                VertexFormat::Unorm8x4 => [
                    read_u8(record, offset)? as f32 / 255.0,
                    read_u8(record, offset + 1)? as f32 / 255.0,
                    read_u8(record, offset + 2)? as f32 / 255.0,
                    read_u8(record, offset + 3)? as f32 / 255.0,
                ],
                _ => return Err(IrSubmitError::InvalidVertexData),
            };
            if !color
                .iter()
                .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
            {
                return Err(IrSubmitError::InvalidVertexData);
            }
            Ok(color)
        }
        IrFragmentProgram::TextureRgba
        | IrFragmentProgram::TextureRgbIgnoreAlpha
        | IrFragmentProgram::TextureAlphaMask => {
            if attribute.format() != VertexFormat::Float32x2 {
                return Err(IrSubmitError::InvalidVertexData);
            }
            let uv = [read_f32(record, offset)?, read_f32(record, offset + 4)?];
            if !uv.iter().all(|value| value.is_finite()) {
                return Err(IrSubmitError::InvalidVertexData);
            }
            Ok([uv[0], uv[1], 0.0, 1.0])
        }
        IrFragmentProgram::TextureVertexColorRgba
        | IrFragmentProgram::TextureVertexColorRgbIgnoreAlpha
        | IrFragmentProgram::TextureVertexColorAlphaMask => {
            let color = match attribute.format() {
                VertexFormat::Float32x3 => [
                    read_f32(record, offset)?,
                    read_f32(record, offset + 4)?,
                    read_f32(record, offset + 8)?,
                    1.0,
                ],
                VertexFormat::Float32x4 => [
                    read_f32(record, offset)?,
                    read_f32(record, offset + 4)?,
                    read_f32(record, offset + 8)?,
                    read_f32(record, offset + 12)?,
                ],
                VertexFormat::Unorm8x4 => [
                    read_u8(record, offset)? as f32 / 255.0,
                    read_u8(record, offset + 1)? as f32 / 255.0,
                    read_u8(record, offset + 2)? as f32 / 255.0,
                    read_u8(record, offset + 3)? as f32 / 255.0,
                ],
                _ => return Err(IrSubmitError::InvalidVertexData),
            };
            if !color
                .iter()
                .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
            {
                return Err(IrSubmitError::InvalidVertexData);
            }
            Ok(color)
        }
    }
}

fn decode_tertiary(
    record: &[u8],
    attribute: Option<VertexAttribute>,
    texture_attribute: Option<VertexAttribute>,
    fragment: IrFragmentProgram,
) -> Result<[f32; 2], IrSubmitError> {
    let attribute = match fragment {
        IrFragmentProgram::TextureRgba
        | IrFragmentProgram::TextureRgbIgnoreAlpha
        | IrFragmentProgram::TextureAlphaMask => texture_attribute,
        IrFragmentProgram::TextureVertexColorRgba
        | IrFragmentProgram::TextureVertexColorRgbIgnoreAlpha
        | IrFragmentProgram::TextureVertexColorAlphaMask => attribute,
        IrFragmentProgram::Solid | IrFragmentProgram::VertexColor => None,
    };
    let Some(attribute) = attribute else {
        return Ok([0.0; 2]);
    };
    if attribute.format() != VertexFormat::Float32x2 {
        return Err(IrSubmitError::InvalidVertexData);
    }
    let offset =
        usize::try_from(attribute.offset()).map_err(|_| IrSubmitError::InvalidVertexData)?;
    let uv = [read_f32(record, offset)?, read_f32(record, offset + 4)?];
    if !uv.iter().all(|value| value.is_finite()) {
        return Err(IrSubmitError::InvalidVertexData);
    }
    Ok(uv)
}

fn read_f32(bytes: &[u8], offset: usize) -> Result<f32, IrSubmitError> {
    let end = offset
        .checked_add(4)
        .ok_or(IrSubmitError::InvalidVertexData)?;
    let array: [u8; 4] = bytes
        .get(offset..end)
        .ok_or(IrSubmitError::InvalidVertexData)?
        .try_into()
        .map_err(|_| IrSubmitError::InvalidVertexData)?;
    Ok(f32::from_le_bytes(array))
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, IrSubmitError> {
    let end = offset
        .checked_add(2)
        .ok_or(IrSubmitError::InvalidVertexData)?;
    let array: [u8; 2] = bytes
        .get(offset..end)
        .ok_or(IrSubmitError::InvalidVertexData)?
        .try_into()
        .map_err(|_| IrSubmitError::InvalidVertexData)?;
    Ok(u16::from_le_bytes(array))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, IrSubmitError> {
    let end = offset
        .checked_add(4)
        .ok_or(IrSubmitError::InvalidVertexData)?;
    let array: [u8; 4] = bytes
        .get(offset..end)
        .ok_or(IrSubmitError::InvalidVertexData)?
        .try_into()
        .map_err(|_| IrSubmitError::InvalidVertexData)?;
    Ok(u32::from_le_bytes(array))
}

fn read_u8(bytes: &[u8], offset: usize) -> Result<u8, IrSubmitError> {
    bytes
        .get(offset)
        .copied()
        .ok_or(IrSubmitError::InvalidVertexData)
}

fn convert_texture_upload<'data>(
    texture: driver::IrTextureSpec,
    write: TextureWrite<'data>,
    native_narrow: bool,
) -> Result<IrTextureUpload<'data>, IrSubmitError> {
    let destination = write.destination();
    if write.array_layer() >= texture.array_layers
        || write.mip_level() >= texture.mip_levels
        || !destination.is_within(ir::Extent2D::new(
            (texture.width >> write.mip_level()).max(1),
            (texture.height >> write.mip_level()).max(1),
        )?)
    {
        return Err(ir::Error::OutOfBounds.into());
    }
    let tight = usize::try_from(destination.width())
        .ok()
        .and_then(|width| {
            width.checked_mul(match texture.format {
                IrTextureFormat::R8 => 1,
                IrTextureFormat::Rg8 => 2,
                IrTextureFormat::Bgra8 | IrTextureFormat::Rgba8 => 4,
                IrTextureFormat::Depth32Float => 4,
                IrTextureFormat::Rgba16Float => 8,
                IrTextureFormat::Rgba32Float => 16,
            })
        })
        .ok_or(IrSubmitError::InvalidVertexData)?;
    let source_stride =
        usize::try_from(write.bytes_per_row()).map_err(|_| IrSubmitError::InvalidVertexData)?;
    let height =
        usize::try_from(destination.height()).map_err(|_| IrSubmitError::InvalidVertexData)?;
    let required = source_stride
        .checked_mul(
            height
                .checked_sub(1)
                .ok_or(IrSubmitError::InvalidVertexData)?,
        )
        .and_then(|value| value.checked_add(tight))
        .ok_or(IrSubmitError::InvalidVertexData)?;
    if write.data().len() < required || source_stride < tight {
        return Err(IrSubmitError::InvalidVertexData);
    }
    let storage_format = texture.format.storage_format(native_narrow);
    let output_len = usize::try_from(destination.width())
        .ok()
        .and_then(|width| width.checked_mul(height))
        .and_then(|pixels| pixels.checked_mul(storage_format.bytes_per_texel()))
        .ok_or(IrSubmitError::OutOfMemory)?;
    let pixels = if texture.format == storage_format && source_stride == tight {
        // The command payload outlives this plan and is copied into owned
        // transport packets before asynchronous submission can retain it.
        Cow::Borrowed(&write.data()[..output_len])
    } else {
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(output_len)
            .map_err(|_| IrSubmitError::OutOfMemory)?;
        for row in 0..height {
            let start = row
                .checked_mul(source_stride)
                .ok_or(IrSubmitError::InvalidVertexData)?;
            let source = write
                .data()
                .get(start..start + tight)
                .ok_or(IrSubmitError::InvalidVertexData)?;
            match texture.format {
                IrTextureFormat::Bgra8 => pixels.extend_from_slice(source),
                IrTextureFormat::Rgba8 => {
                    for pixel in source.chunks_exact(4) {
                        pixels.extend_from_slice(&[pixel[2], pixel[1], pixel[0], pixel[3]]);
                    }
                }
                IrTextureFormat::R8 if native_narrow => pixels.extend_from_slice(source),
                IrTextureFormat::Rg8 if native_narrow => pixels.extend_from_slice(source),
                IrTextureFormat::R8 => {
                    for value in source {
                        pixels.extend_from_slice(&[0, 0, *value, 255]);
                    }
                }
                IrTextureFormat::Rg8 => {
                    for pixel in source.chunks_exact(2) {
                        pixels.extend_from_slice(&[0, pixel[1], pixel[0], 255]);
                    }
                }
                IrTextureFormat::Depth32Float
                | IrTextureFormat::Rgba16Float
                | IrTextureFormat::Rgba32Float => pixels.extend_from_slice(source),
            }
        }
        Cow::Owned(pixels)
    };
    Ok(IrTextureUpload {
        mip_level: write.mip_level(),
        array_layer: write.array_layer(),
        texture,
        destination: IrRect {
            x: destination.x(),
            y: destination.y(),
            width: destination.width(),
            height: destination.height(),
        },
        pixels,
        storage_format,
    })
}

fn uniform_state(uniforms: DrawUniforms) -> IrUniforms {
    IrUniforms {
        transform: uniforms.transform().columns(),
        color: uniforms.color().components(),
    }
}

fn fragment_program(fragment: FragmentProgram) -> IrFragmentProgram {
    match fragment {
        FragmentProgram::Solid => IrFragmentProgram::Solid,
        FragmentProgram::VertexColor => IrFragmentProgram::VertexColor,
        FragmentProgram::Texture(TextureSampleMode::Rgba) => IrFragmentProgram::TextureRgba,
        FragmentProgram::Texture(TextureSampleMode::RgbIgnoreAlpha) => {
            IrFragmentProgram::TextureRgbIgnoreAlpha
        }
        FragmentProgram::Texture(TextureSampleMode::AlphaMask) => {
            IrFragmentProgram::TextureAlphaMask
        }
        FragmentProgram::TextureVertexColor(TextureSampleMode::Rgba) => {
            IrFragmentProgram::TextureVertexColorRgba
        }
        FragmentProgram::TextureVertexColor(TextureSampleMode::RgbIgnoreAlpha) => {
            IrFragmentProgram::TextureVertexColorRgbIgnoreAlpha
        }
        FragmentProgram::TextureVertexColor(TextureSampleMode::AlphaMask) => {
            IrFragmentProgram::TextureVertexColorAlphaMask
        }
    }
}

fn color_target_blend(target: ir::ColorTargetState) -> (driver::IrBlendState, u8) {
    let mut blend = blend_state(target.blend());
    let mut mask = target.write_mask().bits();
    if matches!(
        target.format(),
        TextureFormat::R8Unorm | TextureFormat::Rg8Unorm
    ) {
        // Missing destination alpha is one, for native narrow storage as well
        // as BGRA transport emulation. Do not write nonexistent channels.
        let factor = |factor| match factor {
            driver::IrBlendFactor::DestinationAlpha => driver::IrBlendFactor::One,
            driver::IrBlendFactor::OneMinusDestinationAlpha
            | driver::IrBlendFactor::SourceAlphaSaturated => driver::IrBlendFactor::Zero,
            other => other,
        };
        blend.color.source_factor = factor(blend.color.source_factor);
        blend.color.destination_factor = factor(blend.color.destination_factor);
        mask &= if target.format() == TextureFormat::R8Unorm {
            1
        } else {
            3
        };
    }
    (blend, mask)
}

fn blend_state(state: BlendState) -> IrBlendState {
    IrBlendState {
        color: blend_component(state.color()),
        alpha: blend_component(state.alpha()),
    }
}

fn blend_component(component: BlendComponent) -> IrBlendComponent {
    IrBlendComponent {
        source_factor: match component.source_factor() {
            BlendFactor::Zero => IrBlendFactor::Zero,
            BlendFactor::One => IrBlendFactor::One,
            BlendFactor::SourceAlpha => IrBlendFactor::SourceAlpha,
            BlendFactor::OneMinusSourceAlpha => IrBlendFactor::OneMinusSourceAlpha,
            BlendFactor::DestinationAlpha => IrBlendFactor::DestinationAlpha,
            BlendFactor::OneMinusDestinationAlpha => IrBlendFactor::OneMinusDestinationAlpha,
            BlendFactor::SourceColor => IrBlendFactor::SourceColor,
            BlendFactor::OneMinusSourceColor => IrBlendFactor::OneMinusSourceColor,
            BlendFactor::DestinationColor => IrBlendFactor::DestinationColor,
            BlendFactor::OneMinusDestinationColor => IrBlendFactor::OneMinusDestinationColor,
            BlendFactor::Constant => IrBlendFactor::Constant,
            BlendFactor::OneMinusConstant => IrBlendFactor::OneMinusConstant,
            BlendFactor::ConstantAlpha => IrBlendFactor::ConstantAlpha,
            BlendFactor::OneMinusConstantAlpha => IrBlendFactor::OneMinusConstantAlpha,
            BlendFactor::SourceAlphaSaturated => IrBlendFactor::SourceAlphaSaturated,
        },
        destination_factor: match component.destination_factor() {
            BlendFactor::Zero => IrBlendFactor::Zero,
            BlendFactor::One => IrBlendFactor::One,
            BlendFactor::SourceAlpha => IrBlendFactor::SourceAlpha,
            BlendFactor::OneMinusSourceAlpha => IrBlendFactor::OneMinusSourceAlpha,
            BlendFactor::DestinationAlpha => IrBlendFactor::DestinationAlpha,
            BlendFactor::OneMinusDestinationAlpha => IrBlendFactor::OneMinusDestinationAlpha,
            BlendFactor::SourceColor => IrBlendFactor::SourceColor,
            BlendFactor::OneMinusSourceColor => IrBlendFactor::OneMinusSourceColor,
            BlendFactor::DestinationColor => IrBlendFactor::DestinationColor,
            BlendFactor::OneMinusDestinationColor => IrBlendFactor::OneMinusDestinationColor,
            BlendFactor::Constant => IrBlendFactor::Constant,
            BlendFactor::OneMinusConstant => IrBlendFactor::OneMinusConstant,
            BlendFactor::ConstantAlpha => IrBlendFactor::ConstantAlpha,
            BlendFactor::OneMinusConstantAlpha => IrBlendFactor::OneMinusConstantAlpha,
            BlendFactor::SourceAlphaSaturated => IrBlendFactor::SourceAlphaSaturated,
        },
        operation: match component.operation() {
            BlendOp::Add => IrBlendOp::Add,
            BlendOp::Subtract => IrBlendOp::Subtract,
            BlendOp::ReverseSubtract => IrBlendOp::ReverseSubtract,
            BlendOp::Min => IrBlendOp::Min,
            BlendOp::Max => IrBlendOp::Max,
        },
    }
}

fn rect_within(rectangle: ir::PixelRect, area: IrRect) -> bool {
    rectangle.x() >= area.x
        && rectangle.y() >= area.y
        && rectangle
            .x()
            .checked_add(rectangle.width())
            .is_some_and(|right| right <= area.x + area.width)
        && rectangle
            .y()
            .checked_add(rectangle.height())
            .is_some_and(|bottom| bottom <= area.y + area.height)
}

fn ir_rect(rectangle: ir::PixelRect) -> IrRect {
    IrRect {
        x: rectangle.x(),
        y: rectangle.y(),
        width: rectangle.width(),
        height: rectangle.height(),
    }
}

fn texture_spec(
    texture: TextureRef<'_>,
    descriptor: TextureDesc,
) -> Result<driver::IrTextureSpec, IrSubmitError> {
    if descriptor.usage().contains(TextureUsage::STORAGE)
        && !descriptor.usage().contains(TextureUsage::SAMPLED)
        && !descriptor.usage().contains(TextureUsage::COPY_DST)
        && !descriptor.usage().contains(TextureUsage::RENDER_ATTACHMENT)
    {
        return Err(IrSubmitError::Unsupported(
            UnsupportedIrFeature::TargetUsage,
        ));
    }
    let extent = descriptor.extent();
    let usage = descriptor.usage();
    Ok(driver::IrTextureSpec {
        slot: texture.slot(),
        width: extent.width(),
        height: extent.height(),
        mip_levels: descriptor.mip_level_count(),
        array_layers: descriptor.array_layer_count(),
        cube: descriptor.cube_compatible(),
        sampled: usage.contains(TextureUsage::SAMPLED),
        render_attachment: usage.contains(TextureUsage::RENDER_ATTACHMENT),
        copy_destination: usage.contains(TextureUsage::COPY_DST),
        present: usage.contains(TextureUsage::PRESENT),
        format: match descriptor.format() {
            TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb => IrTextureFormat::Bgra8,
            TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => IrTextureFormat::Rgba8,
            TextureFormat::Nv12 => {
                return Err(IrSubmitError::Unsupported(
                    UnsupportedIrFeature::TextureSampling,
                ));
            }
            TextureFormat::R8Unorm => IrTextureFormat::R8,
            TextureFormat::Rg8Unorm => IrTextureFormat::Rg8,
            TextureFormat::Depth32Float => IrTextureFormat::Depth32Float,
            TextureFormat::Rgba16Float => IrTextureFormat::Rgba16Float,
            TextureFormat::Rgba32Float => IrTextureFormat::Rgba32Float,
        },
    })
}

fn materializable_texture(spec: driver::IrTextureSpec) -> bool {
    spec.sampled || spec.render_attachment || spec.copy_destination || spec.present
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "profile-submissions")]
    use super::submission_profile::Profile;
    use super::*;
    use crate::driver::{
        IrBlendComponent, IrBlendFactor, IrBlendOp, IrBlendState, IrCullMode, IrFragmentProgram,
        IrFrontFace,
    };

    struct TestPlanResources<'a> {
        table: &'a ResourceTable,
        shadows: &'a [BufferShadow],
    }

    #[test]
    fn mapped_images_are_drawn_to_or_sampled() {
        let copies = TextureUsage::COPY_SRC | TextureUsage::COPY_DST;
        assert!(mappable_image_usage(TextureUsage::SAMPLED));
        assert!(mappable_image_usage(TextureUsage::SAMPLED | copies));
        assert!(mappable_image_usage(
            TextureUsage::RENDER_ATTACHMENT | TextureUsage::PRESENT
        ));
        assert!(!mappable_image_usage(copies));
        assert!(!mappable_image_usage(
            TextureUsage::SAMPLED | TextureUsage::PRESENT
        ));
        assert!(!mappable_image_usage(
            TextureUsage::SAMPLED | TextureUsage::STORAGE
        ));
    }

    #[cfg(feature = "programmable")]
    #[test]
    fn varying_index_prefixes_reuse_blocks_without_reading_whole_ranges() {
        let table = ResourceTable::new();
        let bytes: Vec<u8> = (0..4096u32).flat_map(u32::to_le_bytes).collect();
        let buffer = table
            .define_buffer(ir::BufferDesc::new(bytes.len() as u64, BufferUsage::INDEX).unwrap())
            .unwrap();
        let shadows = [range_test_shadow(bytes)];
        let resources = TestPlanResources {
            table: &table,
            shadows: &shadows,
        };
        let pending = PendingBuffers::new();
        for words in [1025, 1033, 2049, 2057, 1027] {
            assert_eq!(
                programmable::cached_index_maximum(
                    &resources,
                    &pending,
                    buffer,
                    0..words * 4,
                    IndexFormat::Uint32,
                    0,
                    false
                )
                .unwrap(),
                words as u32 - 1
            );
        }
        let stats = *pending.index_scan_stats.borrow();
        assert_eq!(stats.index_words, 2071); // rescanning every prefix would consume 7191
        assert_eq!(stats.range_reads, 7);
        assert_eq!((stats.block_hits, stats.block_misses), (5, 2));
        assert!(matches!(
            programmable::cached_index_maximum(
                &resources,
                &pending,
                buffer,
                0..1027 * 4,
                IndexFormat::Uint32,
                -1,
                false
            ),
            Err(IrSubmitError::InvalidIr(ir::Error::OutOfBounds))
        ));
        assert_eq!(
            *pending.index_scan_stats.borrow(),
            stats,
            "exact hit and base validation must not read any bytes"
        );
    }

    #[cfg(feature = "programmable")]
    #[test]
    fn index_block_edges_never_read_outside_the_requested_indices() {
        let table = ResourceTable::new();
        let start = 17usize;
        let end = 3 * 1024 + 9;
        let mut words = vec![u32::MAX; 4 * 1024];
        words[start..end].fill(3);
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let buffer = table
            .define_buffer(ir::BufferDesc::new(bytes.len() as u64, BufferUsage::INDEX).unwrap())
            .unwrap();
        let shadows = [range_test_shadow(bytes)];
        let resources = TestPlanResources {
            table: &table,
            shadows: &shadows,
        };
        let pending = PendingBuffers::new();
        for last in [end, end - 4] {
            // The immediately preceding/following values overflow with base=1.
            assert_eq!(
                programmable::cached_index_maximum(
                    &resources,
                    &pending,
                    buffer,
                    start * 4..last * 4,
                    IndexFormat::Uint32,
                    1,
                    false
                )
                .unwrap(),
                4
            );
        }
        let stats = *pending.index_scan_stats.borrow();
        assert_eq!(stats.index_words, 4076);
        assert_eq!((stats.block_hits, stats.block_misses), (2, 2));
        assert!(matches!(
            programmable::cached_index_maximum(
                &resources,
                &pending,
                buffer,
                start * 4..(end + 1) * 4,
                IndexFormat::Uint32,
                1,
                false
            ),
            Err(IrSubmitError::InvalidIr(ir::Error::OutOfBounds))
        ));
        let before = *pending.index_scan_stats.borrow();
        assert!(matches!(
            programmable::cached_index_maximum(
                &resources,
                &pending,
                buffer,
                0..usize::MAX,
                IndexFormat::Uint32,
                0,
                false
            ),
            Err(IrSubmitError::InvalidVertexData)
        ));
        assert_eq!(
            programmable::cached_index_maximum(
                &resources,
                &pending,
                buffer,
                1..1,
                IndexFormat::Uint16,
                i32::MIN,
                false
            )
            .unwrap(),
            0
        );
        assert_eq!(
            *pending.index_scan_stats.borrow(),
            before,
            "empty/invalid ranges must not read blocks"
        );
    }

    #[cfg(feature = "programmable")]
    #[test]
    fn index_blocks_preserve_format_and_nonzero_byte_phase() {
        let table = ResourceTable::new();
        let mut bytes = vec![255; 3 + (2 * 1024 + 11) * 2 + 8];
        for item in bytes[3..3 + (2 * 1024 + 11) * 2].chunks_exact_mut(2) {
            item.copy_from_slice(&2u16.to_le_bytes());
        }
        let buffer = table
            .define_buffer(ir::BufferDesc::new(8192, BufferUsage::INDEX).unwrap())
            .unwrap();
        let shadows = [range_test_shadow(bytes)];
        let resources = TestPlanResources {
            table: &table,
            shadows: &shadows,
        };
        let pending = PendingBuffers::new();
        for count in [2 * 1024 + 7, 2 * 1024 + 11] {
            assert_eq!(
                programmable::cached_index_maximum(
                    &resources,
                    &pending,
                    buffer,
                    3..3 + count * 2,
                    IndexFormat::Uint16,
                    -1,
                    false
                )
                .unwrap(),
                1
            );
        }
        assert_eq!(pending.index_scan_stats.borrow().block_hits, 1);
        let bytes: Vec<_> = (0..2048)
            .flat_map(|_| 0x0001_0002u32.to_le_bytes())
            .collect();
        let shadows = [range_test_shadow(bytes)];
        let resources = TestPlanResources {
            table: &table,
            shadows: &shadows,
        };
        let pending = PendingBuffers::new();
        for (format, expected) in [(IndexFormat::Uint32, 65538), (IndexFormat::Uint16, 2)] {
            for end in [8192, 8188] {
                assert_eq!(
                    programmable::cached_index_maximum(
                        &resources,
                        &pending,
                        buffer,
                        0..end,
                        format,
                        0,
                        false
                    )
                    .unwrap(),
                    expected
                );
            }
        }
    }

    #[cfg(feature = "programmable")]
    #[test]
    fn pending_same_revision_writes_and_copies_invalidate_exact_and_block_proofs() {
        let table = ResourceTable::new();
        let usage = BufferUsage::INDEX | BufferUsage::COPY_SRC | BufferUsage::COPY_DST;
        let source = table
            .define_buffer(ir::BufferDesc::new(8192, usage).unwrap())
            .unwrap();
        let target = table
            .define_buffer(ir::BufferDesc::new(8192, usage).unwrap())
            .unwrap();
        let bytes = |value: u32| (0..2048).flat_map(|_| value.to_le_bytes()).collect();
        let shadows = [range_test_shadow(bytes(5)), range_test_shadow(bytes(1))];
        let resources = TestPlanResources {
            table: &table,
            shadows: &shadows,
        };
        let mut pending = PendingBuffers::new();
        let maximum = |pending: &PendingBuffers<'_>, count: usize| {
            programmable::cached_index_maximum(
                &resources,
                pending,
                target,
                0..count * 4,
                IndexFormat::Uint32,
                0,
                false,
            )
            .unwrap()
        };
        assert_eq!(maximum(&pending, 1025), 1);
        assert_eq!(maximum(&pending, 1026), 1);
        pending
            .write(&table, &shadows, target, 0, &[9, 0, 0, 0])
            .unwrap();
        let revision = pending.revision(&resources, target).unwrap();
        assert_eq!(maximum(&pending, 1025), 9);
        pending
            .write(&table, &shadows, target, 0, &[11, 0, 0, 0])
            .unwrap();
        assert_eq!(pending.revision(&resources, target).unwrap(), revision);
        assert_eq!(maximum(&pending, 1026), 11);
        pending
            .copy(&table, &shadows, (source, 0), (target, 0), 4096)
            .unwrap();
        assert_eq!(pending.revision(&resources, target).unwrap(), revision);
        assert_eq!(maximum(&pending, 1025), 5);
        assert_eq!(pending.index_scan_stats.borrow().block_misses, 4);
    }

    #[cfg(feature = "programmable")]
    #[test]
    fn index_cache_tracks_pending_writes_and_copies_even_at_the_same_revision() {
        let table = ResourceTable::new();
        let usage = BufferUsage::INDEX | BufferUsage::COPY_SRC | BufferUsage::COPY_DST;
        let source = table
            .define_buffer(ir::BufferDesc::new(16, usage).unwrap())
            .unwrap();
        let destination = table
            .define_buffer(ir::BufferDesc::new(16, usage).unwrap())
            .unwrap();
        let words = |values: &[u32]| values.iter().flat_map(|word| word.to_le_bytes()).collect();
        let shadows = [
            range_test_shadow(words(&[8, 7, 6, 5])),
            range_test_shadow(words(&[1, 2, 3, 4])),
        ];
        let resources = TestPlanResources {
            table: &table,
            shadows: &shadows,
        };
        let mut pending = PendingBuffers::new();
        let maximum = |pending: &PendingBuffers<'_>| {
            programmable::cached_index_maximum(
                &resources,
                pending,
                destination,
                0..16,
                IndexFormat::Uint32,
                0,
                false,
            )
            .unwrap()
        };
        assert_eq!(maximum(&pending), 4);
        assert_eq!(maximum(&pending), 4);
        pending
            .write(&table, &shadows, destination, 0, &[9, 0, 0, 0])
            .unwrap();
        let revision = pending.revision(&resources, destination).unwrap();
        assert_eq!(maximum(&pending), 9);
        pending
            .write(&table, &shadows, destination, 0, &[11, 0, 0, 0])
            .unwrap();
        assert_eq!(pending.revision(&resources, destination).unwrap(), revision);
        assert_eq!(maximum(&pending), 11);
        pending
            .write(&table, &shadows, destination, 0, &[2, 0, 0, 0])
            .unwrap();
        assert_eq!(maximum(&pending), 4);
        pending
            .copy(&table, &shadows, (source, 0), (destination, 0), 16)
            .unwrap();
        assert_eq!(pending.revision(&resources, destination).unwrap(), revision);
        assert_eq!(maximum(&pending), 8);
        pending
            .copy(&table, &shadows, (destination, 4), (destination, 0), 12)
            .unwrap();
        assert_eq!(maximum(&pending), 7);
        assert_eq!(shadows[destination.slot()].revision, 7);
        assert_eq!(
            shadows[destination.slot()].bytes.as_deref(),
            Some(words(&[1, 2, 3, 4]).as_slice())
        );
        let fresh_plan = PendingBuffers::new();
        assert_eq!(
            maximum(&fresh_plan),
            4,
            "another plan must not inherit pending bounds"
        );
    }

    #[cfg(feature = "programmable")]
    #[test]
    fn cached_index_ranges_formats_base_vertices_and_invalid_ranges_match_the_scan() {
        let table = ResourceTable::new();
        let buffer = table
            .define_buffer(ir::BufferDesc::new(16, BufferUsage::INDEX).unwrap())
            .unwrap();
        let mut shadows = [range_test_shadow(vec![
            1, 0, 2, 0, 7, 0, 3, 0, 255, 255, 255, 255,
        ])];
        let pending = PendingBuffers::new();
        {
            let resources = TestPlanResources {
                table: &table,
                shadows: &shadows,
            };
            let maximum = |range, format, base| {
                programmable::cached_index_maximum(
                    &resources, &pending, buffer, range, format, base, false,
                )
            };
            assert_eq!(maximum(0..4, IndexFormat::Uint16, 0).unwrap(), 2);
            assert_eq!(maximum(0..4, IndexFormat::Uint32, 0).unwrap(), 131073);
            assert_eq!(maximum(0..2, IndexFormat::Uint16, 0).unwrap(), 1);
            assert_eq!(maximum(2..6, IndexFormat::Uint16, 0).unwrap(), 7);
            assert_eq!(maximum(0..4, IndexFormat::Uint16, 5).unwrap(), 7);
            assert_eq!(maximum(0..4, IndexFormat::Uint16, -1).unwrap(), 1);
            for (range, format, base) in [
                (0..4, IndexFormat::Uint16, -2),
                (8..12, IndexFormat::Uint32, 1),
            ] {
                assert!(matches!(
                    maximum(range, format, base),
                    Err(IrSubmitError::InvalidIr(ir::Error::OutOfBounds))
                ));
            }
            assert_eq!(maximum(0..0, IndexFormat::Uint16, i32::MIN).unwrap(), 0);
            assert!(matches!(
                maximum(0..14, IndexFormat::Uint16, 0),
                Err(IrSubmitError::InvalidVertexData)
            ));
            assert!(matches!(
                maximum(
                    core::ops::Range { start: 4, end: 2 },
                    IndexFormat::Uint16,
                    0
                ),
                Err(IrSubmitError::InvalidVertexData)
            ));
        }
        // Accepted revision changes form a new key, and a hit never bypasses
        // the current shadow-length validation.
        shadows[0].revision += 1;
        shadows[0].bytes.as_mut().unwrap()[0] = 9;
        let resources = TestPlanResources {
            table: &table,
            shadows: &shadows,
        };
        assert_eq!(
            programmable::cached_index_maximum(
                &resources,
                &pending,
                buffer,
                0..4,
                IndexFormat::Uint16,
                0,
                false
            )
            .unwrap(),
            9
        );
        shadows[0].bytes.as_mut().unwrap().truncate(2);
        let resources = TestPlanResources {
            table: &table,
            shadows: &shadows,
        };
        assert!(matches!(
            programmable::cached_index_maximum(
                &resources,
                &pending,
                buffer,
                0..4,
                IndexFormat::Uint16,
                0,
                false
            ),
            Err(IrSubmitError::InvalidVertexData)
        ));
    }

    impl PlanResourceAccess for TestPlanResources<'_> {
        fn table(&self) -> &ResourceTable {
            self.table
        }

        fn buffer_shadows(&self) -> &[BufferShadow] {
            self.shadows
        }

        fn mapped_image(&self, _texture: TextureRef<'_>) -> Result<Rc<Image>, IrSubmitError> {
            Err(IrSubmitError::ImageNotMapped)
        }

        fn is_image_mapped(&self, _texture: TextureId) -> bool {
            false
        }

        fn supports_anisotropy_16(&self) -> bool {
            false
        }

        fn compiled_pipeline(
            &self,
            _id: ir::ProgrammableRenderPipelineId,
        ) -> Result<Rc<driver::IrProgrammablePipeline>, IrSubmitError> {
            Err(IrSubmitError::Unsupported(
                UnsupportedIrFeature::ProgrammableExecution,
            ))
        }

        fn decode_draw_vertices(
            &self,
            pending: &mut PendingBuffers<'_>,
            pass: &ActivePass<'_>,
            first_vertex: u32,
            vertex_count: u32,
        ) -> Result<DecodedDraw, IrSubmitError> {
            // This planning fixture models a persistent fetch without a GPU.
            // Production decoding and native packets have separate coverage.
            let (buffer, offset) = pass.vertex_buffer.ok_or(IrSubmitError::InvalidVertexData)?;
            let descriptor = self.table.buffer(buffer)?;
            let info = pipeline_info(
                self.table,
                pass.pipeline.ok_or(IrSubmitError::InvalidVertexData)?,
            )?;
            Ok(DecodedDraw {
                vertices: DecodedVertices::Persistent {
                    binding: IrVertexBufferBinding {
                        buffer: IrBufferSpec {
                            slot: buffer.slot(),
                            size: descriptor.size(),
                            revision: pending.revision(self, buffer)?,
                        },
                        offset: offset
                            .try_into()
                            .map_err(|_| IrSubmitError::InvalidVertexData)?,
                    },
                    first_vertex: first_vertex as usize,
                    vertex_count: vertex_count as usize,
                },
                pipeline: info.state,
                texture: None,
                sampler: None,
                uniforms: uniform_state(pass.uniforms.ok_or(IrSubmitError::InvalidVertexData)?),
                scissor: pass_scissor(pass),
            })
        }

        fn decode_indexed_draw_vertices(
            &self,
            _pending: &PendingBuffers<'_>,
            _pass: &ActivePass<'_>,
            _first_index: u32,
            _index_count: u32,
            _base_vertex: i32,
        ) -> Result<DecodedDraw, IrSubmitError> {
            Err(IrSubmitError::Unsupported(
                UnsupportedIrFeature::CommandSequence,
            ))
        }

        #[cfg(feature = "programmable")]
        fn decode_programmable_draw(
            &self,
            _pending: &PendingBuffers<'_>,
            _pass: &mut ActivePass<'_>,
            _parameters: programmable::DrawParameters,
        ) -> Result<IrDraw, IrSubmitError> {
            Err(IrSubmitError::Unsupported(
                UnsupportedIrFeature::ProgrammableExecution,
            ))
        }
    }

    #[test]
    fn cleanup_failure_after_a_destroy_prefix_blocks_retry_and_submission() {
        let destroyed = core::cell::Cell::new(0);
        let mut failed = false;
        let result = run_retirement(&mut failed, || {
            // The transport can execute DESTROY then fail its fence/response.
            destroyed.set(destroyed.get() + 1);
            Err(HandleError::SystemError(-1))
        });
        assert!(matches!(result, Err(IrSubmitError::Backend(_))));
        assert!(failed);
        assert_eq!(destroyed.get(), 1);
        assert!(matches!(
            ensure_submission_usable(failed),
            Err(IrSubmitError::SubmissionFailed)
        ));
        assert!(matches!(
            run_retirement(&mut failed, || {
                destroyed.set(destroyed.get() + 1);
                Ok(())
            }),
            Err(IrSubmitError::SubmissionFailed)
        ));
        assert_eq!(
            destroyed.get(),
            1,
            "an uncertain destroyed id must never be retired again"
        );
    }

    #[test]
    fn fast_path_preflight_rejects_poison_foreign_table_and_context_mismatch() {
        assert!(matches!(
            validate_ir_submission_state(Err(IrSubmitError::SubmissionFailed), true, 7, 7, 7),
            Err(IrSubmitError::SubmissionFailed)
        ));
        assert!(matches!(
            validate_ir_submission_state(Ok(()), false, 7, 7, 7),
            Err(IrSubmitError::ResourceTableMismatch)
        ));
        assert!(matches!(
            validate_ir_submission_state(Ok(()), true, 7, 8, 7),
            Err(IrSubmitError::ContextMismatch)
        ));
        assert!(matches!(
            validate_ir_submission_state(Ok(()), true, 7, 7, 8),
            Err(IrSubmitError::ContextMismatch)
        ));
        assert!(matches!(
            validate_ir_submission_state(Ok(()), true, 7, 7, 7),
            Ok(())
        ));
    }

    #[test]
    fn successful_retirement_preserves_a_usable_resource_cache() {
        let mut failed = false;
        run_retirement(&mut failed, || Ok(())).unwrap();
        ensure_submission_usable(failed).unwrap();
        run_retirement(&mut failed, || Ok(())).unwrap();
        assert!(!failed);
    }

    #[test]
    fn unchanged_texture_uploads_borrow_exact_payload_and_repack_padded_rows() {
        for format in [
            IrTextureFormat::Bgra8,
            IrTextureFormat::R8,
            IrTextureFormat::Rg8,
            IrTextureFormat::Depth32Float,
            IrTextureFormat::Rgba16Float,
            IrTextureFormat::Rgba32Float,
        ] {
            let spec = driver::IrTextureSpec {
                slot: 0,
                width: 3,
                height: 2,
                mip_levels: 1,
                array_layers: 1,
                cube: false,
                sampled: true,
                render_attachment: false,
                copy_destination: true,
                present: false,
                format,
            };
            let row_bytes = 3 * format.bytes_per_texel();
            // Trailing bytes must not become part of the physical payload.
            let source: Vec<u8> = (0..row_bytes * 2 + 7).map(|i| (i * 37) as u8).collect();
            let destination = ir::PixelRect::new(0, 0, 3, 2).unwrap();
            for native_narrow in [false, true] {
                if format.storage_format(native_narrow) != format {
                    continue;
                }
                let write = TextureWrite::new(destination, row_bytes as u32, &source).unwrap();
                let upload = convert_texture_upload(spec, write, native_narrow).unwrap();
                assert!(matches!(upload.pixels, Cow::Borrowed(_)));
                assert_eq!(upload.pixels.as_ptr(), source.as_ptr());
                assert_eq!(upload.pixels.as_ref(), &source[..row_bytes * 2]);

                let stride = row_bytes + 5;
                let mut padded = alloc::vec![0xa5; stride + row_bytes];
                padded[..row_bytes].copy_from_slice(&source[..row_bytes]);
                padded[stride..].copy_from_slice(&source[row_bytes..row_bytes * 2]);
                let write = TextureWrite::new(destination, stride as u32, &padded).unwrap();
                let upload = convert_texture_upload(spec, write, native_narrow).unwrap();
                assert!(matches!(upload.pixels, Cow::Owned(_)));
                assert_eq!(upload.pixels.as_ref(), &source[..row_bytes * 2]);

                let short =
                    TextureWrite::new(destination, row_bytes as u32, &source[..row_bytes * 2 - 1])
                        .unwrap();
                assert!(convert_texture_upload(spec, short, native_narrow).is_err());
            }
        }
    }

    #[test]
    fn rgba_texture_upload_owns_swizzled_pixels_for_tight_and_padded_rows() {
        let spec = driver::IrTextureSpec {
            slot: 0,
            width: 1,
            height: 2,
            mip_levels: 1,
            array_layers: 1,
            cube: false,
            sampled: true,
            render_attachment: false,
            copy_destination: true,
            present: false,
            format: IrTextureFormat::Rgba8,
        };
        for (stride, source) in [
            (4, &[1, 2, 3, 4, 5, 6, 7, 8][..]),
            (6, &[1, 2, 3, 4, 0xaa, 0xbb, 5, 6, 7, 8][..]),
        ] {
            let write =
                TextureWrite::new(ir::PixelRect::new(0, 0, 1, 2).unwrap(), stride, source).unwrap();
            let upload = convert_texture_upload(spec, write, true).unwrap();
            assert!(matches!(upload.pixels, Cow::Owned(_)));
            assert!(upload.storage_format == IrTextureFormat::Bgra8);
            assert_eq!(upload.pixels.as_ref(), &[3, 2, 1, 4, 7, 6, 5, 8]);
        }
    }

    #[test]
    fn narrow_upload_preserves_padded_rows_mip_layer_and_logical_channels() {
        for format in [IrTextureFormat::R8, IrTextureFormat::Rg8] {
            let bpp = format.bytes_per_texel();
            let spec = driver::IrTextureSpec {
                slot: 0,
                width: 16,
                height: 16,
                mip_levels: 2,
                array_layers: 2,
                cube: false,
                sampled: true,
                render_attachment: true,
                copy_destination: true,
                present: false,
                format,
            };
            let row_bytes = 3 * bpp;
            let stride = row_bytes + 5;
            let mut source = alloc::vec![0xa5; stride + row_bytes];
            let mut tight = Vec::new();
            for row in 0..2 {
                for byte in 0..row_bytes {
                    let value = (row * 41 + byte * 17 + 3) as u8;
                    source[row * stride + byte] = value;
                    tight.push(value);
                }
            }
            let write = TextureWrite::new(
                ir::PixelRect::new(2, 3, 3, 2).unwrap(),
                stride as u32,
                &source,
            )
            .unwrap()
            .with_mip_level(1)
            .with_array_layer(1);
            let native = convert_texture_upload(spec, write, true).unwrap();
            assert!(matches!(native.pixels, Cow::Owned(_)));
            assert!(native.storage_format == format);
            assert_eq!(native.pixels, tight);
            assert_eq!((native.mip_level, native.array_layer), (1, 1));
            assert_eq!((native.destination.x, native.destination.y), (2, 3));
            let emulated = convert_texture_upload(spec, write, false).unwrap();
            assert!(matches!(emulated.pixels, Cow::Owned(_)));
            assert!(emulated.storage_format == IrTextureFormat::Bgra8);
            for (pixel, logical) in emulated.pixels.chunks_exact(4).zip(tight.chunks_exact(bpp)) {
                assert_eq!(
                    pixel,
                    &[0, if bpp == 2 { logical[1] } else { 0 }, logical[0], 255]
                );
            }
            let invalid =
                TextureWrite::new(write.destination(), row_bytes as u32 - 1, &source).unwrap();
            assert!(convert_texture_upload(spec, invalid, true).is_err());
        }
    }

    #[test]
    fn color_only_persistent_vertices_ignore_unused_uv_without_proving_texture_reads() {
        let table = ResourceTable::new();
        let pipeline = table
            .define_render_pipeline(
                ir::RenderPipelineDesc::new(
                    TextureFormat::Bgra8Unorm,
                    PrimitiveTopology::TriangleList,
                    ir::VertexBufferLayout::new(
                        40,
                        vec![
                            VertexAttribute::new(0, VertexFormat::Float32x4, 0),
                            VertexAttribute::new(1, VertexFormat::Float32x4, 16),
                        ],
                    )
                    .unwrap(),
                    FragmentProgram::VertexColor,
                    BlendState::REPLACE,
                    ir::RasterState::new(ir::CullMode::None, ir::FrontFace::CounterClockwise),
                )
                .unwrap(),
            )
            .unwrap();
        let mut info = pipeline_info(&table, pipeline).unwrap();
        assert!(is_canonical_persistent_layout(info));
        let mut record = [0; 40];
        record[32..36].copy_from_slice(&f32::NAN.to_le_bytes());
        record[36..40].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(!validate_canonical_record(&record, false).unwrap());
        assert!(validate_canonical_record(&record, true).is_err());
        record[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(validate_canonical_record(&record, false).is_err());
        info.state.fragment = IrFragmentProgram::TextureVertexColorRgba;
        assert!(!is_canonical_persistent_layout(info));
        info.tertiary = Some(VertexAttribute::new(2, VertexFormat::Float32x2, 32));
        assert!(is_canonical_persistent_layout(info));
        info.stride = 32;
        assert!(!is_canonical_persistent_layout(info));

        let mut pending = PendingBuffers::new();
        pending.mark_canonical_validated(0, 7, false).unwrap();
        assert!(!pending.canonical_needs_validation(None, 0, 7, false));
        assert!(pending.canonical_needs_validation(None, 0, 7, true));
        pending.mark_canonical_validated(0, 7, true).unwrap();
        pending.mark_canonical_validated(0, 7, false).unwrap();
        assert!(!pending.canonical_needs_validation(None, 0, 7, true));
        pending.invalidate_canonical_validation(0);
        assert!(pending.canonical_needs_validation(None, 0, 7, false));
        assert!(pending.canonical_needs_validation(Some((7, false)), 0, 7, true));
        assert!(!pending.canonical_needs_validation(Some((7, true)), 0, 7, false));
        assert!(pending.canonical_needs_validation(Some((7, true)), 0, 8, false));
    }

    #[test]
    fn fixed_narrow_render_pipeline_lowers_implicit_alpha_and_channel_masks() {
        for (format, mask) in [
            (TextureFormat::R8Unorm, 1),
            (TextureFormat::Rg8Unorm, 3),
            (TextureFormat::Bgra8Unorm, 15),
        ] {
            let table = ResourceTable::new();
            let component = BlendComponent::new(
                BlendFactor::DestinationAlpha,
                BlendFactor::OneMinusDestinationAlpha,
                BlendOp::Add,
            );
            let pipeline = table
                .define_render_pipeline(
                    ir::RenderPipelineDesc::new(
                        format,
                        PrimitiveTopology::TriangleList,
                        ir::VertexBufferLayout::new(
                            8,
                            alloc::vec![VertexAttribute::new(0, VertexFormat::Float32x2, 0)],
                        )
                        .unwrap(),
                        FragmentProgram::Solid,
                        BlendState::new(component, component),
                        ir::RasterState::new(ir::CullMode::None, ir::FrontFace::CounterClockwise),
                    )
                    .unwrap(),
                )
                .unwrap();
            // Exercise the actual fixed pipeline lowering, beyond core IR validation.
            let lowered = pipeline_info(&table, pipeline).unwrap();
            assert_eq!(lowered.state.color_write_mask, mask);
            if format == TextureFormat::Bgra8Unorm {
                assert!(matches!(
                    lowered.state.blend.color.source_factor,
                    IrBlendFactor::DestinationAlpha
                ));
                assert!(matches!(
                    lowered.state.blend.color.destination_factor,
                    IrBlendFactor::OneMinusDestinationAlpha
                ));
            } else {
                assert!(matches!(
                    lowered.state.blend.color.source_factor,
                    IrBlendFactor::One
                ));
                assert!(matches!(
                    lowered.state.blend.color.destination_factor,
                    IrBlendFactor::Zero
                ));
            }
        }
    }

    #[test]
    fn independent_color_factors_survive_ir_bridge_in_both_components() {
        for (factor, native) in [
            (BlendFactor::SourceColor, IrBlendFactor::SourceColor),
            (
                BlendFactor::OneMinusSourceColor,
                IrBlendFactor::OneMinusSourceColor,
            ),
            (
                BlendFactor::DestinationColor,
                IrBlendFactor::DestinationColor,
            ),
            (
                BlendFactor::OneMinusDestinationColor,
                IrBlendFactor::OneMinusDestinationColor,
            ),
        ] {
            let component = BlendComponent::new(factor, factor, BlendOp::ReverseSubtract);
            let lowered = blend_state(BlendState::new(component, component));
            for value in [lowered.color, lowered.alpha] {
                assert_eq!(
                    core::mem::discriminant(&value.source_factor),
                    core::mem::discriminant(&native)
                );
                assert_eq!(
                    core::mem::discriminant(&value.destination_factor),
                    core::mem::discriminant(&native)
                );
                assert!(matches!(value.operation, IrBlendOp::ReverseSubtract));
            }
        }
    }

    #[test]
    fn full_buffer_flush_tracks_only_changed_bytes_and_merges_later_writes() {
        let previous = vec![3; 4096];
        let mut flushed = previous.clone();
        flushed[1025..1032].fill(9);
        let mut pending = PendingBuffers::new();
        let shadows = [BufferShadow {
            bytes: Some(previous.clone()),
            revision: 7,
            upload: None,
        }];
        pending
            .plan
            .write(&shadows, 0, 0, Cow::Borrowed(&flushed))
            .unwrap();
        assert_eq!(pending.plan.updates[0].upload.range, 1025..1032);
        pending
            .plan
            .write(&shadows, 0, 100, Cow::Borrowed(&[8, 3]))
            .unwrap();
        let update = &pending.plan.updates[0];
        assert_eq!(update.upload.range, 100..1032);
        assert_eq!(
            update.upload.intervals.as_ref().unwrap().ranges(),
            &[100..104, 1024..1032]
        );
        assert_eq!(update.upload.previous_revision, 7);
        assert_eq!(update.revision, 8);
        let mut bytes = vec![0; 4096];
        pending.plan.read_range(&shadows, 0, 0, &mut bytes);
        assert_eq!(&bytes[101..1025], &previous[101..1025]);
        assert_eq!(&bytes[1032..], &previous[1032..]);
    }

    #[test]
    fn shadow_growth_uploads_the_zero_filled_gap() {
        let mut pending = PendingBuffers::new();
        let shadows = [BufferShadow {
            bytes: Some(vec![1; 4]),
            revision: 7,
            upload: None,
        }];
        pending
            .plan
            .write(&shadows, 0, 8, Cow::Borrowed(&[0; 4]))
            .unwrap();
        assert_eq!(pending.plan.updates[0].upload.range, 4..12);
        let mut bytes = [0; 12];
        pending.plan.read_range(&shadows, 0, 0, &mut bytes);
        assert_eq!(bytes, [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
        let mut initial = PendingBuffers::new();
        initial
            .plan
            .write(&[BufferShadow::default()], 0, 8, Cow::Borrowed(&[0; 4]))
            .unwrap();
        assert_eq!(initial.plan.updates[0].upload.range, 0..12);
    }

    #[test]
    fn identical_shadow_writes_keep_the_uploaded_revision() {
        let mut pending = PendingBuffers::new();
        let previous = [1, 2, 3, 4];
        let shadows = [BufferShadow {
            bytes: Some(previous.to_vec()),
            revision: 9,
            upload: None,
        }];
        pending
            .plan
            .write(&shadows, 0, 1, Cow::Borrowed(&[2, 3]))
            .unwrap();
        pending
            .plan
            .write(&shadows, 0, 0, Cow::Borrowed(&previous))
            .unwrap();
        assert!(pending.plan.updates.is_empty());
    }

    #[test]
    fn ordered_shadow_writes_compare_against_the_pending_contents() {
        let mut pending = PendingBuffers::new();
        let previous = [1, 2, 3, 4];
        let shadows = [BufferShadow {
            bytes: Some(previous.to_vec()),
            revision: 9,
            upload: None,
        }];
        pending
            .plan
            .write(&shadows, 0, 1, Cow::Borrowed(&[8, 9]))
            .unwrap();
        let writes = pending.plan.writes.len();
        pending
            .plan
            .write(&shadows, 0, 1, Cow::Borrowed(&[8, 9]))
            .unwrap();
        assert_eq!(pending.plan.writes.len(), writes);
        pending
            .plan
            .write(&shadows, 0, 2, Cow::Borrowed(&[3, 7]))
            .unwrap();
        assert_eq!(pending.plan.updates.len(), 1);
        assert_eq!(pending.plan.updates[0].revision, 10);
        let mut bytes = [0; 4];
        pending.plan.read_range(&shadows, 0, 0, &mut bytes);
        assert_eq!(bytes, [1, 8, 3, 7]);
        assert_eq!(previous, [1, 2, 3, 4]);
    }

    #[test]
    fn a_zero_write_without_a_shadow_still_materializes_buffer_storage() {
        let mut pending = PendingBuffers::new();
        let shadows = [BufferShadow::default()];
        pending
            .plan
            .write(&shadows, 0, 4, Cow::Borrowed(&[0; 4]))
            .unwrap();
        assert_eq!(pending.plan.updates[0].revision, 1);
        let mut bytes = [1; 8];
        pending.plan.read_range(&shadows, 0, 0, &mut bytes);
        assert_eq!(bytes, [0; 8]);
        pending
            .plan
            .write(&shadows, 0, 0, Cow::Borrowed(&[0; 8]))
            .unwrap();
        assert_eq!(pending.plan.updates.len(), 1);
    }

    fn shadow_write(shadow: &BufferShadow, offset: usize, data: &[u8]) -> BufferOnlyPlan<'static> {
        let mut pending = PendingBuffers::new();
        pending
            .plan
            .write(
                core::slice::from_ref(shadow),
                0,
                offset,
                Cow::Owned(data.to_vec()),
            )
            .unwrap();
        pending.plan
    }

    fn range_test_shadow(bytes: Vec<u8>) -> BufferShadow {
        BufferShadow {
            bytes: Some(bytes),
            revision: 7,
            upload: Some(driver::IrBufferUpdate {
                previous_revision: 6,
                range: 0..4,
                intervals: None,
            }),
        }
    }

    #[test]
    fn buffer_only_acceptance_reuses_large_shadow_and_preserves_unwritten_bytes() {
        let mut shadows = [range_test_shadow(vec![3; 1024 * 1024])];
        let pointer = shadows[0].bytes.as_ref().unwrap().as_ptr();
        let mut plan = BufferOnlyPlan::default();
        plan.write(&shadows, 0, 513, Cow::Borrowed(&[9; 4]))
            .unwrap();
        assert_eq!(plan.writes.len(), 1);
        assert_eq!(plan.writes[0].bytes().len(), 4);
        assert!(matches!(plan.writes[0].data, Cow::Borrowed(_)));
        let prepared = plan.reserve(&mut shadows).unwrap();
        assert_eq!(&shadows[0].bytes.as_ref().unwrap()[513..517], &[3; 4]);
        assert_eq!(shadows[0].revision, 7);
        prepared.publish(&mut shadows, Ok(())).unwrap();
        let (bytes, upload) = shadows[0].for_draw(None).unwrap();
        assert_eq!(bytes.as_ptr(), pointer);
        assert!(bytes[..513].iter().all(|byte| *byte == 3));
        assert_eq!(&bytes[513..517], &[9; 4]);
        assert!(bytes[517..].iter().all(|byte| *byte == 3));
        assert_eq!(shadows[0].revision, 8);
        assert_eq!(upload.as_ref().unwrap().previous_revision, 6);
        assert_eq!(upload.as_ref().unwrap().range, 0..517);

        let mut identical = BufferOnlyPlan::default();
        identical
            .write(&shadows, 0, 513, Cow::Borrowed(&[9; 4]))
            .unwrap();
        assert!(identical.updates.is_empty());
        identical
            .reserve(&mut shadows)
            .unwrap()
            .publish(&mut shadows, Ok(()))
            .unwrap();
        assert_eq!(shadows[0].revision, 8);
        assert_eq!(shadows[0].upload.as_ref().unwrap().range, 0..517);
    }

    #[test]
    fn buffer_only_busy_and_rejection_preserve_accepted_state_after_reserving_growth() {
        for busy_result in [false, true] {
            let mut shadows = [range_test_shadow(vec![3; 16]), BufferShadow::default()];
            let mut plan = BufferOnlyPlan::default();
            plan.write(&shadows, 0, 4, Cow::Borrowed(&[9; 4])).unwrap();
            plan.write(&shadows, 0, 4096, Cow::Borrowed(&[8; 4]))
                .unwrap();
            plan.write(&shadows, 1, 8, Cow::Borrowed(&[7; 4])).unwrap();
            // The normalized read view can split and replace earlier ranges;
            // neither it nor an owned overlapping self-copy may publish on a
            // rejected checkpoint, including after shadow growth is reserved.
            plan.write(&shadows, 0, 2, Cow::Borrowed(&[6; 8])).unwrap();
            plan.copy(&shadows, 0, 0, 0, 6, 12).unwrap();
            let prepared = plan.reserve(&mut shadows).unwrap();
            assert!(shadows[0].bytes.as_ref().unwrap().capacity() >= 4100);
            assert_eq!(shadows[0].bytes.as_deref(), Some(&[3; 16][..]));
            assert!(shadows[1].bytes.is_none());
            let mut mode = SubmitMode::tracked();
            if let SubmitMode::Tracked { busy, .. } = &mut mode {
                *busy = busy_result;
            }
            let error = if busy_result {
                IrSubmitError::Backend(HandleError::OutOfResources)
            } else {
                IrSubmitError::InvalidVertexData
            };
            let result = mode.finish(prepared.publish(&mut shadows, Err(error)));
            if busy_result {
                assert!(matches!(result, Err(SubmitError::Busy)));
            } else {
                assert!(matches!(
                    result,
                    Err(SubmitError::Rejected(IrSubmitError::InvalidVertexData))
                ));
            }
            assert_eq!(shadows[0].bytes.as_deref(), Some(&[3; 16][..]));
            assert_eq!(shadows[0].revision, 7);
            assert_eq!(shadows[0].upload.as_ref().unwrap().previous_revision, 6);
            assert_eq!(shadows[0].upload.as_ref().unwrap().range, 0..4);
            assert!(shadows[1].bytes.is_none());
            assert_eq!(shadows[1].revision, 0);
            assert!(shadows[1].upload.is_none());
        }
    }

    #[test]
    fn buffer_only_reserve_failure_and_revision_overflow_do_not_publish() {
        let mut shadows = [range_test_shadow(vec![3; 16])];
        let mut plan = BufferOnlyPlan::default();
        plan.write(&shadows, 0, 0, Cow::Borrowed(&[9])).unwrap();
        plan.updates[0].length = usize::MAX; // deterministic capacity failure
        assert!(matches!(
            plan.reserve(&mut shadows),
            Err(IrSubmitError::OutOfMemory)
        ));
        assert_eq!(shadows[0].bytes.as_deref(), Some(&[3; 16][..]));
        assert_eq!(shadows[0].revision, 7);
        assert_eq!(shadows[0].upload.as_ref().unwrap().range, 0..4);
        shadows[0].revision = u64::MAX;
        let mut plan = BufferOnlyPlan::default();
        assert!(matches!(
            plan.write(&shadows, 0, 0, Cow::Borrowed(&[9])),
            Err(IrSubmitError::OutOfMemory)
        ));
        assert_eq!(shadows[0].bytes.as_deref(), Some(&[3; 16][..]));
    }

    #[test]
    fn buffer_only_copies_snapshot_overlap_and_observe_prior_writes() {
        let mut shadows = [
            range_test_shadow((0..16).collect()),
            BufferShadow::default(),
        ];
        let pointer = shadows[0].bytes.as_ref().unwrap().as_ptr();
        let mut plan = BufferOnlyPlan::default();
        plan.write(&shadows, 0, 4, Cow::Borrowed(&[90, 91, 92, 93]))
            .unwrap();
        plan.copy(&shadows, 0, 0, 0, 4, 12).unwrap();
        plan.copy(&shadows, 0, 8, 1, 0, 8).unwrap();
        plan.reserve(&mut shadows)
            .unwrap()
            .publish(&mut shadows, Ok(()))
            .unwrap();
        assert_eq!(
            shadows[0].bytes.as_deref(),
            Some(&[0, 1, 2, 3, 0, 1, 2, 3, 90, 91, 92, 93, 8, 9, 10, 11][..])
        );
        assert_eq!(
            shadows[1].bytes.as_deref(),
            Some(&[90, 91, 92, 93, 8, 9, 10, 11][..])
        );
        assert_eq!(shadows[0].bytes.as_ref().unwrap().as_ptr(), pointer);
        assert_eq!(shadows[0].revision, 8);
        assert_eq!(shadows[0].upload.as_ref().unwrap().range, 0..16);
    }

    #[test]
    fn buffer_only_copies_zero_uninitialized_source_bytes_and_growth_gaps() {
        let mut shadows = [range_test_shadow(vec![1, 2, 3, 4]), BufferShadow::default()];
        let mut plan = BufferOnlyPlan::default();
        plan.write(&shadows, 0, 8, Cow::Borrowed(&[8, 9, 10, 11]))
            .unwrap();
        plan.copy(&shadows, 0, 2, 1, 4, 16).unwrap();
        plan.reserve(&mut shadows)
            .unwrap()
            .publish(&mut shadows, Ok(()))
            .unwrap();
        assert_eq!(
            shadows[0].bytes.as_deref(),
            Some(&[1, 2, 3, 4, 0, 0, 0, 0, 8, 9, 10, 11][..])
        );
        assert_eq!(
            shadows[1].bytes.as_deref(),
            Some(&[0, 0, 0, 0, 3, 4, 0, 0, 0, 0, 8, 9, 10, 11, 0, 0, 0, 0, 0, 0][..])
        );
        assert_eq!(shadows[0].upload.as_ref().unwrap().range, 0..12);
        assert_eq!(shadows[1].upload.as_ref().unwrap().range, 0..20);

        let mut shadows = [BufferShadow::default(), range_test_shadow(vec![7; 8])];
        let mut plan = BufferOnlyPlan::default();
        plan.copy(&shadows, 0, 0, 1, 2, 4).unwrap();
        plan.reserve(&mut shadows)
            .unwrap()
            .publish(&mut shadows, Ok(()))
            .unwrap();
        assert_eq!(
            shadows[1].bytes.as_deref(),
            Some(&[7, 7, 0, 0, 0, 0, 7, 7][..])
        );
        assert!(shadows[0].bytes.is_none());
    }

    #[test]
    fn sparse_overlay_matches_an_independent_byte_model() {
        let mut shadows = [
            range_test_shadow(vec![3; 512]),
            range_test_shadow(vec![5; 1024]),
            BufferShadow::default(),
        ];
        let mut expected: Vec<Vec<u8>> = shadows
            .iter()
            .map(|shadow| shadow.bytes.clone().unwrap_or_default())
            .collect();
        let mut sparse = BufferOnlyPlan::default();
        let mut seed = 42_u64;
        for index in 0..96 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let slot = (seed as usize / 16) % 3;
            let start = (seed as usize / 64) % 1024;
            let size = 1 + (seed as usize / 1024) % 300;
            let data = if index % 3 == 0 {
                let source = (slot + 1) % 3;
                let mut data = vec![0; size];
                if start < expected[source].len() {
                    let count = size.min(expected[source].len() - start);
                    data[..count].copy_from_slice(&expected[source][start..start + count]);
                }
                sparse
                    .copy(&shadows, source, start, slot, start, size)
                    .unwrap();
                data
            } else {
                let data = vec![index as u8; size];
                sparse
                    .write(&shadows, slot, start, Cow::Owned(data.clone()))
                    .unwrap();
                data
            };
            let end = start + data.len();
            if expected[slot].len() < end {
                expected[slot].resize(end, 0);
            }
            expected[slot][start..end].copy_from_slice(&data);
            // Exercise the indexed planner and upload views before publication,
            // not just the chronological write replay at accepted publication.
            for (slot, expected) in expected.iter().enumerate() {
                let mut actual = vec![0; expected.len()];
                sparse.read_range(&shadows, slot, 0, &mut actual);
                assert_eq!(
                    &actual, expected,
                    "pending read, operation {index}, slot {slot}"
                );
                if !expected.is_empty() {
                    let mut overlays = Vec::new();
                    let source = sparse.source(&shadows[slot], slot, &mut overlays).unwrap();
                    source.copy_range(0..expected.len(), &mut actual).unwrap();
                    assert_eq!(&actual, expected, "upload, operation {index}, slot {slot}");
                }
            }
        }
        sparse
            .reserve(&mut shadows)
            .unwrap()
            .publish(&mut shadows, Ok(()))
            .unwrap();
        for (shadow, expected) in shadows.iter().zip(expected) {
            assert_eq!(shadow.bytes.as_deref(), Some(expected.as_slice()));
        }
    }

    #[test]
    fn successful_pending_writes_and_copies_invalidate_only_destination_validation_tags() {
        let table = ResourceTable::new();
        let usage = BufferUsage::COPY_DST | BufferUsage::COPY_SRC | BufferUsage::VERTEX;
        let first = table
            .define_buffer(ir::BufferDesc::new(80, usage).unwrap())
            .unwrap();
        let other = table
            .define_buffer(ir::BufferDesc::new(80, usage).unwrap())
            .unwrap();
        let shadows = [
            range_test_shadow(vec![3; 80]),
            range_test_shadow(vec![4; 80]),
        ];
        let resources = TestPlanResources {
            table: &table,
            shadows: &shadows,
        };
        let mut pending = PendingBuffers::new();
        pending.write(&table, &shadows, first, 0, &[7; 40]).unwrap();
        let revision = pending.revision(&resources, first).unwrap();
        assert_ne!(revision, shadows[first.slot()].revision);
        let other_revision = pending.revision(&resources, other).unwrap();
        pending
            .mark_canonical_validated(first.slot(), revision, true)
            .unwrap();
        pending
            .mark_canonical_validated(other.slot(), other_revision, true)
            .unwrap();
        assert!(
            pending
                .canonical_validations
                .contains(&(first.slot(), revision, true))
        );
        pending.write(&table, &shadows, first, 0, &[8; 40]).unwrap();
        assert_eq!(pending.revision(&resources, first).unwrap(), revision);
        assert!(
            !pending
                .canonical_validations
                .contains(&(first.slot(), revision, true))
        );
        assert!(
            pending
                .canonical_validations
                .contains(&(other.slot(), other_revision, true))
        );
        pending
            .mark_canonical_validated(first.slot(), revision, true)
            .unwrap();
        pending
            .copy(&table, &shadows, (other, 0), (first, 40), 40)
            .unwrap();
        assert_eq!(pending.revision(&resources, first).unwrap(), revision);
        assert!(
            !pending
                .canonical_validations
                .contains(&(first.slot(), revision, true))
        );
        assert!(
            pending
                .canonical_validations
                .contains(&(other.slot(), other_revision, true))
        );
        pending
            .mark_canonical_validated(first.slot(), revision, true)
            .unwrap();
        assert!(pending.write(&table, &shadows, first, 79, &[9; 4]).is_err());
        assert!(
            pending
                .copy(&table, &shadows, (other, 79), (first, 0), 4)
                .is_err()
        );
        assert!(
            pending
                .canonical_validations
                .contains(&(first.slot(), revision, true))
        );
        assert!(
            pending
                .canonical_validations
                .contains(&(other.slot(), other_revision, true))
        );
        assert_eq!(shadows[0].bytes.as_deref(), Some(&[3; 80][..]));
        assert_eq!(shadows[0].revision, 7);
    }

    #[test]
    fn indexed_pending_queries_skip_other_buffers_and_unrelated_writes_in_one_large_buffer() {
        let table = ResourceTable::new();
        let buffers = (0..14)
            .map(|_| {
                table
                    .define_buffer(
                        ir::BufferDesc::new(131072, BufferUsage::COPY_DST | BufferUsage::UNIFORM)
                            .unwrap(),
                    )
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let shadows = (0..14)
            .map(|_| range_test_shadow(vec![3; 131072]))
            .collect::<Vec<_>>();
        let resources = TestPlanResources {
            table: &table,
            shadows: &shadows,
        };
        let mut pending = PendingBuffers::new();
        // Nonascending slot order and descending starts in the same buffer.
        for slot in (0..14).rev() {
            pending
                .plan
                .write(&shadows, slot, 0, Cow::Borrowed(&[7; 4]))
                .unwrap();
        }
        for index in (1..8192).rev() {
            pending
                .plan
                .write(&shadows, 0, index * 16, Cow::Borrowed(&[9; 8]))
                .unwrap();
        }
        for update in &pending.plan.updates {
            update.ranges.visits.set(0);
        }
        let bytes = pending.range(&resources, buffers[0], 65535..65553).unwrap();
        assert_eq!(
            &*bytes,
            &[3, 9, 9, 9, 9, 9, 9, 9, 9, 3, 3, 3, 3, 3, 3, 3, 3, 9]
        );
        // One intersection determines that a merge is needed, then the read
        // applies exactly its two overlapping segments.
        assert_eq!(
            pending.plan.update_for_slot(0).unwrap().ranges.visits.get(),
            3
        );
        assert!(
            pending.plan.updates[1..]
                .iter()
                .all(|update| update.ranges.visits.get() == 0)
        );
        pending
            .plan
            .update_for_slot(0)
            .unwrap()
            .ranges
            .visits
            .set(0);
        let gap = pending.range(&resources, buffers[0], 65528..65536).unwrap();
        assert!(matches!(gap, Cow::Borrowed(_)));
        assert_eq!(&*gap, &[3; 8]);
        assert_eq!(
            pending.plan.update_for_slot(0).unwrap().ranges.visits.get(),
            0
        );
        let mut replacement = vec![3; 512];
        pending
            .plan
            .read_range(&shadows, 0, 65536, &mut replacement);
        pending
            .plan
            .update_for_slot(0)
            .unwrap()
            .ranges
            .visits
            .set(0);
        assert!(
            pending
                .plan
                .changed_range(&shadows, 0, 65536, &replacement)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            pending.plan.update_for_slot(0).unwrap().ranges.visits.get(),
            32
        );
        assert!(shadows.iter().all(|shadow| shadow.revision == 7));
    }

    #[test]
    fn normalized_overlays_keep_borrowed_payloads_growth_zeros_and_owned_self_copy_snapshots() {
        let mut shadows = [range_test_shadow(vec![3; 65532]), BufferShadow::default()];
        let first = [1; 20];
        let second = [2; 4];
        let mut plan = BufferOnlyPlan::default();
        plan.write(&shadows, 0, 65528, Cow::Borrowed(&first))
            .unwrap();
        plan.write(&shadows, 0, 65534, Cow::Borrowed(&second))
            .unwrap();
        plan.copy(&shadows, 0, 65530, 0, 65534, 12).unwrap();
        plan.write(&shadows, 0, 65560, Cow::Borrowed(&[0; 4]))
            .unwrap();
        // Growth with no payload still exposes its zero-filled range through
        // a sparse source even though the normalized index has no segment.
        plan.write(&shadows, 1, 65540, Cow::Borrowed(&[])).unwrap();
        assert!(matches!(plan.writes[0].data, Cow::Borrowed(_)));
        assert!(matches!(plan.writes[2].data, Cow::Owned(_)));
        let mut expected = vec![3; 65532];
        expected.resize(65548, 0);
        expected[65528..65548].copy_from_slice(&first);
        expected[65534..65538].copy_from_slice(&second);
        expected.copy_within(65530..65542, 65534);
        expected.resize(65564, 0);
        let mut actual = vec![0; 65564];
        plan.read_range(&shadows, 0, 0, &mut actual);
        assert_eq!(actual, expected);
        let mut overlays = Vec::new();
        let source = plan.source(&shadows[0], 0, &mut overlays).unwrap();
        assert!(matches!(&source, IrBufferSource::Sparse { overlays, .. }
            if overlays.iter().any(|overlay| overlay.bytes.as_ptr() == first.as_ptr())));
        source.copy_range(0..65536, &mut actual[..65536]).unwrap();
        source
            .copy_range(65536..65564, &mut actual[65536..])
            .unwrap();
        assert_eq!(actual, expected);
        let mut empty_overlays = Vec::new();
        let zero_source = plan.source(&shadows[1], 1, &mut empty_overlays).unwrap();
        assert_eq!(zero_source.len(), 65540);
        assert!(
            matches!(&zero_source, IrBufferSource::Sparse { overlays, .. } if overlays.is_empty())
        );
        let mut gap = [9; 8];
        zero_source.copy_range(65532..65540, &mut gap).unwrap();
        assert_eq!(gap, [0; 8]);
        plan.reserve(&mut shadows)
            .unwrap()
            .publish(&mut shadows, Ok(()))
            .unwrap();
        assert_eq!(shadows[0].bytes.as_deref(), Some(expected.as_slice()));
        assert!(
            shadows[1]
                .bytes
                .as_ref()
                .unwrap()
                .iter()
                .all(|byte| *byte == 0)
        );
    }

    #[test]
    fn mixed_render_tiny_write_keeps_the_64_mib_shadow_allocation() {
        const LENGTH: usize = 64 * 1024 * 1024;
        let mut shadows = [range_test_shadow(vec![3; LENGTH])];
        let pointer = shadows[0].bytes.as_ref().unwrap().as_ptr();
        let mut pending = PendingBuffers::new();
        pending
            .plan
            .write(&shadows, 0, LENGTH / 2, Cow::Borrowed(&[9; 4]))
            .unwrap();
        let plan = ExecutionPlan {
            has_content_preserving_pass: false,
            events: vec![ExecutionEvent::Pass(execution_pass(
                Vec::new(),
                vec![draw(0, 3, 0)],
            ))],
            buffer_updates: pending.plan,
            canonical_validations: Vec::new(),
        };
        #[cfg(feature = "profile-submissions")]
        {
            let mut profile = Profile::new(1, true);
            profile.record_plan(&plan, &shadows);
            assert_eq!(profile.shadow_clone_bytes, 0);
        }
        let ExecutionPlan {
            events,
            buffer_updates,
            ..
        } = plan;
        assert!(matches!(events.as_slice(), [ExecutionEvent::Pass(_)]));
        let prepared = buffer_updates.reserve(&mut shadows).unwrap();
        assert_eq!(shadows[0].bytes.as_ref().unwrap().as_ptr(), pointer);
        assert_eq!(shadows[0].revision, 7);
        assert_eq!(
            &shadows[0].bytes.as_ref().unwrap()[LENGTH / 2..LENGTH / 2 + 4],
            &[3; 4]
        );
        prepared.publish(&mut shadows, Ok(())).unwrap();
        assert_eq!(shadows[0].bytes.as_ref().unwrap().as_ptr(), pointer);
        assert_eq!(
            &shadows[0].bytes.as_ref().unwrap()[LENGTH / 2..LENGTH / 2 + 4],
            &[9; 4]
        );
        assert_eq!(shadows[0].revision, 8);
    }

    #[test]
    fn ordered_sparse_versions_keep_prior_bytes_and_trailing_uploads() {
        let mut shadows = [range_test_shadow(vec![3; 4096])];
        let mut pending = BufferOnlyPlan::default();
        let first_bytes = [7; 4];
        pending
            .write(&shadows, 0, 100, Cow::Borrowed(&first_bytes))
            .unwrap();
        let spec = IrBufferSpec {
            slot: 0,
            size: 4096,
            revision: 8,
        };
        let first = BufferVersion::capture(&mut pending, &shadows, spec).unwrap();
        assert_eq!(first.ranges.len(), 1);
        assert!(
            matches!(&first.ranges[0].1, Cow::Borrowed(bytes) if bytes.as_ptr() == first_bytes.as_ptr())
        );
        // Equal writes do not consume another physical revision.
        pending
            .write(&shadows, 0, 100, Cow::Borrowed(&first_bytes))
            .unwrap();
        assert_eq!(pending.updates[0].revision, 8);
        pending.copy(&shadows, 0, 100, 0, 102, 4).unwrap();
        assert_eq!(pending.updates[0].revision, 9);
        let second = BufferVersion::capture(
            &mut pending,
            &shadows,
            IrBufferSpec {
                revision: 9,
                ..spec
            },
        )
        .unwrap();
        pending
            .write(&shadows, 0, 100, Cow::Borrowed(&[9; 4]))
            .unwrap();
        assert_eq!(pending.updates[0].revision, 10);
        let prepared = pending.reserve(&mut shadows).unwrap();
        for (version, expected) in [(&first, [7, 7, 7, 7, 3, 3]), (&second, [7; 6])] {
            let mut overlays = Vec::new();
            let source = version.source(&shadows[0], &mut overlays).unwrap();
            let mut actual = [0; 6];
            source.copy_range(100..106, &mut actual).unwrap();
            assert_eq!(
                actual, expected,
                "later writes cannot change an earlier upload"
            );
        }
        let events = vec![
            ExecutionEvent::Buffer(first),
            ExecutionEvent::Buffer(second),
        ];
        prepared.publish(&mut shadows, Ok(())).unwrap();
        clear_prepared_uploads(&events, &mut shadows);
        assert_eq!(shadows[0].revision, 10);
        assert_eq!(
            &shadows[0].bytes.as_ref().unwrap()[100..106],
            &[9, 9, 9, 9, 7, 7]
        );
        assert!(
            shadows[0].upload.is_some(),
            "undrawn trailing writes still need upload"
        );
        let mut final_pending = BufferOnlyPlan::default();
        let final_version = BufferVersion::capture(
            &mut final_pending,
            &shadows,
            IrBufferSpec {
                revision: 10,
                ..spec
            },
        )
        .unwrap();
        clear_prepared_uploads(&[ExecutionEvent::Buffer(final_version)], &mut shadows);
        assert!(shadows[0].upload.is_none());
    }

    #[test]
    fn rejected_versioned_updates_keep_accepted_shadow_and_zero_growth_snapshot() {
        let mut shadows = [range_test_shadow(vec![3; 4])];
        let mut pending = BufferOnlyPlan::default();
        pending.write(&shadows, 0, 12, Cow::Borrowed(&[])).unwrap();
        let version = BufferVersion::capture(
            &mut pending,
            &shadows,
            IrBufferSpec {
                slot: 0,
                size: 16,
                revision: 8,
            },
        )
        .unwrap();
        let mut overlays = Vec::new();
        let source = version.source(&shadows[0], &mut overlays).unwrap();
        assert_eq!(source.len(), 12);
        let mut bytes = [9; 12];
        source.copy_range(0..12, &mut bytes).unwrap();
        assert_eq!(bytes, [3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0]);
        let prepared = pending.reserve(&mut shadows).unwrap();
        assert!(
            prepared
                .publish(&mut shadows, Err(IrSubmitError::OutOfMemory))
                .is_err()
        );
        assert_eq!(shadows[0].revision, 7);
        assert_eq!(shadows[0].bytes.as_deref(), Some(&[3; 4][..]));
        assert_eq!(shadows[0].upload.as_ref().unwrap().previous_revision, 6);
        assert_eq!(shadows[0].upload.as_ref().unwrap().range, 0..4);
    }

    #[test]
    fn render_write_copy_render_plans_physical_versions_in_command_order() {
        let table = ResourceTable::new();
        let buffer = table
            .define_buffer(
                ir::BufferDesc::new(
                    120,
                    BufferUsage::VERTEX | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
                )
                .unwrap(),
            )
            .unwrap();
        let source = table
            .define_buffer(
                ir::BufferDesc::new(4, BufferUsage::COPY_SRC | BufferUsage::COPY_DST).unwrap(),
            )
            .unwrap();
        let target = table
            .define_texture(
                TextureDesc::new(
                    TextureFormat::Bgra8Unorm,
                    ir::Extent2D::new(8, 8).unwrap(),
                    TextureUsage::RENDER_ATTACHMENT,
                )
                .unwrap(),
            )
            .unwrap();
        let pipeline = table
            .define_render_pipeline(
                ir::RenderPipelineDesc::new(
                    TextureFormat::Bgra8Unorm,
                    PrimitiveTopology::TriangleList,
                    ir::VertexBufferLayout::new(
                        40,
                        vec![
                            VertexAttribute::new(0, VertexFormat::Float32x4, 0),
                            VertexAttribute::new(1, VertexFormat::Float32x4, 16),
                            VertexAttribute::new(2, VertexFormat::Float32x2, 32),
                        ],
                    )
                    .unwrap(),
                    FragmentProgram::VertexColor,
                    ir::BlendState::REPLACE,
                    ir::RasterState::new(ir::CullMode::None, ir::FrontFace::CounterClockwise),
                )
                .unwrap(),
            )
            .unwrap();
        let mut shadows = [
            range_test_shadow(vec![3; 120]),
            range_test_shadow(vec![3; 4]),
        ];
        let mut encoder = ir::CommandEncoder::new(&table);
        let initial = [7; 120];
        encoder.write_buffer(buffer, 0, &initial).unwrap();
        for pass_index in 0..3 {
            if pass_index == 1 {
                encoder.write_buffer(buffer, 0, &[9; 4]).unwrap();
                encoder.write_buffer(source, 0, &[9; 4]).unwrap();
                encoder
                    .copy_buffer_to_buffer(source, 0, buffer, 4, 4)
                    .unwrap();
            }
            let mut pass = encoder
                .begin_render_pass(
                    ir::RenderPassDesc::new(
                        &table,
                        target,
                        ir::PixelRect::new(0, 0, 8, 8).unwrap(),
                        LoadOp::Clear(ir::Color::rgba(0., 0., 0., 1.).unwrap()),
                        ir::StoreOp::Store,
                    )
                    .unwrap(),
                )
                .unwrap();
            pass.set_pipeline(pipeline).unwrap();
            pass.set_vertex_buffer(buffer, 0).unwrap();
            pass.set_uniforms(DrawUniforms::new(
                ir::Transform::identity(),
                ir::Color::rgba(1., 1., 1., 1.).unwrap(),
            ))
            .unwrap();
            pass.draw(3, 0).unwrap();
            pass.end().unwrap();
        }
        let commands = encoder.finish().unwrap();
        let planning = TestPlanResources {
            table: &table,
            shadows: &shadows,
        };
        let plan = ExecutionPlan::from_commands(&planning, &commands, false).unwrap();
        plan.validate_transport_chunks().unwrap();
        assert!(matches!(
            plan.events.as_slice(),
            [
                ExecutionEvent::Buffer(_),
                ExecutionEvent::Pass(_),
                ExecutionEvent::Buffer(_),
                ExecutionEvent::Pass(_),
                ExecutionEvent::Pass(_)
            ]
        ));
        let mut revisions = Vec::new();
        for event in &plan.events {
            if let ExecutionEvent::Buffer(version) = event {
                revisions.push(version.spec.revision);
                let mut overlays = Vec::new();
                let source = version.source(&shadows[0], &mut overlays).unwrap();
                let mut bytes = [0; 8];
                source.copy_range(0..8, &mut bytes).unwrap();
                assert_eq!(
                    bytes,
                    if version.spec.revision == 8 {
                        [7; 8]
                    } else {
                        [9; 8]
                    }
                );
            }
            if let ExecutionEvent::Pass(pass) = event {
                assert_eq!(
                    pass.submission.draws[0]
                        .vertex_buffer
                        .unwrap()
                        .buffer
                        .revision,
                    *revisions.last().unwrap()
                );
            }
        }
        assert_eq!(revisions, [8, 9]);
        let ExecutionPlan {
            events,
            buffer_updates,
            ..
        } = plan;
        buffer_updates
            .reserve(&mut shadows)
            .unwrap()
            .publish(&mut shadows, Ok(()))
            .unwrap();
        clear_prepared_uploads(&events, &mut shadows);
        assert_eq!(shadows[0].revision, 9);
        assert!(shadows[0].upload.is_none());
    }

    #[test]
    fn owned_command_buffer_mixed_write_and_render_uses_the_sparse_plan() {
        let table = ResourceTable::new();
        let buffer_ref = table
            .define_buffer(ir::BufferDesc::new(1024 * 1024, BufferUsage::COPY_DST).unwrap())
            .unwrap();
        let buffer_slot = buffer_ref.slot();
        let buffer = buffer_ref.id();
        let target = table
            .define_texture(
                TextureDesc::new(
                    TextureFormat::Rgba8Unorm,
                    ir::Extent2D::new(8, 8).unwrap(),
                    TextureUsage::RENDER_ATTACHMENT,
                )
                .unwrap(),
            )
            .unwrap()
            .id();
        let mut shadows: Vec<_> = (0..=buffer_slot).map(|_| BufferShadow::default()).collect();
        shadows[buffer_slot] = range_test_shadow(vec![3; 1024 * 1024]);
        let pointer = shadows[buffer_slot].bytes.as_ref().unwrap().as_ptr();

        let recording = ir::OwnedCommandBuffer::new(vec![
            ir::OwnedCommand::WriteBuffer {
                buffer,
                offset: 4096,
                data: vec![9; 4],
            },
            ir::OwnedCommand::BeginRenderPass(ir::OwnedRenderPassDesc {
                target,
                area: ir::PixelRect::new(0, 0, 8, 8).unwrap(),
                load: LoadOp::Clear(ir::Color::rgba(0.0, 0.0, 0.0, 1.0).unwrap()),
                store: ir::StoreOp::Store,
                depth: None,
            }),
            ir::OwnedCommand::EndRenderPass,
        ]);
        let commands = recording.record(&table).unwrap();
        let planning = TestPlanResources {
            table: &table,
            shadows: &shadows,
        };
        let plan = ExecutionPlan::from_commands(&planning, &commands, false)
            .expect("lower owned mixed stream");
        assert_eq!(plan.buffer_updates.updates.len(), 1);
        assert_eq!(plan.buffer_updates.writes.len(), 1);
        assert!(matches!(plan.events.as_slice(), [ExecutionEvent::Pass(_)]));

        let prepared = plan
            .buffer_updates
            .reserve(&mut shadows)
            .expect("reserve overlay");
        assert_eq!(
            shadows[buffer_slot].bytes.as_ref().unwrap().as_ptr(),
            pointer
        );
        assert_eq!(
            &shadows[buffer_slot].bytes.as_ref().unwrap()[4096..4100],
            &[3; 4]
        );
        prepared.publish(&mut shadows, Ok(())).unwrap();
        assert_eq!(
            shadows[buffer_slot].bytes.as_ref().unwrap().as_ptr(),
            pointer
        );
        assert_eq!(
            &shadows[buffer_slot].bytes.as_ref().unwrap()[4096..4100],
            &[9; 4]
        );
    }

    #[test]
    fn mixed_render_disjoint_writes_keep_both_sparse_ranges() {
        const LENGTH: usize = 64 * 1024 * 1024;
        let mut shadows = [range_test_shadow(vec![3; LENGTH])];
        let mut pending = PendingBuffers::new();
        pending
            .plan
            .write(&shadows, 0, 4, Cow::Borrowed(&[9; 4]))
            .unwrap();
        pending
            .plan
            .write(&shadows, 0, LENGTH - 8, Cow::Borrowed(&[7; 4]))
            .unwrap();
        let prepared = pending.plan.reserve(&mut shadows).unwrap();
        let update = prepared.update_for_slot(0).unwrap();
        assert_eq!(update.upload.range, 4..LENGTH - 4);
        assert_eq!(
            update.upload.intervals.as_ref().unwrap().ranges(),
            &[4..8, LENGTH - 8..LENGTH - 4]
        );
        let mut overlays = Vec::new();
        let source = prepared.source(&shadows[0], 0, &mut overlays).unwrap();
        let mut gap = [0x55; 8];
        source.copy_range(0..8, &mut gap).unwrap();
        assert_eq!(gap, [3, 3, 3, 3, 9, 9, 9, 9]);
        let mut tail = [0x55; 8];
        source.copy_range(LENGTH - 8..LENGTH, &mut tail).unwrap();
        assert_eq!(tail, [7, 7, 7, 7, 3, 3, 3, 3]);
    }

    #[test]
    fn mixed_render_rejection_preserves_shadow_bytes_revision_and_delta() {
        let mut shadows = [range_test_shadow(vec![3; 64])];
        let pointer = shadows[0].bytes.as_ref().unwrap().as_ptr();
        let mut pending = PendingBuffers::new();
        pending
            .plan
            .write(&shadows, 0, 20, Cow::Borrowed(&[7; 4]))
            .unwrap();
        let prepared = pending.plan.reserve(&mut shadows).unwrap();
        assert!(
            prepared
                .publish(
                    &mut shadows,
                    Err(IrSubmitError::Backend(HandleError::OutOfResources))
                )
                .is_err()
        );
        assert_eq!(shadows[0].bytes.as_ref().unwrap().as_ptr(), pointer);
        assert_eq!(&shadows[0].bytes.as_ref().unwrap()[20..24], &[3; 4]);
        assert_eq!(shadows[0].revision, 7);
        assert_eq!(shadows[0].upload.as_ref().unwrap().range, 0..4);
    }

    #[test]
    fn sparse_source_full_repair_merges_base_gap_and_overlay() {
        let shadow = BufferShadow {
            bytes: Some(vec![1, 2, 3, 4, 5, 6, 7, 8]),
            revision: 4,
            upload: None,
        };
        let mut plan = BufferOnlyPlan::default();
        plan.write(core::slice::from_ref(&shadow), 0, 2, Cow::Borrowed(&[9, 8]))
            .unwrap();
        plan.write(
            core::slice::from_ref(&shadow),
            0,
            12,
            Cow::Borrowed(&[7, 6]),
        )
        .unwrap();
        let mut overlays = Vec::new();
        let source = plan.source(&shadow, 0, &mut overlays).unwrap();
        let mut repaired = vec![0; source.len()];
        source.copy_range(0..source.len(), &mut repaired).unwrap();
        assert_eq!(repaired, [1, 2, 9, 8, 5, 6, 7, 8, 0, 0, 0, 0, 7, 6]);
    }

    #[test]
    fn sparse_source_uses_the_requested_nonzero_slot() {
        let shadows = [BufferShadow::default(), range_test_shadow(vec![1; 4])];
        let mut plan = BufferOnlyPlan::default();
        plan.write(&shadows, 1, 8, Cow::Borrowed(&[9; 4])).unwrap();
        let mut overlays = Vec::new();
        let source = plan.source(&shadows[1], 1, &mut overlays).unwrap();
        assert_eq!(source.len(), 12);
        let mut bytes = [0; 12];
        source.copy_range(0..12, &mut bytes).unwrap();
        assert_eq!(bytes, [1, 1, 1, 1, 0, 0, 0, 0, 9, 9, 9, 9]);
    }

    #[cfg(feature = "backend-abi")]
    #[test]
    fn buffer_only_abi_commands_validate_and_publish_without_shadow_clones() {
        let table = ResourceTable::new();
        table.enable_abi_commands();
        let usage = BufferUsage::COPY_SRC | BufferUsage::COPY_DST;
        let source = table
            .define_buffer(ir::BufferDesc::new(64, usage).unwrap())
            .unwrap();
        let destination = table
            .define_buffer(ir::BufferDesc::new(64, usage).unwrap())
            .unwrap();
        let mut shadows: Vec<_> = (0..=destination.slot())
            .map(|_| BufferShadow::default())
            .collect();
        shadows[source.slot()] = range_test_shadow(vec![3; 64]);
        let mut encoder = ir::CommandEncoder::new(&table);
        encoder.write_buffer(source, 4, &[9; 4]).unwrap();
        encoder
            .copy_buffer_to_buffer(source, 0, destination, 8, 12)
            .unwrap();
        let commands = encoder.finish().unwrap();
        let batch = commands.abi_batch().unwrap();
        let mut truncated = batch;
        truncated.words.len -= 1;
        // SAFETY: shortening the live word span retains valid backing storage.
        let malformed = unsafe { CommandBuffer::from_abi(&table, batch.table, truncated) }.unwrap();
        assert!(BufferOnlyPlan::from_commands(&table, &shadows, &malformed).is_err());
        assert_eq!(shadows[source.slot()].revision, 7);
        assert!(shadows[destination.slot()].bytes.is_none());
        // SAFETY: commands and all borrowed upload bytes outlive the imported view.
        let imported = unsafe { CommandBuffer::from_abi(&table, batch.table, batch) }.unwrap();
        let plan = BufferOnlyPlan::from_commands(&table, &shadows, &imported)
            .unwrap()
            .unwrap();
        assert_eq!(plan.updates.len(), 2);
        let pointer = shadows[source.slot()].bytes.as_ref().unwrap().as_ptr();
        plan.reserve(&mut shadows)
            .unwrap()
            .publish(&mut shadows, Ok(()))
            .unwrap();
        assert_eq!(
            shadows[source.slot()].bytes.as_ref().unwrap().as_ptr(),
            pointer
        );
        assert_eq!(
            shadows[destination.slot()].bytes.as_deref(),
            Some(&[0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 9, 9, 9, 9, 3, 3, 3, 3][..])
        );
        assert!(BufferOnlyPlan::write_start(&table, destination, 63, 4).is_err());
        assert!(BufferOnlyPlan::write_start(&table, destination, u64::MAX, 4).is_err());

        let mut encoder = ir::CommandEncoder::new(&table);
        encoder.write_buffer(source, 0, &[1; 4]).unwrap();
        encoder
            .resource_barrier(ir::ResourceBarrier::Buffer {
                buffer: source,
                before: ir::BufferAccess::CopyDestination,
                after: ir::BufferAccess::CopySource,
            })
            .unwrap();
        let mixed = encoder.finish().unwrap();
        assert!(
            BufferOnlyPlan::from_commands(&table, &shadows, &mixed)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn draw_only_preparation_retains_disjoint_updates_from_older_streams() {
        const LENGTH: usize = 128 * 1024 * 1024;
        let mut shadows = [range_test_shadow(vec![3; LENGTH])];
        shadows[0].upload = None; // physical storage already contains revision 7
        let pointer = shadows[0].bytes.as_ref().unwrap().as_ptr();
        for (start, value) in [(4, 9), (LENGTH - 8, 7)] {
            let mut update = BufferOnlyPlan::default();
            update
                .write(&shadows, 0, start, Cow::Owned(vec![value; 4]))
                .unwrap();
            update
                .reserve(&mut shadows)
                .unwrap()
                .publish(&mut shadows, Ok(()))
                .unwrap();
        }
        // Production draw preparation has no writes in this stream. It must
        // use the cumulative physical base, rather than choose a full repair.
        let drawing = BufferOnlyPlan::default().reserve(&mut shadows).unwrap();
        let upload = drawing
            .upload_for_slot(&shadows[0], 0)
            .expect("preceding updates must survive a draw-only stream");
        assert_eq!(upload.previous_revision, 7);
        assert_eq!(shadows[0].revision, 9);
        assert_eq!(
            upload.intervals.as_ref().unwrap().ranges(),
            &[4..8, LENGTH - 8..LENGTH - 4]
        );
        assert_eq!(
            upload
                .intervals
                .as_ref()
                .unwrap()
                .ranges()
                .iter()
                .map(core::ops::Range::len)
                .sum::<usize>(),
            8
        );
        let mut overlays = Vec::new();
        assert!(
            matches!(drawing.source(&shadows[0], 0, &mut overlays).unwrap(), IrBufferSource::Contiguous(bytes) if bytes.as_ptr() == pointer)
        );
    }

    #[test]
    fn accepted_buffer_only_update_retains_delta_for_later_draws() {
        let mut shadows = [BufferShadow::default()];
        let original = vec![3; 4096];
        let initial = shadow_write(&shadows[0], 0, &original);
        commit_buffer_updates(&mut shadows, initial, Ok(())).unwrap();
        commit_prepared_buffer_updates(&mut shadows, BufferOnlyPlan::default(), &[0], Ok(()))
            .unwrap();

        // A full frontend snapshot changes only six bytes. This stream has no
        // draw, so its delta must survive publication until another stream uses it.
        let mut changed = original.clone();
        changed[5..11].fill(9);
        let updates = shadow_write(&shadows[0], 0, &changed);
        commit_buffer_updates(&mut shadows, updates, Ok(())).unwrap();
        assert_eq!(shadows[0].revision, 2);
        for _ in 0..2 {
            let (bytes, upload) = shadows[0].for_draw(None).unwrap();
            let upload = upload.expect("draw must retain the preceding update-only delta");
            assert_eq!(upload.previous_revision, 1);
            assert_eq!(upload.range, 5..11);
            assert_eq!(bytes, changed);
            assert_eq!(&bytes[..5], &original[..5]);
            assert_eq!(&bytes[11..], &original[11..]);
        }

        // Empty control points and identical host snapshots must not erase the
        // last accepted delta or advance its revision.
        commit_buffer_updates(&mut shadows, BufferOnlyPlan::default(), Ok(())).unwrap();
        let identical = shadow_write(&shadows[0], 0, &changed);
        assert!(identical.updates.is_empty());
        commit_buffer_updates(&mut shadows, identical, Ok(())).unwrap();
        let (_, upload) = shadows[0].for_draw(None).unwrap();
        assert_eq!(upload.unwrap().range, 5..11);
        assert_eq!(shadows[0].revision, 2);
    }

    #[test]
    fn current_draw_update_merges_the_persistent_delta_without_publishing() {
        let mut shadows = [BufferShadow::default()];
        let initial = shadow_write(&shadows[0], 0, &[3; 64]);
        commit_buffer_updates(&mut shadows, initial, Ok(())).unwrap();
        commit_prepared_buffer_updates(&mut shadows, BufferOnlyPlan::default(), &[0], Ok(()))
            .unwrap();
        let accepted = shadow_write(&shadows[0], 4, &[9; 4]);
        commit_buffer_updates(&mut shadows, accepted, Ok(())).unwrap();

        let pending = shadow_write(&shadows[0], 20, &[7; 4]);
        let upload = shadows[0].merged_upload(pending.updates[0].upload.clone());
        let mut bytes = vec![0; 64];
        pending.read_range(&shadows, 0, 0, &mut bytes);
        assert_eq!(upload.previous_revision, 1);
        assert_eq!(upload.range, 4..24);
        assert_eq!(&bytes[4..8], &[9; 4]);
        assert_eq!(&bytes[20..24], &[7; 4]);
        assert_eq!(pending.updates[0].revision, 3);

        let accepted = shadows[0].bytes.as_deref().unwrap();
        let upload = shadows[0].upload.clone();
        assert_eq!(&accepted[20..24], &[3; 4]);
        assert_eq!(upload.unwrap().range, 4..8);
        assert_eq!(shadows[0].revision, 2);
    }

    #[test]
    fn rejected_and_busy_publication_preserve_bytes_revision_and_delta() {
        let mut shadows = [BufferShadow::default()];
        let initial = shadow_write(&shadows[0], 0, &[3; 64]);
        commit_buffer_updates(&mut shadows, initial, Ok(())).unwrap();
        commit_prepared_buffer_updates(&mut shadows, BufferOnlyPlan::default(), &[0], Ok(()))
            .unwrap();
        let accepted = shadow_write(&shadows[0], 4, &[9; 4]);
        commit_buffer_updates(&mut shadows, accepted, Ok(())).unwrap();
        let accepted_bytes = shadows[0].bytes.clone().unwrap();
        let accepted_pointer = shadows[0].bytes.as_ref().unwrap().as_ptr();

        for busy_result in [false, true] {
            let pending = shadow_write(&shadows[0], 20, &[7; 4]);
            let mut mode = SubmitMode::tracked();
            if let SubmitMode::Tracked { busy, .. } = &mut mode {
                *busy = busy_result;
            }
            let error = if busy_result {
                IrSubmitError::Backend(HandleError::OutOfResources)
            } else {
                IrSubmitError::InvalidVertexData
            };
            let result = commit_prepared_buffer_updates(&mut shadows, pending, &[0], Err(error));
            let result = mode.finish(result);
            if busy_result {
                assert!(matches!(result, Err(SubmitError::Busy)));
            } else {
                assert!(matches!(
                    result,
                    Err(SubmitError::Rejected(IrSubmitError::InvalidVertexData))
                ));
            }
            let (bytes, upload) = shadows[0].for_draw(None).unwrap();
            let upload = upload.unwrap();
            assert_eq!(bytes, accepted_bytes);
            assert_eq!(bytes.as_ptr(), accepted_pointer);
            assert_eq!(shadows[0].revision, 2);
            assert_eq!(upload.previous_revision, 1);
            assert_eq!(upload.range, 4..8);
        }
    }

    #[test]
    fn successive_buffer_only_updates_retain_the_physical_base_and_union() {
        let mut shadows = [BufferShadow::default()];
        let initial = shadow_write(&shadows[0], 0, &[3; 64]);
        commit_buffer_updates(&mut shadows, initial, Ok(())).unwrap();
        commit_prepared_buffer_updates(&mut shadows, BufferOnlyPlan::default(), &[0], Ok(()))
            .unwrap();
        let first = shadow_write(&shadows[0], 4, &[9; 4]);
        commit_buffer_updates(&mut shadows, first, Ok(())).unwrap();
        let second = shadow_write(&shadows[0], 20, &[7; 4]);
        commit_buffer_updates(&mut shadows, second, Ok(())).unwrap();

        let (bytes, upload) = shadows[0].for_draw(None).unwrap();
        let upload = upload.unwrap();
        assert_eq!(shadows[0].revision, 3);
        assert_eq!(upload.previous_revision, 1);
        assert_eq!(upload.range, 4..24);
        // Physical revision 1 can upload the union directly to CPU revision 3.
        assert_eq!(&bytes[4..8], &[9; 4]);
        assert_eq!(&bytes[20..24], &[7; 4]);
        assert_eq!(&bytes[8..20], &[3; 12]);
    }

    #[test]
    fn prepared_delta_reset_is_acceptance_gated_and_slot_scoped() {
        let mut shadows = [
            range_test_shadow(vec![3; 64]),
            range_test_shadow(vec![5; 64]),
        ];
        commit_prepared_buffer_updates(&mut shadows, BufferOnlyPlan::default(), &[0, 1], Ok(()))
            .unwrap();
        let mut first = BufferOnlyPlan::default();
        first.write(&shadows, 0, 4, Cow::Borrowed(&[9; 4])).unwrap();
        first.write(&shadows, 1, 8, Cow::Borrowed(&[8; 4])).unwrap();
        first
            .reserve(&mut shadows)
            .unwrap()
            .publish(&mut shadows, Ok(()))
            .unwrap();
        let mut second = BufferOnlyPlan::default();
        second
            .write(&shadows, 0, 20, Cow::Borrowed(&[7; 4]))
            .unwrap();
        second
            .reserve(&mut shadows)
            .unwrap()
            .publish(&mut shadows, Ok(()))
            .unwrap();
        assert_eq!(shadows[0].revision, 9);
        assert_eq!(shadows[0].upload.as_ref().unwrap().previous_revision, 7);
        assert_eq!(shadows[0].upload.as_ref().unwrap().range, 4..24);
        let pointer = shadows[0].bytes.as_ref().unwrap().as_ptr();

        for error in [
            IrSubmitError::Backend(HandleError::OutOfResources),
            IrSubmitError::InvalidVertexData,
        ] {
            let pending = shadow_write(&shadows[0], 40, &[6; 4]);
            let upload = shadows[0].merged_upload(pending.updates[0].upload.clone());
            assert_eq!(upload.previous_revision, 7);
            assert_eq!(upload.range, 4..44);
            assert!(
                commit_prepared_buffer_updates(&mut shadows, pending, &[0], Err(error)).is_err()
            );
            assert_eq!(shadows[0].revision, 9);
            assert_eq!(shadows[0].bytes.as_ref().unwrap().as_ptr(), pointer);
            assert_eq!(&shadows[0].bytes.as_ref().unwrap()[40..44], &[3; 4]);
            assert_eq!(shadows[0].upload.as_ref().unwrap().previous_revision, 7);
            assert_eq!(shadows[0].upload.as_ref().unwrap().range, 4..24);
        }

        let pending = shadow_write(&shadows[0], 40, &[6; 4]);
        commit_prepared_buffer_updates(&mut shadows, pending, &[0], Ok(())).unwrap();
        assert_eq!(shadows[0].revision, 10);
        assert!(shadows[0].upload.is_none());
        assert_eq!(&shadows[0].bytes.as_ref().unwrap()[4..8], &[9; 4]);
        assert_eq!(&shadows[0].bytes.as_ref().unwrap()[20..24], &[7; 4]);
        assert_eq!(&shadows[0].bytes.as_ref().unwrap()[40..44], &[6; 4]);
        assert_eq!(shadows[1].upload.as_ref().unwrap().previous_revision, 7);
        assert_eq!(shadows[1].upload.as_ref().unwrap().range, 8..12);

        let mut next = BufferOnlyPlan::default();
        next.write(&shadows, 0, 56, Cow::Borrowed(&[2; 4])).unwrap();
        next.reserve(&mut shadows)
            .unwrap()
            .publish(&mut shadows, Ok(()))
            .unwrap();
        assert_eq!(shadows[0].revision, 11);
        assert_eq!(shadows[0].upload.as_ref().unwrap().previous_revision, 10);
        assert_eq!(shadows[0].upload.as_ref().unwrap().range, 56..60);
    }

    #[test]
    fn sparse_intervals_survive_accepted_revisions_and_rejected_preparation() {
        let mut shadows = [range_test_shadow(vec![3; 65536])];
        commit_prepared_buffer_updates(&mut shadows, BufferOnlyPlan::default(), &[0], Ok(()))
            .unwrap();
        let pointer = shadows[0].bytes.as_ref().unwrap().as_ptr();
        for offset in [4, 60000] {
            let mut plan = BufferOnlyPlan::default();
            plan.write(&shadows, 0, offset, Cow::Borrowed(&[9; 4]))
                .unwrap();
            plan.reserve(&mut shadows)
                .unwrap()
                .publish(&mut shadows, Ok(()))
                .unwrap();
        }
        let (bytes, upload) = shadows[0].for_draw(None).unwrap();
        let upload = upload.unwrap();
        assert_eq!(upload.previous_revision, 7);
        assert_eq!(shadows[0].revision, 9);
        assert_eq!(upload.range, 4..60004);
        assert_eq!(
            upload.intervals.as_ref().unwrap().ranges(),
            &[4..8, 60000..60004]
        );
        assert_eq!(
            upload
                .intervals
                .as_ref()
                .unwrap()
                .ranges()
                .iter()
                .map(|range| range.len())
                .sum::<usize>(),
            8
        );
        assert_eq!(bytes.as_ptr(), pointer);
        assert!(bytes[8..60000].iter().all(|byte| *byte == 3));
        for busy in [false, true] {
            let mut plan = BufferOnlyPlan::default();
            plan.write(&shadows, 0, 30000, Cow::Borrowed(&[7; 4]))
                .unwrap();
            let prepared = plan.reserve(&mut shadows).unwrap();
            let error = if busy {
                IrSubmitError::Backend(HandleError::OutOfResources)
            } else {
                IrSubmitError::InvalidVertexData
            };
            assert!(prepared.publish(&mut shadows, Err(error)).is_err());
            assert_eq!(shadows[0].revision, 9);
            assert_eq!(&shadows[0].bytes.as_ref().unwrap()[30000..30004], &[3; 4]);
            assert_eq!(
                shadows[0]
                    .upload
                    .as_ref()
                    .unwrap()
                    .intervals
                    .as_ref()
                    .unwrap()
                    .ranges(),
                &[4..8, 60000..60004]
            );
        }
        assert!(
            commit_prepared_buffer_updates(
                &mut shadows,
                BufferOnlyPlan::default(),
                &[0],
                Err(IrSubmitError::Backend(HandleError::OutOfResources))
            )
            .is_err()
        );
        assert_eq!(
            shadows[0]
                .upload
                .as_ref()
                .unwrap()
                .intervals
                .as_ref()
                .unwrap()
                .ranges(),
            &[4..8, 60000..60004]
        );
        commit_prepared_buffer_updates(&mut shadows, BufferOnlyPlan::default(), &[0], Ok(()))
            .unwrap();
        assert!(shadows[0].upload.is_none());
        let mut next = BufferOnlyPlan::default();
        next.write(&shadows, 0, 32000, Cow::Borrowed(&[6; 4]))
            .unwrap();
        next.reserve(&mut shadows)
            .unwrap()
            .publish(&mut shadows, Ok(()))
            .unwrap();
        let upload = shadows[0].upload.as_ref().unwrap();
        assert_eq!(upload.previous_revision, 9);
        assert_eq!(upload.intervals.as_ref().unwrap().ranges().len(), 1);
        assert_eq!(upload.intervals.as_ref().unwrap().ranges()[0], 32000..32004);
        shadows[0].clear();
        assert!(shadows[0].upload.is_none());
        assert_eq!(shadows[0].revision, 0);
    }

    #[test]
    fn retired_buffer_shadow_clears_delta_before_slot_reuse() {
        let mut shadows = [BufferShadow::default()];
        let initial = shadow_write(&shadows[0], 0, &[3; 64]);
        commit_buffer_updates(&mut shadows, initial, Ok(())).unwrap();
        let changed = shadow_write(&shadows[0], 4, &[9; 4]);
        commit_buffer_updates(&mut shadows, changed, Ok(())).unwrap();

        shadows[0].clear();
        assert!(shadows[0].bytes.is_none());
        assert!(shadows[0].upload.is_none());
        assert_eq!(shadows[0].revision, 0);
        assert!(matches!(
            shadows[0].for_draw(None),
            Err(IrSubmitError::InvalidVertexData)
        ));

        let replacement = shadow_write(&shadows[0], 8, &[0; 4]);
        commit_buffer_updates(&mut shadows, replacement, Ok(())).unwrap();
        let (bytes, upload) = shadows[0].for_draw(None).unwrap();
        let upload = upload.unwrap();
        assert_eq!(bytes, &[0; 12]);
        assert_eq!(shadows[0].revision, 1);
        assert_eq!(upload.previous_revision, 0);
        assert_eq!(upload.range, 0..12);
    }

    fn target() -> driver::IrTextureSpec {
        driver::IrTextureSpec {
            slot: 0,
            width: 64,
            height: 64,
            mip_levels: 1,
            array_layers: 1,
            cube: false,
            sampled: false,
            render_attachment: true,
            copy_destination: false,
            present: false,
            format: IrTextureFormat::Bgra8,
        }
    }

    fn draw(start_vertex: usize, vertex_count: usize, order: usize) -> IrDraw {
        let blend_component = IrBlendComponent {
            source_factor: IrBlendFactor::One,
            destination_factor: IrBlendFactor::Zero,
            operation: IrBlendOp::Add,
        };
        IrDraw {
            draw_index: 0,
            instance_count: 1,
            first_instance: 0,
            vertex_buffers: [None; 8],
            programmable: None,
            start_vertex,
            vertex_count,
            vertex_buffer: None,
            pipeline: IrPipelineState {
                depth_bias: [0; 2],
                depth_clamp: false,
                polygon_mode: crate::ir::PolygonMode::Fill,
                logic_op: None,
                slot: 0,
                fragment: IrFragmentProgram::VertexColor,
                blend: IrBlendState {
                    color: blend_component,
                    alpha: blend_component,
                },
                color_write_mask: 0xf,
                additional_color_blends: [None; 7],
                cull_mode: IrCullMode::None,
                front_face: IrFrontFace::CounterClockwise,
                depth: None,
            },
            texture: None,
            sampler: None,
            uniforms: IrUniforms {
                transform: [0.0; 16],
                color: [order as f32, 0.0, 0.0, 0.0],
            },
            scissor: IrRect {
                x: 0,
                y: 0,
                width: 64,
                height: 64,
            },
            viewport: None,
            blend_constant: None,
        }
    }

    fn execution_pass(vertices: Vec<IrVertex>, draws: Vec<IrDraw>) -> ExecutionPass<'static> {
        ExecutionPass {
            target: ExecutionTarget::Internal(target()),
            submission: IrSubmission {
                clear_color: Some([0.1, 0.2, 0.3, 1.0]),
                additional_colors: Vec::new(),
                depth_attachment: None,
                depth_read_only: false,
                clear_depth: None,
                render_area: IrRect {
                    x: 0,
                    y: 0,
                    width: 64,
                    height: 64,
                },
                vertices,
                draws,
                texture_uploads: Vec::new(),
            },
        }
    }

    fn depth_target() -> driver::IrTextureSpec {
        driver::IrTextureSpec {
            slot: 1,
            width: 64,
            height: 64,
            mip_levels: 1,
            array_layers: 1,
            cube: false,
            sampled: false,
            render_attachment: true,
            copy_destination: false,
            present: false,
            format: IrTextureFormat::Depth32Float,
        }
    }

    fn plan_with_pass(pass: ExecutionPass<'static>) -> ExecutionPlan<'static> {
        ExecutionPlan {
            has_content_preserving_pass: false,
            events: vec![ExecutionEvent::Pass(pass)],
            buffer_updates: BufferOnlyPlan::default(),
            canonical_validations: Vec::new(),
        }
    }

    #[test]
    fn clear_only_color_pass_is_lowered_and_transport_valid() {
        let chunks = split_pass(execution_pass(Vec::new(), Vec::new())).expect("split pass");

        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].submission.draws.is_empty());
        assert!(chunks[0].submission.clear_color.is_some());
        assert!(
            plan_with_pass(chunks.into_iter().next().expect("clear pass"))
                .validate_transport_chunks()
                .is_ok()
        );
    }

    #[test]
    fn clear_only_depth_pass_is_lowered_and_transport_valid() {
        let mut pass = execution_pass(Vec::new(), Vec::new());
        pass.submission.clear_color = None;
        pass.submission.depth_attachment = Some(depth_target());
        pass.submission.clear_depth = Some(1.0);
        let chunks = split_pass(pass).expect("split pass");

        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].submission.draws.is_empty());
        assert!(chunks[0].submission.clear_depth.is_some());
        assert!(
            plan_with_pass(chunks.into_iter().next().expect("clear pass"))
                .validate_transport_chunks()
                .is_ok()
        );
    }

    #[test]
    fn pass_elision_requires_load_store_on_every_color_and_depth_attachment() {
        let table = ResourceTable::new();
        let texture = |format| {
            table
                .define_texture(
                    TextureDesc::new(
                        format,
                        ir::Extent2D::new(8, 8).unwrap(),
                        TextureUsage::RENDER_ATTACHMENT,
                    )
                    .unwrap(),
                )
                .unwrap()
        };
        let first = texture(TextureFormat::Rgba8Unorm);
        let second = texture(TextureFormat::Rgba8Unorm);
        let depth = texture(TextureFormat::Depth32Float);
        let area = ir::PixelRect::new(2, 3, 4, 2).unwrap();
        let pass =
            ir::RenderPassDesc::new(&table, first, area, LoadOp::Load, ir::StoreOp::Store).unwrap();
        assert!(pass_preserves_contents(pass));
        for load in [LoadOp::Load, LoadOp::DontCare] {
            for store in [ir::StoreOp::Store, ir::StoreOp::DontCare] {
                let mrt = pass
                    .with_color_attachment(&table, second, load, store)
                    .unwrap();
                assert_eq!(
                    pass_preserves_contents(mrt),
                    load == LoadOp::Load && store == ir::StoreOp::Store
                );
            }
        }
        for load in [
            DepthLoadOp::Load,
            DepthLoadOp::DontCare,
            DepthLoadOp::Clear(1.0),
        ] {
            for store in [ir::StoreOp::Store, ir::StoreOp::DontCare] {
                let pass = pass
                    .with_depth_attachment(&table, depth, load, store)
                    .unwrap();
                assert_eq!(
                    pass_preserves_contents(pass),
                    load == DepthLoadOp::Load && store == ir::StoreOp::Store
                );
            }
        }
    }

    #[test]
    fn draw_free_load_store_pass_is_elided_without_a_fake_clear() {
        let mut pass = execution_pass(Vec::new(), Vec::new());
        pass.submission.clear_color = None;
        assert!(finish_pass(pass, true).unwrap().is_empty());
        let mut pass = execution_pass(Vec::new(), Vec::new());
        pass.submission.clear_color = None;
        assert!(matches!(
            finish_pass(pass, false),
            Err(IrSubmitError::Unsupported(
                UnsupportedIrFeature::CommandSequence
            ))
        ));
        let chunks = finish_pass(execution_pass(Vec::new(), Vec::new()), false).unwrap();
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].submission.clear_color.is_some());
    }

    #[test]
    fn empty_pass_without_a_clear_remains_rejected() {
        let mut pass = execution_pass(Vec::new(), Vec::new());
        pass.submission.clear_color = None;
        let plan = plan_with_pass(pass);

        assert!(matches!(
            plan.validate_transport_chunks(),
            Err(IrSubmitError::InvalidVertexData)
        ));
    }

    #[test]
    fn oversized_inline_pass_is_split_in_order_without_repeating_clear() {
        let vertex = IrVertex {
            position: [0.0; 4],
            secondary: [0.0; 4],
            tertiary: [0.0; 2],
        };
        let vertex_count = MAX_IR_VERTICES + 6;
        let vertices = vec![vertex; vertex_count];
        let draws = vec![draw(0, vertex_count, 7)];
        let chunks = split_pass(execution_pass(vertices, draws)).expect("split pass");

        assert!(chunks.len() > 1);
        assert!(chunks[0].submission.clear_color.is_some());
        assert!(
            chunks[1..]
                .iter()
                .all(|chunk| chunk.submission.clear_color.is_none())
        );
        assert!(chunks.iter().all(|chunk| {
            chunk.submission.vertices.len() <= MAX_IR_VERTICES
                && chunk.submission.draws.len() <= MAX_IR_DRAWS_PER_SUBMISSION
                && chunk_fits_transport(
                    chunk.submission.vertices.len(),
                    chunk.submission.draws.len(),
                )
        }));
        let planned_vertices: usize = chunks
            .iter()
            .flat_map(|chunk| chunk.submission.draws.iter())
            .map(|draw| {
                assert_eq!(draw.uniforms.color[0], 7.0);
                assert!(draw.vertex_count.is_multiple_of(3));
                draw.vertex_count
            })
            .sum();
        assert_eq!(planned_vertices, vertex_count);
    }

    #[test]
    fn persistent_draws_are_chunked_without_inline_vertices() {
        let draw_count = MAX_IR_DRAWS_PER_SUBMISSION + 5;
        let mut draws: Vec<_> = (0..draw_count).map(|index| draw(0, 3, index)).collect();
        for draw in &mut draws {
            draw.vertex_buffer = Some(IrVertexBufferBinding {
                buffer: IrBufferSpec {
                    slot: 1,
                    size: 120,
                    revision: 1,
                },
                offset: 0,
            });
        }
        let chunks = split_pass(execution_pass(Vec::new(), draws)).expect("split pass");

        assert_eq!(chunks.len(), 2);
        assert!(
            chunks
                .iter()
                .all(|chunk| chunk.submission.vertices.is_empty()
                    && chunk.submission.draws.len() <= MAX_IR_DRAWS_PER_SUBMISSION
                    && chunk_fits_transport(0, chunk.submission.draws.len()))
        );
    }

    #[cfg(feature = "programmable")]
    fn programmable_pipeline(slot: usize) -> Rc<driver::IrProgrammablePipeline> {
        use sgfx_codegen_virgl::programmable::compile_shader;
        let module = ir::ShaderModuleDesc::wgsl(
            "@vertex fn vs(@location(0) position: vec4<f32>) -> @builtin(position) vec4<f32> { return position; }
             @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"
                .into(),
        ).unwrap();
        Rc::new(driver::IrProgrammablePipeline {
            slot,
            vertex: compile_shader(&module, ir::ShaderStage::Vertex, "vs").unwrap(),
            fragment: compile_shader(&module, ir::ShaderStage::Fragment, "fs").unwrap(),
            vertex_buffers: vec![
                ir::VertexBufferLayout::new(
                    16,
                    vec![VertexAttribute::new(0, VertexFormat::Float32x4, 0)],
                )
                .unwrap(),
            ],
            topology: PrimitiveTopology::TriangleList,
            primitive_restart: false,
        })
    }

    #[cfg(feature = "programmable")]
    fn programmable_draw(pipeline: &Rc<driver::IrProgrammablePipeline>, marker: usize) -> IrDraw {
        let mut draw = draw(0, 3, marker);
        draw.pipeline.slot = pipeline.slot + crate::virgl::IR_PROGRAMMABLE_PIPELINE_OFFSET;
        draw.vertex_buffer = Some(IrVertexBufferBinding {
            buffer: IrBufferSpec {
                slot: 1,
                size: 48,
                revision: 1,
            },
            offset: 0,
        });
        draw.programmable = Some(Rc::new(driver::IrProgrammableDraw {
            pipeline: Rc::clone(pipeline),
            index_buffer: None,
            constants: vec![driver::IrConstantBuffer {
                stage: ir::ShaderStage::Vertex,
                first_register: 0,
                words: vec![marker as u32, 0, 0, 0].into(),
            }]
            .into(),
            textures: Vec::new().into(),
            storage_buffers: Vec::new().into(),
        }));
        draw
    }

    #[cfg(feature = "programmable")]
    #[test]
    fn programmable_draws_share_bounded_chunks_and_keep_each_constant_snapshot() {
        let pipeline = programmable_pipeline(0);
        let draws = (0..130)
            .map(|marker| programmable_draw(&pipeline, marker))
            .collect();
        let chunks = split_pass(execution_pass(Vec::new(), draws)).unwrap();
        assert!(chunks.len() < 130 / 8);
        assert_eq!(
            chunks
                .iter()
                .filter(|chunk| chunk.submission.clear_color.is_some())
                .count(),
            1
        );
        let markers: Vec<_> = chunks
            .iter()
            .flat_map(|chunk| {
                assert!(chunk.submission.draws.len() <= MAX_IR_DRAWS_PER_SUBMISSION);
                chunk
                    .submission
                    .draws
                    .iter()
                    .map(|draw| draw.programmable.as_ref().unwrap().constants[0].words[0])
            })
            .collect();
        assert_eq!(markers, (0..130).collect::<Vec<_>>());
    }

    #[cfg(feature = "programmable")]
    #[test]
    fn shared_constant_snapshots_survive_chunk_splitting_and_state_changes() {
        let pipeline = programmable_pipeline(0);
        let first = programmable_draw(&pipeline, 7);
        let second = programmable_draw(&pipeline, 9);
        let draws = (0..130)
            .map(|index| {
                if index < 65 {
                    first.clone()
                } else {
                    second.clone()
                }
            })
            .collect();
        let chunks = split_pass(execution_pass(Vec::new(), draws)).unwrap();
        assert!(chunks.len() > 1);
        for (index, draw) in chunks
            .iter()
            .flat_map(|chunk| &chunk.submission.draws)
            .enumerate()
        {
            let expected = if index < 65 { &first } else { &second };
            let snapshot = draw.programmable.as_ref().unwrap();
            assert!(Rc::ptr_eq(
                snapshot,
                expected.programmable.as_ref().unwrap()
            ));
            assert_eq!(
                snapshot.constants[0].words[0],
                if index < 65 { 7 } else { 9 }
            );
        }
    }

    #[cfg(feature = "programmable")]
    #[test]
    fn fixed_and_different_programmable_pipelines_keep_draw_order_and_one_clear() {
        let first = programmable_pipeline(0);
        let second = programmable_pipeline(1);
        let draws = vec![
            draw(0, 3, 0),
            draw(0, 3, 1),
            programmable_draw(&first, 2),
            programmable_draw(&first, 3),
            programmable_draw(&second, 4),
            programmable_draw(&second, 5),
            draw(0, 3, 6),
            programmable_draw(&first, 7),
        ];
        let vertex = IrVertex {
            position: [0.0; 4],
            secondary: [0.0; 4],
            tertiary: [0.0; 2],
        };
        let chunks = split_pass(execution_pass(vec![vertex; 3], draws)).unwrap();
        let markers: Vec<_> = chunks
            .iter()
            .flat_map(|chunk| {
                chunk
                    .submission
                    .draws
                    .iter()
                    .map(|draw| draw.uniforms.color[0] as usize)
            })
            .collect();
        assert_eq!(markers, (0..8).collect::<Vec<_>>());
        assert_eq!(
            chunks
                .iter()
                .filter(|chunk| chunk.submission.clear_color.is_some())
                .count(),
            1
        );
        assert!(
            chunks[0]
                .submission
                .draws
                .iter()
                .all(|draw| draw.programmable.is_none())
        );
        let pipelines: Vec<_> = chunks[1]
            .submission
            .draws
            .iter()
            .map(|draw| draw.programmable.as_ref().unwrap().pipeline.slot)
            .collect();
        assert_eq!(pipelines, [0, 0, 1, 1]);
        assert_eq!(chunks.len(), 4);
    }

    #[cfg(feature = "programmable")]
    #[test]
    fn alternating_programmable_pipelines_share_bounded_chunks() {
        let pipelines = [programmable_pipeline(0), programmable_pipeline(1)];
        let draws = (0..130)
            .map(|marker| programmable_draw(&pipelines[marker % 2], marker))
            .collect();
        let chunks = split_pass(execution_pass(Vec::new(), draws)).unwrap();
        assert!(chunks.len() < 130 / 8);
        let mut markers = Vec::new();
        for chunk in &chunks {
            let draws = &chunk.submission.draws;
            assert!(draws.len() <= MAX_IR_DRAWS_PER_SUBMISSION);
            assert!(programmable_chunk_bytes(draws).unwrap() <= IR_COMMAND_TRANSPORT_BYTES);
            for draw in draws {
                let programmable = draw.programmable.as_ref().unwrap();
                let marker = programmable.constants[0].words[0] as usize;
                assert_eq!(programmable.pipeline.slot, marker % 2);
                markers.push(marker);
            }
        }
        assert_eq!(markers, (0..130).collect::<Vec<_>>());
    }

    #[cfg(feature = "programmable")]
    #[test]
    fn register_gaps_split_large_constant_banks_before_the_draw_count_limit() {
        let pipeline = programmable_pipeline(0);
        let draws = (0..20)
            .map(|marker| {
                let mut draw = programmable_draw(&pipeline, marker);
                let programmable = Rc::get_mut(draw.programmable.as_mut().unwrap()).unwrap();
                programmable.constants = [ir::ShaderStage::Vertex, ir::ShaderStage::Fragment]
                    .into_iter()
                    .map(|stage| driver::IrConstantBuffer {
                        stage,
                        first_register: 255,
                        words: vec![marker as u32; 4].into(),
                    })
                    .collect::<Vec<_>>()
                    .into();
                draw
            })
            .collect();
        let chunks = split_pass(execution_pass(Vec::new(), draws)).unwrap();
        assert!(chunks.len() > 3);
        assert!(chunks.iter().all(|chunk| chunk.submission.draws.len() < 8));
        assert_eq!(
            chunks
                .iter()
                .map(|chunk| chunk.submission.draws.len())
                .sum::<usize>(),
            20
        );
    }
}
