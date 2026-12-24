//! Validated logical upload, copy, and render commands.

#[cfg(feature = "backend-abi")]
use super::abi::commands::Storage as CommandStorage;
use alloc::vec::Vec;
#[cfg(not(feature = "backend-abi"))]
type CommandStorage<'r, 'data> = Vec<Command<'r, 'data>>;

mod programmable_commands;
use super::{
    BindGroupRef, ComputePipelineRef, MAX_BIND_GROUPS, MAX_VERTEX_BUFFERS,
    ProgrammableRenderPipelineRef, ResourceBarrier, ShaderStages,
};
use super::{BufferAccess, TextureAccess};
use super::{ColorAttachment, MAX_COLOR_ATTACHMENTS};
pub use programmable_commands::ComputePassEncoder;
use programmable_commands::{AnnouncedAccess, PendingWrite};

use super::{
    BufferRef, BufferUsage, Color, DrawUniforms, Error, FilterMode, FragmentProgram, IndexFormat,
    PixelRect, RenderPipelineRef, ResourceTable, Result, SamplerRef, TextureFormat, TextureRef,
    TextureUsage, TextureWrite, Viewport,
};

/// Maximum commands retained by one logical command buffer.
pub const MAX_COMMANDS: usize = 65_536;

/// Color attachment initialization operation for a render pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoadOp {
    /// Preserve the attachment contents in the render area.
    Load,
    /// Clear the render area to a finite color before drawing.
    Clear(Color),
    /// Permit a backend to discard prior attachment contents.
    DontCare,
}

/// Color attachment finalization operation for a render pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreOp {
    /// Preserve attachment contents after the pass.
    Store,
    /// Permit a backend to discard attachment contents after the pass.
    DontCare,
}

/// Depth attachment initialization operation for a render pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DepthLoadOp {
    /// Preserve the attachment contents in the render area.
    Load,
    /// Clear the render area to the finite depth value before drawing.
    Clear(f32),
    /// Permit a backend to discard prior attachment contents.
    DontCare,
}

/// Validated depth attachment configuration for one render pass.
#[derive(Clone, Copy)]
pub struct DepthAttachment<'r> {
    pub(crate) target: TextureRef<'r>,
    pub(crate) load: DepthLoadOp,
    pub(crate) store: StoreOp,
    pub(crate) read_only: bool,
}

impl<'r> DepthAttachment<'r> {
    /// Whether depth may be sampled while the pass uses it for read-only tests.
    pub const fn read_only(self) -> bool {
        self.read_only
    }
    /// Return the depth attachment reference.
    ///
    /// # Returns
    /// The lifetime-branded depth texture reference.
    pub const fn target(self) -> TextureRef<'r> {
        self.target
    }

    /// Return the depth attachment initialization operation.
    ///
    /// # Returns
    /// The configured depth load operation.
    pub const fn load(self) -> DepthLoadOp {
        self.load
    }

    /// Return the depth attachment finalization operation.
    ///
    /// # Returns
    /// The configured store operation.
    pub const fn store(self) -> StoreOp {
        self.store
    }
}

/// Validated configuration for one logical color render pass.
#[derive(Clone, Copy)]
pub struct RenderPassDesc<'r> {
    pub(crate) target: TextureRef<'r>,
    pub(crate) area: PixelRect,
    pub(crate) load: LoadOp,
    pub(crate) store: StoreOp,
    pub(crate) depth: Option<DepthAttachment<'r>>,
    extra_colors: [Option<ColorAttachment<'r>>; MAX_COLOR_ATTACHMENTS - 1],
}

impl<'r> RenderPassDesc<'r> {
    /// Construct a validated color render-pass descriptor.
    ///
    /// # Arguments
    ///
    /// * `resources` - Table that owns `target`.
    /// * `target` - `RENDER_ATTACHMENT` texture.
    /// * `area` - Non-empty render area inside `target`.
    /// * `load` - Attachment initialization operation.
    /// * `store` - Attachment finalization operation.
    ///
    /// # Returns
    /// A validated pass descriptor, or an error for table mismatch, usage, or bounds.
    pub fn new(
        resources: &'r ResourceTable,
        target: TextureRef<'r>,
        area: PixelRect,
        load: LoadOp,
        store: StoreOp,
    ) -> Result<Self> {
        let texture = resources.texture(target)?;
        if texture.format() == TextureFormat::Depth32Float || texture.array_layer_count() != 1 {
            return Err(Error::InvalidDescriptor);
        }
        if !texture.usage().contains(TextureUsage::RENDER_ATTACHMENT) {
            return Err(Error::InvalidUsage);
        }
        if !area.is_within(texture.extent()) {
            return Err(Error::OutOfBounds);
        }
        Ok(Self {
            target,
            area,
            load,
            store,
            depth: None,
            extra_colors: [None; MAX_COLOR_ATTACHMENTS - 1],
        })
    }

    /// Add a validated depth attachment to this color render pass.
    ///
    /// # Arguments
    ///
    /// * `resources` - Table that owns `target` and the color attachment.
    /// * `target` - `Depth32Float` `RENDER_ATTACHMENT` texture.
    /// * `load` - Depth attachment initialization operation.
    /// * `store` - Depth attachment finalization operation.
    ///
    /// # Returns
    /// The updated descriptor, or an error for table mismatch, format, usage,
    /// bounds, or a non-finite/out-of-range clear value.
    pub fn with_depth_attachment(
        mut self,
        resources: &'r ResourceTable,
        target: TextureRef<'r>,
        load: DepthLoadOp,
        store: StoreOp,
    ) -> Result<Self> {
        let texture = resources.texture(target)?;
        let color_texture = resources.texture(self.target)?;
        if texture.format() != TextureFormat::Depth32Float || texture.array_layer_count() != 1 {
            return Err(Error::InvalidDescriptor);
        }
        if !texture.usage().contains(TextureUsage::RENDER_ATTACHMENT) {
            return Err(Error::InvalidUsage);
        }
        if texture.extent() != color_texture.extent() || !self.area.is_within(texture.extent()) {
            return Err(Error::OutOfBounds);
        }
        if matches!(load, DepthLoadOp::Clear(value) if !value.is_finite() || !(0.0..=1.0).contains(&value))
        {
            return Err(Error::InvalidDescriptor);
        }
        self.depth = Some(DepthAttachment {
            target,
            load,
            store,
            read_only: false,
        });
        Ok(self)
    }

    /// Append a color output with matching extent and a distinct allocation.
    pub fn with_color_attachment(
        mut self,
        resources: &'r ResourceTable,
        target: TextureRef<'r>,
        load: LoadOp,
        store: StoreOp,
    ) -> Result<Self> {
        Self::new(resources, target, self.area, load, store)?;
        if resources.texture(target)?.extent() != resources.texture(self.target)?.extent() {
            return Err(Error::OutOfBounds);
        }
        if self
            .color_attachments()
            .any(|attachment| attachment.target() == target)
        {
            return Err(Error::AttachmentFeedback);
        }
        let slot = self
            .extra_colors
            .iter_mut()
            .find(|slot| slot.is_none())
            .ok_or(Error::ResourceLimitExceeded)?;
        *slot = Some(ColorAttachment {
            target,
            load,
            store,
        });
        Ok(self)
    }

    /// Preserve depth contents and allow simultaneous read-only depth sampling.
    pub fn with_read_only_depth(mut self) -> Result<Self> {
        let depth = self.depth.as_mut().ok_or(Error::InvalidDescriptor)?;
        if matches!(depth.load, DepthLoadOp::Clear(_)) {
            return Err(Error::InvalidDescriptor);
        }
        depth.read_only = true;
        Ok(self)
    }

    /// Iterate color outputs in fragment output-location order.
    pub fn color_attachments(self) -> impl Iterator<Item = ColorAttachment<'r>> {
        core::iter::once(ColorAttachment {
            target: self.target,
            load: self.load,
            store: self.store,
        })
        .chain(self.extra_colors.into_iter().flatten())
    }

    /// Return the color attachment reference.
    ///
    /// # Returns
    /// The lifetime-branded target texture reference.
    pub const fn target(self) -> TextureRef<'r> {
        self.target
    }

    /// Return the render area.
    ///
    /// # Returns
    /// The validated non-empty target rectangle.
    pub const fn area(self) -> PixelRect {
        self.area
    }

    /// Return the attachment initialization operation.
    ///
    /// # Returns
    /// The configured load operation.
    pub const fn load(self) -> LoadOp {
        self.load
    }

    /// Return the attachment finalization operation.
    ///
    /// # Returns
    /// The configured store operation.
    pub const fn store(self) -> StoreOp {
        self.store
    }

    /// Return the optional depth attachment configuration.
    ///
    /// # Returns
    /// The depth attachment when depth testing is available for this pass.
    pub const fn depth_attachment(self) -> Option<DepthAttachment<'r>> {
        self.depth
    }
}

/// One validated logical graphics command.
///
/// Commands are exposed only through [`CommandBuffer::commands`]. Resource
/// references remain lifetime-branded and cannot be constructed from raw IDs.
// Render-pass descriptors stay inline to avoid allocating while recording commands.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy)]
pub enum Command<'r, 'data> {
    /// Scale a complete color mip level into a complete destination mip level.
    /// The operation is a GPU transfer; filtering uses texel-center coordinates.
    BlitTexture {
        /// Source texture with COPY_SRC usage.
        source: TextureRef<'r>,
        /// Source mip level.
        source_mip: u32,
        /// Destination texture with COPY_DST usage.
        destination: TextureRef<'r>,
        /// Destination mip level.
        destination_mip: u32,
        /// Rectangle in the source mip.
        source_rect: PixelRect,
        /// Rectangle in the destination mip.
        destination_rect: PixelRect,
        /// Nearest or linear sampling.
        filter: FilterMode,
        /// Reverse source sampling horizontally/vertically within the bounded rectangle.
        flips: [bool; 2],
    },
    /// Copy non-overlapping byte ranges between logical buffers.
    CopyBufferToBuffer {
        /// Source buffer.
        source: BufferRef<'r>,
        /// Source byte offset.
        source_offset: u64,
        /// Destination buffer.
        destination: BufferRef<'r>,
        /// Destination byte offset.
        destination_offset: u64,
        /// Non-zero byte count.
        size: u64,
    },
    /// Bind a programmable graphics pipeline.
    SetProgrammablePipeline(ProgrammableRenderPipelineRef<'r>),
    /// Bind immutable resources at a descriptor set number.
    SetBindGroup {
        /// Descriptor set number.
        index: u32,
        /// Resources.
        bind_group: BindGroupRef<'r>,
    },
    /// Begin a compute pass.
    BeginComputePass,
    /// End a compute pass.
    EndComputePass,
    /// Bind a compute pipeline.
    SetComputePipeline(ComputePipelineRef<'r>),
    /// Dispatch a non-zero grid of workgroups.
    Dispatch {
        /// X workgroup count.
        x: u32,
        /// Y workgroup count.
        y: u32,
        /// Z workgroup count.
        z: u32,
    },
    /// Declare an execution and memory dependency outside passes.
    ResourceBarrier(ResourceBarrier<'r>),
    /// Upload borrowed bytes into a logical buffer.
    WriteBuffer {
        /// Destination buffer reference.
        buffer: BufferRef<'r>,
        /// Destination byte offset.
        offset: u64,
        /// Borrowed source bytes.
        data: &'data [u8],
    },
    /// Upload borrowed pixel data into a logical texture.
    WriteTexture {
        /// Destination texture reference.
        texture: TextureRef<'r>,
        /// Validated pixel source layout and destination rectangle.
        write: TextureWrite<'data>,
    },
    /// Copy an equal-sized rectangle between compatible logical textures.
    CopyTextureToTexture {
        /// Source texture reference.
        source: TextureRef<'r>,
        /// Source rectangle.
        source_rect: PixelRect,
        /// Destination texture reference.
        destination: TextureRef<'r>,
        /// Destination rectangle.
        destination_rect: PixelRect,
    },
    /// Begin a render pass with explicit attachment operations.
    BeginRenderPass(RenderPassDesc<'r>),
    /// End the current render pass.
    EndRenderPass,
    /// Bind a render pipeline for subsequent draws.
    SetPipeline(RenderPipelineRef<'r>),
    /// Bind a vertex buffer for subsequent draws.
    SetVertexBuffer {
        /// Vertex buffer reference.
        buffer: BufferRef<'r>,
        /// Byte offset of vertex zero.
        offset: u64,
    },
    /// Bind a numbered programmable vertex buffer slot.
    SetVertexBufferSlot {
        /// Zero-based slot.
        slot: u32,
        /// Vertex buffer reference.
        buffer: BufferRef<'r>,
        /// Byte offset of vertex zero.
        offset: u64,
    },
    /// Bind an index buffer for subsequent indexed draws.
    SetIndexBuffer {
        /// Index buffer reference.
        buffer: BufferRef<'r>,
        /// Byte offset of index zero.
        offset: u64,
        /// Width of each encoded index.
        format: IndexFormat,
    },
    /// Bind a sampled texture for subsequent draws.
    SetTexture(TextureRef<'r>),
    /// Bind a sampler for subsequent draws.
    SetSampler(SamplerRef<'r>),
    /// Bind transform and color uniforms for subsequent draws.
    SetUniforms(DrawUniforms),
    /// Logical index within a multi-draw operation. Defaults to zero.
    SetDrawIndex(u32),
    /// Set or reset the scissor for subsequent draws.
    SetScissor(Option<PixelRect>),
    /// Set the RGBA value read by the constant blend factors.
    SetBlendConstant([f32; 4]),
    /// Set the viewport for subsequent draws.
    SetViewport(Viewport),
    /// Update aligned bytes for declared programmable shader stages.
    SetPushConstants {
        /// Updated shader stages.
        stages: ShaderStages,
        /// First byte in the stage's push-constant block.
        offset: u32,
        /// Bytes retained by this command recording.
        data: &'data [u8],
    },
    /// Issue a non-indexed draw.
    Draw {
        /// Number of vertices to draw.
        vertex_count: u32,
        /// First vertex relative to the bound vertex buffer.
        first_vertex: u32,
    },
    /// Issue an instanced programmable draw.
    DrawInstanced {
        /// Number of vertices per instance.
        vertex_count: u32,
        /// First vertex.
        first_vertex: u32,
        /// Number of instances.
        instance_count: u32,
        /// First shader instance index.
        first_instance: u32,
    },
    /// Issue an indexed instanced programmable draw.
    DrawIndexedInstanced {
        /// Number of indices per instance.
        index_count: u32,
        /// First index.
        first_index: u32,
        /// Signed vertex offset.
        base_vertex: i32,
        /// Number of instances.
        instance_count: u32,
        /// First shader instance index.
        first_instance: u32,
    },
    /// Issue an indexed draw.
    DrawIndexed {
        /// Number of indices to draw.
        index_count: u32,
        /// First index relative to the bound index buffer.
        first_index: u32,
        /// Signed base vertex applied by a backend.
        base_vertex: i32,
    },
}

/// Encoder that records validated logical graphics commands.
pub struct CommandEncoder<'r, 'data> {
    resources: &'r ResourceTable,
    commands: CommandStorage<'r, 'data>,
    command_count: usize,
    validation_only: bool,
    pass_open: bool,
    pending_writes: Vec<PendingWrite>,
    announced_accesses: Vec<AnnouncedAccess>,
}

impl<'r, 'data> CommandEncoder<'r, 'data> {
    /// Start an empty command encoder for one resource table.
    ///
    /// # Arguments
    ///
    /// * `resources` - Table whose branded references may be recorded.
    ///
    /// # Returns
    /// An empty encoder with the fixed [`MAX_COMMANDS`] bound.
    pub fn new(resources: &'r ResourceTable) -> Self {
        Self {
            resources,
            #[cfg(not(feature = "backend-abi"))]
            commands: Vec::new(),
            #[cfg(feature = "backend-abi")]
            commands: CommandStorage::new(resources),
            command_count: 0,
            validation_only: false,
            pass_open: false,
            pending_writes: Vec::new(),
            announced_accesses: Vec::new(),
        }
    }

    // Replay validation uses the same state machine without constructing an
    // unused command Vec or encoding a second ABI stream before batch splitting.
    pub(super) fn for_validation(resources: &'r ResourceTable) -> Self {
        Self {
            validation_only: true,
            ..Self::new(resources)
        }
    }

    /// Record a buffer upload outside a render pass.
    ///
    /// # Arguments
    ///
    /// * `buffer` - `COPY_DST` buffer in this encoder's table.
    /// * `offset` - Destination byte offset.
    /// * `data` - Non-empty borrowed source bytes.
    ///
    /// # Returns
    /// Success, or an error for table mismatch, usage, range, pass state, or capacity.
    pub fn write_buffer(
        &mut self,
        buffer: BufferRef<'r>,
        offset: u64,
        data: &'data [u8],
    ) -> Result<()> {
        self.ensure_outside_pass()?;
        let desc = self.resources.buffer(buffer)?;
        Self::require_buffer_usage(desc.usage(), BufferUsage::COPY_DST)?;
        if data.is_empty() {
            return Err(Error::InvalidValue);
        }
        Self::validate_byte_range(
            offset,
            u64::try_from(data.len()).map_err(|_| Error::Overflow)?,
            desc.size(),
        )?;
        self.check_buffer_access(buffer, BufferAccess::CopyDestination)?;
        self.push(Command::WriteBuffer {
            buffer,
            offset,
            data,
        })
    }

    /// Record a texture upload outside a render pass.
    ///
    /// # Arguments
    ///
    /// * `texture` - `COPY_DST` texture in this encoder's table.
    /// * `write` - Borrowed pixel data and destination layout.
    ///
    /// # Returns
    /// Success, or an error for table mismatch, usage, bounds, source layout, pass state, or capacity.
    pub fn write_texture(
        &mut self,
        texture: TextureRef<'r>,
        write: TextureWrite<'data>,
    ) -> Result<()> {
        self.ensure_outside_pass()?;
        let desc = self.resources.texture(texture)?;
        Self::require_texture_usage(desc.usage(), TextureUsage::COPY_DST)?;
        if write.array_layer() >= desc.array_layer_count() {
            return Err(Error::OutOfBounds);
        }
        if !write
            .destination()
            .is_within(desc.mip_extent(write.mip_level())?)
        {
            return Err(Error::OutOfBounds);
        }
        let tight = write
            .destination()
            .width()
            .checked_mul(
                desc.format()
                    .bytes_per_pixel()
                    .ok_or(Error::InvalidDescriptor)?,
            )
            .ok_or(Error::Overflow)?;
        if write.bytes_per_row() < tight {
            return Err(Error::InvalidValue);
        }
        let rows_before_last = u64::from(write.destination().height() - 1);
        let required = u64::from(write.bytes_per_row())
            .checked_mul(rows_before_last)
            .and_then(|value| value.checked_add(u64::from(tight)))
            .ok_or(Error::Overflow)?;
        if u64::try_from(write.data().len()).map_err(|_| Error::Overflow)? < required {
            return Err(Error::OutOfBounds);
        }
        self.check_texture_mip_access(texture, write.mip_level(), TextureAccess::CopyDestination)?;
        self.push(Command::WriteTexture { texture, write })
    }

    /// Record a GPU blit between complete color mip levels. Different levels
    /// of one texture are allowed; the same texture/level pair is rejected.
    pub fn blit_texture(
        &mut self,
        source: TextureRef<'r>,
        source_mip: u32,
        destination: TextureRef<'r>,
        destination_mip: u32,
        filter: FilterMode,
    ) -> Result<()> {
        let src = self.resources.texture(source)?.mip_extent(source_mip)?;
        let dst = self
            .resources
            .texture(destination)?
            .mip_extent(destination_mip)?;
        self.blit_texture_region(
            source,
            source_mip,
            PixelRect::new(0, 0, src.width(), src.height())?,
            destination,
            destination_mip,
            PixelRect::new(0, 0, dst.width(), dst.height())?,
            filter,
        )
    }

    /// Scale bounded, positive-direction color rectangles on the GPU.
    #[allow(clippy::too_many_arguments)] // Explicit source/destination subresources match blit_texture.
    pub fn blit_texture_region(
        &mut self,
        source: TextureRef<'r>,
        source_mip: u32,
        source_rect: PixelRect,
        destination: TextureRef<'r>,
        destination_mip: u32,
        destination_rect: PixelRect,
        filter: FilterMode,
    ) -> Result<()> {
        self.blit_texture_region_flipped(
            source,
            source_mip,
            source_rect,
            destination,
            destination_mip,
            destination_rect,
            filter,
            [false; 2],
        )
    }

    /// Blit bounded color rectangles with independently reversed source axes.
    #[allow(clippy::too_many_arguments)] // Adds axis selection to the same explicit blit API.
    pub fn blit_texture_region_flipped(
        &mut self,
        source: TextureRef<'r>,
        source_mip: u32,
        source_rect: PixelRect,
        destination: TextureRef<'r>,
        destination_mip: u32,
        destination_rect: PixelRect,
        filter: FilterMode,
        flips: [bool; 2],
    ) -> Result<()> {
        self.ensure_outside_pass()?;
        let src = self.resources.texture(source)?;
        let dst = self.resources.texture(destination)?;
        Self::require_texture_usage(src.usage(), TextureUsage::COPY_SRC)?;
        Self::require_texture_usage(dst.usage(), TextureUsage::COPY_DST)?;
        if !source_rect.is_within(src.mip_extent(source_mip)?)
            || !destination_rect.is_within(dst.mip_extent(destination_mip)?)
        {
            return Err(Error::OutOfBounds);
        }
        // Keep format policy in one place, including same-format float blits.
        if !src.format().blit_compatible(dst.format())
            || src.array_layer_count() != 1
            || dst.array_layer_count() != 1
        {
            return Err(Error::InvalidDescriptor);
        }
        if self.resources.same_texture(source, destination)? && source_mip == destination_mip {
            return Err(Error::ResourceAccessConflict);
        }
        self.check_texture_mip_access(source, source_mip, TextureAccess::CopySource)?;
        self.check_texture_mip_access(
            destination,
            destination_mip,
            TextureAccess::CopyDestination,
        )?;
        self.push(Command::BlitTexture {
            source,
            source_mip,
            destination,
            destination_mip,
            source_rect,
            destination_rect,
            filter,
            flips,
        })
    }

    /// Record a format-preserving texture-to-texture copy outside a render pass.
    ///
    /// # Arguments
    ///
    /// * `source` - `COPY_SRC` source texture.
    /// * `source_rect` - Source rectangle.
    /// * `destination` - `COPY_DST` destination texture.
    /// * `destination_rect` - Equal-sized destination rectangle.
    ///
    /// # Returns
    /// Success, or an error for mismatched tables, usage, format, bounds, overlapping self-copy, pass state, or capacity.
    pub fn copy_texture_to_texture(
        &mut self,
        source: TextureRef<'r>,
        source_rect: PixelRect,
        destination: TextureRef<'r>,
        destination_rect: PixelRect,
    ) -> Result<()> {
        self.ensure_outside_pass()?;
        let source_desc = self.resources.texture(source)?;
        let destination_desc = self.resources.texture(destination)?;
        Self::require_texture_usage(source_desc.usage(), TextureUsage::COPY_SRC)?;
        Self::require_texture_usage(destination_desc.usage(), TextureUsage::COPY_DST)?;
        if source_desc.format() != destination_desc.format()
            || source_desc.array_layer_count() != 1
            || destination_desc.array_layer_count() != 1
            || !source_rect.same_extent(destination_rect)
        {
            return Err(Error::InvalidDescriptor);
        }
        if !source_rect.is_within(source_desc.extent())
            || !destination_rect.is_within(destination_desc.extent())
        {
            return Err(Error::OutOfBounds);
        }
        if self.resources.same_texture(source, destination)?
            && Self::rectangles_overlap(source_rect, destination_rect)
        {
            return Err(Error::InvalidValue);
        }
        if self.resources.same_texture(source, destination)? {
            // One announced access cannot describe both roles of a self-copy.
            self.check_texture_mip_access(source, 0, TextureAccess::CopySource)
                .or_else(|_| {
                    self.check_texture_mip_access(source, 0, TextureAccess::CopyDestination)
                })?;
        } else {
            self.check_texture_mip_access(source, 0, TextureAccess::CopySource)?;
            self.check_texture_mip_access(destination, 0, TextureAccess::CopyDestination)?;
        }
        self.push(Command::CopyTextureToTexture {
            source,
            source_rect,
            destination,
            destination_rect,
        })
    }

    /// Begin a render pass described by explicit load and store operations.
    ///
    /// # Arguments
    ///
    /// * `desc` - Validated pass descriptor from this encoder's resource table.
    ///
    /// # Returns
    /// A pass encoder, or an error for usage, bounds, nested-pass state, or capacity.
    pub fn begin_render_pass<'encoder>(
        &'encoder mut self,
        desc: RenderPassDesc<'r>,
    ) -> Result<RenderPassEncoder<'encoder, 'r, 'data>> {
        self.ensure_outside_pass()?;
        let target_desc = self.resources.texture(desc.target)?;
        Self::require_texture_usage(target_desc.usage(), TextureUsage::RENDER_ATTACHMENT)?;
        if !desc.area.is_within(target_desc.extent()) {
            return Err(Error::OutOfBounds);
        }
        let depth_format = desc
            .depth_attachment()
            .map(|depth| {
                self.resources
                    .texture(depth.target())
                    .map(|desc| desc.format())
            })
            .transpose()?;
        let mut color_targets = [None; MAX_COLOR_ATTACHMENTS];
        let mut color_formats = [None; MAX_COLOR_ATTACHMENTS];
        for (slot, attachment) in desc.color_attachments().enumerate() {
            self.check_texture_mip_access(attachment.target(), 0, TextureAccess::RenderAttachment)?;
            color_targets[slot] = Some(attachment.target());
            color_formats[slot] = Some(self.resources.texture(attachment.target())?.format());
        }
        if let Some(depth) = desc.depth_attachment() {
            self.check_texture_mip_access(
                depth.target(),
                0,
                if depth.read_only() {
                    TextureAccess::Sampled
                } else {
                    TextureAccess::RenderAttachment
                },
            )?;
        }
        self.reserve_pass_begin()?;
        self.push(Command::BeginRenderPass(desc))?;
        self.pass_open = true;
        Ok(RenderPassEncoder {
            encoder: self,
            target: desc.target,
            target_format: target_desc.format(),
            color_targets,
            color_formats,
            depth_read_only: desc
                .depth_attachment()
                .is_some_and(|depth| depth.read_only()),
            depth_format,
            area: desc.area,
            pipeline: None,
            programmable_pipeline: None,
            bind_groups: [None; MAX_BIND_GROUPS],
            depth_target: desc.depth_attachment().map(|depth| depth.target()),
            used_resources: Vec::new(),
            vertex_buffers: [None; MAX_VERTEX_BUFFERS],
            index_buffer: None,
            texture: None,
            sampler: None,
            uniforms: None,
            scissor: None,
            viewport: None,
            blend_constant: None,
        })
    }

    /// Finish this encoder into an immutable logical command buffer.
    ///
    /// # Returns
    /// The finished command buffer, or [`Error::RenderPassStillActive`] when a pass was not ended.
    pub fn finish(self) -> Result<CommandBuffer<'r, 'data>> {
        if self.pass_open {
            Err(Error::RenderPassStillActive)
        } else {
            Ok(CommandBuffer {
                resources: self.resources,
                commands: self.commands,
            })
        }
    }

    fn ensure_outside_pass(&self) -> Result<()> {
        if self.pass_open {
            Err(Error::RenderPassActive)
        } else {
            Ok(())
        }
    }
    fn push(&mut self, command: Command<'r, 'data>) -> Result<()> {
        let reserved_end_slot = usize::from(self.pass_open);
        if self.command_count >= MAX_COMMANDS - reserved_end_slot {
            return Err(Error::CommandLimitExceeded);
        }
        if !self.validation_only {
            self.commands
                .try_reserve(1)
                .map_err(|_| Error::OutOfMemory)?;
        }
        match &command {
            Command::WriteBuffer { buffer, .. } => {
                self.consume_access(PendingWrite::Buffer(buffer.id()))
            }
            Command::WriteTexture { texture, .. } => {
                self.consume_access(PendingWrite::Texture(texture.id()))
            }
            Command::CopyBufferToBuffer {
                source,
                destination,
                ..
            } => {
                self.consume_access(PendingWrite::Buffer(source.id()));
                self.consume_access(PendingWrite::Buffer(destination.id()));
            }
            Command::CopyTextureToTexture {
                source,
                destination,
                ..
            } => {
                self.consume_access(PendingWrite::Texture(source.id()));
                self.consume_access(PendingWrite::Texture(destination.id()));
            }
            Command::BeginRenderPass(desc) => {
                for attachment in desc.color_attachments() {
                    self.consume_access(PendingWrite::Texture(attachment.target().id()));
                }
                if let Some(depth) = desc.depth_attachment() {
                    self.consume_access(PendingWrite::Texture(depth.target().id()));
                }
            }
            _ => {}
        }
        self.command_count += 1;
        if !self.validation_only {
            self.commands.push(command);
        }
        Ok(())
    }
    fn reserve_pass_begin(&self) -> Result<()> {
        if self.command_count > MAX_COMMANDS - 2 {
            Err(Error::CommandLimitExceeded)
        } else {
            Ok(())
        }
    }
    fn push_end_render_pass(&mut self) -> Result<()> {
        self.push_pass_end(Command::EndRenderPass)
    }
    fn push_pass_end(&mut self, command: Command<'r, 'data>) -> Result<()> {
        if self.command_count >= MAX_COMMANDS {
            return Err(Error::CommandLimitExceeded);
        }
        if !self.validation_only {
            self.commands
                .try_reserve(1)
                .map_err(|_| Error::OutOfMemory)?;
            self.commands.push(command);
        }
        self.command_count += 1;
        Ok(())
    }
    fn require_texture_usage(usage: TextureUsage, required: TextureUsage) -> Result<()> {
        if usage.contains(required) {
            Ok(())
        } else {
            Err(Error::InvalidUsage)
        }
    }
    fn require_buffer_usage(usage: BufferUsage, required: BufferUsage) -> Result<()> {
        if usage.contains(required) {
            Ok(())
        } else {
            Err(Error::InvalidUsage)
        }
    }
    fn validate_byte_range(offset: u64, length: u64, limit: u64) -> Result<()> {
        match offset.checked_add(length) {
            Some(end) if end <= limit => Ok(()),
            Some(_) => Err(Error::OutOfBounds),
            None => Err(Error::Overflow),
        }
    }
    fn rectangles_overlap(left: PixelRect, right: PixelRect) -> bool {
        left.x() < right.x() + right.width()
            && right.x() < left.x() + left.width()
            && left.y() < right.y() + right.height()
            && right.y() < left.y() + left.height()
    }
}

/// Encoder for commands within one active render pass.
/// Repeated state settings are validated but only changes are recorded. Every
/// pass starts with fresh state, including after a previous pass used the same resources.
pub struct RenderPassEncoder<'encoder, 'r, 'data> {
    encoder: &'encoder mut CommandEncoder<'r, 'data>,
    target: TextureRef<'r>,
    target_format: super::TextureFormat,
    color_targets: [Option<TextureRef<'r>>; MAX_COLOR_ATTACHMENTS],
    color_formats: [Option<TextureFormat>; MAX_COLOR_ATTACHMENTS],
    depth_read_only: bool,
    depth_format: Option<TextureFormat>,
    area: PixelRect,
    pipeline: Option<RenderPipelineRef<'r>>,
    programmable_pipeline: Option<ProgrammableRenderPipelineRef<'r>>,
    bind_groups: [Option<BindGroupRef<'r>>; MAX_BIND_GROUPS],
    depth_target: Option<TextureRef<'r>>,
    used_resources: Vec<PendingWrite>,
    vertex_buffers: [Option<(BufferRef<'r>, u64)>; MAX_VERTEX_BUFFERS],
    index_buffer: Option<(BufferRef<'r>, u64, IndexFormat)>,
    texture: Option<TextureRef<'r>>,
    sampler: Option<SamplerRef<'r>>,
    uniforms: Option<DrawUniforms>,
    scissor: Option<Option<PixelRect>>,
    viewport: Option<Viewport>,
    blend_constant: Option<[f32; 4]>,
}

impl<'encoder, 'r, 'data> RenderPassEncoder<'encoder, 'r, 'data> {
    /// Set the render pipeline for subsequent draws.
    ///
    /// # Arguments
    ///
    /// * `pipeline` - Pipeline from this encoder's resource table.
    ///
    /// # Returns
    /// Success, or an error when the table differs, a required color/depth
    /// attachment format does not match, or command capacity is exhausted.
    /// A pipeline without depth state does not require a depth attachment.
    pub fn set_pipeline(&mut self, pipeline: RenderPipelineRef<'r>) -> Result<()> {
        let (target_format, depth_format, depth_write) =
            self.encoder
                .resources
                .with_pipeline(pipeline, |descriptor| {
                    (
                        descriptor.target_format(),
                        descriptor.depth_state().map(|depth| depth.format()),
                        descriptor
                            .depth_state()
                            .is_some_and(|depth| depth.write_enabled()),
                    )
                })?;
        if self.color_targets[1].is_some()
            || (self.depth_read_only && depth_write)
            || target_format != self.target_format
            || depth_format.is_some_and(|format| Some(format) != self.depth_format)
        {
            return Err(Error::PipelineTargetMismatch);
        }
        if self
            .pipeline
            .is_some_and(|current| current.id() == pipeline.id())
        {
            return Ok(());
        }
        self.encoder.push(Command::SetPipeline(pipeline))?;
        self.pipeline = Some(pipeline);
        self.programmable_pipeline = None;
        Ok(())
    }

    /// Set the vertex buffer and first vertex byte offset.
    ///
    /// # Arguments
    ///
    /// * `buffer` - `VERTEX` buffer from this encoder's resource table.
    /// * `offset` - Byte offset of vertex zero.
    ///
    /// # Returns
    /// Success, or an error for table mismatch, usage, range, or capacity.
    pub fn set_vertex_buffer(&mut self, buffer: BufferRef<'r>, offset: u64) -> Result<()> {
        let desc = self.encoder.resources.buffer(buffer)?;
        CommandEncoder::require_buffer_usage(desc.usage(), BufferUsage::VERTEX)?;
        if offset > desc.size() {
            return Err(Error::OutOfBounds);
        }
        if self.vertex_buffers[0].is_some_and(|(current, current_offset)| {
            current.id() == buffer.id() && current_offset == offset
        }) {
            return Ok(());
        }
        self.encoder
            .push(Command::SetVertexBuffer { buffer, offset })?;
        self.vertex_buffers[0] = Some((buffer, offset));
        Ok(())
    }

    /// Bind a numbered programmable vertex buffer. Slot zero is shared with
    /// the fixed pipeline's vertex binding.
    pub fn set_vertex_buffer_slot(
        &mut self,
        slot: u32,
        buffer: BufferRef<'r>,
        offset: u64,
    ) -> Result<()> {
        if slot as usize >= MAX_VERTEX_BUFFERS {
            return Err(Error::OutOfBounds);
        }
        if slot == 0 {
            return self.set_vertex_buffer(buffer, offset);
        }
        let desc = self.encoder.resources.buffer(buffer)?;
        CommandEncoder::require_buffer_usage(desc.usage(), BufferUsage::VERTEX)?;
        if offset > desc.size() {
            return Err(Error::OutOfBounds);
        }
        if self.vertex_buffers[slot as usize].is_some_and(|(current, current_offset)| {
            current.id() == buffer.id() && current_offset == offset
        }) {
            return Ok(());
        }
        self.encoder.push(Command::SetVertexBufferSlot {
            slot,
            buffer,
            offset,
        })?;
        self.vertex_buffers[slot as usize] = Some((buffer, offset));
        Ok(())
    }

    /// Set the index buffer, byte offset, and encoded index format.
    ///
    /// # Arguments
    ///
    /// * `buffer` - `INDEX` buffer from this encoder's resource table.
    /// * `offset` - Aligned byte offset of index zero.
    /// * `format` - Width of each encoded index.
    ///
    /// # Returns
    /// Success, or an error for table mismatch, usage, alignment, range, or capacity.
    pub fn set_index_buffer(
        &mut self,
        buffer: BufferRef<'r>,
        offset: u64,
        format: IndexFormat,
    ) -> Result<()> {
        let desc = self.encoder.resources.buffer(buffer)?;
        CommandEncoder::require_buffer_usage(desc.usage(), BufferUsage::INDEX)?;
        if offset > desc.size() {
            return Err(Error::OutOfBounds);
        }
        if !offset.is_multiple_of(format.byte_size()) {
            return Err(Error::InvalidValue);
        }
        if self
            .index_buffer
            .is_some_and(|(current, current_offset, current_format)| {
                current.id() == buffer.id() && current_offset == offset && current_format == format
            })
        {
            return Ok(());
        }
        self.encoder.push(Command::SetIndexBuffer {
            buffer,
            offset,
            format,
        })?;
        self.index_buffer = Some((buffer, offset, format));
        Ok(())
    }

    /// Set the sampled texture for a textured pipeline.
    ///
    /// # Arguments
    ///
    /// * `texture` - `SAMPLED` texture from this encoder's resource table.
    ///
    /// # Returns
    /// Success, or an error for usage, table mismatch, attachment feedback, or capacity.
    pub fn set_texture(&mut self, texture: TextureRef<'r>) -> Result<()> {
        let desc = self.encoder.resources.texture(texture)?;
        CommandEncoder::require_texture_usage(desc.usage(), TextureUsage::SAMPLED)?;
        if desc.array_layer_count() != 1 || desc.format() == TextureFormat::Depth32Float {
            return Err(Error::BindingLayoutMismatch);
        }
        if self.encoder.resources.same_texture(texture, self.target)? {
            return Err(Error::AttachmentFeedback);
        }
        if self
            .texture
            .is_some_and(|current| current.id() == texture.id())
        {
            return Ok(());
        }
        self.encoder.push(Command::SetTexture(texture))?;
        self.texture = Some(texture);
        Ok(())
    }

    /// Set the sampler for a textured pipeline.
    ///
    /// # Arguments
    ///
    /// * `sampler` - Sampler from this encoder's resource table.
    ///
    /// # Returns
    /// Success, or an error for table mismatch or capacity.
    pub fn set_sampler(&mut self, sampler: SamplerRef<'r>) -> Result<()> {
        if self.encoder.resources.sampler(sampler)?.compare().is_some() {
            return Err(Error::BindingLayoutMismatch);
        }
        if self
            .sampler
            .is_some_and(|current| current.id() == sampler.id())
        {
            return Ok(());
        }
        self.encoder.push(Command::SetSampler(sampler))?;
        self.sampler = Some(sampler);
        Ok(())
    }

    /// Set finite transform and color uniforms for subsequent draws.
    ///
    /// # Arguments
    ///
    /// * `uniforms` - General transform and finite color values.
    ///
    /// # Returns
    /// Success, or an allocation/capacity error.
    /// Select the logical multi-draw index for following draws.
    pub fn set_draw_index(&mut self, index: u32) -> Result<()> {
        self.encoder.push(Command::SetDrawIndex(index))
    }

    pub fn set_uniforms(&mut self, uniforms: DrawUniforms) -> Result<()> {
        if self.uniforms.is_some_and(|current| {
            current.transform().columns().map(f32::to_bits)
                == uniforms.transform().columns().map(f32::to_bits)
                && current.color().components().map(f32::to_bits)
                    == uniforms.color().components().map(f32::to_bits)
        }) {
            return Ok(());
        }
        self.encoder.push(Command::SetUniforms(uniforms))?;
        self.uniforms = Some(uniforms);
        Ok(())
    }

    /// Set or disable the scissor for subsequent draws.
    ///
    /// # Arguments
    ///
    /// * `scissor` - A rectangle wholly inside the pass area, or `None` to reset clipping to the pass render area.
    ///
    /// # Returns
    /// Success, or [`Error::OutOfBounds`] for a scissor outside the render area. `None` never permits drawing outside that area.
    pub fn set_scissor(&mut self, scissor: Option<PixelRect>) -> Result<()> {
        if let Some(scissor) = scissor
            && (scissor.x() < self.area.x()
                || scissor.y() < self.area.y()
                || scissor.x() + scissor.width() > self.area.x() + self.area.width()
                || scissor.y() + scissor.height() > self.area.y() + self.area.height())
        {
            return Err(Error::OutOfBounds);
        }
        if self.scissor == Some(scissor) {
            return Ok(());
        }
        self.encoder.push(Command::SetScissor(scissor))?;
        self.scissor = Some(scissor);
        Ok(())
    }

    /// Set the finite RGBA value read by the constant blend factors. It is zero
    /// at the start of a pass.
    pub fn set_blend_constant(&mut self, color: [f32; 4]) -> Result<()> {
        if color.iter().any(|component| !component.is_finite()) {
            return Err(Error::InvalidValue);
        }
        if self
            .blend_constant
            .is_some_and(|current| current.map(f32::to_bits) == color.map(f32::to_bits))
        {
            return Ok(());
        }
        self.encoder.push(Command::SetBlendConstant(color))?;
        self.blend_constant = Some(color);
        Ok(())
    }

    /// Set the viewport, which may extend past the color attachment.
    pub fn set_viewport(&mut self, viewport: Viewport) -> Result<()> {
        if self.viewport.is_some_and(|current| {
            current.components().map(f32::to_bits) == viewport.components().map(f32::to_bits)
        }) {
            return Ok(());
        }
        self.encoder.push(Command::SetViewport(viewport))?;
        self.viewport = Some(viewport);
        Ok(())
    }

    /// Record a non-indexed draw using the selected pipeline's topology.
    ///
    /// # Arguments
    ///
    /// * `vertex_count` - Positive multiple of three for lists, at least three for strips.
    /// * `first_vertex` - First vertex relative to the bound vertex buffer.
    ///
    /// # Returns
    /// Success, or an error for missing state, vertex range, texture bindings, or capacity.
    pub fn draw(&mut self, vertex_count: u32, first_vertex: u32) -> Result<()> {
        if self.programmable_pipeline.is_some() {
            return self.draw_programmable(vertex_count, first_vertex, 1, 0);
        }
        self.validate_draw(vertex_count)?;
        let sampled_texture = self.active_sampled_texture()?;
        let pipeline = self.pipeline.ok_or(Error::PipelineNotSet)?;
        let stride = self
            .encoder
            .resources
            .with_pipeline(pipeline, |descriptor| descriptor.vertex_buffer().stride())?;
        let (buffer, offset) = self.vertex_buffers[0].ok_or(Error::VertexBufferNotSet)?;
        let desc = self.encoder.resources.buffer(buffer)?;
        self.encoder
            .check_buffer_access(buffer, BufferAccess::Vertex)?;
        if offset % u64::from(stride) != 0 {
            return Err(Error::InvalidValue);
        }
        let vertices = u64::from(first_vertex)
            .checked_add(u64::from(vertex_count))
            .ok_or(Error::Overflow)?;
        let bytes = vertices
            .checked_mul(u64::from(stride))
            .ok_or(Error::Overflow)?;
        CommandEncoder::validate_byte_range(offset, bytes, desc.size())?;
        self.used_resources
            .try_reserve(2)
            .map_err(|_| Error::OutOfMemory)?;
        self.encoder.push(Command::Draw {
            vertex_count,
            first_vertex,
        })?;
        self.encoder
            .consume_access(PendingWrite::Buffer(buffer.id()));
        self.used_resources.push(PendingWrite::Buffer(buffer.id()));
        if let Some(texture) = sampled_texture {
            self.encoder
                .consume_access(PendingWrite::Texture(texture.id()));
            self.used_resources
                .push(PendingWrite::Texture(texture.id()));
        }
        Ok(())
    }

    /// Record an indexed draw using the selected pipeline's topology.
    ///
    /// # Arguments
    ///
    /// * `index_count` - Positive multiple of three for lists, at least three for strips.
    /// * `first_index` - First index relative to the bound index buffer.
    /// * `base_vertex` - Signed base vertex added by a future backend.
    ///
    /// # Returns
    /// Success, or an error for missing pipeline, vertex/index buffers, index range, bindings, or capacity. A future backend validates the maximum vertex addressed by opaque index data.
    pub fn draw_indexed(
        &mut self,
        index_count: u32,
        first_index: u32,
        base_vertex: i32,
    ) -> Result<()> {
        if self.programmable_pipeline.is_some() {
            return self.draw_indexed_programmable(index_count, first_index, base_vertex, 1, 0);
        }
        self.validate_draw(index_count)?;
        let sampled_texture = self.active_sampled_texture()?;
        let pipeline = self.pipeline.ok_or(Error::PipelineNotSet)?;
        let stride = self
            .encoder
            .resources
            .with_pipeline(pipeline, |descriptor| descriptor.vertex_buffer().stride())?;
        let (vertex_buffer, vertex_offset) =
            self.vertex_buffers[0].ok_or(Error::VertexBufferNotSet)?;
        let vertex_desc = self.encoder.resources.buffer(vertex_buffer)?;
        self.encoder
            .check_buffer_access(vertex_buffer, BufferAccess::Vertex)?;
        if vertex_offset % u64::from(stride) != 0 {
            return Err(Error::InvalidValue);
        }
        CommandEncoder::validate_byte_range(vertex_offset, u64::from(stride), vertex_desc.size())?;
        let (buffer, offset, format) = self.index_buffer.ok_or(Error::IndexBufferNotSet)?;
        let desc = self.encoder.resources.buffer(buffer)?;
        self.encoder
            .check_buffer_access(buffer, BufferAccess::Index)?;
        let indices = u64::from(first_index)
            .checked_add(u64::from(index_count))
            .ok_or(Error::Overflow)?;
        let bytes = indices
            .checked_mul(format.byte_size())
            .ok_or(Error::Overflow)?;
        CommandEncoder::validate_byte_range(offset, bytes, desc.size())?;
        self.used_resources
            .try_reserve(3)
            .map_err(|_| Error::OutOfMemory)?;
        self.encoder.push(Command::DrawIndexed {
            index_count,
            first_index,
            base_vertex,
        })?;
        self.encoder
            .consume_access(PendingWrite::Buffer(buffer.id()));
        self.encoder
            .consume_access(PendingWrite::Buffer(vertex_buffer.id()));
        self.used_resources.extend([
            PendingWrite::Buffer(buffer.id()),
            PendingWrite::Buffer(vertex_buffer.id()),
        ]);
        if let Some(texture) = sampled_texture {
            self.encoder
                .consume_access(PendingWrite::Texture(texture.id()));
            self.used_resources
                .push(PendingWrite::Texture(texture.id()));
        }
        Ok(())
    }

    /// End this render pass.
    ///
    /// # Returns
    /// Success, or an allocation/capacity error while recording the end command.
    pub fn end(self) -> Result<()> {
        self.encoder.push_end_render_pass()?;
        self.encoder.pass_open = false;
        Ok(())
    }

    fn active_sampled_texture(&self) -> Result<Option<TextureRef<'r>>> {
        let pipeline = self.pipeline.ok_or(Error::PipelineNotSet)?;
        let samples = self.encoder.resources.with_pipeline(pipeline, |desc| {
            matches!(
                desc.fragment(),
                FragmentProgram::Texture(_) | FragmentProgram::TextureVertexColor(_)
            )
        })?;
        Ok(if samples { self.texture } else { None })
    }

    fn validate_draw(&self, count: u32) -> Result<()> {
        let pipeline = self.pipeline.ok_or(Error::PipelineNotSet)?;
        let valid_count = self
            .encoder
            .resources
            .with_pipeline(pipeline, |descriptor| {
                descriptor.topology().accepts_count(count)
            })?;
        if !valid_count {
            return Err(Error::InvalidValue);
        }
        let fragment = self
            .encoder
            .resources
            .with_pipeline(pipeline, |descriptor| descriptor.fragment())?;
        self.uniforms.ok_or(Error::UniformsNotSet)?;
        if let Some(texture) = self.active_sampled_texture()? {
            self.encoder
                .check_texture_access(texture, TextureAccess::Sampled)?;
        }
        if matches!(
            fragment,
            FragmentProgram::Texture(_) | FragmentProgram::TextureVertexColor(_)
        ) && (self.texture.is_none() || self.sampler.is_none())
        {
            return Err(Error::TextureBindingNotSet);
        }
        Ok(())
    }
}

/// Finished, immutable logical command buffer with separate resource and data lifetimes.
pub struct CommandBuffer<'r, 'data> {
    pub(crate) resources: &'r ResourceTable,
    pub(crate) commands: CommandStorage<'r, 'data>,
}

impl<'r, 'data> CommandBuffer<'r, 'data> {
    /// Return the resource table that owns this buffer's references.
    ///
    /// # Returns
    ///
    /// The lifetime-branded resource table retained at finish time.
    pub const fn resources(&self) -> &'r ResourceTable {
        self.resources
    }

    /// Return the immutable ordered command stream.
    ///
    /// # Returns
    ///
    /// The validated command slice. Its resource references cannot be forged
    /// because their owner and index fields are not public.
    pub fn commands(&self) -> &[Command<'r, 'data>] {
        #[cfg(not(feature = "backend-abi"))]
        {
            &self.commands
        }
        #[cfg(feature = "backend-abi")]
        {
            self.commands.as_slice(self.resources)
        }
    }

    /// Return the number of recorded commands.
    ///
    /// # Returns
    /// The immutable command count without exposing resource identities.
    pub const fn command_count(&self) -> usize {
        self.commands.len()
    }
    /// Return whether no commands were recorded.
    ///
    /// # Returns
    /// `true` when the command buffer is empty.
    pub const fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }
}
