//! VirGL execution through Scarlet's GPU transport.

use alloc::{rc::Rc, sync::Arc, vec::Vec};
use core::cell::{Cell, RefCell};
use std::sync::Mutex;

use gpu_raw::{
    GPU_DEVICE_STATE_READY, GPU_EXECUTION_SUPPORT_QUEUE, GPU_IMAGE_FORMAT_BGRA8_UNORM,
    GPU_IMAGE_FORMAT_DEPTH32_FLOAT, GPU_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT,
    GPU_IMAGE_USAGE_PRESENTABLE, GPU_IMAGE_USAGE_RENDER_TARGET, GPU_IMAGE_USAGE_SAMPLED,
    GPU_IMAGE_USAGE_TRANSFER_DST, GPU_IMAGE_USAGE_TRANSFER_SRC, GPU_MAX_IMAGE_UPLOAD_SIZE,
    GPU_RESULT_SUCCESS, Gpu as RawGpu, GpuBuffer as RawBuffer, GpuCompletion,
    GpuContext as RawContext, GpuDialect as RawDialect, GpuImage as RawImage, GpuImageBgraRect,
    GpuQueryInfo, GpuQueue as RawQueue,
};
#[cfg(feature = "std")]
use scarlet_os::handle::{Handle, HandleError, HandleResult};
#[cfg(feature = "std")]
use scarlet_os::ipc::SharedMemory;
#[cfg(not(feature = "std"))]
use std::{
    handle::{Handle, HandleError, HandleResult},
    ipc::SharedMemory,
};

use crate::completion::SubmitMode;
use crate::dispatch::NativeScheduler;
use crate::driver::{
    IrAddressMode, IrBlendFactor, IrBlendOp, IrBlendState, IrBufferSource, IrBufferSpec,
    IrBufferUpdate, IrCompareFunction, IrConstantBuffer, IrCullMode, IrDraw, IrFilterMode,
    IrFragmentProgram, IrFrontFace, IrPipelineState, IrProgrammablePipeline, IrSamplerState,
    IrSubmission, IrTextureCopy, IrTextureFormat, IrTextureSpec, IrTextureUpload, IrUniforms,
    IrVertex, MAX_IR_VERTICES,
};
use crate::packets::UPLOAD_ARENA_COUNT;
use crate::{
    Capabilities, Color, CullMode, FrontFace, MAX_COMPOSITION_OPERATIONS, PipelineDesc,
    PipelineKind, PixelRect, SourceAlpha, VertexClip4Color3, Viewport,
};

const VIRGL_CCMD_CREATE_OBJECT: u32 = 1;
// The sampler view covers the whole allocation even when a descriptor exposes
// a smaller range; STK places several storage slices in one buffer.
pub(crate) const MAX_STORAGE_VIEW_BYTES: u64 = 1024 * 1024;
const VIRGL_CCMD_BIND_OBJECT: u32 = 2;
const VIRGL_CCMD_DESTROY_OBJECT: u32 = 3;
const VIRGL_CCMD_SET_VIEWPORT_STATE: u32 = 4;
const VIRGL_CCMD_SET_FRAMEBUFFER_STATE: u32 = 5;
const VIRGL_CCMD_SET_VERTEX_BUFFERS: u32 = 6;
const VIRGL_CCMD_CLEAR: u32 = 7;
const VIRGL_CCMD_DRAW_VBO: u32 = 8;
const VIRGL_CCMD_RESOURCE_INLINE_WRITE: u32 = 9;
const VIRGL_CCMD_SET_SAMPLER_VIEWS: u32 = 10;
const VIRGL_CCMD_SET_INDEX_BUFFER: u32 = 11;
const VIRGL_CCMD_RESOURCE_COPY_REGION: u32 = 17;
const VIRGL_CCMD_BLIT: u32 = 16;
const VIRGL_CCMD_SET_CONSTANT_BUFFER: u32 = 12;
const VIRGL_CCMD_SET_BLEND_COLOR: u32 = 14;
const VIRGL_CCMD_SET_SCISSOR_STATE: u32 = 15;
const VIRGL_CCMD_BIND_SAMPLER_STATES: u32 = 18;
const VIRGL_CCMD_BIND_SHADER: u32 = 31;
const VIRGL_CCMD_CLEAR_SURFACE: u32 = 62;

const VIRGL_OBJECT_BLEND: u32 = 1;
const VIRGL_OBJECT_RASTERIZER: u32 = 2;
const VIRGL_OBJECT_DSA: u32 = 3;
const VIRGL_OBJECT_SHADER: u32 = 4;
const VIRGL_OBJECT_VERTEX_ELEMENTS: u32 = 5;
const VIRGL_OBJECT_SAMPLER_VIEW: u32 = 6;
const VIRGL_OBJECT_SAMPLER_STATE: u32 = 7;
const VIRGL_OBJECT_SURFACE: u32 = 8;

const VIRGL_FORMAT_B8G8R8A8_UNORM: u32 = 1;
const VIRGL_FORMAT_Z32_FLOAT: u32 = 18;
const VIRGL_FORMAT_R32G32B32A32_FLOAT: u32 = 31;
#[cfg(feature = "programmable")]
const VIRGL_FORMAT_R32_FLOAT: u32 = 28;
const VIRGL_FORMAT_R32G32_FLOAT: u32 = 29;
#[cfg(feature = "programmable")]
const VIRGL_FORMAT_R32G32B32_FLOAT: u32 = 30;
const VIRGL_FORMAT_R8_UNORM: u32 = 64;
const VIRGL_FORMAT_R8G8_UNORM: u32 = 65;
#[cfg(feature = "programmable")]
const VIRGL_FORMAT_R8G8B8A8_UNORM: u32 = 67;
const PIPE_SHADER_VERTEX: u32 = 0;
const PIPE_SHADER_FRAGMENT: u32 = 1;
const VIRGL_SHADER_TOKEN_COUNT_HINT: u32 = 300;
const PIPE_PRIM_LINES: u32 = 1;
const PIPE_PRIM_LINE_STRIP: u32 = 3;
const PIPE_PRIM_TRIANGLES: u32 = 4;
const PIPE_PRIM_TRIANGLE_STRIP: u32 = 5;
const PIPE_PRIM_TRIANGLE_FAN: u32 = 6;
const PIPE_CLEAR_COLOR0: u32 = 1 << 2;
const PIPE_CLEAR_DEPTH: u32 = 1 << 0;

const SURFACE_HANDLE: u32 = 1;
const VERTEX_SHADER_HANDLE: u32 = 2;
const FRAGMENT_SHADER_HANDLE: u32 = 3;
const VERTEX_ELEMENTS_HANDLE: u32 = 4;
const BLEND_HANDLE: u32 = 5;
const RASTERIZER_HANDLE: u32 = 6;
const COMPOSITION_BLEND_HANDLE: u32 = 16;
const COMPOSITION_RASTERIZER_HANDLE: u32 = 17;
const COMPOSITION_VERTEX_SHADER_HANDLE: u32 = 18;
const COMPOSITION_TEXTURE_ALPHA_SHADER_HANDLE: u32 = 19;
const COMPOSITION_TEXTURE_OPAQUE_SHADER_HANDLE: u32 = 20;
const COMPOSITION_SOLID_SHADER_HANDLE: u32 = 21;
const COMPOSITION_VERTEX_ELEMENTS_HANDLE: u32 = 22;
const COMPOSITION_SAMPLER_STATE_HANDLE: u32 = 23;
const FIRST_DYNAMIC_OBJECT_HANDLE: u32 = 64;
const VIRGL_RASTERIZER_DEPTH_CLIP: u32 = 1 << 1;
const VIRGL_RASTERIZER_SCISSOR: u32 = 1 << 14;
const VIRGL_RASTERIZER_CULL_FACE_SHIFT: u32 = 8;
const VIRGL_RASTERIZER_FRONT_CCW: u32 = 1 << 15;
const VIRGL_BLEND_ENABLE: u32 = 1;
const VIRGL_BLEND_RGB_SRC_FACTOR_SHIFT: u32 = 4;
const VIRGL_BLEND_RGB_DST_FACTOR_SHIFT: u32 = 9;
const VIRGL_BLEND_ALPHA_SRC_FACTOR_SHIFT: u32 = 17;
const VIRGL_BLEND_ALPHA_DST_FACTOR_SHIFT: u32 = 22;
const VIRGL_BLEND_COLORMASK_SHIFT: u32 = 27;
const PIPE_BLENDFACTOR_ONE: u32 = 1;
const PIPE_BLENDFACTOR_SRC_COLOR: u32 = 2;
const PIPE_BLENDFACTOR_DST_COLOR: u32 = 5;
const PIPE_BLENDFACTOR_INV_SRC_COLOR: u32 = 18;
const PIPE_BLENDFACTOR_INV_DST_COLOR: u32 = 21;
const PIPE_BLENDFACTOR_SRC_ALPHA: u32 = 3;
const PIPE_BLENDFACTOR_DST_ALPHA: u32 = 4;
const PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE: u32 = 6;
const PIPE_BLENDFACTOR_CONST_COLOR: u32 = 7;
const PIPE_BLENDFACTOR_CONST_ALPHA: u32 = 8;
const PIPE_BLENDFACTOR_INV_CONST_COLOR: u32 = 0x17;
const PIPE_BLENDFACTOR_INV_CONST_ALPHA: u32 = 0x18;
const PIPE_BLENDFACTOR_ZERO: u32 = 0x11;
const PIPE_BLENDFACTOR_INV_SRC_ALPHA: u32 = 19;
const PIPE_BLENDFACTOR_INV_DST_ALPHA: u32 = 20;
const PIPE_BLEND_ADD: u32 = 0;
const PIPE_BLEND_SUBTRACT: u32 = 1;
const PIPE_BLEND_REVERSE_SUBTRACT: u32 = 2;
const PIPE_TEX_WRAP_REPEAT: u32 = 0;
const PIPE_TEX_WRAP_CLAMP_TO_EDGE: u32 = 2;
const PIPE_TEX_WRAP_CLAMP_TO_BORDER: u32 = 3;
const PIPE_TEX_WRAP_MIRROR_REPEAT: u32 = 4;
const PIPE_TEX_FILTER_NEAREST: u32 = 0;
const PIPE_TEX_FILTER_LINEAR: u32 = 1;
const PIPE_TEX_MIPFILTER_NONE: u32 = 2;
const PIPE_SWIZZLE_X: u32 = 0;
const PIPE_SWIZZLE_Y: u32 = 1;
const PIPE_SWIZZLE_Z: u32 = 2;
const PIPE_SWIZZLE_W: u32 = 3;
const IR_VERTEX_BUFFER_BYTES: usize = MAX_IR_VERTICES * 10 * core::mem::size_of::<f32>();
const IR_BUFFER_SLOTS: usize = crate::ir::MAX_BUFFERS;
const IR_TEXTURE_SLOTS: usize = crate::ir::MAX_TEXTURES;
const IR_SAMPLER_SLOTS: usize = crate::ir::MAX_SAMPLERS;
pub(crate) const IR_PROGRAMMABLE_PIPELINE_OFFSET: usize = crate::ir::MAX_RENDER_PIPELINES;
const IR_PROGRAMMABLE_PIPELINE_SLOTS: usize = crate::ir::MAX_PROGRAMMABLE_RENDER_PIPELINES;
const IR_PIPELINE_SLOTS: usize = IR_PROGRAMMABLE_PIPELINE_OFFSET + IR_PROGRAMMABLE_PIPELINE_SLOTS;
// Internal transfer draws cannot collide with public IR resource slots.
const IR_BLIT_PIPELINE_SLOT: usize = IR_PIPELINE_SLOTS;
const IR_BLIT_SAMPLER_SLOT: usize = IR_SAMPLER_SLOTS;

fn programmable_pipeline_alias(slot: usize) -> HandleResult<usize> {
    if slot >= IR_PROGRAMMABLE_PIPELINE_SLOTS {
        return Err(HandleError::InvalidParameter);
    }
    Ok(IR_PROGRAMMABLE_PIPELINE_OFFSET + slot)
}

type SharedScheduler = Rc<RefCell<Option<Arc<NativeScheduler>>>>;

pub(crate) fn wait_scheduled(scheduler: &SharedScheduler) -> HandleResult<()> {
    let scheduler = scheduler.borrow().clone();
    scheduler
        .as_ref()
        .map_or(Ok(()), |scheduler| scheduler.wait_idle())
}

#[cfg(feature = "backend-abi")]
fn poll_scheduled(scheduler: &SharedScheduler, cleanup_failed: &Cell<bool>) -> HandleResult<bool> {
    if cleanup_failed.get() {
        return Err(HandleError::SystemError(-1));
    }
    scheduler
        .borrow()
        .as_ref()
        .map_or(Ok(true), |scheduler| scheduler.is_idle())
}

#[derive(Clone, Copy)]
struct FramebufferOrientation {
    origin_upper_left: bool,
}

impl FramebufferOrientation {
    const UPPER_LEFT: Self = Self {
        origin_upper_left: true,
    };

    fn viewport_scale_y(self, height: u32) -> f32 {
        let scale = height as f32 / 2.0;
        if self.origin_upper_left {
            -scale
        } else {
            scale
        }
    }
}

const COMPOSITION_VERTEX_SHADER: &str = "VERT\n\
DCL IN[0]\n\
DCL IN[1]\n\
DCL IN[2]\n\
DCL OUT[0], POSITION\n\
DCL OUT[1], GENERIC[0]\n\
DCL OUT[2], COLOR\n\
  0: MOV OUT[0], IN[0]\n\
  1: MOV OUT[1], IN[1]\n\
  2: MOV OUT[2], IN[2]\n\
  3: END\n";

const COMPOSITION_TEXTURE_ALPHA_SHADER: &str = "FRAG\n\
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n\
DCL IN[0], GENERIC[0], PERSPECTIVE\n\
DCL IN[1], COLOR, PERSPECTIVE\n\
DCL SAMP[0]\n\
DCL SVIEW[0], 2D, FLOAT\n\
DCL OUT[0], COLOR\n\
DCL TEMP[0]\n\
  0: TEX TEMP[0], IN[0], SAMP[0], 2D\n\
  1: MOV OUT[0].xyz, TEMP[0].xyzx\n\
  2: MUL OUT[0].w, TEMP[0].wwww, IN[1].wwww\n\
  3: END\n";

const COMPOSITION_TEXTURE_OPAQUE_SHADER: &str = "FRAG\n\
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n\
DCL IN[0], GENERIC[0], PERSPECTIVE\n\
DCL IN[1], COLOR, PERSPECTIVE\n\
DCL SAMP[0]\n\
DCL SVIEW[0], 2D, FLOAT\n\
DCL OUT[0], COLOR\n\
DCL TEMP[0]\n\
  0: TEX TEMP[0], IN[0], SAMP[0], 2D\n\
  1: MOV OUT[0].xyz, TEMP[0].xyzx\n\
  2: MOV OUT[0].w, IN[1].wwww\n\
  3: END\n";

const COMPOSITION_SOLID_SHADER: &str = "FRAG\n\
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n\
DCL IN[1], COLOR, PERSPECTIVE\n\
DCL OUT[0], COLOR\n\
   0: MOV OUT[0], IN[1]\n\
   1: END\n";

const IR_VERTEX_SHADER: &str = "VERT\n\
DCL IN[0]\n\
DCL IN[1]\n\
DCL IN[2]\n\
DCL CONST[0..3]\n\
DCL OUT[0], POSITION\n\
DCL OUT[1], COLOR\n\
DCL OUT[2], GENERIC[0]\n\
DCL TEMP[0]\n\
  0: MUL TEMP[0], CONST[0], IN[0].xxxx\n\
  1: MAD TEMP[0], CONST[1], IN[0].yyyy, TEMP[0]\n\
  2: MAD TEMP[0], CONST[2], IN[0].zzzz, TEMP[0]\n\
  3: MAD OUT[0], CONST[3], IN[0].wwww, TEMP[0]\n\
  4: MOV OUT[1], IN[1]\n\
  5: MOV OUT[2], IN[2]\n\
  6: END\n";

const IR_SOLID_FRAGMENT_SHADER: &str = "FRAG\n\
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n\
DCL CONST[0]\n\
DCL OUT[0], COLOR\n\
  0: MOV OUT[0], CONST[0]\n\
  1: END\n";

const IR_VERTEX_COLOR_FRAGMENT_SHADER: &str = "FRAG\n\
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n\
DCL IN[0], COLOR, PERSPECTIVE\n\
DCL CONST[0]\n\
DCL OUT[0], COLOR\n\
  0: MUL OUT[0], IN[0], CONST[0]\n\
  1: END\n";

const IR_TEXTURE_RGBA_FRAGMENT_SHADER: &str = "FRAG\n\
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n\
DCL IN[0], GENERIC[0], PERSPECTIVE\n\
DCL CONST[0]\n\
DCL SAMP[0]\n\
DCL SVIEW[0], 2D, FLOAT\n\
DCL OUT[0], COLOR\n\
DCL TEMP[0]\n\
  0: TEX TEMP[0], IN[0], SAMP[0], 2D\n\
  1: MUL OUT[0], TEMP[0], CONST[0]\n\
  2: END\n";

const IR_TEXTURE_RGB_IGNORE_ALPHA_FRAGMENT_SHADER: &str = "FRAG\n\
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n\
DCL IN[0], GENERIC[0], PERSPECTIVE\n\
DCL CONST[0]\n\
DCL SAMP[0]\n\
DCL SVIEW[0], 2D, FLOAT\n\
DCL OUT[0], COLOR\n\
DCL TEMP[0]\n\
  0: TEX TEMP[0], IN[0], SAMP[0], 2D\n\
  1: MUL OUT[0].xyz, TEMP[0].xyzx, CONST[0].xyzx\n\
  2: MOV OUT[0].w, CONST[0].wwww\n\
  3: END\n";

const IR_TEXTURE_ALPHA_MASK_FRAGMENT_SHADER: &str = "FRAG\n\
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n\
DCL IN[0], GENERIC[0], PERSPECTIVE\n\
DCL CONST[0]\n\
DCL SAMP[0]\n\
DCL SVIEW[0], 2D, FLOAT\n\
DCL OUT[0], COLOR\n\
DCL TEMP[0]\n\
  0: TEX TEMP[0], IN[0], SAMP[0], 2D\n\
  1: MOV OUT[0].xyz, CONST[0].xyzx\n\
  2: MUL OUT[0].w, TEMP[0].wwww, CONST[0].wwww\n\
  3: END\n";

const IR_TEXTURE_VERTEX_COLOR_RGBA_FRAGMENT_SHADER: &str = "FRAG\n\
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n\
DCL IN[0], GENERIC[0], PERSPECTIVE\n\
DCL IN[1], COLOR, PERSPECTIVE\n\
DCL CONST[0]\n\
DCL SAMP[0]\n\
DCL SVIEW[0], 2D, FLOAT\n\
DCL OUT[0], COLOR\n\
DCL TEMP[0]\n\
  0: TEX TEMP[0], IN[0], SAMP[0], 2D\n\
  1: MUL TEMP[0], TEMP[0], IN[1]\n\
  2: MUL OUT[0], TEMP[0], CONST[0]\n\
  3: END\n";

const IR_TEXTURE_VERTEX_COLOR_RGB_IGNORE_ALPHA_FRAGMENT_SHADER: &str = "FRAG\n\
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n\
DCL IN[0], GENERIC[0], PERSPECTIVE\n\
DCL IN[1], COLOR, PERSPECTIVE\n\
DCL CONST[0]\n\
DCL SAMP[0]\n\
DCL SVIEW[0], 2D, FLOAT\n\
DCL OUT[0], COLOR\n\
DCL TEMP[0]\n\
  0: TEX TEMP[0], IN[0], SAMP[0], 2D\n\
  1: MUL TEMP[0].xyz, TEMP[0].xyzx, IN[1].xyzx\n\
  2: MUL OUT[0].xyz, TEMP[0].xyzx, CONST[0].xyzx\n\
  3: MOV OUT[0].w, CONST[0].wwww\n\
  4: END\n";

const IR_TEXTURE_VERTEX_COLOR_ALPHA_MASK_FRAGMENT_SHADER: &str = "FRAG\n\
PROPERTY FS_COLOR0_WRITES_ALL_CBUFS 1\n\
DCL IN[0], GENERIC[0], PERSPECTIVE\n\
DCL IN[1], COLOR, PERSPECTIVE\n\
DCL CONST[0]\n\
DCL SAMP[0]\n\
DCL SVIEW[0], 2D, FLOAT\n\
DCL OUT[0], COLOR\n\
DCL TEMP[0]\n\
  0: TEX TEMP[0], IN[0], SAMP[0], 2D\n\
  1: MUL OUT[0].xyz, IN[1].xyzx, CONST[0].xyzx\n\
  2: MUL TEMP[0].w, TEMP[0].wwww, IN[1].wwww\n\
  3: MUL OUT[0].w, TEMP[0].wwww, CONST[0].wwww\n\
  4: END\n";

pub(crate) struct Device {
    pub(crate) raw: RawGpu,
    dialect: RawDialect,
    capabilities: Capabilities,
    #[cfg(all(feature = "std", feature = "programmable"))]
    pub(crate) compute_supported: Cell<Option<bool>>,
}

impl Device {
    /// Return whether already-queried GPU information selects VirGL execution.
    ///
    /// # Arguments
    ///
    /// * `info` - Information returned from the same [`RawGpu`] connection.
    ///
    /// # Returns
    ///
    /// `true` only when the ready GPU reports Scarlet's VirtIO GPU backend and
    /// supports queue execution.
    pub(crate) fn supports(info: &GpuQueryInfo) -> bool {
        info.result == GPU_RESULT_SUCCESS
            && info.device_state == GPU_DEVICE_STATE_READY
            && crate::matches_backend_id(info.backend_id_bytes())
            && info.execution_support & GPU_EXECUTION_SUPPORT_QUEUE != 0
    }

    /// Adopt an already-opened compatible GPU connection.
    ///
    /// # Arguments
    ///
    /// * `raw` - Owning GPU connection used to retrieve `info`.
    /// * `info` - GPU information returned by `raw`.
    ///
    /// # Returns
    ///
    /// A VirGL device, or [`HandleError::Unsupported`] when the GPU is not a
    /// compatible Scarlet VirtIO GPU device.
    pub(crate) fn from_gpu(raw: RawGpu, info: GpuQueryInfo) -> HandleResult<Self> {
        if !Self::supports(&info) {
            return Err(HandleError::Unsupported);
        }

        let capabilities = Capabilities::from_query_info(&info);
        let dialect = raw.query_dialect(0)?;
        Ok(Self {
            raw,
            dialect,
            capabilities,
            #[cfg(all(feature = "std", feature = "programmable"))]
            compute_supported: Cell::new(None),
        })
    }

    pub(crate) fn open(path: &str) -> HandleResult<Self> {
        let raw = RawGpu::open(path)?;
        let info = raw.query_info()?;
        Self::from_gpu(raw, info)
    }

    pub(crate) const fn capabilities(&self) -> Capabilities {
        self.capabilities
    }

    pub(crate) fn create_context(self: &Rc<Self>) -> HandleResult<Context> {
        Ok(Context {
            device: Rc::clone(self),
            raw: Rc::new(self.raw.create_context(&self.dialect)?),
            cleanup_failed: Rc::new(Cell::new(false)),
            next_object_handle: Cell::new(FIRST_DYNAMIC_OBJECT_HANDLE),
            scheduler: Rc::new(RefCell::new(None)),
            #[cfg(feature = "std")]
            queries: Default::default(),
        })
    }
}

pub(crate) struct Context {
    pub(crate) device: Rc<Device>,
    pub(crate) raw: Rc<RawContext>,
    cleanup_failed: Rc<Cell<bool>>,
    next_object_handle: Cell<u32>,
    pub(crate) scheduler: SharedScheduler,
    #[cfg(feature = "std")]
    pub(crate) queries: crate::queries::Scopes,
}

impl Context {
    #[cfg(feature = "std")]
    pub(crate) fn timestamp_ns(&self) -> HandleResult<u64> {
        use scarlet_os::handle::capability::memory_mapping::{MemoryMappingOps, flags, prot};
        wait_scheduled(&self.scheduler)?;
        let handle = self.allocate_object_handle()?;
        let buffer = self.device.raw.create_buffer(
            4096,
            gpu_raw::GPU_BUFFER_FLAG_CPU_VISIBLE | gpu_raw::GPU_BUFFER_FLAG_QUERY_RESULT,
        )?;
        let token = self.raw.attach_buffer(&buffer)?;
        let mapped = (|| {
            let resource = resource_id_from_token(token)?;
            let mapping = buffer.as_handle().as_memory_mapping()?;
            // SAFETY: this fresh mapping is private to the query operation.
            // GPU-written scalars are accessed with volatile reads below.
            let address =
                unsafe { mapping.mmap(0, 4096, prot::READ | prot::WRITE, flags::SHARED, 0) }
                    .map_err(|_| HandleError::OutOfResources)?;
            Ok((resource, address))
        })();
        let (resource, address) = match mapped {
            Ok(mapping) => mapping,
            Err(error) => {
                let _ = self.raw.detach_buffer(&buffer);
                return Err(error);
            }
        };
        let result = (|| {
            let mut commands = Vec::new();
            // VirGL query object: VIRGL_QUERY_TIMESTAMP=2 (not modern Gallium enum values), 64-bit result at offset 8.
            push_dword(
                &mut commands,
                command_header(VIRGL_CCMD_CREATE_OBJECT, 9, 4),
            );
            for value in [handle, 2, 0, resource] {
                push_dword(&mut commands, value);
            }
            push_dword(&mut commands, command_header(20, 0, 1));
            push_dword(&mut commands, handle);
            push_dword(&mut commands, command_header(21, 0, 2));
            push_dword(&mut commands, handle);
            push_dword(&mut commands, 1);
            self.raw.create_queue()?.submit(&commands)?;
            let mut transfer = Vec::new();
            push_dword(&mut transfer, command_header(43, 0, 13));
            for value in [resource, 0, 0, 0, 0, 0, 0, 0, 16, 1, 1, 0, 2] {
                push_dword(&mut transfer, value);
            }
            for _ in 0..100 {
                self.raw.create_queue()?.submit(&transfer)?;
                // SAFETY: the 16-byte query result lies within the live mapping.
                if unsafe { core::ptr::read_volatile(address as *const u32) } == 1 {
                    let value = unsafe { core::ptr::read_volatile((address + 8) as *const u64) };
                    // Some host GL implementations expose timer queries yet
                    // return a permanently zero counter. Do not advertise a clock.
                    return if value == 0 {
                        Err(HandleError::Unsupported)
                    } else {
                        Ok(value)
                    };
                }
                std::thread::sleep(core::time::Duration::from_millis(1));
            }
            Err(HandleError::Unsupported)
        })();
        let mut destroy = Vec::new();
        push_destroy_object(&mut destroy, 9, handle);
        let cleanup = self
            .raw
            .create_queue()
            .and_then(|q| q.submit(&destroy).map(|_| ()));
        // SAFETY: all query/transfer calls have returned and no references exist.
        let unmapped = unsafe { MemoryMappingOps::munmap(address, 4096) };
        let detached = self.raw.detach_buffer(&buffer);
        cleanup?;
        unmapped.map_err(|_| HandleError::OutOfResources)?;
        detached?;
        result
    }

    #[cfg(feature = "backend-abi")]
    pub(crate) fn is_idle(&self) -> HandleResult<bool> {
        // Poll the existing dispatch state directly. Creating a temporary
        // rendering queue here allocates/attaches a private VBO, and dropping
        // that queue must wait for GPU retirement before detaching it.
        poll_scheduled(&self.scheduler, &self.cleanup_failed)
    }

    pub(crate) fn cleanup_failed(&self) -> bool {
        self.cleanup_failed.get()
    }
    pub(crate) fn abandon_cleanup(&self) {
        self.cleanup_failed.set(true);
    }

    pub(crate) fn retire_ir_resources(&self, resources: &mut IrResources) -> HandleResult<()> {
        let result = resources.retire(self);
        if result.is_err() {
            self.abandon_cleanup();
        }
        result
    }

    pub(crate) fn capabilities(&self) -> Capabilities {
        self.device.capabilities
    }

    pub(crate) fn create_image(&self, width: u32, height: u32) -> HandleResult<Image> {
        if width == 0 || height == 0 {
            return Err(HandleError::InvalidParameter);
        }

        let raw = self.device.raw.create_image(width, height)?;
        let resource_id = resource_id_from_token(self.raw.attach_image(&raw)?)?;
        Ok(Image {
            raw,
            resource_id,
            context_handle: self.handle_id(),
            orientation: FramebufferOrientation::UPPER_LEFT,
            width,
            height,
            composition_surface_handle: self.allocate_object_handle()?,
            composition_surface_initialized: Cell::new(false),
            ir_surface_handle: self.allocate_object_handle()?,
            ir_surface_initialized: Cell::new(false),
        })
    }

    pub(crate) fn create_shared_image(&self, width: u32, height: u32) -> HandleResult<Image> {
        if width == 0 || height == 0 {
            return Err(HandleError::InvalidParameter);
        }

        let raw = self.device.raw.create_image_with_usage(
            width,
            height,
            GPU_IMAGE_USAGE_RENDER_TARGET
                | GPU_IMAGE_USAGE_PRESENTABLE
                | GPU_IMAGE_USAGE_SAMPLED
                | GPU_IMAGE_USAGE_TRANSFER_SRC
                | GPU_IMAGE_USAGE_TRANSFER_DST,
        )?;
        let resource_id = resource_id_from_token(self.raw.attach_image(&raw)?)?;
        Ok(Image {
            raw,
            resource_id,
            context_handle: self.handle_id(),
            orientation: FramebufferOrientation::UPPER_LEFT,
            width,
            height,
            composition_surface_handle: self.allocate_object_handle()?,
            composition_surface_initialized: Cell::new(false),
            ir_surface_handle: self.allocate_object_handle()?,
            ir_surface_initialized: Cell::new(false),
        })
    }

    pub(crate) fn create_sampled_bgra_texture(
        &self,
        width: u32,
        height: u32,
    ) -> HandleResult<Texture> {
        if width == 0 || height == 0 {
            return Err(HandleError::InvalidParameter);
        }
        if !self.device.capabilities.supports_image_upload() {
            return Err(HandleError::Unsupported);
        }
        let raw = self.device.raw.create_image_with_usage(
            width,
            height,
            GPU_IMAGE_USAGE_SAMPLED | GPU_IMAGE_USAGE_TRANSFER_DST,
        )?;
        let resource_id = resource_id_from_token(self.raw.attach_image(&raw)?)?;
        Ok(Texture {
            raw,
            resource_id,
            width,
            height,
            context_handle: self.handle_id(),
            sampler_view_handle: self.allocate_object_handle()?,
            sampler_view_initialized: Cell::new(false),
            r8_sampler_view_handle: 0,
            ir_surface_handle: self.allocate_object_handle()?,
            ir_surface_initialized: Cell::new(false),
        })
    }

    pub(crate) fn create_imported_bgra_texture(
        &self,
        shared_memory: &SharedMemory,
        width: u32,
        height: u32,
        shm_offset: usize,
        source_stride: u32,
    ) -> HandleResult<Texture> {
        if width == 0 || height == 0 || !self.device.capabilities.supports_image_upload() {
            return Err(HandleError::InvalidParameter);
        }
        let shm_offset = u64::try_from(shm_offset).map_err(|_| HandleError::InvalidParameter)?;
        let raw = self.device.raw.create_imported_bgra_image(
            shared_memory,
            width,
            height,
            shm_offset,
            source_stride,
        )?;
        let resource_id = resource_id_from_token(self.raw.attach_image(&raw)?)?;
        Ok(Texture {
            raw,
            resource_id,
            width,
            height,
            context_handle: self.handle_id(),
            sampler_view_handle: self.allocate_object_handle()?,
            sampler_view_initialized: Cell::new(false),
            r8_sampler_view_handle: 0,
            ir_surface_handle: self.allocate_object_handle()?,
            ir_surface_initialized: Cell::new(false),
        })
    }

    pub(crate) fn import_shared_bgra_texture(
        &self,
        handle: Handle,
    ) -> HandleResult<(Texture, u32, u32)> {
        let transferred_handle = handle.as_raw();
        let raw = RawImage::from_handle(handle).inspect_err(|error| {
            #[cfg(feature = "std")]
            std::eprintln!("[SGFX import] stage=adopt_image context={} transferred_handle={transferred_handle} error={error:?}", self.handle_id());
        })?;
        let info = raw.query().inspect_err(|error| {
            #[cfg(feature = "std")]
            std::eprintln!("[SGFX import] stage=query_image context={} transferred_handle={transferred_handle} error={error:?}", self.handle_id());
        })?;
        if info.format != gpu_raw::GPU_IMAGE_FORMAT_BGRA8_UNORM
            || info.usage & GPU_IMAGE_USAGE_SAMPLED == 0
            || info.width == 0
            || info.height == 0
        {
            #[cfg(feature = "std")]
            std::eprintln!(
                "[SGFX import] stage=validate_image context={} transferred_handle={transferred_handle} info={info:?}",
                self.handle_id()
            );
            return Err(HandleError::InvalidParameter);
        }
        let resource_id = resource_id_from_token(self.raw.attach_image(&raw).inspect_err(|error| {
            #[cfg(feature = "std")]
            std::eprintln!("[SGFX import] stage=attach_image context={} transferred_handle={transferred_handle} info={info:?} error={error:?}", self.handle_id());
        })?)?;
        let texture = Texture {
            raw,
            resource_id,
            width: info.width,
            height: info.height,
            context_handle: self.handle_id(),
            sampler_view_handle: self.allocate_object_handle()?,
            sampler_view_initialized: Cell::new(false),
            r8_sampler_view_handle: 0,
            ir_surface_handle: self.allocate_object_handle()?,
            ir_surface_initialized: Cell::new(false),
        };
        Ok((texture, info.width, info.height))
    }

    pub(crate) fn upload_texture_bgra(
        &self,
        texture: &Texture,
        pixels: &[u8],
        source_stride: u32,
        damage: PixelRect,
    ) -> HandleResult<()> {
        if texture.context_handle != self.handle_id()
            || !damage.is_within(texture.width, texture.height)
        {
            return Err(HandleError::InvalidParameter);
        }
        wait_scheduled(&self.scheduler)?;
        self.raw.upload_image_bgra(
            &texture.raw,
            pixels,
            source_stride,
            GpuImageBgraRect::new(damage.x(), damage.y(), damage.width(), damage.height()),
        )
    }

    fn create_ir_texture(&self, spec: IrTextureSpec) -> HandleResult<Texture> {
        if spec.width == 0 || spec.height == 0 || spec.present {
            return Err(HandleError::InvalidParameter);
        }
        let mut usage = 0;
        if spec.render_attachment {
            usage |= GPU_IMAGE_USAGE_RENDER_TARGET;
        }
        if spec.sampled {
            usage |= GPU_IMAGE_USAGE_SAMPLED;
        }
        if spec.copy_destination {
            usage |= GPU_IMAGE_USAGE_TRANSFER_DST;
        }
        if matches!(spec.format, IrTextureFormat::Depth32Float) {
            usage &= !GPU_IMAGE_USAGE_RENDER_TARGET;
            usage |= GPU_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT;
        }
        usage |= GPU_IMAGE_USAGE_TRANSFER_SRC;
        if usage == 0 {
            return Err(HandleError::InvalidParameter);
        }
        if matches!(
            spec.format,
            IrTextureFormat::Rgba16Float | IrTextureFormat::Rgba32Float
        ) && !self.capabilities().supports_float_color()
        {
            return Err(HandleError::Unsupported);
        }
        let storage_format = spec
            .format
            .storage_format(self.capabilities().supports_native_narrow_color());
        let format = match storage_format {
            IrTextureFormat::R8 => gpu_raw::GPU_IMAGE_FORMAT_R8_UNORM,
            IrTextureFormat::Rg8 => gpu_raw::GPU_IMAGE_FORMAT_RG8_UNORM,
            IrTextureFormat::Depth32Float => GPU_IMAGE_FORMAT_DEPTH32_FLOAT,
            IrTextureFormat::Rgba16Float => 6, // GPU_IMAGE_FORMAT_RGBA16_FLOAT
            IrTextureFormat::Rgba32Float => 7, // GPU_IMAGE_FORMAT_RGBA32_FLOAT
            _ => GPU_IMAGE_FORMAT_BGRA8_UNORM,
        };
        let raw = self.device.raw.create_layered_image_with_format_and_usage(
            format,
            spec.width,
            spec.height,
            usage,
            spec.mip_levels,
            spec.array_layers,
            spec.cube,
        ).inspect_err(|_error| {
            #[cfg(feature = "std")]
            if std::env::var_os("SGFX_VULKAN_TRACE").is_some() {
                std::eprintln!("[SGFX native] image allocation failed: slot={} extent={}x{} layers={} mips={} format={format} error={_error:?}", spec.slot, spec.width, spec.height, spec.array_layers, spec.mip_levels);
            }
        })?;
        let resource_id = resource_id_from_token(self.raw.attach_image(&raw).inspect_err(|_error| {
            #[cfg(feature = "std")]
            if std::env::var_os("SGFX_VULKAN_TRACE").is_some() {
                std::eprintln!("[SGFX native] image attachment failed: slot={} extent={}x{} error={_error:?}", spec.slot, spec.width, spec.height);
            }
        })?)?;
        Ok(Texture {
            raw,
            resource_id,
            width: spec.width,
            height: spec.height,
            context_handle: self.handle_id(),
            sampler_view_handle: self.allocate_object_handle()?,
            sampler_view_initialized: Cell::new(false),
            r8_sampler_view_handle: if spec.format == IrTextureFormat::R8 {
                self.allocate_object_handle()?
            } else {
                0
            },
            ir_surface_handle: self.allocate_object_handle()?,
            ir_surface_initialized: Cell::new(false),
        })
    }

    pub(crate) fn transfer_imported_bgra_rect(
        &self,
        texture: &Texture,
        damage: PixelRect,
    ) -> HandleResult<()> {
        if texture.context_handle != self.handle_id()
            || !damage.is_within(texture.width, texture.height)
        {
            return Err(HandleError::InvalidParameter);
        }
        wait_scheduled(&self.scheduler)?;
        self.raw.transfer_imported_image_bgra(
            &texture.raw,
            GpuImageBgraRect::new(damage.x(), damage.y(), damage.width(), damage.height()),
        )
    }

    pub(crate) fn readback_image_bgra(
        &self,
        image: &Image,
        destination: &mut [u8],
        destination_stride: u32,
        rect: PixelRect,
    ) -> HandleResult<()> {
        if image.context_handle != self.handle_id()
            || !rect.is_within(image.width, image.height)
            || !self.device.capabilities.supports_image_readback()
        {
            return Err(HandleError::InvalidParameter);
        }
        let row_bytes = usize::try_from(rect.width())
            .ok()
            .and_then(|width| width.checked_mul(4))
            .ok_or(HandleError::InvalidParameter)?;
        let max_rows = usize::try_from(GPU_MAX_IMAGE_UPLOAD_SIZE)
            .ok()
            .and_then(|maximum| maximum.checked_div(row_bytes))
            .and_then(|rows| u32::try_from(rows).ok())
            .filter(|rows| *rows != 0)
            .ok_or(HandleError::InvalidParameter)?;

        wait_scheduled(&self.scheduler)?;
        let mut y = rect.y();
        let mut remaining = rect.height();
        while remaining != 0 {
            let height = remaining.min(max_rows);
            self.raw.readback_image_bgra(
                &image.raw,
                destination,
                destination_stride,
                GpuImageBgraRect::new(rect.x(), y, rect.width(), height),
            )?;
            y = y.checked_add(height).ok_or(HandleError::InvalidParameter)?;
            remaining -= height;
        }
        Ok(())
    }

    pub(crate) fn readback_ir_texture(
        &self,
        resources: &mut IrResources,
        spec: IrTextureSpec,
        pixels: &mut [u8],
    ) -> HandleResult<()> {
        if resources.context_handle != self.handle_id()
            || !matches!(
                spec.format,
                IrTextureFormat::Depth32Float
                    | IrTextureFormat::Bgra8
                    | IrTextureFormat::Rgba8
                    | IrTextureFormat::R8
                    | IrTextureFormat::Rg8
                    | IrTextureFormat::Rgba16Float
                    | IrTextureFormat::Rgba32Float
            )
            || !self.device.capabilities.supports_image_readback()
        {
            return Err(HandleError::InvalidParameter);
        }
        // Flush accepted asynchronous work before transferring from the image's
        // device backing. A raw readback alone cannot order scheduler batches.
        wait_scheduled(&self.scheduler)?;
        let texture = ir_texture(self, resources, spec)?;
        let IrTexture::Internal(texture) = texture else {
            return Err(HandleError::InvalidParameter);
        };
        let native_narrow = self.capabilities().supports_native_narrow_color()
            && matches!(spec.format, IrTextureFormat::R8 | IrTextureFormat::Rg8);
        let stride = spec
            .width
            .checked_mul(spec.format.storage_format(native_narrow).bytes_per_texel() as u32)
            .ok_or(HandleError::InvalidParameter)?;
        let length = usize::try_from(stride)
            .ok()
            .and_then(|stride| stride.checked_mul(spec.height as usize))
            .ok_or(HandleError::InvalidParameter)?;
        let rows = GPU_MAX_IMAGE_UPLOAD_SIZE
            .checked_div(stride)
            .filter(|rows| *rows != 0)
            .ok_or(HandleError::InvalidParameter)?;
        if pixels.len() != length {
            return Err(HandleError::InvalidParameter);
        }
        let mut y = 0;
        while y < spec.height {
            let height = (spec.height - y).min(rows);
            let rect = GpuImageBgraRect::new(0, y, spec.width, height);
            if native_narrow
                || matches!(
                    spec.format,
                    IrTextureFormat::Depth32Float
                        | IrTextureFormat::Rgba16Float
                        | IrTextureFormat::Rgba32Float
                )
            {
                self.raw
                    .readback_image(&texture.raw, pixels, stride, rect)?;
            } else {
                self.raw
                    .readback_image_bgra(&texture.raw, pixels, stride, rect)?;
            }
            y += height;
        }
        Ok(())
    }

    fn retire_texture(&self, texture: &Texture) -> HandleResult<()> {
        if self.cleanup_failed.get() {
            return Err(HandleError::Unsupported);
        }
        let result = self.retire_texture_inner(texture);
        if result.is_err() {
            self.abandon_cleanup();
        }
        result
    }

    fn retire_texture_inner(&self, texture: &Texture) -> HandleResult<()> {
        if texture.context_handle != self.handle_id() {
            return Err(HandleError::InvalidParameter);
        }
        wait_scheduled(&self.scheduler)?;
        if texture.sampler_view_initialized.get() || texture.ir_surface_initialized.get() {
            let mut commands = Vec::new();
            push_retirement_unbinds(&mut commands);
            if texture.sampler_view_initialized.get() {
                push_destroy_object(
                    &mut commands,
                    VIRGL_OBJECT_SAMPLER_VIEW,
                    texture.sampler_view_handle,
                );
                if texture.r8_sampler_view_handle != 0 {
                    push_destroy_object(
                        &mut commands,
                        VIRGL_OBJECT_SAMPLER_VIEW,
                        texture.r8_sampler_view_handle,
                    );
                }
            }
            if texture.ir_surface_initialized.get() {
                push_destroy_object(
                    &mut commands,
                    VIRGL_OBJECT_SURFACE,
                    texture.ir_surface_handle,
                );
            }
            // Views and surfaces hold renderer references after resource detach.
            // Complete their destruction before closing the image capability.
            self.raw.create_queue()?.submit(&commands)?;
        }
        texture.sampler_view_initialized.set(false);
        texture.ir_surface_initialized.set(false);
        self.raw.detach_image(&texture.raw)
    }

    pub(crate) fn release_texture(&self, texture: Texture) -> HandleResult<()> {
        self.retire_texture(&texture)
    }

    pub(crate) fn release_image(&self, image: Image) -> HandleResult<()> {
        if image.context_handle != self.handle_id() {
            return Err(HandleError::InvalidParameter);
        }
        let result = (|| {
            let objects = [
                image
                    .composition_surface_initialized
                    .get()
                    .then_some((VIRGL_OBJECT_SURFACE, image.composition_surface_handle)),
                image
                    .ir_surface_initialized
                    .get()
                    .then_some((VIRGL_OBJECT_SURFACE, image.ir_surface_handle)),
            ];
            retire_native_objects(
                &self.raw,
                &self.scheduler,
                &self.cleanup_failed,
                objects.into_iter().flatten(),
            )?;
            self.raw.detach_image(&image.raw)
        })();
        if result.is_err() {
            self.abandon_cleanup();
        }
        result
    }

    pub(crate) fn create_pipeline(
        &self,
        image: &Image,
        description: PipelineDesc,
    ) -> HandleResult<Pipeline> {
        if image.context_handle != self.handle_id()
            || description.kind() != PipelineKind::ClipSpaceVertexColor
            || description.max_vertices() == 0
        {
            return Err(HandleError::InvalidParameter);
        }

        let vertex_bytes = description
            .max_vertices()
            .checked_mul(core::mem::size_of::<VertexClip4Color3>())
            .ok_or(HandleError::InvalidParameter)?;
        let raw_buffer = self.device.raw.create_buffer(vertex_bytes as u64, 0)?;
        let vertex_resource_id = resource_id_from_token(self.raw.attach_buffer(&raw_buffer)?)?;
        Ok(Pipeline {
            vertex_buffer: raw_buffer,
            target_resource_id: image.resource_id,
            vertex_resource_id,
            context_handle: self.handle_id(),
            max_vertices: description.max_vertices(),
            cull_mode: description.cull_mode(),
            front_face: description.front_face(),
            initialized: Cell::new(false),
        })
    }

    pub(crate) fn create_queue(&self) -> HandleResult<Queue> {
        let max_vertices = MAX_COMPOSITION_OPERATIONS
            .checked_mul(6)
            .ok_or(HandleError::InvalidParameter)?;
        let vertex_bytes = max_vertices
            .checked_mul(core::mem::size_of::<CompositionVertex>())
            .ok_or(HandleError::InvalidParameter)?;
        let raw_vertex_buffer = self.device.raw.create_buffer(
            u64::try_from(vertex_bytes).map_err(|_| HandleError::InvalidParameter)?,
            0,
        )?;
        let composition_vertex_resource_id =
            resource_id_from_token(self.raw.attach_buffer(&raw_vertex_buffer)?)?;
        Ok(Queue {
            context: Rc::clone(&self.raw),
            cleanup_failed: Rc::clone(&self.cleanup_failed),
            raw: Arc::new(self.raw.create_queue()?),
            scheduler: Rc::clone(&self.scheduler),
            context_handle: self.handle_id(),
            composition_vertex_buffer: raw_vertex_buffer,
            composition_vertex_resource_id,
            composition_initialized: Cell::new(false),
        })
    }

    pub(crate) fn create_ir_resources(&self) -> HandleResult<IrResources> {
        let vertex_bytes =
            u64::try_from(IR_VERTEX_BUFFER_BYTES).map_err(|_| HandleError::InvalidParameter)?;
        let vertex_buffer = self.device.raw.create_buffer(vertex_bytes, 0)?;
        let vertex_resource_id = resource_id_from_token(self.raw.attach_buffer(&vertex_buffer)?)?;
        Ok(IrResources {
            context_handle: self.handle_id(),
            vertex_buffer,
            vertex_resource_id,
            upload_arenas: Vec::new(),
            buffers: empty_slots(IR_BUFFER_SLOTS)?,
            textures: empty_slots(IR_TEXTURE_SLOTS)?,
            depth_sample_copies: empty_slots(IR_TEXTURE_SLOTS)?,
            texture_specs: empty_slots(IR_TEXTURE_SLOTS)?,
            samplers: empty_slots(IR_SAMPLER_SLOTS + 64)?,
            pipelines: empty_slots(IR_PIPELINE_SLOTS + 1)?,
            programmable_pipelines: empty_slots(IR_PROGRAMMABLE_PIPELINE_SLOTS)?,
            vertex_shader_handle: self.allocate_object_handle()?,
            solid_fragment_shader_handle: self.allocate_object_handle()?,
            vertex_color_fragment_shader_handle: self.allocate_object_handle()?,
            texture_rgba_fragment_shader_handle: self.allocate_object_handle()?,
            texture_rgb_ignore_alpha_fragment_shader_handle: self.allocate_object_handle()?,
            texture_alpha_mask_fragment_shader_handle: self.allocate_object_handle()?,
            texture_vertex_color_rgba_fragment_shader_handle: self.allocate_object_handle()?,
            texture_vertex_color_rgb_ignore_alpha_fragment_shader_handle: self
                .allocate_object_handle()?,
            texture_vertex_color_alpha_mask_fragment_shader_handle: self
                .allocate_object_handle()?,
            vertex_elements_handle: self.allocate_object_handle()?,
            initialized: Cell::new(false),
        })
    }

    pub(crate) fn map_ir_image(
        &self,
        resources: &mut IrResources,
        texture: IrTextureSpec,
        image: &Image,
    ) -> HandleResult<()> {
        if resources.context_handle != self.handle_id()
            || image.context_handle != self.handle_id()
            || texture.slot >= resources.textures.len()
            || texture.width != image.width
            || texture.height != image.height
            || !(texture.render_attachment || texture.sampled)
        {
            return Err(HandleError::InvalidParameter);
        }
        let slot = resources
            .textures
            .get_mut(texture.slot)
            .ok_or(HandleError::InvalidParameter)?;
        if slot.is_some() {
            return Err(HandleError::InvalidParameter);
        }
        *slot = Some(IrTexture::Mapped(MappedIrTexture {
            resource_id: image.resource_id,
            width: image.width,
            height: image.height,
            sampler_view_handle: self.allocate_object_handle()?,
            sampler_view_initialized: Cell::new(false),
            surface_handle: image.ir_surface_handle,
            surface_initialized: Cell::new(image.ir_surface_initialized.get()),
        }));
        if let Some(spec) = resources.texture_specs.get_mut(texture.slot) {
            *spec = Some(texture);
        }
        Ok(())
    }

    pub(crate) fn map_ir_texture(
        &self,
        resources: &mut IrResources,
        texture: IrTextureSpec,
        image: &Texture,
    ) -> HandleResult<()> {
        if resources.context_handle != self.handle_id()
            || image.context_handle != self.handle_id()
            || texture.slot >= resources.textures.len()
            || texture.width != image.width
            || texture.height != image.height
            || !texture.sampled
            || texture.present
            || texture.format != IrTextureFormat::Bgra8
        {
            return Err(HandleError::InvalidParameter);
        }
        let slot = resources
            .textures
            .get_mut(texture.slot)
            .ok_or(HandleError::InvalidParameter)?;
        if slot.is_some() {
            return Err(HandleError::InvalidParameter);
        }
        *slot = Some(IrTexture::Mapped(MappedIrTexture {
            resource_id: image.resource_id,
            width: image.width,
            height: image.height,
            // The imported Texture may also be used by the legacy composition
            // path.  Give the IR resource table its own sampler-view object so
            // the two paths cannot CREATE the same VirGL object id while
            // tracking initialization in separate Cells.
            sampler_view_handle: self.allocate_object_handle()?,
            sampler_view_initialized: Cell::new(false),
            surface_handle: image.ir_surface_handle,
            surface_initialized: Cell::new(image.ir_surface_initialized.get()),
        }));
        if let Some(spec) = resources.texture_specs.get_mut(texture.slot) {
            *spec = Some(texture);
        }
        Ok(())
    }

    pub(crate) fn unmap_ir_texture(
        &self,
        resources: &mut IrResources,
        texture: IrTextureSpec,
        image: &Texture,
    ) -> HandleResult<()> {
        if resources.context_handle != self.handle_id()
            || image.context_handle != self.handle_id()
            || texture.slot >= resources.textures.len()
        {
            return Err(HandleError::InvalidParameter);
        }
        let slot = resources
            .textures
            .get_mut(texture.slot)
            .ok_or(HandleError::InvalidParameter)?;
        let Some(IrTexture::Mapped(mapped)) = slot.as_ref() else {
            return Err(HandleError::InvalidParameter);
        };
        if mapped.resource_id != image.resource_id {
            return Err(HandleError::InvalidParameter);
        }
        // map_ir_texture owns a distinct IR sampler view. Closing the original
        // Texture destroys only its legacy view, so retire this view while its
        // mapping and image are still alive. Otherwise each imported frame
        // leaves a renderer reference to the full GPU image until context exit.
        if let Some(commands) = mapped_texture_retirement_commands(mapped)? {
            wait_scheduled(&self.scheduler)?;
            self.raw.create_queue()?.submit(&commands)?;
        }
        // The surface is borrowed from Texture, unlike the IR sampler view.
        image
            .ir_surface_initialized
            .set(mapped.surface_initialized.get());
        *slot = None;
        if let Some(spec) = resources.texture_specs.get_mut(texture.slot) {
            *spec = None;
        }
        Ok(())
    }

    pub(crate) fn context_id(&self) -> i32 {
        self.handle_id()
    }

    fn handle_id(&self) -> i32 {
        self.raw.as_handle().as_raw()
    }

    pub(crate) fn allocate_object_handle(&self) -> HandleResult<u32> {
        let handle = self.next_object_handle.get();
        let next_handle = handle.checked_add(1).ok_or(HandleError::OutOfResources)?;
        if handle == 0 {
            return Err(HandleError::OutOfResources);
        }
        self.next_object_handle.set(next_handle);
        Ok(handle)
    }
}

pub(crate) struct Queue {
    context: Rc<RawContext>,
    cleanup_failed: Rc<Cell<bool>>,
    raw: Arc<RawQueue>,
    pub(crate) scheduler: SharedScheduler,
    context_handle: i32,
    composition_vertex_buffer: RawBuffer,
    composition_vertex_resource_id: u32,
    composition_initialized: Cell<bool>,
}

pub(crate) enum CompositionOperation<'a> {
    Textured {
        texture: &'a Texture,
        destination: PixelRect,
        source: PixelRect,
        opacity: f32,
        source_alpha: SourceAlpha,
        clip: Option<PixelRect>,
    },
    Solid {
        destination: PixelRect,
        color: Color,
        clip: Option<PixelRect>,
    },
}

pub(crate) struct IrResources {
    context_handle: i32,
    vertex_buffer: RawBuffer,
    vertex_resource_id: u32,
    upload_arenas: Vec<Arc<UploadArena>>,
    buffers: Vec<Option<IrBuffer>>,
    textures: Vec<Option<IrTexture>>,
    depth_sample_copies: Vec<Option<Texture>>,
    texture_specs: Vec<Option<IrTextureSpec>>,
    samplers: Vec<Option<IrSampler>>,
    pipelines: Vec<Option<IrPipeline>>,
    programmable_pipelines: Vec<Option<IrNativeProgrammablePipeline>>,
    vertex_shader_handle: u32,
    solid_fragment_shader_handle: u32,
    vertex_color_fragment_shader_handle: u32,
    texture_rgba_fragment_shader_handle: u32,
    texture_rgb_ignore_alpha_fragment_shader_handle: u32,
    texture_alpha_mask_fragment_shader_handle: u32,
    texture_vertex_color_rgba_fragment_shader_handle: u32,
    texture_vertex_color_rgb_ignore_alpha_fragment_shader_handle: u32,
    texture_vertex_color_alpha_mask_fragment_shader_handle: u32,
    vertex_elements_handle: u32,
    initialized: Cell<bool>,
}

struct IrBuffer {
    _raw: RawBuffer,
    resource_id: u32,
    size: u64,
    uploaded_revision: Option<u64>,
    sampler_view_handle: u32,
    sampler_view_initialized: Cell<bool>,
}

// RESOURCE_INLINE_WRITE maps PIPE_BUFFER storage with UNSYNCHRONIZED even
// when its unused "usage" word is zero. Only write an idle arena, using each
// range once. GPU copies into the actual vertex buffers then obey draw order.
pub(crate) struct UploadArena {
    _raw: RawBuffer,
    pub(crate) resource_id: u32,
    pub(crate) completion: Mutex<Option<Arc<GpuCompletion>>>,
}

/// CPU cache state before staged commands have been accepted.
pub(crate) struct IrStateSnapshot {
    initialized: bool,
    buffers: Vec<Option<u64>>,
    buffer_views: Vec<bool>,
    textures: Vec<(bool, bool)>,
    depth_copy_views: Vec<bool>,
    samplers: Vec<bool>,
    pipelines: Vec<bool>,
    programmable_pipelines: Vec<bool>,
}

impl IrResources {
    fn retire(&mut self, context: &Context) -> HandleResult<()> {
        if context.cleanup_failed.get() {
            return Err(HandleError::Unsupported);
        }
        wait_scheduled(&context.scheduler)?;
        for slot in 0..self.textures.len() {
            if matches!(self.textures[slot], Some(IrTexture::Mapped(_))) {
                return Err(HandleError::InvalidParameter);
            }
            self.release_texture(context, slot)?;
        }
        for slot in 0..self.buffers.len() {
            self.release_buffer(context, slot)?;
        }
        let globals = [
            (VIRGL_OBJECT_SHADER, self.vertex_shader_handle),
            (VIRGL_OBJECT_SHADER, self.solid_fragment_shader_handle),
            (
                VIRGL_OBJECT_SHADER,
                self.vertex_color_fragment_shader_handle,
            ),
            (
                VIRGL_OBJECT_SHADER,
                self.texture_rgba_fragment_shader_handle,
            ),
            (
                VIRGL_OBJECT_SHADER,
                self.texture_rgb_ignore_alpha_fragment_shader_handle,
            ),
            (
                VIRGL_OBJECT_SHADER,
                self.texture_alpha_mask_fragment_shader_handle,
            ),
            (
                VIRGL_OBJECT_SHADER,
                self.texture_vertex_color_rgba_fragment_shader_handle,
            ),
            (
                VIRGL_OBJECT_SHADER,
                self.texture_vertex_color_rgb_ignore_alpha_fragment_shader_handle,
            ),
            (
                VIRGL_OBJECT_SHADER,
                self.texture_vertex_color_alpha_mask_fragment_shader_handle,
            ),
            (VIRGL_OBJECT_VERTEX_ELEMENTS, self.vertex_elements_handle),
        ];
        let objects = globals
            .into_iter()
            .filter(|_| self.initialized.get())
            .chain(
                self.samplers
                    .iter()
                    .flatten()
                    .filter(|p| p.initialized.get())
                    .map(|p| (VIRGL_OBJECT_SAMPLER_STATE, p.handle)),
            )
            .chain(
                self.pipelines
                    .iter()
                    .flatten()
                    .filter(|p| p.initialized.get())
                    .flat_map(|p| {
                        [
                            Some((VIRGL_OBJECT_BLEND, p.blend_handle)),
                            Some((VIRGL_OBJECT_RASTERIZER, p.rasterizer_handle)),
                            p.dsa_handle.map(|id| (VIRGL_OBJECT_DSA, id)),
                        ]
                        .into_iter()
                        .flatten()
                    }),
            )
            .chain(
                self.programmable_pipelines
                    .iter()
                    .flatten()
                    .filter(|p| p.initialized.get())
                    .flat_map(|p| {
                        [
                            (VIRGL_OBJECT_SHADER, p.vertex_shader_handle),
                            (VIRGL_OBJECT_SHADER, p.fragment_shader_handle),
                            (VIRGL_OBJECT_VERTEX_ELEMENTS, p.vertex_elements_handle),
                        ]
                    }),
            );
        retire_native_objects(
            &context.raw,
            &context.scheduler,
            &context.cleanup_failed,
            objects,
        )?;
        context.raw.detach_buffer(&self.vertex_buffer)?;
        for arena in &self.upload_arenas {
            context.raw.detach_buffer(&arena._raw)?;
        }
        self.upload_arenas.clear();
        self.samplers.clear();
        self.pipelines.clear();
        self.programmable_pipelines.clear();
        self.initialized.set(false);
        Ok(())
    }

    pub(crate) fn release_texture(&mut self, context: &Context, slot: usize) -> HandleResult<()> {
        if self.context_handle != context.handle_id() || slot >= self.textures.len() {
            return Err(HandleError::InvalidParameter);
        }
        if matches!(self.textures[slot], Some(IrTexture::Mapped(_))) {
            return Err(HandleError::InvalidParameter);
        }
        if let Some(IrTexture::Internal(texture)) = self.textures[slot].as_ref() {
            context.retire_texture(texture)?;
            self.textures[slot] = None;
        }
        if let Some(texture) = self.depth_sample_copies[slot].as_ref() {
            context.retire_texture(texture)?;
            self.depth_sample_copies[slot] = None;
        }
        self.texture_specs[slot] = None;
        Ok(())
    }

    pub(crate) fn release_buffer(&mut self, context: &Context, slot: usize) -> HandleResult<()> {
        if self.context_handle != context.handle_id() || slot >= self.buffers.len() {
            return Err(HandleError::InvalidParameter);
        }
        if let Some(buffer) = self.buffers[slot].as_ref() {
            wait_scheduled(&context.scheduler)?;
            let mut commands = Vec::new();
            push_retirement_unbinds(&mut commands);
            if buffer.sampler_view_initialized.get() {
                push_destroy_object(
                    &mut commands,
                    VIRGL_OBJECT_SAMPLER_VIEW,
                    buffer.sampler_view_handle,
                );
            }
            context.raw.create_queue()?.submit(&commands)?;
            buffer.sampler_view_initialized.set(false);
            context.raw.detach_buffer(&buffer._raw)?;
            self.buffers[slot] = None;
        }
        Ok(())
    }

    pub(crate) fn release_programmable_render_pipeline(
        &mut self,
        context: &Context,
        slot: usize,
    ) -> HandleResult<()> {
        if self.context_handle != context.handle_id() || slot >= self.programmable_pipelines.len() {
            return Err(HandleError::InvalidParameter);
        }
        let fixed_slot = programmable_pipeline_alias(slot)?;
        if self.programmable_pipelines[slot].is_none() && self.pipelines[fixed_slot].is_none() {
            return Ok(());
        }
        let objects = programmable_retirement_objects(
            self.programmable_pipelines[slot].as_ref(),
            self.pipelines[fixed_slot].as_ref(),
        );
        // Keep both old descriptions/handle sets until retirement succeeds. An
        // accepted asynchronous packet may still reference these object handles.
        retire_native_objects(
            &context.raw,
            &context.scheduler,
            &context.cleanup_failed,
            objects.into_iter().flatten(),
        )?;
        self.programmable_pipelines[slot] = None;
        self.pipelines[fixed_slot] = None;
        Ok(())
    }

    pub(crate) fn unmap_ir_image(
        &mut self,
        context: &Context,
        texture: IrTextureSpec,
        image: &Image,
    ) -> HandleResult<()> {
        if self.context_handle != image.context_handle || texture.slot >= self.textures.len() {
            return Err(HandleError::InvalidParameter);
        }
        let slot = self
            .textures
            .get_mut(texture.slot)
            .ok_or(HandleError::InvalidParameter)?;
        let Some(IrTexture::Mapped(mapped)) = slot.as_ref() else {
            return Err(HandleError::InvalidParameter);
        };
        if mapped.resource_id != image.resource_id
            || mapped.width != image.width
            || mapped.height != image.height
        {
            return Err(HandleError::InvalidParameter);
        }
        if let Some(commands) = mapped_texture_retirement_commands(mapped)? {
            wait_scheduled(&context.scheduler)?;
            context.raw.create_queue()?.submit(&commands)?;
        }
        image
            .ir_surface_initialized
            .set(mapped.surface_initialized.get());
        *slot = None;
        if let Some(spec) = self.texture_specs.get_mut(texture.slot) {
            *spec = None;
        }
        Ok(())
    }

    pub(crate) fn snapshot(&self) -> HandleResult<IrStateSnapshot> {
        fn collect<T>(length: usize, values: impl Iterator<Item = T>) -> HandleResult<Vec<T>> {
            let mut result = Vec::new();
            result
                .try_reserve_exact(length)
                .map_err(|_| HandleError::OutOfResources)?;
            result.extend(values);
            Ok(result)
        }
        Ok(IrStateSnapshot {
            initialized: self.initialized.get(),
            buffers: collect(
                self.buffers.len(),
                self.buffers
                    .iter()
                    .map(|value| value.as_ref().and_then(|buffer| buffer.uploaded_revision)),
            )?,
            buffer_views: collect(
                self.buffers.len(),
                self.buffers.iter().map(|buffer| {
                    buffer
                        .as_ref()
                        .is_some_and(|buffer| buffer.sampler_view_initialized.get())
                }),
            )?,
            textures: collect(
                self.textures.len(),
                self.textures.iter().map(|value| {
                    value.as_ref().map_or((false, false), |texture| {
                        (
                            texture.sampler_view_initialized(),
                            texture.surface_initialized(),
                        )
                    })
                }),
            )?,
            depth_copy_views: collect(
                self.depth_sample_copies.len(),
                self.depth_sample_copies.iter().map(|texture| {
                    texture
                        .as_ref()
                        .is_some_and(|texture| texture.sampler_view_initialized.get())
                }),
            )?,
            samplers: collect(
                self.samplers.len(),
                self.samplers.iter().map(|value| {
                    value
                        .as_ref()
                        .is_some_and(|sampler| sampler.initialized.get())
                }),
            )?,
            pipelines: collect(
                self.pipelines.len(),
                self.pipelines.iter().map(|value| {
                    value
                        .as_ref()
                        .is_some_and(|pipeline| pipeline.initialized.get())
                }),
            )?,
            programmable_pipelines: collect(
                self.programmable_pipelines.len(),
                self.programmable_pipelines.iter().map(|value| {
                    value
                        .as_ref()
                        .is_some_and(|pipeline| pipeline.initialized.get())
                }),
            )?,
        })
    }

    pub(crate) fn restore(&mut self, snapshot: IrStateSnapshot) {
        self.initialized.set(snapshot.initialized);
        for (index, buffer) in self.buffers.iter_mut().enumerate() {
            if let Some(buffer) = buffer {
                buffer.uploaded_revision = snapshot.buffers.get(index).copied().flatten();
                buffer
                    .sampler_view_initialized
                    .set(snapshot.buffer_views.get(index).copied().unwrap_or(false));
            }
        }
        for (index, texture) in self.textures.iter().enumerate() {
            let (view, surface) = snapshot.textures.get(index).copied().unwrap_or_default();
            match texture {
                Some(IrTexture::Internal(texture)) => {
                    texture.sampler_view_initialized.set(view);
                    texture.ir_surface_initialized.set(surface);
                }
                Some(IrTexture::Mapped(texture)) => {
                    texture.sampler_view_initialized.set(view);
                    texture.surface_initialized.set(surface);
                }
                None => {}
            }
        }
        for (index, texture) in self.depth_sample_copies.iter().enumerate() {
            if let Some(texture) = texture {
                texture.sampler_view_initialized.set(
                    snapshot
                        .depth_copy_views
                        .get(index)
                        .copied()
                        .unwrap_or(false),
                );
            }
        }
        for (index, sampler) in self.samplers.iter().enumerate() {
            if let Some(sampler) = sampler {
                sampler
                    .initialized
                    .set(snapshot.samplers.get(index).copied().unwrap_or(false));
            }
        }
        for (index, pipeline) in self.pipelines.iter().enumerate() {
            if let Some(pipeline) = pipeline {
                pipeline
                    .initialized
                    .set(snapshot.pipelines.get(index).copied().unwrap_or(false));
            }
        }
        for (index, pipeline) in self.programmable_pipelines.iter().enumerate() {
            if let Some(pipeline) = pipeline {
                pipeline.initialized.set(
                    snapshot
                        .programmable_pipelines
                        .get(index)
                        .copied()
                        .unwrap_or(false),
                );
            }
        }
    }
}

struct IrSampler {
    handle: u32,
    state: IrSamplerState,
    initialized: Cell<bool>,
}

struct IrPipeline {
    blend_handle: u32,
    rasterizer_handle: u32,
    dsa_handle: Option<u32>,
    state: IrPipelineState,
    initialized: Cell<bool>,
}

struct IrNativeProgrammablePipeline {
    description: Rc<IrProgrammablePipeline>,
    vertex_shader_handle: u32,
    fragment_shader_handle: u32,
    vertex_elements_handle: u32,
    initialized: Cell<bool>,
}

enum IrTexture {
    Internal(Texture),
    Mapped(MappedIrTexture),
}

struct MappedIrTexture {
    resource_id: u32,
    width: u32,
    height: u32,
    sampler_view_handle: u32,
    sampler_view_initialized: Cell<bool>,
    surface_handle: u32,
    surface_initialized: Cell<bool>,
}

fn programmable_retirement_objects(
    stages: Option<&IrNativeProgrammablePipeline>,
    state: Option<&IrPipeline>,
) -> [Option<(u32, u32)>; 6] {
    let stages = stages.filter(|pipeline| pipeline.initialized.get());
    let state = state.filter(|pipeline| pipeline.initialized.get());
    [
        stages.map(|pipeline| (VIRGL_OBJECT_SHADER, pipeline.vertex_shader_handle)),
        stages.map(|pipeline| (VIRGL_OBJECT_SHADER, pipeline.fragment_shader_handle)),
        stages.map(|pipeline| {
            (
                VIRGL_OBJECT_VERTEX_ELEMENTS,
                pipeline.vertex_elements_handle,
            )
        }),
        state.map(|pipeline| (VIRGL_OBJECT_BLEND, pipeline.blend_handle)),
        state.map(|pipeline| (VIRGL_OBJECT_RASTERIZER, pipeline.rasterizer_handle)),
        state.and_then(|pipeline| pipeline.dsa_handle.map(|handle| (VIRGL_OBJECT_DSA, handle))),
    ]
}

fn encode_retirement_objects(
    limit: usize,
    objects: impl IntoIterator<Item = (u32, u32)>,
    mut submit: impl FnMut(&[u8]) -> HandleResult<()>,
) -> HandleResult<()> {
    let limit = limit.min(64 * 1024);
    let mut commands = Vec::new();
    commands
        .try_reserve_exact(limit)
        .map_err(|_| HandleError::OutOfResources)?;
    push_retirement_unbinds(&mut commands);
    for stage in [PIPE_SHADER_VERTEX, PIPE_SHADER_FRAGMENT] {
        push_bind_shader(&mut commands, stage, 0);
        push_dword(
            &mut commands,
            command_header(VIRGL_CCMD_BIND_SAMPLER_STATES, 0, 34),
        );
        push_dword(&mut commands, stage);
        push_dword(&mut commands, 0);
        for _ in 0..32 {
            push_dword(&mut commands, 0);
        }
    }
    for object in [
        VIRGL_OBJECT_BLEND,
        VIRGL_OBJECT_RASTERIZER,
        VIRGL_OBJECT_DSA,
        VIRGL_OBJECT_VERTEX_ELEMENTS,
    ] {
        push_bind_object(&mut commands, object, 0);
    }
    if commands.len() > limit || limit < 8 {
        return Err(HandleError::InvalidParameter);
    }
    for (object, handle) in objects {
        if commands.len() + 8 > limit {
            submit(&commands)?;
            commands.clear();
        }
        push_destroy_object(&mut commands, object, handle);
    }
    if !commands.is_empty() {
        submit(&commands)?;
    }
    Ok(())
}

fn retire_native_objects(
    context: &RawContext,
    scheduler: &SharedScheduler,
    failed: &Cell<bool>,
    objects: impl IntoIterator<Item = (u32, u32)>,
) -> HandleResult<()> {
    if failed.get() {
        return Err(HandleError::Unsupported);
    }
    let result = (|| {
        wait_scheduled(scheduler)?;
        let queue = context.create_queue()?;
        encode_retirement_objects(
            queue.max_opaque_command_size() as usize,
            objects,
            |commands| queue.submit(commands).map(|_| ()),
        )
    })();
    if result.is_err() {
        failed.set(true);
    }
    result
}

fn mapped_texture_retirement_commands(mapped: &MappedIrTexture) -> HandleResult<Option<Vec<u8>>> {
    if !mapped.sampler_view_initialized.get() {
        return Ok(None);
    }
    let mut commands = Vec::new();
    commands
        .try_reserve_exact(512)
        .map_err(|_| HandleError::OutOfResources)?;
    push_retirement_unbinds(&mut commands);
    push_destroy_object(
        &mut commands,
        VIRGL_OBJECT_SAMPLER_VIEW,
        mapped.sampler_view_handle,
    );
    Ok(Some(commands))
}

struct IrPassTarget {
    resource_id: u32,
    surface_handle: u32,
    surface_initialized: bool,
    width: u32,
    height: u32,
    orientation: FramebufferOrientation,
    format: u32,
}

struct IrPassDepthTarget {
    surface_handle: u32,
    surface_initialized: bool,
}

struct IrPassColorTarget {
    format: u32,
    surface_handle: u32,
    resource_id: u32,
    surface_initialized: bool,
    clear: Option<[f32; 4]>,
}

impl IrTexture {
    fn resource_id(&self) -> u32 {
        match self {
            Self::Internal(texture) => texture.resource_id,
            Self::Mapped(texture) => texture.resource_id,
        }
    }

    fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Internal(texture) => (texture.width, texture.height),
            Self::Mapped(texture) => (texture.width, texture.height),
        }
    }

    fn sampler_view_handle(&self) -> u32 {
        match self {
            Self::Internal(texture) => texture.sampler_view_handle,
            Self::Mapped(texture) => texture.sampler_view_handle,
        }
    }

    fn programmable_sampler_view_handle(&self) -> u32 {
        match self {
            Self::Internal(texture) if texture.r8_sampler_view_handle != 0 => {
                texture.r8_sampler_view_handle
            }
            _ => self.sampler_view_handle(),
        }
    }

    fn sampler_view_initialized(&self) -> bool {
        match self {
            Self::Internal(texture) => texture.sampler_view_initialized.get(),
            Self::Mapped(texture) => texture.sampler_view_initialized.get(),
        }
    }

    fn set_sampler_view_initialized(&self) {
        match self {
            Self::Internal(texture) => texture.sampler_view_initialized.set(true),
            Self::Mapped(texture) => texture.sampler_view_initialized.set(true),
        }
    }

    fn surface_handle(&self) -> u32 {
        match self {
            Self::Internal(texture) => texture.ir_surface_handle,
            Self::Mapped(texture) => texture.surface_handle,
        }
    }

    fn surface_initialized(&self) -> bool {
        match self {
            Self::Internal(texture) => texture.ir_surface_initialized.get(),
            Self::Mapped(texture) => texture.surface_initialized.get(),
        }
    }

    fn set_surface_initialized(&self) {
        match self {
            Self::Internal(texture) => texture.ir_surface_initialized.set(true),
            Self::Mapped(texture) => texture.surface_initialized.set(true),
        }
    }
}

impl Drop for IrResources {
    fn drop(&mut self) {
        let _ = &self.vertex_buffer;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CompositionVertex {
    clip_position: [f32; 4],
    uv: [f32; 2],
    color: [f32; 4],
}

enum CompositionDrawKind<'a> {
    Textured {
        texture: &'a Texture,
        source_alpha: SourceAlpha,
    },
    Solid,
}

struct CompositionDraw<'a> {
    start_vertex: usize,
    clip: PixelRect,
    kind: CompositionDrawKind<'a>,
}

struct CompositionQuad {
    target_width: u32,
    target_height: u32,
    destination: PixelRect,
    source: PixelRect,
    source_width: u32,
    source_height: u32,
    color: [f32; 4],
}

impl Queue {
    fn prepare_ir_upload_arena(
        &self,
        context: &Context,
        resources: &mut IrResources,
        mode: &mut SubmitMode,
    ) -> HandleResult<()> {
        if !mode.needs_upload_arena() {
            return Ok(());
        }
        resources
            .upload_arenas
            .try_reserve(UPLOAD_ARENA_COUNT.saturating_sub(resources.upload_arenas.len()))
            .map_err(|_| HandleError::OutOfResources)?;
        // A fixed ring is reused between native chunks, never within a chunk.
        // The worker waits for its previous fence before transmitting a write
        // to an arena again, independently of caller receipts or submission size.
        while resources.upload_arenas.len() < UPLOAD_ARENA_COUNT {
            let capacity = gpu_raw::GPU_MAX_OPAQUE_COMMAND_SIZE;
            let raw = context.device.raw.create_buffer(u64::from(capacity), 0)?;
            let resource_id = resource_id_from_token(context.raw.attach_buffer(&raw)?)?;
            resources.upload_arenas.push(Arc::new(UploadArena {
                _raw: raw,
                resource_id,
                completion: Mutex::new(None),
            }));
        }
        mode.set_upload_arenas(&resources.upload_arenas)?;
        // Consecutive small logical streams must not all contend for arena 0.
        // Already staged chunks own their Arc mapping independently of this hint.
        resources.upload_arenas.rotate_left(1);
        Ok(())
    }

    pub(crate) fn materialize_ir_texture(
        &self,
        context: &Context,
        resources: &mut IrResources,
        texture: IrTextureSpec,
    ) -> HandleResult<()> {
        ir_texture(context, resources, texture).map(|_| ())
    }

    pub(crate) fn materialize_ir_pass(
        &self,
        context: &Context,
        resources: &mut IrResources,
        submission: &IrSubmission<'_>,
    ) -> HandleResult<()> {
        for color in &submission.additional_colors {
            ir_texture(context, resources, color.texture)?;
        }
        if let Some(texture) = submission.depth_attachment {
            ir_texture(context, resources, texture)?;
        }
        for upload in &submission.texture_uploads {
            ir_texture(context, resources, upload.texture)?;
        }
        for draw in &submission.draws {
            for binding in draw
                .vertex_buffers
                .iter()
                .flatten()
                .copied()
                .chain(draw.vertex_buffer)
            {
                ir_buffer(context, resources, binding.buffer)?;
            }
            if let Some(programmable) = &draw.programmable
                && let Some(binding) = programmable.index_buffer
            {
                ir_buffer(context, resources, binding.buffer)?;
            }
            if let Some(texture) = draw.texture {
                ir_texture(context, resources, texture)?;
            }
            if let Some(programmable) = &draw.programmable {
                for binding in programmable.storage_buffers.iter() {
                    ir_buffer(context, resources, binding.buffer)?;
                }
                for binding in programmable.textures.iter() {
                    ir_texture(context, resources, binding.texture)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn check_async_support(&self) -> HandleResult<usize> {
        if let Some(scheduler) = self.scheduler.borrow().as_ref() {
            scheduler.check()?;
        }
        let info = self.raw.query_async()?;
        if info.abi_version != gpu_raw::GPU_ABI_VERSION
            || info.reserved != 0
            || info.reserved2 != 0
            || info.max_pending_submissions == 0
            || info.max_opaque_command_size < self.raw.max_opaque_command_size()
        {
            #[cfg(feature = "std")]
            std::eprintln!(
                "[SGFX native] async capability mismatch: info={info:?} required_size={}",
                self.raw.max_opaque_command_size()
            );
            return Err(HandleError::Unsupported);
        }
        Ok(info.max_opaque_command_size as usize)
    }

    pub(crate) fn checkpoint(&self, mode: &mut SubmitMode) -> HandleResult<()> {
        let scheduler = {
            let mut slot = self.scheduler.borrow_mut();
            if slot.is_none() {
                *slot = Some(Arc::new(NativeScheduler::new()?));
            }
            slot.as_ref().cloned().ok_or(HandleError::OutOfResources)?
        };
        mode.flush(&scheduler, Arc::clone(&self.raw))
    }

    pub(crate) fn wait_idle(&self) -> HandleResult<()> {
        wait_scheduled(&self.scheduler)
    }

    #[cfg(feature = "backend-abi")]
    pub(crate) fn is_idle(&self) -> HandleResult<bool> {
        poll_scheduled(&self.scheduler, &self.cleanup_failed)
    }

    fn max_command_size(&self) -> usize {
        self.raw.max_opaque_command_size() as usize
    }

    fn submit_commands(&self, commands: &[u8]) -> HandleResult<()> {
        self.wait_idle()?;
        self.raw.submit(commands).map(|_| ())
    }

    pub(crate) fn context_id(&self) -> i32 {
        self.context_handle
    }

    pub(crate) fn prepare_ir_buffer(
        &self,
        context: &Context,
        resources: &mut IrResources,
        spec: IrBufferSpec,
        source: &IrBufferSource<'_>,
        update: Option<&IrBufferUpdate>,
        mode: &mut SubmitMode,
    ) -> HandleResult<()> {
        if self.context_handle != context.handle_id()
            || resources.context_handle != context.handle_id()
            || spec.size == 0
            || spec.size > u64::from(u32::MAX)
            || source.len() == 0
            || !source.len().is_multiple_of(core::mem::size_of::<u32>())
            || u64::try_from(source.len()).map_or(true, |length| length > spec.size)
        {
            return Err(HandleError::InvalidParameter);
        }
        let (resource_id, uploaded_revision) = {
            let buffer = ir_buffer(context, resources, spec)?;
            (buffer.resource_id, buffer.uploaded_revision)
        };
        if uploaded_revision == Some(spec.revision) {
            return Ok(());
        }
        let ranges =
            ir_buffer_upload_ranges(uploaded_revision, spec.revision, source.len(), update)?;
        #[cfg(feature = "profile-submissions")]
        let prepare_started = std::time::Instant::now();
        self.prepare_ir_upload_arena(context, resources, mode)?;

        const INLINE_WRITE_FIXED_BYTES: usize = 12 * core::mem::size_of::<u32>();
        const BUFFER_COPY_BYTES: usize = 14 * core::mem::size_of::<u32>();
        let fixed_bytes = INLINE_WRITE_FIXED_BYTES
            + if mode.is_tracked() {
                BUFFER_COPY_BYTES
            } else {
                0
            };
        let max_payload = self
            .max_command_size()
            .checked_sub(fixed_bytes)
            .map(|bytes| bytes & !(core::mem::size_of::<u32>() - 1))
            .filter(|bytes| *bytes > 0)
            .ok_or(HandleError::InvalidParameter)?;
        let mut commands = Vec::new();
        let scratch_capacity = if matches!(source, IrBufferSource::Contiguous(_)) {
            0
        } else {
            ranges
                .as_slice()
                .iter()
                .map(|range| range.len().min(max_payload))
                .max()
                .unwrap_or(0)
        };
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(scratch_capacity)
            .map_err(|_| HandleError::OutOfResources)?;
        // A failed synchronous prefix may have changed physical bytes. Until
        // every packet succeeds, a later submission must repair the full
        // initialized shadow. Tracked rejection restores its cache snapshot.
        ir_buffer(context, resources, spec)?.uploaded_revision = None;
        for range in ranges.as_slice() {
            let mut offset = range.start;
            while offset < range.end {
                let end = offset.saturating_add(max_payload).min(range.end);
                let chunk = if let Some(bytes) = source.direct_range(offset..end) {
                    bytes
                } else {
                    scratch.resize(end - offset, 0);
                    source
                        .copy_range(offset..end, &mut scratch)
                        .map_err(|_| HandleError::InvalidParameter)?;
                    &scratch
                };
                // Rotate before choosing arena offsets, but reserve only this
                // packet's bytes so small intervals share a native chunk.
                mode.prepare_packet(fixed_bytes + chunk.len())?;
                commands.clear();
                commands
                    .try_reserve_exact(fixed_bytes + chunk.len())
                    .map_err(|_| HandleError::OutOfResources)?;
                push_ir_buffer_upload(
                    &mut commands,
                    resource_id,
                    u32::try_from(offset).map_err(|_| HandleError::InvalidParameter)?,
                    chunk,
                    mode,
                )?;
                mode.submit_owned(&self.raw, &mut commands)?;
                offset = end;
            }
        }
        let buffer = ir_buffer(context, resources, spec)?;
        buffer.uploaded_revision = Some(spec.revision);
        #[cfg(feature = "profile-submissions")]
        {
            let prepare_us = prepare_started.elapsed().as_micros();
            // Include tiny deltas into large native buffers, without logging
            // every small uniform upload or unchanged draw binding. Tracked
            // bytes are staged here; final checkpoint acceptance is separate.
            if source.len() >= 1024 * 1024 || prepare_us >= 50_000 {
                use std::io::Write;
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "SGFX_VIRGL_BUFFER_UPLOAD stage=prepared tracked={} slot={} physical_revision={:?} target_revision={} delta_base={:?} upload_start={} upload_bytes={} shadow_bytes={} prepare_us={} intervals={} upload_span_bytes={}",
                    mode.is_tracked(),
                    spec.slot,
                    uploaded_revision,
                    spec.revision,
                    update.map(|update| update.previous_revision),
                    ranges.as_slice()[0].start,
                    ranges
                        .as_slice()
                        .iter()
                        .map(|range| range.len())
                        .sum::<usize>(),
                    source.len(),
                    prepare_us,
                    ranges.as_slice().len(),
                    ranges.as_slice().last().unwrap().end - ranges.as_slice()[0].start,
                );
            }
        }
        Ok(())
    }

    pub(crate) fn upload_ir_texture(
        &self,
        context: &Context,
        resources: &mut IrResources,
        spec: IrTextureSpec,
        upload: &IrTextureUpload<'_>,
        mode: &mut SubmitMode,
    ) -> HandleResult<()> {
        if self.context_handle != context.handle_id()
            || resources.context_handle != context.handle_id()
            || upload.texture.slot != spec.slot
            || upload.texture.width != spec.width
            || upload.texture.height != spec.height
        {
            return Err(HandleError::InvalidParameter);
        }
        let texture = ir_texture(context, resources, spec)?;
        let IrTexture::Internal(texture) = texture else {
            return Err(HandleError::InvalidParameter);
        };
        if upload.storage_format
            != spec
                .format
                .storage_format(context.capabilities().supports_native_narrow_color())
        {
            return Err(HandleError::InvalidParameter);
        }
        if !mode.is_tracked()
            && upload.storage_format == IrTextureFormat::Bgra8
            && upload.mip_level == 0
            && upload.texture.array_layers == 1
        {
            return context.upload_texture_bgra(
                texture,
                &upload.pixels,
                upload
                    .destination
                    .width
                    .checked_mul(4)
                    .ok_or(HandleError::InvalidParameter)?,
                ir_rect_to_pixel_rect(upload.destination)?,
            );
        }
        submit_ir_texture_inline_write(
            texture.resource_id,
            upload,
            self.max_command_size(),
            |commands| mode.submit(&self.raw, commands),
        )
    }

    pub(crate) fn copy_ir_texture(
        &self,
        context: &Context,
        resources: &mut IrResources,
        copy: IrTextureCopy,
        mode: &mut SubmitMode,
    ) -> HandleResult<()> {
        if self.context_handle != context.handle_id()
            || resources.context_handle != context.handle_id()
            || copy.source_mip >= copy.source.mip_levels
            || copy.destination_mip >= copy.destination.mip_levels
            || copy.source_mip >= 32
            || copy.destination_mip >= 32
            || copy.filter.is_none() && (copy.source_mip != 0 || copy.destination_mip != 0)
            || !ir_rect_is_within(
                copy.source_rect,
                (copy.source.width >> copy.source_mip).max(1),
                (copy.source.height >> copy.source_mip).max(1),
            )
            || !ir_rect_is_within(
                copy.destination_rect,
                (copy.destination.width >> copy.destination_mip).max(1),
                (copy.destination.height >> copy.destination_mip).max(1),
            )
            || copy.filter.is_none()
                && (copy.source_rect.width != copy.destination_rect.width
                    || copy.source_rect.height != copy.destination_rect.height)
        {
            return Err(HandleError::InvalidParameter);
        }
        if copy.filter.is_some()
            && matches!(
                copy.source.format,
                IrTextureFormat::R8 | IrTextureFormat::Rg8
            )
            && matches!(
                copy.destination.format,
                IrTextureFormat::Rgba8 | IrTextureFormat::Bgra8
            )
        {
            let submission = narrow_color_blit_submission(copy)?;
            return self.submit_ir_internal(
                context,
                resources,
                copy.destination,
                &submission,
                mode,
            );
        }
        let source = ir_texture(context, resources, copy.source)?;
        let source_id = source.resource_id();
        let destination = ir_texture(context, resources, copy.destination)?;
        let destination_id = destination.resource_id();
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(88)
            .map_err(|_| HandleError::OutOfResources)?;
        if let Some(filter) = copy.filter {
            push_mip_blit(
                &mut commands,
                destination_id,
                copy.destination_mip,
                copy.destination_rect,
                source_id,
                copy.source_mip,
                copy.source_rect,
                filter,
                copy.flips,
                ir_storage_pipe_format(
                    copy.source.format,
                    context.capabilities().supports_native_narrow_color(),
                ),
                ir_storage_pipe_format(
                    copy.destination.format,
                    context.capabilities().supports_native_narrow_color(),
                ),
            );
        } else {
            push_resource_copy(
                &mut commands,
                destination_id,
                copy.destination_rect,
                source_id,
                copy.source_rect,
            );
        }
        mode.submit(&self.raw, &commands)
    }

    pub(crate) fn submit_ir_internal(
        &self,
        context: &Context,
        resources: &mut IrResources,
        target: IrTextureSpec,
        submission: &IrSubmission<'_>,
        mode: &mut SubmitMode,
    ) -> HandleResult<()> {
        if !target.render_attachment
            || self.context_handle != context.handle_id()
            || resources.context_handle != context.handle_id()
        {
            return Err(HandleError::InvalidParameter);
        }
        let pass_target = {
            let texture = ir_texture(context, resources, target)?;
            let (width, height) = texture.dimensions();
            if matches!(texture, IrTexture::Mapped(_))
                || width != target.width
                || height != target.height
            {
                return Err(HandleError::InvalidParameter);
            }
            IrPassTarget {
                resource_id: texture.resource_id(),
                surface_handle: texture.surface_handle(),
                surface_initialized: texture.surface_initialized(),
                width,
                height,
                orientation: FramebufferOrientation::UPPER_LEFT,
                format: ir_storage_pipe_format(
                    target.format,
                    context.capabilities().supports_native_narrow_color(),
                ),
            }
        };
        self.submit_ir_target(context, resources, pass_target, submission, mode)?;
        let texture = resources
            .textures
            .get(target.slot)
            .and_then(Option::as_ref)
            .ok_or(HandleError::InvalidParameter)?;
        texture.set_surface_initialized();
        Ok(())
    }

    pub(crate) fn submit_ir(
        &self,
        context: &Context,
        resources: &mut IrResources,
        image: &Image,
        submission: &IrSubmission<'_>,
        mode: &mut SubmitMode,
    ) -> HandleResult<()> {
        self.submit_ir_target(
            context,
            resources,
            IrPassTarget {
                resource_id: image.resource_id,
                surface_handle: image.ir_surface_handle,
                surface_initialized: image.ir_surface_initialized.get(),
                width: image.width,
                height: image.height,
                orientation: image.orientation,
                format: VIRGL_FORMAT_B8G8R8A8_UNORM,
            },
            submission,
            mode,
        )?;
        image.ir_surface_initialized.set(true);
        Ok(())
    }

    fn submit_ir_target(
        &self,
        context: &Context,
        resources: &mut IrResources,
        target: IrPassTarget,
        submission: &IrSubmission<'_>,
        mode: &mut SubmitMode,
    ) -> HandleResult<()> {
        if self.context_handle != context.handle_id()
            || resources.context_handle != context.handle_id()
            || submission.vertices.len() > MAX_IR_VERTICES
            || (submission.draws.is_empty()
                && submission.clear_color.is_none()
                && submission.clear_depth.is_none()
                && !submission
                    .additional_colors
                    .iter()
                    .any(|color| color.clear.is_some()))
            || submission.additional_colors.len() > 7
            || !ir_rect_is_within(submission.render_area, target.width, target.height)
            || submission
                .clear_color
                .is_some_and(|color| !color.iter().all(|component| component.is_finite()))
        {
            return Err(HandleError::InvalidParameter);
        }

        let mut additional_colors = Vec::new();
        additional_colors
            .try_reserve_exact(submission.additional_colors.len())
            .map_err(|_| HandleError::OutOfResources)?;
        for color in &submission.additional_colors {
            let spec = color.texture;
            if !spec.render_attachment
                || spec.present
                || !matches!(
                    spec.format,
                    IrTextureFormat::Bgra8
                        | IrTextureFormat::Rgba8
                        | IrTextureFormat::R8
                        | IrTextureFormat::Rg8
                        | IrTextureFormat::Rgba16Float
                        | IrTextureFormat::Rgba32Float
                )
                || spec.width != target.width
                || spec.height != target.height
                || color
                    .clear
                    .is_some_and(|clear| !clear.iter().all(|component| component.is_finite()))
            {
                return Err(HandleError::InvalidParameter);
            }
            let texture = ir_texture(context, resources, spec)?;
            additional_colors.push(IrPassColorTarget {
                format: ir_storage_pipe_format(
                    spec.format,
                    context.capabilities().supports_native_narrow_color(),
                ),
                surface_handle: texture.surface_handle(),
                resource_id: texture.resource_id(),
                surface_initialized: texture.surface_initialized(),
                clear: color.clear,
            });
        }

        let depth_target = if let Some(spec) = submission.depth_attachment {
            if !matches!(spec.format, IrTextureFormat::Depth32Float)
                || spec.width != target.width
                || spec.height != target.height
                || submission
                    .clear_depth
                    .is_some_and(|depth| !depth.is_finite() || !(0.0..=1.0).contains(&depth))
            {
                return Err(HandleError::InvalidParameter);
            }
            let texture = ir_texture(context, resources, spec)?;
            Some(IrPassDepthTarget {
                surface_handle: texture.surface_handle(),
                surface_initialized: texture.surface_initialized(),
            })
        } else {
            if submission.clear_depth.is_some() {
                return Err(HandleError::InvalidParameter);
            }
            None
        };
        if submission.depth_read_only && submission.depth_attachment.is_none() {
            return Err(HandleError::InvalidParameter);
        }
        let depth_sample_copy = if let Some(spec) = submission.depth_attachment.filter(|spec| {
            submission.depth_read_only
                && submission.draws.iter().any(|draw| {
                    draw.programmable.as_ref().is_some_and(|programmable| {
                        programmable
                            .textures
                            .iter()
                            .any(|binding| binding.texture.slot == spec.slot)
                    })
                })
        }) {
            let source_resource_id = resources
                .textures
                .get(spec.slot)
                .and_then(Option::as_ref)
                .ok_or(HandleError::InvalidParameter)?
                .resource_id();
            let copy_slot = resources
                .depth_sample_copies
                .get_mut(spec.slot)
                .ok_or(HandleError::InvalidParameter)?;
            if copy_slot.is_none() {
                *copy_slot = Some(context.create_ir_texture(IrTextureSpec {
                    render_attachment: false,
                    sampled: true,
                    copy_destination: false,
                    ..spec
                })?);
            }
            let copy = copy_slot.as_ref().ok_or(HandleError::InvalidParameter)?;
            if copy.width != spec.width || copy.height != spec.height {
                return Err(HandleError::InvalidParameter);
            }
            Some((
                spec.slot,
                source_resource_id,
                copy.resource_id,
                copy.sampler_view_handle,
                copy.sampler_view_initialized.get(),
                spec,
            ))
        } else {
            None
        };

        // Shader creation is ordered before the pass, but may occupy several
        // transport packets independently of the draw/constant budget.
        for draw in &submission.draws {
            if let Some(programmable) = &draw.programmable {
                let native = ir_programmable_pipeline(context, resources, &programmable.pipeline)?;
                if !native.initialized.get() {
                    let mut setup = Vec::new();
                    push_programmable_pipeline(&mut setup, native)?;
                    for range in command_packet_ranges(&setup, self.max_command_size())? {
                        mode.prepare_packet(range.len())?;
                        mode.submit(&self.raw, &setup[range])?;
                    }
                    native.initialized.set(true);
                }
            }
        }
        if !submission.vertices.is_empty() {
            self.prepare_ir_upload_arena(context, resources, mode)?;
        }
        let mut commands = Vec::new();
        commands
            .try_reserve(16 * 1024)
            .map_err(|_| HandleError::OutOfResources)?;
        let mut initialized_samplers = Vec::new();
        let mut initialized_pipelines = Vec::new();
        let mut initialized_programmable_pipelines = Vec::new();
        let mut initialized_views = Vec::new();
        if !resources.initialized.get() {
            push_ir_setup(&mut commands, resources);
        }
        if !target.surface_initialized {
            push_surface_with_format(
                &mut commands,
                target.surface_handle,
                target.resource_id,
                target.format,
            );
        }
        for color in &additional_colors {
            if !color.surface_initialized {
                push_surface_with_format(
                    &mut commands,
                    color.surface_handle,
                    color.resource_id,
                    color.format,
                );
            }
        }
        if let (Some(depth_spec), Some(depth_target)) =
            (submission.depth_attachment, depth_target.as_ref())
            && !depth_target.surface_initialized
        {
            let texture = resources
                .textures
                .get(depth_spec.slot)
                .and_then(Option::as_ref)
                .ok_or(HandleError::InvalidParameter)?;
            push_depth_surface(
                &mut commands,
                depth_target.surface_handle,
                texture.resource_id(),
            );
        }
        if let Some((_, source, destination, view, view_initialized, spec)) = depth_sample_copy {
            let rect = crate::driver::IrRect {
                x: 0,
                y: 0,
                width: spec.width,
                height: spec.height,
            };
            // Sampling an attached depth image is an OpenGL feedback loop even
            // with depth writes disabled. Keep the depth test attached to the
            // original and bind a copy of its contents for shader reads.
            push_depth_blit(&mut commands, destination, rect, source, rect);
            if !view_initialized {
                push_ir_sampler_view(
                    &mut commands,
                    view,
                    destination,
                    spec,
                    context.capabilities().supports_native_narrow_color(),
                );
            }
        }
        for upload in &submission.texture_uploads {
            let texture = ir_texture(context, resources, IrTextureSpec { ..upload.texture })?;
            let view_is_pending = initialized_views.contains(&upload.texture.slot);
            if !texture.sampler_view_initialized() && !view_is_pending {
                push_ir_sampler_views(
                    &mut commands,
                    texture,
                    upload.texture,
                    context.capabilities().supports_native_narrow_color(),
                );
                initialized_views.push(upload.texture.slot);
            }
        }
        for draw in &submission.draws {
            validate_ir_draw(
                resources,
                target.width,
                target.height,
                draw,
                submission.vertices.len(),
            )?;
            let pipeline = ir_pipeline(context, resources, draw.pipeline)?;
            let pipeline_is_pending = initialized_pipelines.contains(&draw.pipeline.slot);
            if !pipeline.initialized.get() && !pipeline_is_pending {
                push_ir_pipeline(&mut commands, pipeline);
                initialized_pipelines.push(draw.pipeline.slot);
            }
            if let Some(programmable) = &draw.programmable {
                let native = ir_programmable_pipeline(context, resources, &programmable.pipeline)?;
                let slot = programmable.pipeline.slot;
                if !native.initialized.get() && !initialized_programmable_pipelines.contains(&slot)
                {
                    push_programmable_pipeline(&mut commands, native)?;
                    initialized_programmable_pipelines.push(slot);
                }
                for binding in programmable.storage_buffers.iter() {
                    let buffer = ir_buffer(context, resources, binding.buffer)?;
                    if !buffer.sampler_view_initialized.get() {
                        push_buffer_sampler_view(
                            &mut commands,
                            buffer.sampler_view_handle,
                            buffer.resource_id,
                            buffer.size,
                        )?;
                        buffer.sampler_view_initialized.set(true);
                    }
                }
                for binding in programmable.textures.iter() {
                    let texture = ir_texture(context, resources, binding.texture)?;
                    if !texture.sampler_view_initialized()
                        && !initialized_views.contains(&binding.texture.slot)
                    {
                        push_ir_sampler_views(
                            &mut commands,
                            texture,
                            binding.texture,
                            context.capabilities().supports_native_narrow_color(),
                        );
                        initialized_views.push(binding.texture.slot);
                    }
                    if let Some(state) = binding.sampler {
                        let sampler = ir_sampler(context, resources, state)?;
                        if !sampler.initialized.get() && !initialized_samplers.contains(&state.slot)
                        {
                            push_ir_sampler(&mut commands, sampler);
                            initialized_samplers.push(state.slot);
                        }
                    }
                }
            }
            if let (Some(texture_spec), Some(sampler)) = (draw.texture, draw.sampler) {
                let texture = ir_texture(context, resources, texture_spec)?;
                let view_is_pending = initialized_views.contains(&texture_spec.slot);
                if !texture.sampler_view_initialized() && !view_is_pending {
                    push_ir_sampler_views(
                        &mut commands,
                        texture,
                        texture_spec,
                        context.capabilities().supports_native_narrow_color(),
                    );
                    initialized_views.push(texture_spec.slot);
                }
                let sampler = ir_sampler(context, resources, sampler)?;
                let sampler_is_pending = initialized_samplers.contains(&sampler.state.slot);
                if !sampler.initialized.get() && !sampler_is_pending {
                    push_ir_sampler(&mut commands, sampler);
                    initialized_samplers.push(sampler.state.slot);
                }
            }
        }

        push_ir_bind_pass_state(
            &mut commands,
            target.surface_handle,
            &additional_colors,
            depth_target
                .as_ref()
                .map_or(0, |depth| depth.surface_handle),
            resources.vertex_resource_id,
            target.width,
            target.height,
            target.orientation,
            resources.vertex_shader_handle,
            resources.vertex_elements_handle,
        );
        let pass_scissor = ir_rect_to_pixel_rect(submission.render_area)?;
        push_ir_scissor(&mut commands, pass_scissor)?;
        let full_area = submission.render_area.x == 0
            && submission.render_area.y == 0
            && submission.render_area.width == target.width
            && submission.render_area.height == target.height;
        if full_area && (submission.clear_color.is_some() || submission.clear_depth.is_some()) {
            push_ir_clear(
                &mut commands,
                submission.clear_color,
                submission.clear_depth,
            );
        } else {
            if let Some(clear_color) = submission.clear_color {
                push_ir_clear_surface(
                    &mut commands,
                    target.surface_handle,
                    submission.render_area,
                    clear_color,
                )?;
            }
            if let (Some(clear_depth), Some(depth_target)) =
                (submission.clear_depth, depth_target.as_ref())
            {
                push_ir_clear_depth_surface(
                    &mut commands,
                    depth_target.surface_handle,
                    submission.render_area,
                    clear_depth,
                )?;
            }
        }
        for color in &additional_colors {
            if let Some(clear) = color.clear {
                push_ir_clear_surface(
                    &mut commands,
                    color.surface_handle,
                    submission.render_area,
                    clear,
                )?;
            }
        }
        let vertex_upload = if !submission.vertices.is_empty() {
            push_ir_inline_write(
                &mut commands,
                resources.vertex_resource_id,
                &submission.vertices,
                mode.is_tracked(),
            )?
        } else {
            None
        };

        // Re-emitting the complete state for every draw used to make a pass
        // exceed the queue's 64 KiB opaque-command limit even when the vertex
        // payload itself fit below MAX_IR_VERTICES. Cache state that is purely
        // binding data, but reassert rasterizer and DSA state for every draw:
        // these affect face visibility and depth writes and must not be allowed
        // to leak across the backend's draw setup.
        let mut bound_blend = None;
        let mut bound_fragment_shader = None;
        let mut bound_sampler_view = None;
        let mut bound_sampler_state = None;
        let mut bound_vertex_buffer = Some((resources.vertex_resource_id, 0));
        let mut bound_programmable = false;
        let mut programmable_bindings = ProgrammableBindings::default();
        let mut fixed_uniform_bindings = FixedUniformBindings::default();
        let mut bound_viewport = None;
        let mut bound_scissor = Some((
            pass_scissor.x(),
            pass_scissor.y(),
            pass_scissor.width(),
            pass_scissor.height(),
        ));
        for draw in &submission.draws {
            let pipeline = resources
                .pipelines
                .get(draw.pipeline.slot)
                .and_then(Option::as_ref)
                .ok_or(HandleError::InvalidParameter)?;
            if let Some(viewport) = draw
                .viewport
                .filter(|viewport| bound_viewport != Some(*viewport))
            {
                push_ir_viewport(&mut commands, viewport, target.orientation);
                bound_viewport = Some(viewport);
            }
            if let Some(programmable) = &draw.programmable {
                let native = resources
                    .programmable_pipelines
                    .get(programmable.pipeline.slot)
                    .and_then(Option::as_ref)
                    .ok_or(HandleError::InvalidParameter)?;
                push_programmable_draw(
                    &mut commands,
                    resources,
                    native,
                    pipeline,
                    draw,
                    &mut programmable_bindings,
                    depth_sample_copy.map(|(slot, _, _, view, _, _)| (slot, view)),
                )?;
                // The fixed path must restore all state after a programmable draw.
                bound_programmable = true;
                bound_blend = None;
                bound_fragment_shader = None;
                bound_vertex_buffer = None;
                bound_scissor = None;
                fixed_uniform_bindings = FixedUniformBindings::default();
                continue;
            }
            if bound_programmable {
                programmable_bindings = ProgrammableBindings::default();
                push_bind_shader(
                    &mut commands,
                    PIPE_SHADER_VERTEX,
                    resources.vertex_shader_handle,
                );
                push_bind_object(
                    &mut commands,
                    VIRGL_OBJECT_VERTEX_ELEMENTS,
                    resources.vertex_elements_handle,
                );
                bound_programmable = false;
            }
            let vertex_buffer = if let Some(binding) = draw.vertex_buffer {
                let buffer = resources
                    .buffers
                    .get(binding.buffer.slot)
                    .and_then(Option::as_ref)
                    .filter(|buffer| {
                        buffer.size == binding.buffer.size
                            && buffer.uploaded_revision == Some(binding.buffer.revision)
                    })
                    .ok_or(HandleError::InvalidParameter)?;
                (buffer.resource_id, binding.offset)
            } else {
                (resources.vertex_resource_id, 0)
            };
            if bound_vertex_buffer != Some(vertex_buffer) {
                push_ir_vertex_buffer(&mut commands, vertex_buffer.0, vertex_buffer.1);
                bound_vertex_buffer = Some(vertex_buffer);
            }
            if bound_blend != Some(pipeline.blend_handle) {
                push_bind_object(&mut commands, VIRGL_OBJECT_BLEND, pipeline.blend_handle);
                bound_blend = Some(pipeline.blend_handle);
            }
            push_bind_object(
                &mut commands,
                VIRGL_OBJECT_RASTERIZER,
                pipeline.rasterizer_handle,
            );
            push_bind_object(
                &mut commands,
                VIRGL_OBJECT_DSA,
                pipeline.dsa_handle.unwrap_or(0),
            );
            let fragment_shader = ir_fragment_shader_handle(resources, draw.pipeline.fragment);
            if bound_fragment_shader != Some(fragment_shader) {
                push_fragment_shader(&mut commands, fragment_shader);
                bound_fragment_shader = Some(fragment_shader);
                fixed_uniform_bindings = FixedUniformBindings::default();
            }
            fixed_uniform_bindings.bind(&mut commands, draw.uniforms)?;
            let scissor = ir_rect_to_pixel_rect(draw.scissor)?;
            let scissor_key = (scissor.x(), scissor.y(), scissor.width(), scissor.height());
            if bound_scissor != Some(scissor_key) {
                push_ir_scissor(&mut commands, scissor)?;
                bound_scissor = Some(scissor_key);
            }
            if let (Some(texture_spec), Some(sampler)) = (draw.texture, draw.sampler) {
                let texture = resources
                    .textures
                    .get(texture_spec.slot)
                    .and_then(Option::as_ref)
                    .ok_or(HandleError::InvalidParameter)?;
                let sampler = resources
                    .samplers
                    .get(sampler.slot)
                    .and_then(Option::as_ref)
                    .ok_or(HandleError::InvalidParameter)?;
                let sampler_view = if matches!(
                    draw.pipeline.fragment,
                    IrFragmentProgram::TextureAlphaMask
                        | IrFragmentProgram::TextureVertexColorAlphaMask
                ) {
                    texture.sampler_view_handle()
                } else {
                    texture.programmable_sampler_view_handle()
                };
                if bound_sampler_view != Some(sampler_view) {
                    push_sampler_view_binding(&mut commands, sampler_view);
                    bound_sampler_view = Some(sampler_view);
                }
                if bound_sampler_state != Some(sampler.handle) {
                    push_sampler_state_binding(&mut commands, sampler.handle);
                    bound_sampler_state = Some(sampler.handle);
                }
            }
            push_draw(&mut commands, draw.start_vertex, draw.vertex_count)?;
        }
        if commands.len() > self.max_command_size() {
            return Err(HandleError::InvalidParameter);
        }

        for upload in &submission.texture_uploads {
            self.upload_ir_texture(context, resources, upload.texture, upload, mode)?;
        }
        // Choose the staging range only after uploads and exact packet sizing.
        // Reserving the transport maximum here used to force one native fence
        // per pass, even for a few hundred bytes of drawing commands. Choosing
        // the arena earlier also let intervening texture packets rotate it.
        mode.prepare_packet(commands.len())?;
        if let Some(upload) = vertex_upload {
            let (resource, offset) = mode
                .upload_range(upload.byte_len)?
                .ok_or(HandleError::InvalidParameter)?;
            upload.bind(&mut commands, resource, offset);
        }
        mode.submit(&self.raw, &commands)?;
        if !resources.initialized.get() {
            resources.initialized.set(true);
        }
        for slot in initialized_samplers {
            if let Some(Some(sampler)) = resources.samplers.get(slot) {
                sampler.initialized.set(true);
            }
        }
        for slot in initialized_pipelines {
            if let Some(Some(pipeline)) = resources.pipelines.get(slot) {
                pipeline.initialized.set(true);
            }
        }
        for slot in initialized_programmable_pipelines {
            if let Some(Some(pipeline)) = resources.programmable_pipelines.get(slot) {
                pipeline.initialized.set(true);
            }
        }
        for slot in initialized_views {
            if let Some(Some(texture)) = resources.textures.get(slot) {
                texture.set_sampler_view_initialized();
            }
        }
        if let Some((slot, _, _, _, _, _)) = depth_sample_copy
            && let Some(Some(copy)) = resources.depth_sample_copies.get(slot)
        {
            copy.sampler_view_initialized.set(true);
        }
        if let Some(depth) = submission.depth_attachment
            && let Some(Some(texture)) = resources.textures.get(depth.slot)
        {
            texture.set_surface_initialized();
        }
        for color in &submission.additional_colors {
            if let Some(Some(texture)) = resources.textures.get(color.texture.slot) {
                texture.set_surface_initialized();
            }
        }
        Ok(())
    }

    pub(crate) fn submit(
        &self,
        image: &Image,
        viewport: Viewport,
        clear_color: Color,
        pipeline: &Pipeline,
        vertices: &[VertexClip4Color3],
    ) -> HandleResult<()> {
        if image.context_handle != self.context_handle
            || pipeline.context_handle != self.context_handle
            || pipeline.target_resource_id != image.resource_id
            || viewport.width() == 0
            || viewport.height() == 0
            || vertices.is_empty()
            || vertices.len() > pipeline.max_vertices
            || !vertices.len().is_multiple_of(3)
        {
            return Err(HandleError::InvalidParameter);
        }

        let needs_setup = !pipeline.initialized.get();
        let mut commands = if needs_setup {
            sgfx_codegen_virgl::build_vertex_color_setup(
                pipeline.target_resource_id,
                pipeline.vertex_resource_id,
                core::mem::size_of::<VertexClip4Color3>() as u32,
                match pipeline.cull_mode {
                    CullMode::None => crate::ir::CullMode::None,
                    CullMode::Front => crate::ir::CullMode::Front,
                    CullMode::Back => crate::ir::CullMode::Back,
                },
                match pipeline.front_face {
                    FrontFace::Clockwise => crate::ir::FrontFace::Clockwise,
                    FrontFace::CounterClockwise => crate::ir::FrontFace::CounterClockwise,
                },
            )
        } else {
            Vec::with_capacity(2048)
        };
        push_legacy_bind_state(&mut commands, pipeline.vertex_resource_id);
        push_viewport(&mut commands, viewport, image.orientation);
        push_inline_write(&mut commands, pipeline.vertex_resource_id, vertices);
        push_clear_and_draw(&mut commands, clear_color, vertices.len());
        self.submit_commands(&commands)?;
        if needs_setup {
            pipeline.initialized.set(true);
        }
        Ok(())
    }

    pub(crate) fn submit_composition(
        &self,
        image: &Image,
        clear_color: Option<Color>,
        operations: &[CompositionOperation<'_>],
    ) -> HandleResult<()> {
        if image.context_handle != self.context_handle
            || clear_color.is_some_and(|color| !color.is_finite_unit())
            || operations.len() > MAX_COMPOSITION_OPERATIONS
        {
            return Err(HandleError::InvalidParameter);
        }

        let max_vertices = MAX_COMPOSITION_OPERATIONS
            .checked_mul(6)
            .ok_or(HandleError::InvalidParameter)?;
        let mut vertices = Vec::new();
        vertices
            .try_reserve(max_vertices)
            .map_err(|_| HandleError::OutOfResources)?;
        let mut draws = Vec::new();
        draws
            .try_reserve(operations.len())
            .map_err(|_| HandleError::OutOfResources)?;
        for operation in operations {
            let start_vertex = vertices.len();
            match operation {
                CompositionOperation::Textured {
                    texture,
                    destination,
                    source,
                    opacity,
                    source_alpha,
                    clip,
                } => {
                    if texture.context_handle != self.context_handle
                        || !destination.is_within(image_width(image), image_height(image))
                        || !source.is_within(texture.width, texture.height)
                        || clip.is_some_and(|rect| {
                            !rect.is_within(image_width(image), image_height(image))
                        })
                        || !opacity.is_finite()
                        || !(0.0..=1.0).contains(opacity)
                    {
                        return Err(HandleError::InvalidParameter);
                    }
                    append_composition_quad(
                        &mut vertices,
                        CompositionQuad {
                            target_width: image_width(image),
                            target_height: image_height(image),
                            destination: *destination,
                            source: *source,
                            source_width: texture.width,
                            source_height: texture.height,
                            color: [1.0, 1.0, 1.0, *opacity],
                        },
                    )?;
                    draws.push(CompositionDraw {
                        start_vertex,
                        clip: clip.unwrap_or(PixelRect::new(
                            0,
                            0,
                            image_width(image),
                            image_height(image),
                        )),
                        kind: CompositionDrawKind::Textured {
                            texture,
                            source_alpha: *source_alpha,
                        },
                    });
                }
                CompositionOperation::Solid {
                    destination,
                    color,
                    clip,
                } => {
                    if !destination.is_within(image_width(image), image_height(image))
                        || !color.is_finite_unit()
                        || clip.is_some_and(|rect| {
                            !rect.is_within(image_width(image), image_height(image))
                        })
                    {
                        return Err(HandleError::InvalidParameter);
                    }
                    append_composition_quad(
                        &mut vertices,
                        CompositionQuad {
                            target_width: image_width(image),
                            target_height: image_height(image),
                            destination: *destination,
                            source: PixelRect::new(0, 0, 1, 1),
                            source_width: 1,
                            source_height: 1,
                            color: [color.red, color.green, color.blue, color.alpha],
                        },
                    )?;
                    draws.push(CompositionDraw {
                        start_vertex,
                        clip: clip.unwrap_or(PixelRect::new(
                            0,
                            0,
                            image_width(image),
                            image_height(image),
                        )),
                        kind: CompositionDrawKind::Solid,
                    });
                }
            }
        }

        let command_capacity = composition_command_capacity(vertices.len(), draws.len())?;
        if command_capacity > self.max_command_size() {
            return Err(HandleError::InvalidParameter);
        }
        let mut commands = Vec::new();
        commands
            .try_reserve(command_capacity)
            .map_err(|_| HandleError::OutOfResources)?;
        let needs_setup = !self.composition_initialized.get();
        if needs_setup {
            push_composition_setup(&mut commands);
        }
        let needs_surface = !image.composition_surface_initialized.get();
        if needs_surface {
            push_surface(
                &mut commands,
                image.composition_surface_handle,
                image.resource_id,
            );
        }
        push_composition_bind_state(
            &mut commands,
            image.composition_surface_handle,
            self.composition_vertex_resource_id,
        );
        push_viewport(
            &mut commands,
            Viewport::new(image_width(image), image_height(image)),
            image.orientation,
        );
        if let Some(clear_color) = clear_color {
            push_clear(&mut commands, clear_color);
        }
        if !vertices.is_empty() {
            push_composition_inline_write(
                &mut commands,
                self.composition_vertex_resource_id,
                &vertices,
            )?;
        }

        let mut new_sampler_views: Vec<&Texture> = Vec::new();
        new_sampler_views
            .try_reserve(draws.len())
            .map_err(|_| HandleError::OutOfResources)?;
        for draw in &draws {
            push_scissor(&mut commands, draw.clip)?;
            match &draw.kind {
                CompositionDrawKind::Textured {
                    texture,
                    source_alpha,
                } => {
                    let sampler_view_is_new = !texture.sampler_view_initialized.get()
                        && !new_sampler_views
                            .iter()
                            .any(|pending| core::ptr::eq::<Texture>(*pending, *texture));
                    if sampler_view_is_new {
                        push_sampler_view(
                            &mut commands,
                            texture.sampler_view_handle,
                            texture.resource_id,
                        );
                        new_sampler_views.push(*texture);
                    }
                    push_fragment_shader(
                        &mut commands,
                        match *source_alpha {
                            SourceAlpha::Respect => COMPOSITION_TEXTURE_ALPHA_SHADER_HANDLE,
                            SourceAlpha::Ignore => COMPOSITION_TEXTURE_OPAQUE_SHADER_HANDLE,
                        },
                    );
                    push_sampler_view_binding(&mut commands, texture.sampler_view_handle);
                }
                CompositionDrawKind::Solid => {
                    push_fragment_shader(&mut commands, COMPOSITION_SOLID_SHADER_HANDLE);
                }
            }
            push_draw(&mut commands, draw.start_vertex, 6)?;
        }
        if commands.len() > self.max_command_size() {
            return Err(HandleError::InvalidParameter);
        }
        self.submit_commands(&commands)?;
        if needs_setup {
            self.composition_initialized.set(true);
        }
        if needs_surface {
            image.composition_surface_initialized.set(true);
        }
        for texture in new_sampler_views {
            texture.sampler_view_initialized.set(true);
        }
        Ok(())
    }
}

pub(crate) struct Image {
    raw: RawImage,
    resource_id: u32,
    context_handle: i32,
    orientation: FramebufferOrientation,
    width: u32,
    height: u32,
    composition_surface_handle: u32,
    composition_surface_initialized: Cell<bool>,
    ir_surface_handle: u32,
    pub(crate) ir_surface_initialized: Cell<bool>,
}

pub(crate) struct Texture {
    raw: RawImage,
    resource_id: u32,
    width: u32,
    height: u32,
    context_handle: i32,
    sampler_view_handle: u32,
    r8_sampler_view_handle: u32,
    sampler_view_initialized: Cell<bool>,
    ir_surface_handle: u32,
    ir_surface_initialized: Cell<bool>,
}

impl Drop for Queue {
    fn drop(&mut self) {
        if self.cleanup_failed.get() {
            return;
        }
        let result = (|| {
            retire_native_objects(
                &self.context,
                &self.scheduler,
                &self.cleanup_failed,
                core::iter::empty(),
            )?;
            self.context.detach_buffer(&self.composition_vertex_buffer)
        })();
        if let Err(error) = result {
            self.cleanup_failed.set(true);
            #[cfg(feature = "std")]
            std::eprintln!("[SGFX teardown] stage=queue error={error:?}");
        }
    }
}

impl Image {
    pub(crate) fn context_id(&self) -> i32 {
        self.context_handle
    }

    pub(crate) fn shared_handle(&self) -> &Handle {
        self.raw.as_handle()
    }
}

pub(crate) struct Pipeline {
    vertex_buffer: RawBuffer,
    target_resource_id: u32,
    vertex_resource_id: u32,
    context_handle: i32,
    max_vertices: usize,
    cull_mode: CullMode,
    front_face: FrontFace,
    initialized: Cell<bool>,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        let _ = &self.vertex_buffer;
    }
}

fn empty_slots<T>(count: usize) -> HandleResult<Vec<Option<T>>> {
    let mut slots = Vec::new();
    slots
        .try_reserve_exact(count)
        .map_err(|_| HandleError::OutOfResources)?;
    for _ in 0..count {
        slots.push(None);
    }
    Ok(slots)
}

fn ir_buffer<'resources>(
    context: &Context,
    resources: &'resources mut IrResources,
    spec: IrBufferSpec,
) -> HandleResult<&'resources mut IrBuffer> {
    if spec.slot >= resources.buffers.len() || spec.size == 0 || spec.size > u64::from(u32::MAX) {
        return Err(HandleError::InvalidParameter);
    }
    let slot = resources
        .buffers
        .get_mut(spec.slot)
        .ok_or(HandleError::InvalidParameter)?;
    if slot.is_none() {
        let raw = context.device.raw.create_buffer(spec.size, 0)?;
        let resource_id = resource_id_from_token(context.raw.attach_buffer(&raw)?)?;
        *slot = Some(IrBuffer {
            _raw: raw,
            resource_id,
            size: spec.size,
            uploaded_revision: None,
            sampler_view_handle: context.allocate_object_handle()?,
            sampler_view_initialized: Cell::new(false),
        });
    }
    let buffer = slot.as_mut().ok_or(HandleError::InvalidParameter)?;
    if buffer.size != spec.size {
        return Err(HandleError::InvalidParameter);
    }
    Ok(buffer)
}

fn ir_texture<'resources>(
    context: &Context,
    resources: &'resources mut IrResources,
    spec: IrTextureSpec,
) -> HandleResult<&'resources IrTexture> {
    let known_spec = resources
        .texture_specs
        .get(spec.slot)
        .and_then(|known| *known);
    if let Some(known_spec) = known_spec {
        if known_spec != spec {
            return Err(HandleError::InvalidParameter);
        }
    } else if let Some(known_spec) = resources.texture_specs.get_mut(spec.slot) {
        *known_spec = Some(spec);
    }
    let texture_slot = resources
        .textures
        .get_mut(spec.slot)
        .ok_or(HandleError::InvalidParameter)?;
    if texture_slot.is_none() {
        *texture_slot = Some(IrTexture::Internal(context.create_ir_texture(spec)?));
    }
    let texture = texture_slot.as_ref().ok_or(HandleError::InvalidParameter)?;
    let (width, height) = texture.dimensions();
    if width != spec.width || height != spec.height {
        return Err(HandleError::InvalidParameter);
    }
    Ok(texture)
}

fn narrow_color_blit_submission(copy: IrTextureCopy) -> HandleResult<IrSubmission<'static>> {
    let filter = copy.filter.ok_or(HandleError::InvalidParameter)?;
    if copy.destination_mip != 0
        || copy.source_mip >= 32
        || copy.source.array_layers != 1
        || copy.destination.array_layers != 1
        || !copy.source.sampled
        || !copy.destination.render_attachment
    {
        return Err(HandleError::InvalidParameter);
    }
    let source_width = (copy.source.width >> copy.source_mip).max(1) as f32;
    let source_height = (copy.source.height >> copy.source_mip).max(1) as f32;
    let src = copy.source_rect;
    let dst = copy.destination_rect;
    let mut u = [
        src.x as f32 / source_width,
        (src.x + src.width) as f32 / source_width,
    ];
    let mut v = [
        src.y as f32 / source_height,
        (src.y + src.height) as f32 / source_height,
    ];
    if copy.flips[0] {
        u.swap(0, 1);
    }
    if copy.flips[1] {
        v.swap(0, 1);
    }
    let x = [
        2.0 * dst.x as f32 / copy.destination.width as f32 - 1.0,
        2.0 * (dst.x + dst.width) as f32 / copy.destination.width as f32 - 1.0,
    ];
    let y = [
        1.0 - 2.0 * dst.y as f32 / copy.destination.height as f32,
        1.0 - 2.0 * (dst.y + dst.height) as f32 / copy.destination.height as f32,
    ];
    let mut vertices = Vec::new();
    vertices
        .try_reserve_exact(6)
        .map_err(|_| HandleError::OutOfResources)?;
    for (i, j) in [(0, 0), (1, 0), (0, 1), (0, 1), (1, 0), (1, 1)] {
        vertices.push(IrVertex {
            position: [x[i], y[j], 0.0, 1.0],
            secondary: [1.0; 4],
            tertiary: [u[i], v[j]],
        });
    }
    let replace = crate::driver::IrBlendComponent {
        source_factor: IrBlendFactor::One,
        destination_factor: IrBlendFactor::Zero,
        operation: IrBlendOp::Add,
    };
    let mut draws = Vec::new();
    draws
        .try_reserve_exact(1)
        .map_err(|_| HandleError::OutOfResources)?;
    draws.push(IrDraw {
        draw_index: 0,
        programmable: None,
        start_vertex: 0,
        instance_count: 1,
        first_instance: 0,
        vertex_buffers: [None; 8],
        vertex_count: 6,
        vertex_buffer: None,
        pipeline: IrPipelineState {
            depth_bias: [0; 2],
            depth_clamp: false,
            polygon_mode: crate::ir::PolygonMode::Fill,
            logic_op: None,
            slot: IR_BLIT_PIPELINE_SLOT,
            fragment: IrFragmentProgram::TextureRgba,
            blend: IrBlendState {
                color: replace,
                alpha: replace,
            },
            color_write_mask: 0xf,
            additional_color_blends: [None; 7],
            cull_mode: IrCullMode::None,
            front_face: IrFrontFace::CounterClockwise,
            depth: None,
        },
        texture: Some(copy.source),
        sampler: Some(IrSamplerState {
            slot: IR_BLIT_SAMPLER_SLOT
                + copy.source_mip as usize * 2
                + usize::from(matches!(filter, IrFilterMode::Linear)),
            min_filter: filter,
            mag_filter: filter,
            address_u: IrAddressMode::ClampToEdge,
            address_v: IrAddressMode::ClampToEdge,
            mip_filter: IrFilterMode::Nearest,
            min_lod: copy.source_mip as f32,
            max_lod: copy.source_mip as f32,
            compare: None,
            anisotropy: 1,
            lod_bias: 0.0,
            border_color: [0; 4],
            seamless_cube: true,
        }),
        uniforms: IrUniforms {
            transform: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            color: [1.0; 4],
        },
        scissor: dst,
        viewport: None,
        blend_constant: None,
    });
    Ok(IrSubmission {
        clear_color: None,
        additional_colors: Vec::new(),
        depth_attachment: None,
        depth_read_only: false,
        clear_depth: None,
        render_area: dst,
        vertices,
        draws,
        texture_uploads: Vec::new(),
    })
}

fn ir_sampler<'resources>(
    context: &Context,
    resources: &'resources mut IrResources,
    state: IrSamplerState,
) -> HandleResult<&'resources IrSampler> {
    let sampler_slot = resources
        .samplers
        .get_mut(state.slot)
        .ok_or(HandleError::InvalidParameter)?;
    if sampler_slot.is_none() {
        *sampler_slot = Some(IrSampler {
            handle: context.allocate_object_handle()?,
            state,
            initialized: Cell::new(false),
        });
    }
    let sampler = sampler_slot.as_ref().ok_or(HandleError::InvalidParameter)?;
    if !ir_sampler_states_equal(sampler.state, state) {
        return Err(HandleError::InvalidParameter);
    }
    Ok(sampler)
}

fn ir_pipeline<'resources>(
    context: &Context,
    resources: &'resources mut IrResources,
    state: IrPipelineState,
) -> HandleResult<&'resources IrPipeline> {
    let pipeline_slot = resources
        .pipelines
        .get_mut(state.slot)
        .ok_or(HandleError::InvalidParameter)?;
    if pipeline_slot.is_none() {
        *pipeline_slot = Some(IrPipeline {
            blend_handle: context.allocate_object_handle()?,
            rasterizer_handle: context.allocate_object_handle()?,
            dsa_handle: if state.depth.is_some() {
                Some(context.allocate_object_handle()?)
            } else {
                None
            },
            state,
            initialized: Cell::new(false),
        });
    }
    let pipeline = pipeline_slot
        .as_ref()
        .ok_or(HandleError::InvalidParameter)?;
    if !ir_pipeline_states_equal(pipeline.state, state) {
        return Err(HandleError::InvalidParameter);
    }
    Ok(pipeline)
}

fn ir_sampler_states_equal(left: IrSamplerState, right: IrSamplerState) -> bool {
    left.slot == right.slot
        && left.compare == right.compare
        && left.anisotropy == right.anisotropy
        && left.lod_bias.to_bits() == right.lod_bias.to_bits()
        && left.border_color == right.border_color
        && left.seamless_cube == right.seamless_cube
        && ir_filter_modes_equal(left.min_filter, right.min_filter)
        && ir_filter_modes_equal(left.mag_filter, right.mag_filter)
        && ir_filter_modes_equal(left.mip_filter, right.mip_filter)
        && left.min_lod.to_bits() == right.min_lod.to_bits()
        && left.max_lod.to_bits() == right.max_lod.to_bits()
        && ir_address_modes_equal(left.address_u, right.address_u)
        && ir_address_modes_equal(left.address_v, right.address_v)
}

fn ir_programmable_pipeline<'resources>(
    context: &Context,
    resources: &'resources mut IrResources,
    description: &Rc<IrProgrammablePipeline>,
) -> HandleResult<&'resources IrNativeProgrammablePipeline> {
    let slot = resources
        .programmable_pipelines
        .get_mut(description.slot)
        .ok_or(HandleError::InvalidParameter)?;
    if slot.is_none() {
        *slot = Some(IrNativeProgrammablePipeline {
            description: description.clone(),
            vertex_shader_handle: context.allocate_object_handle()?,
            fragment_shader_handle: context.allocate_object_handle()?,
            vertex_elements_handle: context.allocate_object_handle()?,
            initialized: Cell::new(false),
        });
    }
    let pipeline = slot.as_ref().ok_or(HandleError::InvalidParameter)?;
    if !Rc::ptr_eq(&pipeline.description, description) {
        return Err(HandleError::InvalidParameter);
    }
    Ok(pipeline)
}

fn uploaded_ir_buffer(resources: &IrResources, spec: IrBufferSpec) -> HandleResult<&IrBuffer> {
    resources
        .buffers
        .get(spec.slot)
        .and_then(Option::as_ref)
        .filter(|buffer| {
            buffer.size == spec.size && buffer.uploaded_revision == Some(spec.revision)
        })
        .ok_or(HandleError::InvalidParameter)
}

fn validate_programmable_draw(resources: &IrResources, draw: &IrDraw) -> HandleResult<()> {
    let programmable = draw
        .programmable
        .as_ref()
        .ok_or(HandleError::InvalidParameter)?;
    if programmable.pipeline.slot >= resources.programmable_pipelines.len()
        || draw.pipeline.slot != programmable_pipeline_alias(programmable.pipeline.slot)?
        || draw.texture.is_some()
        || draw.sampler.is_some()
    {
        return Err(HandleError::InvalidParameter);
    }
    let end = draw
        .start_vertex
        .checked_add(draw.vertex_count)
        .ok_or(HandleError::InvalidParameter)?;
    for (slot, layout) in programmable.pipeline.vertex_buffers.iter().enumerate() {
        let binding = draw.vertex_buffers[slot].ok_or(HandleError::InvalidParameter)?;
        uploaded_ir_buffer(resources, binding.buffer)?;
        let elements = if layout.step_mode() == crate::ir::VertexStepMode::Instance {
            u64::from(
                draw.instance_count
                    .checked_sub(1)
                    .ok_or(HandleError::InvalidParameter)?
                    / layout.instance_divisor(),
            ) + 1
        } else if programmable.index_buffer.is_some() {
            1
        } else {
            end as u64
        };
        let attribute_end = layout
            .attributes()
            .iter()
            .map(|a| u64::from(a.offset()) + u64::from(a.format().byte_size()))
            .max()
            .unwrap_or(0);
        let byte_end = elements
            .checked_sub(1)
            .and_then(|last| last.checked_mul(u64::from(layout.stride())))
            .and_then(|n| n.checked_add(u64::from(binding.offset)))
            .and_then(|n| n.checked_add(attribute_end));
        if byte_end.is_none_or(|end| end > binding.buffer.size) {
            return Err(HandleError::InvalidParameter);
        }
    }
    if let Some(binding) = programmable.index_buffer {
        uploaded_ir_buffer(resources, binding.buffer)?;
        let index_size = binding.format.byte_size();
        if u64::from(binding.offset) % index_size != 0
            || (end as u64)
                .checked_mul(index_size)
                .and_then(|size| size.checked_add(u64::from(binding.offset)))
                .is_none_or(|end| end > binding.buffer.size)
        {
            return Err(HandleError::InvalidParameter);
        }
    }
    for constant in programmable.constants.iter() {
        if !matches!(
            constant.stage,
            crate::ir::ShaderStage::Vertex | crate::ir::ShaderStage::Fragment
        ) || constant.words.is_empty()
            || !constant.words.len().is_multiple_of(4)
            || usize::try_from(constant.first_register)
                .ok()
                .and_then(|start| start.checked_mul(4))
                .and_then(|start| start.checked_add(constant.words.len()))
                .is_none_or(|end| end > 4096)
        {
            return Err(HandleError::InvalidParameter);
        }
    }
    for binding in programmable.storage_buffers.iter() {
        if binding.slot >= 16 || binding.buffer.size > MAX_STORAGE_VIEW_BYTES {
            return Err(HandleError::InvalidParameter);
        }
        uploaded_ir_buffer(resources, binding.buffer)?;
    }
    for binding in programmable.textures.iter() {
        if !matches!(
            binding.stage,
            crate::ir::ShaderStage::Vertex | crate::ir::ShaderStage::Fragment
        ) || binding.slot >= 16
            || !binding.texture.sampled
        {
            return Err(HandleError::InvalidParameter);
        }
        if resources
            .texture_specs
            .get(binding.texture.slot)
            .copied()
            .flatten()
            != Some(binding.texture)
        {
            return Err(HandleError::InvalidParameter);
        }
    }
    Ok(())
}

fn ir_pipeline_states_equal(left: IrPipelineState, right: IrPipelineState) -> bool {
    left.slot == right.slot
        && left.depth_bias == right.depth_bias
        && left.depth_clamp == right.depth_clamp
        && left.polygon_mode == right.polygon_mode
        && left.logic_op == right.logic_op
        && ir_fragment_programs_equal(left.fragment, right.fragment)
        && ir_blend_states_equal(left.blend, right.blend)
        && left.color_write_mask == right.color_write_mask
        && left
            .additional_color_blends
            .iter()
            .zip(right.additional_color_blends.iter())
            .all(|(left, right)| match (left, right) {
                (None, None) => true,
                (Some((left_blend, left_mask)), Some((right_blend, right_mask))) => {
                    left_mask == right_mask && ir_blend_states_equal(*left_blend, *right_blend)
                }
                _ => false,
            })
        && ir_cull_modes_equal(left.cull_mode, right.cull_mode)
        && ir_front_faces_equal(left.front_face, right.front_face)
        && match (left.depth, right.depth) {
            (None, None) => true,
            (Some(left), Some(right)) => {
                left.write_enabled == right.write_enabled
                    && core::mem::discriminant(&left.compare)
                        == core::mem::discriminant(&right.compare)
            }
            _ => false,
        }
}

fn ir_fragment_programs_equal(left: IrFragmentProgram, right: IrFragmentProgram) -> bool {
    core::mem::discriminant(&left) == core::mem::discriminant(&right)
}

fn ir_blend_states_equal(left: IrBlendState, right: IrBlendState) -> bool {
    ir_blend_components_equal(left.color, right.color)
        && ir_blend_components_equal(left.alpha, right.alpha)
}

fn ir_blend_components_equal(
    left: crate::driver::IrBlendComponent,
    right: crate::driver::IrBlendComponent,
) -> bool {
    ir_blend_factors_equal(left.source_factor, right.source_factor)
        && ir_blend_factors_equal(left.destination_factor, right.destination_factor)
        && ir_blend_ops_equal(left.operation, right.operation)
}

fn ir_blend_factors_equal(left: IrBlendFactor, right: IrBlendFactor) -> bool {
    core::mem::discriminant(&left) == core::mem::discriminant(&right)
}

fn ir_blend_ops_equal(left: IrBlendOp, right: IrBlendOp) -> bool {
    core::mem::discriminant(&left) == core::mem::discriminant(&right)
}

fn ir_cull_modes_equal(left: IrCullMode, right: IrCullMode) -> bool {
    core::mem::discriminant(&left) == core::mem::discriminant(&right)
}

fn ir_front_faces_equal(left: IrFrontFace, right: IrFrontFace) -> bool {
    core::mem::discriminant(&left) == core::mem::discriminant(&right)
}

fn ir_filter_modes_equal(left: IrFilterMode, right: IrFilterMode) -> bool {
    core::mem::discriminant(&left) == core::mem::discriminant(&right)
}

fn ir_address_modes_equal(left: IrAddressMode, right: IrAddressMode) -> bool {
    core::mem::discriminant(&left) == core::mem::discriminant(&right)
}

fn ir_rect_is_within(rect: crate::driver::IrRect, width: u32, height: u32) -> bool {
    rect.width != 0
        && rect.height != 0
        && rect
            .x
            .checked_add(rect.width)
            .is_some_and(|right| right <= width)
        && rect
            .y
            .checked_add(rect.height)
            .is_some_and(|bottom| bottom <= height)
}

fn ir_rect_to_pixel_rect(rect: crate::driver::IrRect) -> HandleResult<PixelRect> {
    if rect.width == 0
        || rect.height == 0
        || rect.x.checked_add(rect.width).is_none()
        || rect.y.checked_add(rect.height).is_none()
    {
        return Err(HandleError::InvalidParameter);
    }
    Ok(PixelRect::new(rect.x, rect.y, rect.width, rect.height))
}

fn validate_ir_draw(
    resources: &IrResources,
    target_width: u32,
    target_height: u32,
    draw: &IrDraw,
    vertices_len: usize,
) -> HandleResult<()> {
    if let Some([x, y, width, height, min_depth, max_depth]) = draw.viewport
        && crate::ir::Viewport::new(x, y, width, height, min_depth, max_depth).is_err()
    {
        return Err(HandleError::InvalidParameter);
    }
    if draw.programmable.is_some() {
        if !super::driver::draw_count_valid(draw)
            || draw.pipeline.slot >= resources.pipelines.len()
            || !ir_rect_is_within(draw.scissor, target_width, target_height)
        {
            return Err(HandleError::InvalidParameter);
        }
        return validate_programmable_draw(resources, draw);
    }
    let end = draw
        .start_vertex
        .checked_add(draw.vertex_count)
        .ok_or(HandleError::InvalidParameter)?;
    let vertex_range_valid = match draw.vertex_buffer {
        None => end <= vertices_len,
        Some(binding) => {
            let byte_end = end
                .checked_mul(40)
                .and_then(|bytes| bytes.checked_add(binding.offset as usize))
                .and_then(|bytes| u64::try_from(bytes).ok());
            binding.buffer.slot < resources.buffers.len()
                && byte_end.is_some_and(|end| end <= binding.buffer.size)
                && resources
                    .buffers
                    .get(binding.buffer.slot)
                    .and_then(Option::as_ref)
                    .is_some_and(|buffer| {
                        buffer.size == binding.buffer.size
                            && buffer.uploaded_revision == Some(binding.buffer.revision)
                    })
        }
    };
    if draw.vertex_count == 0
        || !draw.vertex_count.is_multiple_of(3)
        || !vertex_range_valid
        || !ir_rect_is_within(draw.scissor, target_width, target_height)
        || !draw
            .uniforms
            .transform
            .iter()
            .all(|value| value.is_finite())
        || !draw.uniforms.color.iter().all(|value| value.is_finite())
        || draw.pipeline.slot >= resources.pipelines.len()
    {
        return Err(HandleError::InvalidParameter);
    }
    match draw.pipeline.fragment {
        IrFragmentProgram::TextureRgba
        | IrFragmentProgram::TextureRgbIgnoreAlpha
        | IrFragmentProgram::TextureAlphaMask
        | IrFragmentProgram::TextureVertexColorRgba
        | IrFragmentProgram::TextureVertexColorRgbIgnoreAlpha
        | IrFragmentProgram::TextureVertexColorAlphaMask => {
            let Some(texture) = draw.texture else {
                return Err(HandleError::InvalidParameter);
            };
            if texture.width == 0
                || texture.height == 0
                || !texture.sampled
                || texture.slot >= resources.textures.len()
                || draw.sampler.is_none()
            {
                return Err(HandleError::InvalidParameter);
            }
        }
        IrFragmentProgram::Solid | IrFragmentProgram::VertexColor => {
            if draw.texture.is_some() || draw.sampler.is_some() {
                return Err(HandleError::InvalidParameter);
            }
        }
    }
    Ok(())
}

pub(crate) fn resource_id_from_token(token: u64) -> HandleResult<u32> {
    u32::try_from(token)
        .ok()
        .filter(|&resource_id| resource_id != 0)
        .ok_or(HandleError::SystemError(-1))
}

fn image_width(image: &Image) -> u32 {
    image.width
}

fn image_height(image: &Image) -> u32 {
    image.height
}

fn composition_command_capacity(vertex_count: usize, draw_count: usize) -> HandleResult<usize> {
    let vertex_dwords = vertex_count
        .checked_mul(10)
        .ok_or(HandleError::InvalidParameter)?;
    let vertex_command_bytes = vertex_dwords
        .checked_add(12)
        .and_then(|dwords| dwords.checked_mul(core::mem::size_of::<u32>()))
        .ok_or(HandleError::InvalidParameter)?;
    let draw_command_bytes = draw_count
        .checked_mul(50)
        .and_then(|dwords| dwords.checked_mul(core::mem::size_of::<u32>()))
        .ok_or(HandleError::InvalidParameter)?;
    (16 * 1024usize)
        .checked_add(vertex_command_bytes)
        .and_then(|bytes| bytes.checked_add(draw_command_bytes))
        .ok_or(HandleError::InvalidParameter)
}

fn append_composition_quad(
    vertices: &mut Vec<CompositionVertex>,
    quad: CompositionQuad,
) -> HandleResult<()> {
    let destination_right = quad
        .destination
        .x()
        .checked_add(quad.destination.width())
        .ok_or(HandleError::InvalidParameter)?;
    let destination_bottom = quad
        .destination
        .y()
        .checked_add(quad.destination.height())
        .ok_or(HandleError::InvalidParameter)?;
    let source_right = quad
        .source
        .x()
        .checked_add(quad.source.width())
        .ok_or(HandleError::InvalidParameter)?;
    let source_bottom = quad
        .source
        .y()
        .checked_add(quad.source.height())
        .ok_or(HandleError::InvalidParameter)?;
    if quad.target_width == 0
        || quad.target_height == 0
        || quad.source_width == 0
        || quad.source_height == 0
        || !quad
            .destination
            .is_within(quad.target_width, quad.target_height)
        || !quad.source.is_within(quad.source_width, quad.source_height)
    {
        return Err(HandleError::InvalidParameter);
    }
    vertices
        .try_reserve(6)
        .map_err(|_| HandleError::OutOfResources)?;
    let left = quad.destination.x() as f32 * 2.0 / quad.target_width as f32 - 1.0;
    let right = destination_right as f32 * 2.0 / quad.target_width as f32 - 1.0;
    let top = 1.0 - quad.destination.y() as f32 * 2.0 / quad.target_height as f32;
    let bottom = 1.0 - destination_bottom as f32 * 2.0 / quad.target_height as f32;
    let source_left = quad.source.x() as f32 / quad.source_width as f32;
    let source_right = source_right as f32 / quad.source_width as f32;
    let source_top = quad.source.y() as f32 / quad.source_height as f32;
    let source_bottom = source_bottom as f32 / quad.source_height as f32;
    let top_left = CompositionVertex {
        clip_position: [left, top, 0.0, 1.0],
        uv: [source_left, source_top],
        color: quad.color,
    };
    let bottom_left = CompositionVertex {
        clip_position: [left, bottom, 0.0, 1.0],
        uv: [source_left, source_bottom],
        color: quad.color,
    };
    let bottom_right = CompositionVertex {
        clip_position: [right, bottom, 0.0, 1.0],
        uv: [source_right, source_bottom],
        color: quad.color,
    };
    let top_right = CompositionVertex {
        clip_position: [right, top, 0.0, 1.0],
        uv: [source_right, source_top],
        color: quad.color,
    };
    vertices.extend_from_slice(&[
        top_left,
        bottom_left,
        bottom_right,
        top_left,
        bottom_right,
        top_right,
    ]);
    Ok(())
}

pub(crate) fn command_header(command: u32, object: u32, payload_dwords: u32) -> u32 {
    command | (object << 8) | (payload_dwords << 16)
}

pub(crate) fn push_dword(commands: &mut Vec<u8>, value: u32) {
    commands.extend_from_slice(&value.to_le_bytes());
}

fn push_words(commands: &mut Vec<u8>, values: &[u32]) -> HandleResult<()> {
    commands
        .try_reserve(core::mem::size_of_val(values))
        .map_err(|_| HandleError::OutOfResources)?;
    commands.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    Ok(())
}

fn push_float(commands: &mut Vec<u8>, value: f32) {
    push_dword(commands, value.to_bits());
}

fn push_bind_object(commands: &mut Vec<u8>, object: u32, handle: u32) {
    push_dword(commands, command_header(VIRGL_CCMD_BIND_OBJECT, object, 1));
    push_dword(commands, handle);
}

fn push_fragment_shader(commands: &mut Vec<u8>, handle: u32) {
    push_bind_shader(commands, PIPE_SHADER_FRAGMENT, handle);
}

pub(crate) fn push_bind_shader(commands: &mut Vec<u8>, stage: u32, handle: u32) {
    push_dword(commands, command_header(VIRGL_CCMD_BIND_SHADER, 0, 2));
    push_dword(commands, handle);
    push_dword(commands, stage);
}

fn ir_storage_pipe_format(format: IrTextureFormat, native_narrow: bool) -> u32 {
    match format.storage_format(native_narrow) {
        IrTextureFormat::R8 => VIRGL_FORMAT_R8_UNORM,
        IrTextureFormat::Rg8 => VIRGL_FORMAT_R8G8_UNORM,
        IrTextureFormat::Depth32Float => VIRGL_FORMAT_Z32_FLOAT,
        IrTextureFormat::Rgba16Float => 94,
        IrTextureFormat::Rgba32Float => 31,
        _ => VIRGL_FORMAT_B8G8R8A8_UNORM,
    }
}

fn push_surface(commands: &mut Vec<u8>, handle: u32, resource_id: u32) {
    push_surface_with_format(commands, handle, resource_id, VIRGL_FORMAT_B8G8R8A8_UNORM);
}

fn push_surface_with_format(commands: &mut Vec<u8>, handle: u32, resource_id: u32, format: u32) {
    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_SURFACE, 5),
    );
    push_dword(commands, handle);
    push_dword(commands, resource_id);
    push_dword(commands, format);
    push_dword(commands, 0);
    push_dword(commands, 0);
}

fn push_depth_surface(commands: &mut Vec<u8>, handle: u32, resource_id: u32) {
    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_SURFACE, 5),
    );
    push_dword(commands, handle);
    push_dword(commands, resource_id);
    push_dword(commands, VIRGL_FORMAT_Z32_FLOAT);
    push_dword(commands, 0);
    push_dword(commands, 0);
}

fn push_composition_setup(commands: &mut Vec<u8>) {
    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_BLEND, 11),
    );
    push_dword(commands, COMPOSITION_BLEND_HANDLE);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(
        commands,
        VIRGL_BLEND_ENABLE
            | (PIPE_BLENDFACTOR_SRC_ALPHA << VIRGL_BLEND_RGB_SRC_FACTOR_SHIFT)
            | (PIPE_BLENDFACTOR_INV_SRC_ALPHA << VIRGL_BLEND_RGB_DST_FACTOR_SHIFT)
            | (PIPE_BLENDFACTOR_ONE << VIRGL_BLEND_ALPHA_SRC_FACTOR_SHIFT)
            | (PIPE_BLENDFACTOR_INV_SRC_ALPHA << VIRGL_BLEND_ALPHA_DST_FACTOR_SHIFT)
            | (0xf << VIRGL_BLEND_COLORMASK_SHIFT),
    );
    for _ in 0..7 {
        push_dword(commands, 0);
    }

    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_RASTERIZER, 9),
    );
    push_dword(commands, COMPOSITION_RASTERIZER_HANDLE);
    push_dword(
        commands,
        VIRGL_RASTERIZER_DEPTH_CLIP | VIRGL_RASTERIZER_SCISSOR,
    );
    push_float(commands, 1.0);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_float(commands, 1.0);
    push_float(commands, 0.0);
    push_float(commands, 0.0);
    push_float(commands, 0.0);

    push_shader(
        commands,
        COMPOSITION_VERTEX_SHADER_HANDLE,
        PIPE_SHADER_VERTEX,
        COMPOSITION_VERTEX_SHADER,
    );
    push_shader(
        commands,
        COMPOSITION_TEXTURE_ALPHA_SHADER_HANDLE,
        PIPE_SHADER_FRAGMENT,
        COMPOSITION_TEXTURE_ALPHA_SHADER,
    );
    push_shader(
        commands,
        COMPOSITION_TEXTURE_OPAQUE_SHADER_HANDLE,
        PIPE_SHADER_FRAGMENT,
        COMPOSITION_TEXTURE_OPAQUE_SHADER,
    );
    push_shader(
        commands,
        COMPOSITION_SOLID_SHADER_HANDLE,
        PIPE_SHADER_FRAGMENT,
        COMPOSITION_SOLID_SHADER,
    );

    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_VERTEX_ELEMENTS, 13),
    );
    push_dword(commands, COMPOSITION_VERTEX_ELEMENTS_HANDLE);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, VIRGL_FORMAT_R32G32B32A32_FLOAT);
    push_dword(commands, 16);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, VIRGL_FORMAT_R32G32_FLOAT);
    push_dword(commands, 24);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, VIRGL_FORMAT_R32G32B32A32_FLOAT);

    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_SAMPLER_STATE, 9),
    );
    push_dword(commands, COMPOSITION_SAMPLER_STATE_HANDLE);
    push_dword(
        commands,
        PIPE_TEX_WRAP_CLAMP_TO_EDGE
            | (PIPE_TEX_WRAP_CLAMP_TO_EDGE << 3)
            | (PIPE_TEX_WRAP_CLAMP_TO_EDGE << 6)
            | (PIPE_TEX_FILTER_LINEAR << 9)
            | (PIPE_TEX_MIPFILTER_NONE << 11)
            | (PIPE_TEX_FILTER_LINEAR << 13),
    );
    push_float(commands, 0.0);
    push_float(commands, 0.0);
    push_float(commands, 0.0);
    for _ in 0..4 {
        push_dword(commands, 0);
    }
}

fn push_composition_bind_state(
    commands: &mut Vec<u8>,
    surface_handle: u32,
    vertex_resource_id: u32,
) {
    push_bind_object(commands, VIRGL_OBJECT_BLEND, COMPOSITION_BLEND_HANDLE);
    push_bind_object(
        commands,
        VIRGL_OBJECT_RASTERIZER,
        COMPOSITION_RASTERIZER_HANDLE,
    );
    push_dword(commands, command_header(VIRGL_CCMD_BIND_SHADER, 0, 2));
    push_dword(commands, COMPOSITION_VERTEX_SHADER_HANDLE);
    push_dword(commands, PIPE_SHADER_VERTEX);
    push_bind_object(
        commands,
        VIRGL_OBJECT_VERTEX_ELEMENTS,
        COMPOSITION_VERTEX_ELEMENTS_HANDLE,
    );
    push_dword(
        commands,
        command_header(VIRGL_CCMD_SET_FRAMEBUFFER_STATE, 0, 3),
    );
    push_dword(commands, 1);
    push_dword(commands, 0);
    push_dword(commands, surface_handle);
    push_dword(
        commands,
        command_header(VIRGL_CCMD_SET_VERTEX_BUFFERS, 0, 3),
    );
    push_dword(commands, core::mem::size_of::<CompositionVertex>() as u32);
    push_dword(commands, 0);
    push_dword(commands, vertex_resource_id);
    push_dword(
        commands,
        command_header(VIRGL_CCMD_BIND_SAMPLER_STATES, 0, 3),
    );
    push_dword(commands, PIPE_SHADER_FRAGMENT);
    push_dword(commands, 0);
    push_dword(commands, COMPOSITION_SAMPLER_STATE_HANDLE);
}

fn push_legacy_bind_state(commands: &mut Vec<u8>, vertex_resource_id: u32) {
    push_bind_object(commands, VIRGL_OBJECT_BLEND, BLEND_HANDLE);
    push_bind_object(commands, VIRGL_OBJECT_RASTERIZER, RASTERIZER_HANDLE);
    push_dword(commands, command_header(VIRGL_CCMD_BIND_SHADER, 0, 2));
    push_dword(commands, VERTEX_SHADER_HANDLE);
    push_dword(commands, PIPE_SHADER_VERTEX);
    push_fragment_shader(commands, FRAGMENT_SHADER_HANDLE);
    push_bind_object(
        commands,
        VIRGL_OBJECT_VERTEX_ELEMENTS,
        VERTEX_ELEMENTS_HANDLE,
    );
    push_dword(
        commands,
        command_header(VIRGL_CCMD_SET_FRAMEBUFFER_STATE, 0, 3),
    );
    push_dword(commands, 1);
    push_dword(commands, 0);
    push_dword(commands, SURFACE_HANDLE);
    push_dword(
        commands,
        command_header(VIRGL_CCMD_SET_VERTEX_BUFFERS, 0, 3),
    );
    push_dword(commands, core::mem::size_of::<VertexClip4Color3>() as u32);
    push_dword(commands, 0);
    push_dword(commands, vertex_resource_id);
}

fn push_sampler_view(commands: &mut Vec<u8>, handle: u32, resource_id: u32) {
    push_sampler_mip_view(commands, handle, resource_id, 1);
}

fn push_sampler_mip_view(commands: &mut Vec<u8>, handle: u32, resource_id: u32, mip_levels: u32) {
    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_SAMPLER_VIEW, 6),
    );
    push_dword(commands, handle);
    push_dword(commands, resource_id);
    push_dword(commands, VIRGL_FORMAT_B8G8R8A8_UNORM);
    push_dword(commands, 0);
    push_dword(commands, (mip_levels - 1) << 8); // first level 0, last level in bits 8..15
    push_dword(
        commands,
        PIPE_SWIZZLE_X | (PIPE_SWIZZLE_Y << 3) | (PIPE_SWIZZLE_Z << 6) | (PIPE_SWIZZLE_W << 9),
    );
}

fn push_ir_sampler_views(
    commands: &mut Vec<u8>,
    texture: &IrTexture,
    spec: IrTextureSpec,
    native_narrow: bool,
) {
    if spec.format == IrTextureFormat::R8 {
        // Keep the fixed alpha-mask sampler contract while storing the logical
        // red channel in physical red, matching render-target writes and clears.
        push_ir_sampler_view_swizzled(
            commands,
            texture.sampler_view_handle(),
            texture.resource_id(),
            spec,
            native_narrow,
            (4 << 3) | (4 << 6) | (PIPE_SWIZZLE_X << 9),
        );
        // Programmable R8 sampling returns (r, 0, 0, 1).
        push_ir_sampler_view_swizzled(
            commands,
            texture.programmable_sampler_view_handle(),
            texture.resource_id(),
            spec,
            native_narrow,
            PIPE_SWIZZLE_X | (4 << 3) | (4 << 6) | (5 << 9),
        );
    } else if spec.format == IrTextureFormat::Rg8 {
        push_ir_sampler_view_swizzled(
            commands,
            texture.sampler_view_handle(),
            texture.resource_id(),
            spec,
            native_narrow,
            PIPE_SWIZZLE_X | (PIPE_SWIZZLE_Y << 3) | (4 << 6) | (5 << 9),
        );
    } else {
        push_ir_sampler_view(
            commands,
            texture.sampler_view_handle(),
            texture.resource_id(),
            spec,
            native_narrow,
        );
    }
}

fn push_ir_sampler_view(
    commands: &mut Vec<u8>,
    handle: u32,
    resource_id: u32,
    spec: IrTextureSpec,
    native_narrow: bool,
) {
    push_ir_sampler_view_swizzled(
        commands,
        handle,
        resource_id,
        spec,
        native_narrow,
        PIPE_SWIZZLE_X | (PIPE_SWIZZLE_Y << 3) | (PIPE_SWIZZLE_Z << 6) | (PIPE_SWIZZLE_W << 9),
    );
}

fn push_ir_sampler_view_swizzled(
    commands: &mut Vec<u8>,
    handle: u32,
    resource_id: u32,
    spec: IrTextureSpec,
    native_narrow: bool,
    swizzle: u32,
) {
    let format = ir_storage_pipe_format(spec.format, native_narrow);
    let target = if spec.cube {
        4
    } else if spec.array_layers > 1 {
        7
    } else {
        2
    };
    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_SAMPLER_VIEW, 6),
    );
    push_dword(commands, handle);
    push_dword(commands, resource_id);
    push_dword(commands, format | (target << 24));
    push_dword(commands, (spec.array_layers - 1) << 16);
    push_dword(commands, (spec.mip_levels - 1) << 8);
    push_dword(commands, swizzle);
}

pub(crate) fn push_destroy_object(commands: &mut Vec<u8>, object: u32, handle: u32) {
    push_dword(
        commands,
        command_header(VIRGL_CCMD_DESTROY_OBJECT, object, 1),
    );
    push_dword(commands, handle);
}

// Lowering caches bindings within one submission only. Clearing all persistent
// resource bindings here is safe: the next submission explicitly rebinds them.
fn push_retirement_unbinds(commands: &mut Vec<u8>) {
    for stage in [PIPE_SHADER_VERTEX, PIPE_SHADER_FRAGMENT] {
        push_dword(
            commands,
            command_header(VIRGL_CCMD_SET_SAMPLER_VIEWS, 0, 34),
        );
        push_dword(commands, stage);
        push_dword(commands, 0);
        for _ in 0..32 {
            push_dword(commands, 0);
        }
    }
    push_dword(
        commands,
        command_header(VIRGL_CCMD_SET_FRAMEBUFFER_STATE, 0, 2),
    );
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(
        commands,
        command_header(VIRGL_CCMD_SET_VERTEX_BUFFERS, 0, 24),
    );
    for _ in 0..24 {
        push_dword(commands, 0);
    }
    push_index_buffer(commands, 0, 0, 0);
}

fn push_sampler_view_binding(commands: &mut Vec<u8>, handle: u32) {
    push_dword(commands, command_header(VIRGL_CCMD_SET_SAMPLER_VIEWS, 0, 3));
    push_dword(commands, PIPE_SHADER_FRAGMENT);
    push_dword(commands, 0);
    push_dword(commands, handle);
}

fn push_resource_copy(
    commands: &mut Vec<u8>,
    destination_resource: u32,
    destination: crate::driver::IrRect,
    source_resource: u32,
    source: crate::driver::IrRect,
) {
    push_dword(
        commands,
        command_header(VIRGL_CCMD_RESOURCE_COPY_REGION, 0, 13),
    );
    push_dword(commands, destination_resource);
    push_dword(commands, 0);
    push_dword(commands, destination.x);
    push_dword(commands, destination.y);
    push_dword(commands, 0);
    push_dword(commands, source_resource);
    push_dword(commands, 0);
    push_dword(commands, source.x);
    push_dword(commands, source.y);
    push_dword(commands, 0);
    push_dword(commands, source.width);
    push_dword(commands, source.height);
    push_dword(commands, 1);
}

fn push_depth_blit(
    commands: &mut Vec<u8>,
    destination_resource: u32,
    destination: crate::driver::IrRect,
    source_resource: u32,
    source: crate::driver::IrRect,
) {
    push_dword(commands, command_header(VIRGL_CCMD_BLIT, 0, 21));
    push_dword(commands, 0x10); // PIPE_MASK_Z, nearest filtering, no scissor.
    push_dword(commands, 0);
    push_dword(commands, 0);
    for word in [
        destination_resource,
        0,
        VIRGL_FORMAT_Z32_FLOAT,
        destination.x,
        destination.y,
        0,
        destination.width,
        destination.height,
        1,
        source_resource,
        0,
        VIRGL_FORMAT_Z32_FLOAT,
        source.x,
        source.y,
        0,
        source.width,
        source.height,
        1,
    ] {
        push_dword(commands, word);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_mip_blit(
    commands: &mut Vec<u8>,
    destination_resource: u32,
    destination_level: u32,
    destination: crate::driver::IrRect,
    source_resource: u32,
    source_level: u32,
    source: crate::driver::IrRect,
    filter: IrFilterMode,
    flips: [bool; 2],
    source_format: u32,
    destination_format: u32,
) {
    push_dword(commands, command_header(VIRGL_CCMD_BLIT, 0, 21));
    // PIPE_MASK_RGBA (not PIPE_CLEAR_COLOR0), image filter, no scissor.
    push_dword(commands, 0xf | (ir_filter_mode(filter) << 8));
    push_dword(commands, 0);
    push_dword(commands, 0);
    for word in [
        destination_resource,
        destination_level,
        destination_format,
        destination.x,
        destination.y,
        0,
        destination.width,
        destination.height,
        1,
        source_resource,
        source_level,
        source_format,
        source.x + if flips[0] { source.width } else { 0 },
        source.y + if flips[1] { source.height } else { 0 },
        0,
        if flips[0] {
            0u32.wrapping_sub(source.width)
        } else {
            source.width
        },
        if flips[1] {
            0u32.wrapping_sub(source.height)
        } else {
            source.height
        },
        1,
    ] {
        push_dword(commands, word);
    }
}

fn push_sampler_state_binding(commands: &mut Vec<u8>, handle: u32) {
    push_dword(
        commands,
        command_header(VIRGL_CCMD_BIND_SAMPLER_STATES, 0, 3),
    );
    push_dword(commands, PIPE_SHADER_FRAGMENT);
    push_dword(commands, 0);
    push_dword(commands, handle);
}

#[derive(Default)]
struct FixedUniformBindings {
    vertex: Option<[u32; 16]>,
    fragment: Option<[u32; 4]>,
}

impl FixedUniformBindings {
    fn bind(&mut self, commands: &mut Vec<u8>, uniforms: IrUniforms) -> HandleResult<()> {
        let vertex = uniforms.transform.map(f32::to_bits);
        if self.vertex != Some(vertex) {
            push_constant_buffer(commands, PIPE_SHADER_VERTEX, &uniforms.transform)?;
            self.vertex = Some(vertex);
        }
        let fragment = uniforms.color.map(f32::to_bits);
        if self.fragment != Some(fragment) {
            push_constant_buffer(commands, PIPE_SHADER_FRAGMENT, &uniforms.color)?;
            self.fragment = Some(fragment);
        }
        Ok(())
    }
}

fn push_constant_buffer(
    commands: &mut Vec<u8>,
    shader_type: u32,
    values: &[f32],
) -> HandleResult<()> {
    let payload = u32::try_from(values.len())
        .ok()
        .and_then(|length| length.checked_add(2))
        .ok_or(HandleError::InvalidParameter)?;
    push_dword(
        commands,
        command_header(VIRGL_CCMD_SET_CONSTANT_BUFFER, 0, payload),
    );
    push_dword(commands, shader_type);
    push_dword(commands, 0);
    for value in values {
        push_float(commands, *value);
    }
    Ok(())
}

pub(crate) fn push_constant_words(
    commands: &mut Vec<u8>,
    shader_type: u32,
    values: &[u32],
) -> HandleResult<()> {
    let payload = u32::try_from(values.len())
        .ok()
        .and_then(|length| length.checked_add(2))
        .ok_or(HandleError::InvalidParameter)?;
    push_dword(
        commands,
        command_header(VIRGL_CCMD_SET_CONSTANT_BUFFER, 0, payload),
    );
    push_dword(commands, shader_type);
    push_dword(commands, 0);
    push_words(commands, values)
}

fn push_ir_setup(commands: &mut Vec<u8>, resources: &IrResources) {
    push_shader(
        commands,
        resources.vertex_shader_handle,
        PIPE_SHADER_VERTEX,
        IR_VERTEX_SHADER,
    );
    push_shader(
        commands,
        resources.solid_fragment_shader_handle,
        PIPE_SHADER_FRAGMENT,
        IR_SOLID_FRAGMENT_SHADER,
    );
    push_shader(
        commands,
        resources.vertex_color_fragment_shader_handle,
        PIPE_SHADER_FRAGMENT,
        IR_VERTEX_COLOR_FRAGMENT_SHADER,
    );
    push_shader(
        commands,
        resources.texture_rgba_fragment_shader_handle,
        PIPE_SHADER_FRAGMENT,
        IR_TEXTURE_RGBA_FRAGMENT_SHADER,
    );
    push_shader(
        commands,
        resources.texture_rgb_ignore_alpha_fragment_shader_handle,
        PIPE_SHADER_FRAGMENT,
        IR_TEXTURE_RGB_IGNORE_ALPHA_FRAGMENT_SHADER,
    );
    push_shader(
        commands,
        resources.texture_alpha_mask_fragment_shader_handle,
        PIPE_SHADER_FRAGMENT,
        IR_TEXTURE_ALPHA_MASK_FRAGMENT_SHADER,
    );
    push_shader(
        commands,
        resources.texture_vertex_color_rgba_fragment_shader_handle,
        PIPE_SHADER_FRAGMENT,
        IR_TEXTURE_VERTEX_COLOR_RGBA_FRAGMENT_SHADER,
    );
    push_shader(
        commands,
        resources.texture_vertex_color_rgb_ignore_alpha_fragment_shader_handle,
        PIPE_SHADER_FRAGMENT,
        IR_TEXTURE_VERTEX_COLOR_RGB_IGNORE_ALPHA_FRAGMENT_SHADER,
    );
    push_shader(
        commands,
        resources.texture_vertex_color_alpha_mask_fragment_shader_handle,
        PIPE_SHADER_FRAGMENT,
        IR_TEXTURE_VERTEX_COLOR_ALPHA_MASK_FRAGMENT_SHADER,
    );
    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_VERTEX_ELEMENTS, 13),
    );
    push_dword(commands, resources.vertex_elements_handle);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, VIRGL_FORMAT_R32G32B32A32_FLOAT);
    push_dword(commands, 16);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, VIRGL_FORMAT_R32G32B32A32_FLOAT);
    push_dword(commands, 32);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, VIRGL_FORMAT_R32G32_FLOAT);
}

fn push_programmable_pipeline(
    commands: &mut Vec<u8>,
    pipeline: &IrNativeProgrammablePipeline,
) -> HandleResult<()> {
    #[cfg(not(feature = "programmable"))]
    {
        let _ = (commands, pipeline);
        return Err(HandleError::Unsupported);
    }
    #[cfg(feature = "programmable")]
    {
        let description = &pipeline.description;
        push_programmable_shader(
            commands,
            pipeline.vertex_shader_handle,
            PIPE_SHADER_VERTEX,
            &description.vertex.tgsi,
        )?;
        push_programmable_shader(
            commands,
            pipeline.fragment_shader_handle,
            PIPE_SHADER_FRAGMENT,
            &description.fragment.tgsi,
        )?;
        push_programmable_vertex_elements(
            commands,
            pipeline.vertex_elements_handle,
            &description.vertex_buffers,
            &description.vertex.input_locations,
        )
    }
}

#[cfg(feature = "programmable")]
pub(crate) fn push_programmable_shader(
    commands: &mut Vec<u8>,
    handle: u32,
    stage: u32,
    source: &str,
) -> HandleResult<()> {
    if source.is_empty() || source.len() > 256 * 1024 || source.as_bytes().contains(&0) {
        return Err(HandleError::InvalidParameter);
    }
    // TGSI text is translated into binary tokens by the renderer. The fixed
    // shader's 300-token allocation is too small for arbitrary compiled code;
    // text byte length conservatively bounds the compiler's token count.
    let mut text = source.as_bytes().to_vec();
    text.push(0);
    let length = text.len();
    text.resize(length.div_ceil(4) * 4, 0);
    for (index, part) in text.chunks(16 * 1024).enumerate() {
        push_dword(
            commands,
            command_header(
                VIRGL_CCMD_CREATE_OBJECT,
                VIRGL_OBJECT_SHADER,
                5 + part.len() as u32 / 4,
            ),
        );
        for word in [
            handle,
            stage,
            if index == 0 {
                length as u32
            } else {
                (1 << 31) | (index as u32 * 16 * 1024)
            },
            source.len() as u32,
            0,
        ] {
            push_dword(commands, word);
        }
        commands.extend_from_slice(part);
    }
    Ok(())
}

fn command_packet_ranges(
    commands: &[u8],
    maximum: usize,
) -> HandleResult<Vec<core::ops::Range<usize>>> {
    let mut ranges = Vec::new();
    let mut start = 0;
    let mut offset = 0;
    while offset < commands.len() {
        let header = commands
            .get(offset..offset + 4)
            .ok_or(HandleError::InvalidParameter)?;
        let length = ((u32::from_ne_bytes(header.try_into().unwrap()) >> 16) as usize + 1) * 4;
        if length > maximum || offset + length > commands.len() {
            return Err(HandleError::InvalidParameter);
        }
        if offset + length - start > maximum {
            ranges.push(start..offset);
            start = offset;
        }
        offset += length;
    }
    if start < offset {
        ranges.push(start..offset);
    }
    Ok(ranges)
}

#[cfg(feature = "programmable")]
fn push_programmable_vertex_elements(
    commands: &mut Vec<u8>,
    handle: u32,
    layouts: &[crate::ir::VertexBufferLayout],
    input_locations: &[u32],
) -> HandleResult<()> {
    let count = input_locations.len() as u32;
    if count > 16 {
        return Err(HandleError::InvalidParameter);
    }
    push_dword(
        commands,
        command_header(
            VIRGL_CCMD_CREATE_OBJECT,
            VIRGL_OBJECT_VERTEX_ELEMENTS,
            1 + 4 * count,
        ),
    );
    push_dword(commands, handle);
    for &location in input_locations {
        // Match the compiler's dense IN slots, preserving each logical
        // attribute's buffer, format, offset and instance divisor.
        let (slot, layout, attribute) = layouts
            .iter()
            .enumerate()
            .find_map(|(slot, layout)| {
                layout
                    .attributes()
                    .iter()
                    .find(|attribute| attribute.location() == location)
                    .map(|attribute| (slot, layout, attribute))
            })
            .ok_or(HandleError::InvalidParameter)?;
        push_dword(commands, attribute.offset());
        push_dword(
            commands,
            if layout.step_mode() == crate::ir::VertexStepMode::Instance {
                layout.instance_divisor()
            } else {
                0
            },
        );
        push_dword(commands, slot as u32);
        push_dword(
            commands,
            match attribute.format() {
                crate::ir::VertexFormat::Float32 => VIRGL_FORMAT_R32_FLOAT,
                crate::ir::VertexFormat::Float32x2 => VIRGL_FORMAT_R32G32_FLOAT,
                crate::ir::VertexFormat::Float32x3 => VIRGL_FORMAT_R32G32B32_FLOAT,
                crate::ir::VertexFormat::Float32x4 => VIRGL_FORMAT_R32G32B32A32_FLOAT,
                crate::ir::VertexFormat::Unorm8x4 => VIRGL_FORMAT_R8G8B8A8_UNORM,
                crate::ir::VertexFormat::Sint32 => 197,
                crate::ir::VertexFormat::Uint32 => 193,
                // VIRGL_FORMAT_R16G16_UINT from the shared VirGL protocol.
                crate::ir::VertexFormat::Uint16x2 => 186,
                crate::ir::VertexFormat::Sint16x4 => 192,
                crate::ir::VertexFormat::Sint16x2 => 190,
                crate::ir::VertexFormat::Snorm8x4 => 77,
                crate::ir::VertexFormat::Uint32x2 => 194,
                crate::ir::VertexFormat::Uint32x3 => 195,
                crate::ir::VertexFormat::Uint32x4 => 196,
                crate::ir::VertexFormat::Sint32x2 => 198,
                crate::ir::VertexFormat::Sint32x3 => 199,
                crate::ir::VertexFormat::Sint32x4 => 200,

                crate::ir::VertexFormat::Float16x2 => 92,
                crate::ir::VertexFormat::Float16x4 => 94,
                crate::ir::VertexFormat::Snorm10_10_10_2 => 173,
            },
        );
    }
    Ok(())
}

/// Binding cache is local to one native packet and is discarded when the
/// fixed pipeline takes over. Rasterizer and DSA state are still reasserted
/// for every draw. Constant packing buffers retain their capacity.
#[derive(Default)]
struct ProgrammableBindings {
    rasterizer: Option<u32>,
    blend_constant: Option<[u32; 4]>,
    dsa: Option<u32>,
    pipeline: Option<(u32, u32, u32, u32)>,
    vertex_buffers: Option<[(u32, u32, u32); 8]>,
    constants: sgfx_core::backend::support::state::SharedState<[IrConstantBuffer]>,
    first_instance: Option<[u32; 3]>,
    vertex_constants: Vec<u32>,
    fragment_constants: Vec<u32>,
    textures: Vec<((u32, u32), (u32, u32))>,
    scissor: Option<PixelRect>,
    index_buffer: Option<(u32, u32, u32)>,
}

fn push_programmable_constants(
    commands: &mut Vec<u8>,
    constants: &Rc<[IrConstantBuffer]>,
    first_instance_register: Option<u32>,
    draw_parameters: [u32; 3],
    bindings: &mut ProgrammableBindings,
) -> HandleResult<()> {
    let constants_unchanged = bindings.constants.matches(constants);
    let instance_unchanged =
        first_instance_register.is_none_or(|_| bindings.first_instance == Some(draw_parameters));
    if constants_unchanged && instance_unchanged {
        return Ok(());
    }
    if !constants_unchanged {
        bindings.vertex_constants.clear();
        bindings.fragment_constants.clear();
        for constant in constants.iter() {
            let values = match constant.stage {
                crate::ir::ShaderStage::Vertex => &mut bindings.vertex_constants,
                crate::ir::ShaderStage::Fragment => &mut bindings.fragment_constants,
                _ => return Err(HandleError::InvalidParameter),
            };
            let start = usize::try_from(constant.first_register)
                .ok()
                .and_then(|register| register.checked_mul(4))
                .ok_or(HandleError::InvalidParameter)?;
            let end = start
                .checked_add(constant.words.len())
                .ok_or(HandleError::InvalidParameter)?;
            if values.len() < end {
                values
                    .try_reserve(end - values.len())
                    .map_err(|_| HandleError::OutOfResources)?;
                values.resize(end, 0);
            }
            values[start..end].copy_from_slice(&constant.words);
        }
    }
    if let Some(register) = first_instance_register {
        let start = usize::try_from(register)
            .ok()
            .and_then(|register| register.checked_mul(4))
            .ok_or(HandleError::InvalidParameter)?;
        let end = start.checked_add(4).ok_or(HandleError::InvalidParameter)?;
        if bindings.vertex_constants.len() < end {
            bindings
                .vertex_constants
                .try_reserve(end - bindings.vertex_constants.len())
                .map_err(|_| HandleError::OutOfResources)?;
            bindings.vertex_constants.resize(end, 0);
        }
        bindings.vertex_constants[start..end].copy_from_slice(&[
            draw_parameters[0],
            draw_parameters[1],
            draw_parameters[2],
            0,
        ]);
    }
    if (!constants_unchanged || !instance_unchanged) && !bindings.vertex_constants.is_empty() {
        push_constant_words(commands, PIPE_SHADER_VERTEX, &bindings.vertex_constants)?;
    }
    if !constants_unchanged && !bindings.fragment_constants.is_empty() {
        push_constant_words(commands, PIPE_SHADER_FRAGMENT, &bindings.fragment_constants)?;
    }
    bindings.constants.remember(constants);
    bindings.first_instance = first_instance_register.map(|_| draw_parameters);
    Ok(())
}

fn push_programmable_texture_binding(
    commands: &mut Vec<u8>,
    bindings: &mut ProgrammableBindings,
    stage: u32,
    slot: u32,
    view: u32,
    sampler: u32,
) -> HandleResult<()> {
    let previous = bindings
        .textures
        .iter()
        .find(|entry| entry.0 == (stage, slot))
        .map(|entry| entry.1);
    if previous.is_none_or(|entry| entry.0 != view) {
        push_dword(commands, command_header(VIRGL_CCMD_SET_SAMPLER_VIEWS, 0, 3));
        push_dword(commands, stage);
        push_dword(commands, slot);
        push_dword(commands, view);
        // SET_SAMPLER_VIEWS unbinds every view after the end of this
        // update. Draw bindings are emitted in ascending slot order, so
        // those views must be emitted again even if their handles match.
        bindings
            .textures
            .retain(|entry| entry.0.0 != stage || entry.0.1 <= slot);
    }
    if previous.is_none_or(|entry| entry.1 != sampler) {
        push_dword(
            commands,
            command_header(VIRGL_CCMD_BIND_SAMPLER_STATES, 0, 3),
        );
        push_dword(commands, stage);
        push_dword(commands, slot);
        push_dword(commands, sampler);
    }
    if let Some(previous) = bindings
        .textures
        .iter_mut()
        .find(|entry| entry.0 == (stage, slot))
    {
        previous.1 = (view, sampler);
    } else {
        bindings
            .textures
            .try_reserve(1)
            .map_err(|_| HandleError::OutOfResources)?;
        bindings.textures.push(((stage, slot), (view, sampler)));
    }
    Ok(())
}

fn push_programmable_draw(
    commands: &mut Vec<u8>,
    resources: &IrResources,
    native: &IrNativeProgrammablePipeline,
    state: &IrPipeline,
    draw: &IrDraw,
    bindings: &mut ProgrammableBindings,
    depth_sample_copy: Option<(usize, u32)>,
) -> HandleResult<()> {
    let programmable = draw
        .programmable
        .as_ref()
        .ok_or(HandleError::InvalidParameter)?;
    let pipeline_key = (
        native.vertex_shader_handle,
        native.fragment_shader_handle,
        native.vertex_elements_handle,
        state.blend_handle,
    );
    if bindings.pipeline != Some(pipeline_key) {
        push_bind_shader(commands, PIPE_SHADER_VERTEX, native.vertex_shader_handle);
        push_bind_shader(
            commands,
            PIPE_SHADER_FRAGMENT,
            native.fragment_shader_handle,
        );
        push_bind_object(
            commands,
            VIRGL_OBJECT_VERTEX_ELEMENTS,
            native.vertex_elements_handle,
        );
        push_bind_object(commands, VIRGL_OBJECT_BLEND, state.blend_handle);
        bindings.pipeline = Some(pipeline_key);
        bindings.constants.clear();
    }
    if bindings.rasterizer != Some(state.rasterizer_handle) {
        push_bind_object(commands, VIRGL_OBJECT_RASTERIZER, state.rasterizer_handle);
        bindings.rasterizer = Some(state.rasterizer_handle);
    }
    if let Some(constant) = draw.blend_constant
        && bindings.blend_constant != Some(constant)
    {
        push_dword(commands, command_header(VIRGL_CCMD_SET_BLEND_COLOR, 0, 4));
        for component in constant {
            push_dword(commands, component);
        }
        bindings.blend_constant = Some(constant);
    }
    let dsa = state.dsa_handle.unwrap_or(0);
    if bindings.dsa != Some(dsa) {
        push_bind_object(commands, VIRGL_OBJECT_DSA, dsa);
        bindings.dsa = Some(dsa);
    }
    let mut vertex_bindings = [(0, 0, 0); 8];
    for (slot, layout) in programmable.pipeline.vertex_buffers.iter().enumerate() {
        let binding = draw.vertex_buffers[slot].ok_or(HandleError::InvalidParameter)?;
        let buffer = uploaded_ir_buffer(resources, binding.buffer)?;
        vertex_bindings[slot] = (buffer.resource_id, layout.stride(), binding.offset);
    }
    if bindings.vertex_buffers != Some(vertex_bindings) {
        let count = programmable.pipeline.vertex_buffers.len();
        push_dword(
            commands,
            command_header(VIRGL_CCMD_SET_VERTEX_BUFFERS, 0, count as u32 * 3),
        );
        for (resource, stride, offset) in vertex_bindings.iter().take(count) {
            push_dword(commands, *stride);
            push_dword(commands, *offset);
            push_dword(commands, *resource);
        }
        bindings.vertex_buffers = Some(vertex_bindings);
    }
    #[cfg(feature = "programmable")]
    let first_instance_register = native.description.vertex.first_instance_register;
    #[cfg(not(feature = "programmable"))]
    let first_instance_register = None;
    push_programmable_constants(
        commands,
        &programmable.constants,
        first_instance_register,
        [
            draw.first_instance,
            programmable
                .index_buffer
                .map_or(draw.start_vertex as u32, |b| b.base_vertex as u32),
            draw.draw_index,
        ],
        bindings,
    )?;
    for binding in programmable.storage_buffers.iter() {
        let stage = match binding.stage {
            crate::ir::ShaderStage::Vertex => PIPE_SHADER_VERTEX,
            crate::ir::ShaderStage::Fragment => PIPE_SHADER_FRAGMENT,
            _ => return Err(HandleError::InvalidParameter),
        };
        let buffer = uploaded_ir_buffer(resources, binding.buffer)?;
        push_programmable_texture_binding(
            commands,
            bindings,
            stage,
            binding.slot,
            buffer.sampler_view_handle,
            0,
        )?;
    }
    for binding in programmable.textures.iter() {
        let stage = match binding.stage {
            crate::ir::ShaderStage::Vertex => PIPE_SHADER_VERTEX,
            crate::ir::ShaderStage::Fragment => PIPE_SHADER_FRAGMENT,
            _ => return Err(HandleError::InvalidParameter),
        };
        let texture = resources
            .textures
            .get(binding.texture.slot)
            .and_then(Option::as_ref)
            .ok_or(HandleError::InvalidParameter)?;
        let sampler_handle = if let Some(state) = binding.sampler {
            let sampler = resources
                .samplers
                .get(state.slot)
                .and_then(Option::as_ref)
                .ok_or(HandleError::InvalidParameter)?;
            if !ir_sampler_states_equal(sampler.state, state) {
                return Err(HandleError::InvalidParameter);
            }
            sampler.handle
        } else {
            0
        };
        push_programmable_texture_binding(
            commands,
            bindings,
            stage,
            binding.slot,
            depth_sample_copy
                .filter(|(slot, _)| *slot == binding.texture.slot)
                .map_or_else(
                    || texture.programmable_sampler_view_handle(),
                    |(_, view)| view,
                ),
            sampler_handle,
        )?;
    }
    let scissor = ir_rect_to_pixel_rect(draw.scissor)?;
    if bindings.scissor != Some(scissor) {
        push_ir_scissor(commands, scissor)?;
        bindings.scissor = Some(scissor);
    }
    if let Some(binding) = programmable.index_buffer {
        let buffer = uploaded_ir_buffer(resources, binding.buffer)?;
        let key = (
            buffer.resource_id,
            binding.format.byte_size() as u32,
            indexed_byte_offset(
                binding.offset,
                draw.start_vertex,
                binding.format.byte_size(),
            )?,
        );
        if bindings.index_buffer != Some(key) {
            push_index_buffer(commands, key.0, key.1, key.2);
            bindings.index_buffer = Some(key);
        }
        push_instanced_draw_parameters(
            commands,
            0,
            draw.vertex_count,
            true,
            binding.base_vertex,
            programmable.pipeline.topology,
            draw.instance_count,
            programmable
                .pipeline
                .primitive_restart
                .then_some(match binding.format {
                    crate::ir::IndexFormat::Uint16 => u32::from(u16::MAX),
                    crate::ir::IndexFormat::Uint32 => u32::MAX,
                }),
        )
    } else {
        push_instanced_draw_parameters(
            commands,
            draw.start_vertex,
            draw.vertex_count,
            false,
            0,
            programmable.pipeline.topology,
            draw.instance_count,
            None,
        )
    }
}

fn indexed_byte_offset(offset: u32, first: usize, index_size: u64) -> HandleResult<u32> {
    // VirGL's indexed draw consumes SET_INDEX_BUFFER.offset directly; DRAW_VBO
    // start only applies to non-indexed draws. Fold Vulkan firstIndex into the
    // byte offset, including it in the binding cache key for every draw.
    (first as u64)
        .checked_mul(index_size)
        .and_then(|bytes| bytes.checked_add(u64::from(offset)))
        .and_then(|bytes| u32::try_from(bytes).ok())
        .ok_or(HandleError::InvalidParameter)
}

fn push_buffer_sampler_view(
    commands: &mut Vec<u8>,
    handle: u32,
    resource: u32,
    size: u64,
) -> HandleResult<()> {
    if size == 0 || size > MAX_STORAGE_VIEW_BYTES || !size.is_multiple_of(4) {
        return Err(HandleError::InvalidParameter);
    }
    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_SAMPLER_VIEW, 6),
    );
    // PIPE_BUFFER = 0. The shader applies descriptor offsets itself so this
    // also works on renderers without GL_ARB_texture_buffer_range.
    for word in [
        handle,
        resource,
        193, /* R32_UINT */
        0,
        (size / 4 - 1) as u32,
        (1 << 3) | (2 << 6) | (3 << 9),
    ] {
        push_dword(commands, word);
    }
    Ok(())
}

fn push_index_buffer(commands: &mut Vec<u8>, resource_id: u32, index_size: u32, offset: u32) {
    push_dword(commands, command_header(VIRGL_CCMD_SET_INDEX_BUFFER, 0, 3));
    for word in [resource_id, index_size, offset] {
        push_dword(commands, word);
    }
}

fn push_ir_pipeline(commands: &mut Vec<u8>, pipeline: &IrPipeline) {
    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_BLEND, 11),
    );
    push_dword(commands, pipeline.blend_handle);
    push_dword(
        commands,
        u32::from(
            pipeline
                .state
                .additional_color_blends
                .iter()
                .any(Option::is_some),
        ) | (u32::from(pipeline.state.logic_op.is_some()) << 1),
    );
    push_dword(commands, pipeline.state.logic_op.map_or(0, ir_logic_op));
    push_dword(
        commands,
        ir_blend_target(pipeline.state.blend, pipeline.state.color_write_mask),
    );
    for target in pipeline.state.additional_color_blends {
        push_dword(
            commands,
            target.map_or(0, |(blend, mask)| ir_blend_target(blend, mask)),
        );
    }
    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_RASTERIZER, 9),
    );
    push_dword(commands, pipeline.rasterizer_handle);
    push_dword(
        commands,
        ir_rasterizer_flags(pipeline.state.cull_mode, pipeline.state.front_face)
            & if pipeline.state.depth_clamp {
                !VIRGL_RASTERIZER_DEPTH_CLIP
            } else {
                u32::MAX
            }
            | match pipeline.state.polygon_mode {
                // PIPE_POLYGON_MODE_* for the front and back faces.
                crate::ir::PolygonMode::Fill => 0,
                crate::ir::PolygonMode::Line => 1 << 10 | 1 << 12,
                crate::ir::PolygonMode::Point => 2 << 10 | 2 << 12,
            }
            | if pipeline.state.depth_bias.map(f32::from_bits) != [0.0; 2] {
                // Offset lines, points and filled triangles alike.
                match pipeline.state.polygon_mode {
                    crate::ir::PolygonMode::Fill => 1 << 20,
                    crate::ir::PolygonMode::Line => 1 << 18,
                    crate::ir::PolygonMode::Point => 1 << 19,
                }
            } else {
                0
            },
    );
    push_float(commands, 1.0);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_float(commands, 1.0);
    push_dword(commands, pipeline.state.depth_bias[0]);
    push_dword(commands, pipeline.state.depth_bias[1]);
    push_float(commands, 0.0);
    if let (Some(handle), Some(depth)) = (pipeline.dsa_handle, pipeline.state.depth) {
        push_ir_dsa(commands, handle, depth);
    }
}

fn ir_blend_target(blend: IrBlendState, color_write_mask: u8) -> u32 {
    VIRGL_BLEND_ENABLE
        | (ir_blend_op(blend.color.operation) << 1)
        | (ir_blend_factor(blend.color.source_factor) << VIRGL_BLEND_RGB_SRC_FACTOR_SHIFT)
        | (ir_blend_factor(blend.color.destination_factor) << VIRGL_BLEND_RGB_DST_FACTOR_SHIFT)
        | (ir_blend_op(blend.alpha.operation) << 14)
        | (ir_blend_factor(blend.alpha.source_factor) << VIRGL_BLEND_ALPHA_SRC_FACTOR_SHIFT)
        | (ir_blend_factor(blend.alpha.destination_factor) << VIRGL_BLEND_ALPHA_DST_FACTOR_SHIFT)
        | (u32::from(color_write_mask) << VIRGL_BLEND_COLORMASK_SHIFT)
}

fn push_ir_dsa(commands: &mut Vec<u8>, handle: u32, depth: crate::driver::IrDepthState) {
    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_DSA, 5),
    );
    push_dword(commands, handle);
    let flags =
        1 | (u32::from(depth.write_enabled) << 1) | (ir_compare_function(depth.compare) << 2);
    push_dword(commands, flags);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_float(commands, 0.0);
}

fn push_ir_sampler(commands: &mut Vec<u8>, sampler: &IrSampler) {
    push_dword(
        commands,
        command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_SAMPLER_STATE, 9),
    );
    push_dword(commands, sampler.handle);
    let state = sampler.state;
    push_dword(
        commands,
        ir_address_mode(state.address_u)
            | (ir_address_mode(state.address_v) << 3)
            | (PIPE_TEX_WRAP_CLAMP_TO_EDGE << 6)
            | (ir_filter_mode(state.min_filter) << 9)
            | (ir_filter_mode(state.mip_filter) << 11)
            | (ir_filter_mode(state.mag_filter) << 13)
            | (u32::from(state.anisotropy) << 20)
            | (u32::from(state.compare.is_some()) << 15)
            | (state.compare.map_or(0, |compare| match compare {
                crate::ir::CompareFunction::Never => 0,
                crate::ir::CompareFunction::Less => 1,
                crate::ir::CompareFunction::Equal => 2,
                crate::ir::CompareFunction::LessEqual => 3,
                crate::ir::CompareFunction::Greater => 4,
                crate::ir::CompareFunction::NotEqual => 5,
                crate::ir::CompareFunction::GreaterEqual => 6,
                crate::ir::CompareFunction::Always => 7,
            }) << 16)
            | (u32::from(state.seamless_cube) << 19),
    );
    push_float(commands, state.lod_bias);
    push_float(commands, state.min_lod);
    push_float(commands, state.max_lod);
    for component in state.border_color {
        push_dword(commands, component);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_ir_bind_pass_state(
    commands: &mut Vec<u8>,
    surface_handle: u32,
    additional_surface_handles: &[IrPassColorTarget],
    depth_surface_handle: u32,
    vertex_resource_id: u32,
    width: u32,
    height: u32,
    orientation: FramebufferOrientation,
    vertex_shader_handle: u32,
    vertex_elements_handle: u32,
) {
    push_dword(commands, command_header(VIRGL_CCMD_BIND_SHADER, 0, 2));
    push_dword(commands, vertex_shader_handle);
    push_dword(commands, PIPE_SHADER_VERTEX);
    push_bind_object(
        commands,
        VIRGL_OBJECT_VERTEX_ELEMENTS,
        vertex_elements_handle,
    );
    push_dword(
        commands,
        command_header(
            VIRGL_CCMD_SET_FRAMEBUFFER_STATE,
            0,
            3 + additional_surface_handles.len() as u32,
        ),
    );
    push_dword(commands, 1 + additional_surface_handles.len() as u32);
    push_dword(commands, depth_surface_handle);
    push_dword(commands, surface_handle);
    for color in additional_surface_handles {
        push_dword(commands, color.surface_handle);
    }
    push_dword(
        commands,
        command_header(VIRGL_CCMD_SET_VERTEX_BUFFERS, 0, 3),
    );
    push_dword(commands, 40);
    push_dword(commands, 0);
    push_dword(commands, vertex_resource_id);
    push_viewport(commands, Viewport::new(width, height), orientation);
}

fn push_ir_vertex_buffer(commands: &mut Vec<u8>, resource_id: u32, offset: u32) {
    push_dword(
        commands,
        command_header(VIRGL_CCMD_SET_VERTEX_BUFFERS, 0, 3),
    );
    push_dword(commands, 40);
    push_dword(commands, offset);
    push_dword(commands, resource_id);
}

fn push_ir_clear(commands: &mut Vec<u8>, color: Option<[f32; 4]>, depth: Option<f32>) {
    push_dword(commands, command_header(VIRGL_CCMD_CLEAR, 0, 8));
    push_dword(
        commands,
        if color.is_some() {
            PIPE_CLEAR_COLOR0
        } else {
            0
        } | if depth.is_some() { PIPE_CLEAR_DEPTH } else { 0 },
    );
    for component in color.unwrap_or([0.0; 4]) {
        push_float(commands, component);
    }
    let depth = f64::from(depth.unwrap_or(1.0)).to_bits();
    push_dword(commands, depth as u32);
    push_dword(commands, (depth >> 32) as u32);
    push_dword(commands, 0);
}

fn push_ir_clear_depth_surface(
    commands: &mut Vec<u8>,
    surface_handle: u32,
    area: crate::driver::IrRect,
    depth: f32,
) -> HandleResult<()> {
    push_dword(commands, command_header(VIRGL_CCMD_CLEAR_SURFACE, 0, 10));
    push_dword(commands, PIPE_CLEAR_DEPTH << 1);
    push_dword(commands, surface_handle);
    let depth = f64::from(depth).to_bits();
    push_dword(commands, depth as u32);
    push_dword(commands, (depth >> 32) as u32);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, area.x);
    push_dword(commands, area.y);
    push_dword(commands, area.width);
    push_dword(commands, area.height);
    Ok(())
}

fn push_ir_clear_surface(
    commands: &mut Vec<u8>,
    surface_handle: u32,
    area: crate::driver::IrRect,
    color: [f32; 4],
) -> HandleResult<()> {
    // VIRGL_CCMD_CLEAR disables scissoring. CLEAR_SURFACE carries an explicit
    // rectangle and therefore implements SGFX LoadOp::Clear's render-area
    // semantics without touching preserved pixels outside `area`. IR targets
    // already use an upper-left framebuffer orientation through the negative
    // viewport, so protocol rectangles stay in the same upper-left space.
    push_dword(commands, command_header(VIRGL_CCMD_CLEAR_SURFACE, 0, 10));
    push_dword(commands, PIPE_CLEAR_COLOR0 << 1);
    push_dword(commands, surface_handle);
    for component in color {
        push_float(commands, component);
    }
    push_dword(commands, area.x);
    push_dword(commands, area.y);
    push_dword(commands, area.width);
    push_dword(commands, area.height);
    Ok(())
}

struct PendingVertexUpload {
    inline_start: usize,
    copy_start: usize,
    byte_len: u32,
}

impl PendingVertexUpload {
    fn bind(self, commands: &mut [u8], resource: u32, offset: u32) {
        // Both command records were emitted together below. Patch only their
        // staging source; the vertex payload and final destination stay put.
        for (word, value) in [
            (self.inline_start + 4, resource),
            (self.inline_start + 24, offset),
            (self.copy_start + 24, resource),
            (self.copy_start + 32, offset),
        ] {
            commands[word..word + 4].copy_from_slice(&value.to_ne_bytes());
        }
    }
}

fn push_ir_inline_write(
    commands: &mut Vec<u8>,
    resource_id: u32,
    vertices: &[IrVertex],
    staged: bool,
) -> HandleResult<Option<PendingVertexUpload>> {
    let components = vertices
        .len()
        .checked_mul(10)
        .ok_or(HandleError::InvalidParameter)?;
    let components = u32::try_from(components).map_err(|_| HandleError::InvalidParameter)?;
    let byte_len = vertices
        .len()
        .checked_mul(40)
        .and_then(|length| u32::try_from(length).ok())
        .ok_or(HandleError::InvalidParameter)?;
    let inline_start = commands.len();
    push_dword(
        commands,
        command_header(VIRGL_CCMD_RESOURCE_INLINE_WRITE, 0, 11 + components),
    );
    push_dword(commands, resource_id);
    for _ in 0..4 {
        push_dword(commands, 0);
    }
    push_dword(commands, 0);
    for _ in 0..2 {
        push_dword(commands, 0);
    }
    push_dword(commands, byte_len);
    push_dword(commands, 1);
    push_dword(commands, 1);
    for vertex in vertices {
        for component in vertex.position {
            push_float(commands, component);
        }
        for component in vertex.secondary {
            push_float(commands, component);
        }
        for component in vertex.tertiary {
            push_float(commands, component);
        }
    }
    if staged {
        let copy_start = commands.len();
        push_ir_buffer_copy(commands, resource_id, 0, resource_id, 0, byte_len);
        return Ok(Some(PendingVertexUpload {
            inline_start,
            copy_start,
            byte_len,
        }));
    }
    Ok(None)
}

fn push_ir_buffer_upload(
    commands: &mut Vec<u8>,
    resource_id: u32,
    offset: u32,
    bytes: &[u8],
    mode: &mut SubmitMode,
) -> HandleResult<()> {
    let length = u32::try_from(bytes.len()).map_err(|_| HandleError::InvalidParameter)?;
    if let Some((source, source_offset)) = mode.upload_range(length)? {
        push_ir_buffer_inline_write(commands, source, source_offset, bytes)?;
        push_ir_buffer_copy(commands, resource_id, offset, source, source_offset, length);
        Ok(())
    } else {
        push_ir_buffer_inline_write(commands, resource_id, offset, bytes)
    }
}

fn push_ir_buffer_copy(
    commands: &mut Vec<u8>,
    destination: u32,
    destination_offset: u32,
    source: u32,
    source_offset: u32,
    length: u32,
) {
    // PIPE_BUFFER copies use byte offsets and byte lengths, not texture pixels.
    push_dword(
        commands,
        command_header(VIRGL_CCMD_RESOURCE_COPY_REGION, 0, 13),
    );
    for value in [
        destination,
        0,
        destination_offset,
        0,
        0,
        source,
        0,
        source_offset,
        0,
        0,
        length,
        1,
        1,
    ] {
        push_dword(commands, value);
    }
}

fn push_ir_buffer_inline_write(
    commands: &mut Vec<u8>,
    resource_id: u32,
    offset: u32,
    bytes: &[u8],
) -> HandleResult<()> {
    if resource_id == 0
        || bytes.is_empty()
        || !bytes.len().is_multiple_of(core::mem::size_of::<u32>())
    {
        return Err(HandleError::InvalidParameter);
    }
    let components = u32::try_from(bytes.len() / core::mem::size_of::<u32>())
        .map_err(|_| HandleError::InvalidParameter)?;
    let byte_len = u32::try_from(bytes.len()).map_err(|_| HandleError::InvalidParameter)?;
    push_dword(
        commands,
        command_header(VIRGL_CCMD_RESOURCE_INLINE_WRITE, 0, 11 + components),
    );
    push_dword(commands, resource_id);
    // level, usage, stride, layer_stride
    for _ in 0..4 {
        push_dword(commands, 0);
    }
    // PIPE_BUFFER transfers use box.x as the byte offset and box.width as the
    // byte count. The remaining two origins and dimensions stay 0/1.
    push_dword(commands, offset);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, byte_len);
    push_dword(commands, 1);
    push_dword(commands, 1);
    commands.extend_from_slice(bytes);
    Ok(())
}

// Inline bytes belong to the submitted packet, not to a shared transfer
// backing that a later upload could overwrite while the GPU is still reading.
// VirGL's payload is 11 header words followed by tightly packed pixel bytes.
fn submit_ir_texture_inline_write(
    resource_id: u32,
    upload: &IrTextureUpload<'_>,
    max_command_size: usize,
    mut submit: impl FnMut(&[u8]) -> HandleResult<()>,
) -> HandleResult<()> {
    const FIXED_BYTES: usize = 12 * core::mem::size_of::<u32>();
    // The packet header has a 16-bit word count, excluding the header itself.
    const MAX_PACKET_BYTES: usize = (u16::MAX as usize + 1) * 4;
    let max_payload = max_command_size
        .min(MAX_PACKET_BYTES)
        .checked_sub(FIXED_BYTES)
        .map(|bytes| bytes & !3)
        .filter(|bytes| *bytes >= 4)
        .ok_or(HandleError::InvalidParameter)?;
    let rect = upload.destination;
    let bytes_per_texel = upload.storage_format.bytes_per_texel();
    let row_bytes = usize::try_from(rect.width)
        .ok()
        .and_then(|width| width.checked_mul(bytes_per_texel))
        .ok_or(HandleError::InvalidParameter)?;
    let byte_len = row_bytes
        .checked_mul(rect.height as usize)
        .ok_or(HandleError::InvalidParameter)?;
    if resource_id == 0
        || upload.array_layer >= upload.texture.array_layers
        || upload.mip_level >= upload.texture.mip_levels
        || upload.mip_level >= 32
        || !ir_rect_is_within(
            rect,
            (upload.texture.width >> upload.mip_level).max(1),
            (upload.texture.height >> upload.mip_level).max(1),
        )
        || !matches!(
            upload.storage_format,
            IrTextureFormat::Bgra8
                | IrTextureFormat::R8
                | IrTextureFormat::Rg8
                | IrTextureFormat::Depth32Float
                | IrTextureFormat::Rgba16Float
                | IrTextureFormat::Rgba32Float
        )
        || upload.texture.format == IrTextureFormat::Depth32Float
            && upload.storage_format != IrTextureFormat::Depth32Float
        || upload.storage_format != IrTextureFormat::Bgra8
            && upload.storage_format != upload.texture.format
        || upload.pixels.len() != byte_len
    {
        return Err(HandleError::InvalidParameter);
    }

    let mut commands = Vec::new();
    commands
        .try_reserve_exact(FIXED_BYTES + ((max_payload.min(byte_len) + 3) & !3))
        .map_err(|_| HandleError::OutOfResources)?;
    let mut y = 0;
    while y < rect.height {
        // Prefer whole rows. If even one row exceeds the transport limit,
        // split that row into horizontal spans without carrying source padding.
        let rows = if row_bytes <= max_payload {
            (max_payload / row_bytes).min((rect.height - y) as usize) as u32
        } else {
            1
        };
        let mut x = 0;
        while x < rect.width {
            let width = (rect.width - x).min((max_payload / bytes_per_texel) as u32);
            let stride = width * bytes_per_texel as u32;
            let length = stride as usize * rows as usize;
            let padded_length = (length + 3) & !3;
            let start = y as usize * row_bytes + x as usize * bytes_per_texel;
            let pixels = upload
                .pixels
                .get(start..start + length)
                .ok_or(HandleError::InvalidParameter)?;
            commands.clear();
            push_dword(
                &mut commands,
                command_header(
                    VIRGL_CCMD_RESOURCE_INLINE_WRITE,
                    0,
                    11 + (padded_length / 4) as u32,
                ),
            );
            push_dword(&mut commands, resource_id);
            push_dword(&mut commands, upload.mip_level);
            push_dword(&mut commands, 0); // unused transfer usage; not a synchronization flag
            push_dword(&mut commands, stride);
            push_dword(&mut commands, length as u32); // layer stride
            push_dword(&mut commands, rect.x + x);
            push_dword(&mut commands, rect.y + y);
            push_dword(&mut commands, upload.array_layer);
            push_dword(&mut commands, width);
            push_dword(&mut commands, rows);
            push_dword(&mut commands, 1);
            commands.extend_from_slice(pixels);
            // VirGL packet lengths are dwords; the transfer's row/layer
            // strides remain bytes. Only the packet tail is padded.
            commands.resize(FIXED_BYTES + padded_length, 0);
            submit(&commands)?;
            x += width;
        }
        y += rows;
    }
    Ok(())
}

fn ir_fragment_shader_handle(resources: &IrResources, fragment: IrFragmentProgram) -> u32 {
    match fragment {
        IrFragmentProgram::Solid => resources.solid_fragment_shader_handle,
        IrFragmentProgram::VertexColor => resources.vertex_color_fragment_shader_handle,
        IrFragmentProgram::TextureRgba => resources.texture_rgba_fragment_shader_handle,
        IrFragmentProgram::TextureRgbIgnoreAlpha => {
            resources.texture_rgb_ignore_alpha_fragment_shader_handle
        }
        IrFragmentProgram::TextureAlphaMask => resources.texture_alpha_mask_fragment_shader_handle,
        IrFragmentProgram::TextureVertexColorRgba => {
            resources.texture_vertex_color_rgba_fragment_shader_handle
        }
        IrFragmentProgram::TextureVertexColorRgbIgnoreAlpha => {
            resources.texture_vertex_color_rgb_ignore_alpha_fragment_shader_handle
        }
        IrFragmentProgram::TextureVertexColorAlphaMask => {
            resources.texture_vertex_color_alpha_mask_fragment_shader_handle
        }
    }
}

fn ir_blend_factor(factor: IrBlendFactor) -> u32 {
    match factor {
        IrBlendFactor::Zero => PIPE_BLENDFACTOR_ZERO,
        IrBlendFactor::One => PIPE_BLENDFACTOR_ONE,
        IrBlendFactor::SourceAlpha => PIPE_BLENDFACTOR_SRC_ALPHA,
        IrBlendFactor::OneMinusSourceAlpha => PIPE_BLENDFACTOR_INV_SRC_ALPHA,
        IrBlendFactor::DestinationAlpha => PIPE_BLENDFACTOR_DST_ALPHA,
        IrBlendFactor::OneMinusDestinationAlpha => PIPE_BLENDFACTOR_INV_DST_ALPHA,
        IrBlendFactor::SourceColor => PIPE_BLENDFACTOR_SRC_COLOR,
        IrBlendFactor::OneMinusSourceColor => PIPE_BLENDFACTOR_INV_SRC_COLOR,
        IrBlendFactor::DestinationColor => PIPE_BLENDFACTOR_DST_COLOR,
        IrBlendFactor::OneMinusDestinationColor => PIPE_BLENDFACTOR_INV_DST_COLOR,
        IrBlendFactor::Constant => PIPE_BLENDFACTOR_CONST_COLOR,
        IrBlendFactor::OneMinusConstant => PIPE_BLENDFACTOR_INV_CONST_COLOR,
        IrBlendFactor::ConstantAlpha => PIPE_BLENDFACTOR_CONST_ALPHA,
        IrBlendFactor::OneMinusConstantAlpha => PIPE_BLENDFACTOR_INV_CONST_ALPHA,
        IrBlendFactor::SourceAlphaSaturated => PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE,
    }
}

fn ir_logic_op(operation: crate::ir::LogicOp) -> u32 {
    // PIPE_LOGICOP_* encodes the truth table, unlike the portable order.
    use crate::ir::LogicOp;
    match operation {
        LogicOp::Clear => 0,
        LogicOp::Nor => 1,
        LogicOp::AndInverted => 2,
        LogicOp::CopyInverted => 3,
        LogicOp::AndReverse => 4,
        LogicOp::Invert => 5,
        LogicOp::Xor => 6,
        LogicOp::Nand => 7,
        LogicOp::And => 8,
        LogicOp::Equivalent => 9,
        LogicOp::NoOp => 10,
        LogicOp::OrInverted => 11,
        LogicOp::Copy => 12,
        LogicOp::OrReverse => 13,
        LogicOp::Or => 14,
        LogicOp::Set => 15,
    }
}

fn ir_blend_op(operation: IrBlendOp) -> u32 {
    match operation {
        IrBlendOp::Add => PIPE_BLEND_ADD,
        IrBlendOp::Subtract => PIPE_BLEND_SUBTRACT,
        IrBlendOp::ReverseSubtract => PIPE_BLEND_REVERSE_SUBTRACT,
        IrBlendOp::Min => 3, // PIPE_BLEND_MIN
        IrBlendOp::Max => 4, // PIPE_BLEND_MAX
    }
}

fn ir_compare_function(compare: IrCompareFunction) -> u32 {
    match compare {
        IrCompareFunction::Never => 0,
        IrCompareFunction::Less => 1,
        IrCompareFunction::Equal => 2,
        IrCompareFunction::LessEqual => 3,
        IrCompareFunction::Greater => 4,
        IrCompareFunction::NotEqual => 5,
        IrCompareFunction::GreaterEqual => 6,
        IrCompareFunction::Always => 7,
    }
}

fn ir_filter_mode(filter: IrFilterMode) -> u32 {
    match filter {
        IrFilterMode::Nearest => PIPE_TEX_FILTER_NEAREST,
        IrFilterMode::Linear => PIPE_TEX_FILTER_LINEAR,
    }
}

fn ir_address_mode(address: IrAddressMode) -> u32 {
    match address {
        IrAddressMode::ClampToEdge => PIPE_TEX_WRAP_CLAMP_TO_EDGE,
        IrAddressMode::Repeat => PIPE_TEX_WRAP_REPEAT,
        IrAddressMode::MirrorRepeat => PIPE_TEX_WRAP_MIRROR_REPEAT,
        IrAddressMode::ClampToBorder => PIPE_TEX_WRAP_CLAMP_TO_BORDER,
    }
}

enum BufferUploadRanges<'a> {
    Single(core::ops::Range<usize>),
    Sparse(&'a [core::ops::Range<usize>]),
}

impl BufferUploadRanges<'_> {
    fn as_slice(&self) -> &[core::ops::Range<usize>] {
        match self {
            Self::Single(range) => core::slice::from_ref(range),
            Self::Sparse(ranges) => ranges,
        }
    }
}

fn ir_buffer_upload_ranges(
    uploaded_revision: Option<u64>,
    revision: u64,
    length: usize,
    update: Option<&IrBufferUpdate>,
) -> HandleResult<BufferUploadRanges<'_>> {
    let envelope = ir_buffer_upload_range(uploaded_revision, revision, length, update)?;
    let Some(update) = update else {
        return Ok(BufferUploadRanges::Single(envelope));
    };
    if uploaded_revision != Some(update.previous_revision) || update.previous_revision >= revision {
        return Ok(BufferUploadRanges::Single(envelope));
    }
    let Some(intervals) = &update.intervals else {
        return Ok(BufferUploadRanges::Single(envelope));
    };
    let ranges = intervals.ranges();
    if ranges.is_empty() {
        return Ok(BufferUploadRanges::Single(0..length));
    }
    if ranges.len() > crate::driver::MAX_BUFFER_DIRTY_INTERVALS
        || ranges.first().unwrap().start != envelope.start
        || ranges.last().unwrap().end != envelope.end
        || ranges.iter().any(|range| {
            range.start >= range.end
                || range.end > length
                || !range.start.is_multiple_of(4)
                || !range.end.is_multiple_of(4)
        })
        || ranges.windows(2).any(|pair| pair[0].end >= pair[1].start)
    {
        return Err(HandleError::InvalidParameter);
    }
    Ok(BufferUploadRanges::Sparse(ranges))
}

/// A cumulative delta is safe only on its exact physical base revision.
fn ir_buffer_upload_range(
    uploaded_revision: Option<u64>,
    revision: u64,
    length: usize,
    update: Option<&IrBufferUpdate>,
) -> HandleResult<core::ops::Range<usize>> {
    let Some(update) = update else {
        return Ok(0..length);
    };
    if update.range.start >= update.range.end || update.range.end > length {
        return Err(HandleError::InvalidParameter);
    }
    if uploaded_revision != Some(update.previous_revision) || update.previous_revision >= revision {
        return Ok(0..length);
    }
    let start = update.range.start & !3;
    let end = update
        .range
        .end
        .checked_add(3)
        .ok_or(HandleError::InvalidParameter)?
        & !3;
    Ok(start..end.min(length))
}

fn ir_rasterizer_flags(cull_mode: IrCullMode, front_face: IrFrontFace) -> u32 {
    let cull_face = match cull_mode {
        IrCullMode::None => 0,
        IrCullMode::Front => 1,
        IrCullMode::Back => 2,
    } << VIRGL_RASTERIZER_CULL_FACE_SHIFT;
    let front_ccw = if matches!(front_face, IrFrontFace::CounterClockwise) {
        VIRGL_RASTERIZER_FRONT_CCW
    } else {
        0
    };
    VIRGL_RASTERIZER_DEPTH_CLIP | VIRGL_RASTERIZER_SCISSOR | cull_face | front_ccw
}

fn push_scissor(commands: &mut Vec<u8>, clip: PixelRect) -> HandleResult<()> {
    let max_x = clip
        .x()
        .checked_add(clip.width())
        .ok_or(HandleError::InvalidParameter)?;
    let max_y = clip
        .y()
        .checked_add(clip.height())
        .ok_or(HandleError::InvalidParameter)?;
    if clip.x() > u16::MAX as u32
        || clip.y() > u16::MAX as u32
        || max_x > u16::MAX as u32
        || max_y > u16::MAX as u32
    {
        return Err(HandleError::InvalidParameter);
    }
    push_dword(commands, command_header(VIRGL_CCMD_SET_SCISSOR_STATE, 0, 3));
    push_dword(commands, 0);
    push_dword(commands, clip.x() | (clip.y() << 16));
    push_dword(commands, max_x | (max_y << 16));
    Ok(())
}

fn push_ir_scissor(commands: &mut Vec<u8>, clip: PixelRect) -> HandleResult<()> {
    // The IR viewport establishes an upper-left framebuffer orientation.
    // Converting Y here would mirror partial damage a second time.
    push_scissor(commands, clip)
}

fn push_clear(commands: &mut Vec<u8>, clear_color: Color) {
    push_dword(commands, command_header(VIRGL_CCMD_CLEAR, 0, 8));
    push_dword(commands, PIPE_CLEAR_COLOR0);
    push_float(commands, clear_color.red);
    push_float(commands, clear_color.green);
    push_float(commands, clear_color.blue);
    push_float(commands, clear_color.alpha);
    let depth = 1.0f64.to_bits();
    push_dword(commands, depth as u32);
    push_dword(commands, (depth >> 32) as u32);
    push_dword(commands, 0);
}

fn push_composition_inline_write(
    commands: &mut Vec<u8>,
    resource_id: u32,
    vertices: &[CompositionVertex],
) -> HandleResult<()> {
    let components = vertices
        .len()
        .checked_mul(10)
        .ok_or(HandleError::InvalidParameter)?;
    let components = u32::try_from(components).map_err(|_| HandleError::InvalidParameter)?;
    let byte_len = vertices
        .len()
        .checked_mul(core::mem::size_of::<CompositionVertex>())
        .and_then(|length| u32::try_from(length).ok())
        .ok_or(HandleError::InvalidParameter)?;
    push_dword(
        commands,
        command_header(VIRGL_CCMD_RESOURCE_INLINE_WRITE, 0, 11 + components),
    );
    push_dword(commands, resource_id);
    for _ in 0..7 {
        push_dword(commands, 0);
    }
    push_dword(commands, byte_len);
    push_dword(commands, 1);
    push_dword(commands, 1);
    for vertex in vertices {
        for component in vertex.clip_position {
            push_float(commands, component);
        }
        for component in vertex.uv {
            push_float(commands, component);
        }
        for component in vertex.color {
            push_float(commands, component);
        }
    }
    Ok(())
}

fn push_draw(commands: &mut Vec<u8>, start_vertex: usize, vertex_count: usize) -> HandleResult<()> {
    push_draw_parameters(commands, start_vertex, vertex_count, false, 0)
}

fn push_draw_parameters(
    commands: &mut Vec<u8>,
    start_vertex: usize,
    vertex_count: usize,
    indexed: bool,
    base_vertex: i32,
) -> HandleResult<()> {
    push_draw_topology_parameters(
        commands,
        start_vertex,
        vertex_count,
        indexed,
        base_vertex,
        crate::ir::PrimitiveTopology::TriangleList,
    )
}

fn push_draw_topology_parameters(
    commands: &mut Vec<u8>,
    start_vertex: usize,
    vertex_count: usize,
    indexed: bool,
    base_vertex: i32,
    topology: crate::ir::PrimitiveTopology,
) -> HandleResult<()> {
    push_instanced_draw_parameters(
        commands,
        start_vertex,
        vertex_count,
        indexed,
        base_vertex,
        topology,
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn push_instanced_draw_parameters(
    commands: &mut Vec<u8>,
    start_vertex: usize,
    vertex_count: usize,
    indexed: bool,
    base_vertex: i32,
    topology: crate::ir::PrimitiveTopology,
    instance_count: u32,
    restart_index: Option<u32>,
) -> HandleResult<()> {
    if instance_count == 0 {
        return Err(HandleError::InvalidParameter);
    }
    let start_vertex = u32::try_from(start_vertex).map_err(|_| HandleError::InvalidParameter)?;
    let vertex_count = u32::try_from(vertex_count).map_err(|_| HandleError::InvalidParameter)?;
    if vertex_count == 0
        || restart_index.is_none() && topology.whole_primitives(vertex_count) != vertex_count
    {
        return Err(HandleError::InvalidParameter);
    }
    let primitive = match topology {
        crate::ir::PrimitiveTopology::TriangleList => PIPE_PRIM_TRIANGLES,
        crate::ir::PrimitiveTopology::TriangleStrip => PIPE_PRIM_TRIANGLE_STRIP,
        crate::ir::PrimitiveTopology::TriangleFan => PIPE_PRIM_TRIANGLE_FAN,
        crate::ir::PrimitiveTopology::LineList => PIPE_PRIM_LINES,
        crate::ir::PrimitiveTopology::LineStrip => PIPE_PRIM_LINE_STRIP,
        crate::ir::PrimitiveTopology::PointList => 0, // PIPE_PRIM_POINTS
    };
    // Base instance remains in the shader constant bank on this backend.
    push_words(
        commands,
        &[
            command_header(VIRGL_CCMD_DRAW_VBO, 0, 12),
            start_vertex,
            vertex_count,
            primitive,
            u32::from(indexed),
            instance_count,
            base_vertex as u32,
            0,
            u32::from(restart_index.is_some()),
            restart_index.unwrap_or(0),
            0,
            u32::MAX,
            0,
        ],
    )
}

pub(crate) fn push_shader(commands: &mut Vec<u8>, handle: u32, shader_type: u32, source: &str) {
    push_shader_with_token_count(
        commands,
        handle,
        shader_type,
        source,
        VIRGL_SHADER_TOKEN_COUNT_HINT,
    );
}

fn push_shader_with_token_count(
    commands: &mut Vec<u8>,
    handle: u32,
    shader_type: u32,
    source: &str,
    token_count: u32,
) {
    let source_bytes = source.as_bytes();
    let source_words = (source_bytes.len() + 1).div_ceil(core::mem::size_of::<u32>());
    push_dword(
        commands,
        command_header(
            VIRGL_CCMD_CREATE_OBJECT,
            VIRGL_OBJECT_SHADER,
            5 + source_words as u32,
        ),
    );
    push_dword(commands, handle);
    push_dword(commands, shader_type);
    push_dword(commands, (source_bytes.len() + 1) as u32);
    push_dword(commands, token_count);
    push_dword(commands, 0);
    commands.extend_from_slice(source_bytes);
    commands.resize(commands.len() + (source_words * 4 - source_bytes.len()), 0);
}

fn push_inline_write(commands: &mut Vec<u8>, resource_id: u32, vertices: &[VertexClip4Color3]) {
    let components = vertices.len() * 7;
    push_dword(
        commands,
        command_header(VIRGL_CCMD_RESOURCE_INLINE_WRITE, 0, 11 + components as u32),
    );
    push_dword(commands, resource_id);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, core::mem::size_of_val(vertices) as u32);
    push_dword(commands, 1);
    push_dword(commands, 1);
    for vertex in vertices {
        for component in vertex.clip_position {
            push_float(commands, component);
        }
        for component in vertex.color {
            push_float(commands, component);
        }
    }
}

fn push_viewport(commands: &mut Vec<u8>, viewport: Viewport, orientation: FramebufferOrientation) {
    push_dword(
        commands,
        command_header(VIRGL_CCMD_SET_VIEWPORT_STATE, 0, 7),
    );
    push_dword(commands, 0);
    push_float(commands, viewport.width() as f32 / 2.0);
    push_float(commands, orientation.viewport_scale_y(viewport.height()));
    push_float(commands, 0.5);
    push_float(commands, viewport.width() as f32 / 2.0);
    push_float(commands, viewport.height() as f32 / 2.0);
    push_float(commands, 0.5);
}

fn push_ir_viewport(
    commands: &mut Vec<u8>,
    viewport: [f32; 6],
    orientation: FramebufferOrientation,
) {
    let [x, y, width, height, min_depth, max_depth] = viewport;
    push_dword(
        commands,
        command_header(VIRGL_CCMD_SET_VIEWPORT_STATE, 0, 7),
    );
    push_dword(commands, 0);
    for component in [
        width / 2.0,
        if orientation.origin_upper_left {
            -height / 2.0
        } else {
            height / 2.0
        },
        (max_depth - min_depth) / 2.0,
        x + width / 2.0,
        y + height / 2.0,
        (min_depth + max_depth) / 2.0,
    ] {
        push_float(commands, component);
    }
}

fn push_clear_and_draw(commands: &mut Vec<u8>, clear_color: Color, vertex_count: usize) {
    push_dword(commands, command_header(VIRGL_CCMD_CLEAR, 0, 8));
    push_dword(commands, PIPE_CLEAR_COLOR0);
    push_float(commands, clear_color.red);
    push_float(commands, clear_color.green);
    push_float(commands, clear_color.blue);
    push_float(commands, clear_color.alpha);
    let depth = 1.0f64.to_bits();
    push_dword(commands, depth as u32);
    push_dword(commands, (depth >> 32) as u32);
    push_dword(commands, 0);

    push_dword(commands, command_header(VIRGL_CCMD_DRAW_VBO, 0, 12));
    push_dword(commands, 0);
    push_dword(commands, vertex_count as u32);
    push_dword(commands, PIPE_PRIM_TRIANGLES);
    push_dword(commands, 0);
    push_dword(commands, 1);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, 0);
    push_dword(commands, u32::MAX);
    push_dword(commands, 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_pipeline_capacity_keeps_alias_offset_distinct_from_programmable_capacity() {
        let fixed: Vec<Option<()>> = empty_slots(IR_PIPELINE_SLOTS + 1).unwrap();
        let programmable: Vec<Option<()>> = empty_slots(IR_PROGRAMMABLE_PIPELINE_SLOTS).unwrap();
        assert_eq!(IR_PROGRAMMABLE_PIPELINE_OFFSET, 256);
        assert_eq!(programmable.len(), 512);
        assert_eq!(fixed.len(), 769);
        for (slot, alias) in [(0, 256), (255, 511), (256, 512), (333, 589), (511, 767)] {
            assert_eq!(programmable_pipeline_alias(slot), Ok(alias));
            assert!(programmable.get(slot).is_some());
            assert!(fixed.get(alias).is_some());
            assert!(alias >= crate::ir::MAX_RENDER_PIPELINES);
            assert!(alias < IR_BLIT_PIPELINE_SLOT);
        }
        for slot in [512, usize::MAX] {
            assert_eq!(
                programmable_pipeline_alias(slot),
                Err(HandleError::InvalidParameter)
            );
            assert!(programmable.get(slot).is_none());
        }
        assert_eq!(IR_BLIT_PIPELINE_SLOT, 768);
        assert!(fixed.get(IR_BLIT_PIPELINE_SLOT).is_some());
    }

    #[cfg(feature = "backend-abi")]
    #[test]
    fn idle_poll_without_dispatch_state_rejects_uncertain_cleanup() {
        let scheduler = Rc::new(RefCell::new(None));
        let cleanup_failed = Cell::new(false);
        assert!(poll_scheduled(&scheduler, &cleanup_failed).unwrap());
        cleanup_failed.set(true);
        assert!(matches!(
            poll_scheduled(&scheduler, &cleanup_failed),
            Err(HandleError::SystemError(-1))
        ));
        assert!(scheduler.borrow().is_none());
    }

    #[cfg(feature = "programmable")]
    #[test]
    fn programmable_retirement_destroys_both_stage_and_fixed_state_objects_once() {
        let module = crate::ir::ShaderModuleDesc::wgsl("@vertex fn v() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0,0.0,0.0,1.0); } @fragment fn f() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }".into()).unwrap();
        let description = Rc::new(IrProgrammablePipeline {
            slot: 17,
            vertex: sgfx_codegen_virgl::programmable::compile_shader(
                &module,
                crate::ir::ShaderStage::Vertex,
                "v",
            )
            .unwrap(),
            fragment: sgfx_codegen_virgl::programmable::compile_shader(
                &module,
                crate::ir::ShaderStage::Fragment,
                "f",
            )
            .unwrap(),
            vertex_buffers: Vec::new(),
            primitive_restart: false,
            topology: crate::ir::PrimitiveTopology::TriangleList,
        });
        let pipeline = IrNativeProgrammablePipeline {
            description,
            vertex_shader_handle: 11,
            fragment_shader_handle: 12,
            vertex_elements_handle: 13,
            initialized: Cell::new(false),
        };
        let replace = IrBlendComponent {
            source_factor: IrBlendFactor::One,
            destination_factor: IrBlendFactor::Zero,
            operation: IrBlendOp::Add,
        };
        let state = IrPipeline {
            blend_handle: 21,
            rasterizer_handle: 22,
            dsa_handle: Some(23),
            initialized: Cell::new(false),
            state: IrPipelineState {
                depth_bias: [0; 2],
                depth_clamp: false,
                polygon_mode: crate::ir::PolygonMode::Fill,
                logic_op: None,
                slot: 17 + IR_PROGRAMMABLE_PIPELINE_OFFSET,
                fragment: IrFragmentProgram::Solid,
                blend: IrBlendState {
                    color: replace,
                    alpha: replace,
                },
                color_write_mask: 0xf,
                additional_color_blends: [None; 7],
                cull_mode: IrCullMode::None,
                front_face: IrFrontFace::CounterClockwise,
                depth: None,
            },
        };
        assert!(
            programmable_retirement_objects(Some(&pipeline), Some(&state))
                .iter()
                .all(Option::is_none)
        );
        pipeline.initialized.set(true);
        state.initialized.set(true);
        let expected = vec![
            (VIRGL_OBJECT_SHADER, 11),
            (VIRGL_OBJECT_SHADER, 12),
            (VIRGL_OBJECT_VERTEX_ELEMENTS, 13),
            (VIRGL_OBJECT_BLEND, 21),
            (VIRGL_OBJECT_RASTERIZER, 22),
            (VIRGL_OBJECT_DSA, 23),
        ];
        let objects = programmable_retirement_objects(Some(&pipeline), Some(&state));
        assert_eq!(objects.into_iter().flatten().collect::<Vec<_>>(), expected);
        let mut destroyed = Vec::new();
        encode_retirement_objects(1024, objects.into_iter().flatten(), |commands| {
            let words = dwords(commands);
            let mut offset = 0;
            while offset < words.len() {
                let header = words[offset];
                if header & 255 == VIRGL_CCMD_DESTROY_OBJECT {
                    destroyed.push(((header >> 8) & 255, words[offset + 1]));
                }
                offset += 1 + (header >> 16) as usize;
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(destroyed, expected);
        // Preparing retirement does not discard ownership before the fenced
        // caller succeeds; a submission failure must retain and poison it.
        assert!(pipeline.initialized.get() && state.initialized.get());
    }

    #[test]
    fn resource_teardown_packets_are_bounded_and_destroy_each_object_once() {
        let mut destroyed = Vec::new();
        let mut packets = 0;
        encode_retirement_objects(
            1024,
            (100..10_100).map(|id| (VIRGL_OBJECT_SHADER, id)),
            |commands| {
                assert!(commands.len() <= 1024);
                packets += 1;
                let words = dwords(commands);
                let mut offset = 0;
                while offset < words.len() {
                    let header = words[offset];
                    if header & 255 == VIRGL_CCMD_DESTROY_OBJECT {
                        assert_eq!((header >> 8) & 255, VIRGL_OBJECT_SHADER);
                        destroyed.push(words[offset + 1]);
                    }
                    offset += 1 + (header >> 16) as usize;
                }
                assert_eq!(offset, words.len());
                Ok(())
            },
        )
        .unwrap();
        assert!(packets > 1);
        assert_eq!(destroyed, (100..10_100).collect::<Vec<_>>());
        let mut calls = 0;
        assert!(
            encode_retirement_objects(
                1024,
                (100..10_100).map(|id| (VIRGL_OBJECT_SHADER, id)),
                |_| {
                    calls += 1;
                    if calls == 2 {
                        Err(HandleError::SystemError(-1))
                    } else {
                        Ok(())
                    }
                }
            )
            .is_err()
        );
        assert_eq!(
            calls, 2,
            "do not submit another cleanup packet after an uncertain failure"
        );
    }

    #[test]
    fn mapped_import_retirement_destroys_the_owned_ir_view_and_preserves_borrowed_surface() {
        let mapped = MappedIrTexture {
            resource_id: 77,
            width: 2196,
            height: 1282,
            sampler_view_handle: 123,
            sampler_view_initialized: Cell::new(false),
            surface_handle: 124,
            surface_initialized: Cell::new(true),
        };
        assert!(
            mapped_texture_retirement_commands(&mapped)
                .unwrap()
                .is_none()
        );
        mapped.sampler_view_initialized.set(true);
        let commands = mapped_texture_retirement_commands(&mapped)
            .unwrap()
            .unwrap();
        let words = dwords(&commands);
        let mut offset = 0;
        let mut unbound_stages = Vec::new();
        let mut destroyed = Vec::new();
        while offset < words.len() {
            let header = words[offset];
            let payload = &words[offset + 1..offset + 1 + (header >> 16) as usize];
            if header & 255 == VIRGL_CCMD_SET_SAMPLER_VIEWS {
                assert!(destroyed.is_empty());
                assert!(payload[2..].iter().all(|word| *word == 0));
                unbound_stages.push(payload[0]);
            } else if header & 255 == VIRGL_CCMD_DESTROY_OBJECT {
                assert_eq!(unbound_stages, [PIPE_SHADER_VERTEX, PIPE_SHADER_FRAGMENT]);
                destroyed.push(((header >> 8) & 255, payload[0]));
            }
            offset += 1 + (header >> 16) as usize;
        }
        assert_eq!(offset, words.len());
        assert_eq!(destroyed, [(VIRGL_OBJECT_SAMPLER_VIEW, 123)]);
        // Successful queue completion and mapping removal are performed by the
        // caller; preparing a retirement must not lose ownership on failure.
        assert!(mapped.sampler_view_initialized.get());
        assert!(mapped.surface_initialized.get());
    }

    #[test]
    fn retirement_unbinds_renderer_resource_references_before_destroying_views() {
        let mut commands = Vec::new();
        push_retirement_unbinds(&mut commands);
        push_destroy_object(&mut commands, VIRGL_OBJECT_SAMPLER_VIEW, 123);
        push_destroy_object(&mut commands, VIRGL_OBJECT_SURFACE, 124);
        let words = dwords(&commands);
        let mut packets = Vec::new();
        let mut offset = 0;
        while offset < words.len() {
            let header = words[offset];
            let length = (header >> 16) as usize;
            packets.push((
                header & 255,
                (header >> 8) & 255,
                &words[offset + 1..offset + 1 + length],
            ));
            offset += length + 1;
        }
        assert_eq!(offset, words.len());
        for (index, stage) in [PIPE_SHADER_VERTEX, PIPE_SHADER_FRAGMENT]
            .into_iter()
            .enumerate()
        {
            let (command, _, payload) = packets[index];
            assert_eq!(command, VIRGL_CCMD_SET_SAMPLER_VIEWS);
            assert_eq!(&payload[..2], &[stage, 0]);
            assert_eq!(payload.len(), 34);
            assert!(payload[2..].iter().all(|handle| *handle == 0));
        }
        assert_eq!(
            packets[2],
            (VIRGL_CCMD_SET_FRAMEBUFFER_STATE, 0, &[0, 0][..])
        );
        assert_eq!(packets[3].0, VIRGL_CCMD_SET_VERTEX_BUFFERS);
        assert!(packets[3].2.iter().all(|word| *word == 0));
        assert_eq!(packets[4], (VIRGL_CCMD_SET_INDEX_BUFFER, 0, &[0, 0, 0][..]));
        assert_eq!(
            packets[5],
            (
                VIRGL_CCMD_DESTROY_OBJECT,
                VIRGL_OBJECT_SAMPLER_VIEW,
                &[123][..]
            )
        );
        assert_eq!(
            packets[6],
            (VIRGL_CCMD_DESTROY_OBJECT, VIRGL_OBJECT_SURFACE, &[124][..])
        );
    }
    use crate::driver::{IrBlendComponent, IrDepthState};

    #[test]
    fn buffer_delta_uploads_preserve_neighboring_words_and_repair_stale_storage() {
        let update = IrBufferUpdate {
            previous_revision: 8,
            range: 5..11,
            intervals: None,
        };
        assert_eq!(
            ir_buffer_upload_range(Some(8), 9, 4096, Some(&update)).unwrap(),
            4..12
        );
        for uploaded in [None, Some(7), Some(10)] {
            assert_eq!(
                ir_buffer_upload_range(uploaded, 9, 4096, Some(&update)).unwrap(),
                0..4096
            );
        }
        assert_eq!(
            ir_buffer_upload_range(Some(8), 10, 4096, Some(&update)).unwrap(),
            4..12
        );
        assert_eq!(
            ir_buffer_upload_range(Some(8), 9, 4096, None).unwrap(),
            0..4096
        );
    }

    #[test]
    fn cumulative_buffer_upload_encodes_union_only_on_the_exact_base() {
        let update = IrBufferUpdate {
            previous_revision: 8,
            range: 5..37,
            intervals: None,
        };
        let bytes: Vec<u8> = (0..64).collect();
        let range = ir_buffer_upload_range(Some(8), 11, bytes.len(), Some(&update)).unwrap();
        assert_eq!(range, 4..40);
        let mut commands = Vec::new();
        push_ir_buffer_inline_write(&mut commands, 17, range.start as u32, &bytes[range.clone()])
            .unwrap();
        let words = dwords(&commands);
        assert_eq!(words[6], 4);
        assert_eq!(words[9], 36);
        assert_eq!(&commands[48..], &bytes[4..40]);
        // A missing, older, intervening, or newer physical base cannot certify
        // this retained chain. Equality of the base, not proximity, is required.
        for physical in [None, Some(7), Some(9), Some(10), Some(12)] {
            assert_eq!(
                ir_buffer_upload_range(physical, 11, bytes.len(), Some(&update)).unwrap(),
                0..64
            );
        }
        for current in [7, 8] {
            assert_eq!(
                ir_buffer_upload_range(Some(8), current, bytes.len(), Some(&update)).unwrap(),
                0..64
            );
        }
        assert_eq!(
            ir_buffer_upload_range(Some(8), 11, bytes.len(), None).unwrap(),
            0..64
        );
        for range in [5..5, 5..65] {
            let invalid = IrBufferUpdate {
                previous_revision: 8,
                range,
                intervals: None,
            };
            assert!(ir_buffer_upload_range(Some(8), 11, bytes.len(), Some(&invalid)).is_err());
        }
    }

    #[test]
    fn distant_dirty_words_upload_eight_bytes_and_preserve_the_gap() {
        let mut update = IrBufferUpdate::sparse(7, 4..8);
        let next = IrBufferUpdate::sparse(8, 4092..4096);
        let mut latest = next;
        latest.merge_previous(&update);
        update = latest;
        let ranges = ir_buffer_upload_ranges(Some(7), 9, 8192, Some(&update)).unwrap();
        assert_eq!(ranges.as_slice(), &[4..8, 4092..4096]);
        let mut physical = vec![3_u8; 8192];
        let mut target = physical.clone();
        target[4..8].fill(9);
        target[4092..4096].fill(7);
        let mut payload_bytes = 0;
        for range in ranges.as_slice() {
            let mut packet = Vec::new();
            push_ir_buffer_inline_write(
                &mut packet,
                17,
                range.start as u32,
                &target[range.clone()],
            )
            .unwrap();
            let words = dwords(&packet);
            let start = words[6] as usize;
            let length = words[9] as usize;
            payload_bytes += length;
            physical[start..start + length].copy_from_slice(&packet[48..]);
        }
        assert_eq!(payload_bytes, 8);
        assert_eq!(physical, target);
        assert!(physical[8..4092].iter().all(|byte| *byte == 3));
        for base in [None, Some(6), Some(8), Some(10)] {
            let repair = ir_buffer_upload_ranges(base, 9, 8192, Some(&update)).unwrap();
            assert_eq!(repair.as_slice().len(), 1);
            assert_eq!(repair.as_slice()[0], 0..8192);
        }
        let legacy = IrBufferUpdate {
            previous_revision: 7,
            range: 4..4096,
            intervals: None,
        };
        let ranges = ir_buffer_upload_ranges(Some(7), 9, 8192, Some(&legacy)).unwrap();
        assert_eq!(ranges.as_slice().len(), 1);
        assert_eq!(ranges.as_slice()[0], 4..4096);
        update.range = 0..8192; // An inconsistent envelope must not hide lost intervals.
        assert!(ir_buffer_upload_ranges(Some(7), 9, 8192, Some(&update)).is_err());
    }

    #[test]
    fn interval_overflow_forces_complete_physical_repair() {
        let mut update = IrBufferUpdate::sparse(7, 0..4);
        for index in 1..=crate::driver::MAX_BUFFER_DIRTY_INTERVALS {
            update.include_range(index * 8..index * 8 + 4);
        }
        assert!(update.intervals.as_ref().unwrap().ranges().is_empty());
        let ranges = ir_buffer_upload_ranges(Some(7), 9, 8192, Some(&update)).unwrap();
        assert_eq!(ranges.as_slice().len(), 1);
        assert_eq!(ranges.as_slice()[0], 0..8192);
    }

    #[test]
    fn transparent_border_sampler_uses_native_wrap_and_zero_rgba() {
        let sampler = IrSampler {
            handle: 23,
            initialized: Cell::new(false),
            state: IrSamplerState {
                slot: 0,
                min_filter: IrFilterMode::Linear,
                mag_filter: IrFilterMode::Linear,
                mip_filter: IrFilterMode::Nearest,
                address_u: IrAddressMode::ClampToBorder,
                address_v: IrAddressMode::ClampToBorder,
                min_lod: 0.0,
                max_lod: 1000.0,
                compare: None,
                anisotropy: 1,
                lod_bias: 0.0,
                border_color: [0; 4],
                seamless_cube: true,
            },
        };
        let mut bytes = Vec::new();
        push_ir_sampler(&mut bytes, &sampler);
        let words = dwords(&bytes);
        assert_eq!(words.len(), 10);
        assert_eq!(
            words[0],
            command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_SAMPLER_STATE, 9)
        );
        assert_eq!(words[2] & 7, 3); // Gallium PIPE_TEX_WRAP_CLAMP_TO_BORDER.
        assert_eq!((words[2] >> 3) & 7, 3);
        assert_eq!(&words[6..10], &[0, 0, 0, 0]);
        assert_eq!(f32::from_bits(words[5]), 1000.0);
    }

    #[test]
    fn color_blend_factors_use_exact_gallium_tokens_and_reverse_subtract() {
        // Protocol token values from Gallium p_defines.h, not IR enum ordinals.
        for (factor, token) in [
            (IrBlendFactor::SourceColor, 2),
            (IrBlendFactor::OneMinusSourceColor, 18),
            (IrBlendFactor::DestinationColor, 5),
            (IrBlendFactor::OneMinusDestinationColor, 21),
        ] {
            let blend = IrBlendState {
                color: crate::driver::IrBlendComponent {
                    source_factor: factor,
                    destination_factor: IrBlendFactor::One,
                    operation: IrBlendOp::ReverseSubtract,
                },
                alpha: crate::driver::IrBlendComponent {
                    source_factor: IrBlendFactor::DestinationAlpha,
                    destination_factor: IrBlendFactor::One,
                    operation: IrBlendOp::ReverseSubtract,
                },
            };
            let word = ir_blend_target(blend, 0xf);
            assert_eq!((word >> VIRGL_BLEND_RGB_SRC_FACTOR_SHIFT) & 0x1f, token);
            assert_eq!((word >> VIRGL_BLEND_RGB_DST_FACTOR_SHIFT) & 0x1f, 1);
            assert_eq!((word >> 1) & 7, 2);
            assert_eq!((word >> 14) & 7, 2);
            assert_eq!((word >> VIRGL_BLEND_ALPHA_SRC_FACTOR_SHIFT) & 0x1f, 4);
            assert_eq!((word >> VIRGL_BLEND_ALPHA_DST_FACTOR_SHIFT) & 0x1f, 1);
            assert_eq!((word >> VIRGL_BLEND_COLORMASK_SHIFT) & 0xf, 0xf);
            assert!(!ir_blend_factors_equal(
                factor,
                IrBlendFactor::DestinationAlpha
            ));
        }
    }

    fn dwords(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("four-byte command word")))
            .collect()
    }

    #[test]
    fn fixed_uniforms_only_emit_changed_stage_values() {
        let mut commands = Vec::new();
        let mut bindings = FixedUniformBindings::default();
        let mut uniforms = IrUniforms {
            transform: [0.0; 16],
            color: [1.0; 4],
        };
        bindings.bind(&mut commands, uniforms).unwrap();
        assert_eq!(commands.len(), (19 + 7) * 4);
        bindings.bind(&mut commands, uniforms).unwrap();
        assert_eq!(commands.len(), (19 + 7) * 4);

        uniforms.color[0] = 0.5;
        bindings.bind(&mut commands, uniforms).unwrap();
        assert_eq!(commands.len(), (19 + 7 + 7) * 4);
        assert_eq!(dwords(&commands).last(), Some(&1.0f32.to_bits()));

        uniforms.transform[0] = -0.0;
        bindings.bind(&mut commands, uniforms).unwrap();
        assert_eq!(commands.len(), (19 + 7 + 7 + 19) * 4);
        bindings = FixedUniformBindings::default();
        bindings.bind(&mut commands, uniforms).unwrap();
        assert_eq!(commands.len(), (19 + 7 + 7 + 19 + 19 + 7) * 4);
    }

    #[test]
    fn narrow_color_blit_draw_preserves_regions_flips_lod_and_private_slots() {
        let source = IrTextureSpec {
            slot: 3,
            width: 16,
            height: 8,
            mip_levels: 3,
            array_layers: 1,
            cube: false,
            sampled: true,
            render_attachment: false,
            copy_destination: true,
            present: false,
            format: IrTextureFormat::R8,
        };
        let destination = IrTextureSpec {
            slot: 4,
            width: 16,
            height: 16,
            mip_levels: 1,
            render_attachment: true,
            format: IrTextureFormat::Rgba8,
            ..source
        };
        let copy = IrTextureCopy {
            source,
            destination,
            source_mip: 1,
            destination_mip: 0,
            source_rect: crate::driver::IrRect {
                x: 2,
                y: 1,
                width: 4,
                height: 2,
            },
            destination_rect: crate::driver::IrRect {
                x: 4,
                y: 8,
                width: 8,
                height: 4,
            },
            filter: Some(IrFilterMode::Linear),
            flips: [true, false],
        };
        let submission = narrow_color_blit_submission(copy).unwrap();
        assert_eq!(submission.vertices.len(), 6);
        assert_eq!(submission.vertices[0].position, [-0.5, 0.0, 0.0, 1.0]);
        assert_eq!(submission.vertices[5].position, [0.5, -0.5, 0.0, 1.0]);
        assert_eq!(submission.vertices[0].tertiary, [0.75, 0.25]);
        assert_eq!(submission.vertices[5].tertiary, [0.25, 0.75]);
        let draw = &submission.draws[0];
        assert_eq!(draw.pipeline.slot, IR_PIPELINE_SLOTS);
        assert_eq!(draw.pipeline.color_write_mask, 0xf);
        let sampler = draw.sampler.unwrap();
        assert_eq!(sampler.slot, IR_SAMPLER_SLOTS + 3);
        assert_eq!(sampler.min_lod, 1.0);
        assert_eq!(sampler.max_lod, 1.0);
        assert!(matches!(
            draw.pipeline.fragment,
            IrFragmentProgram::TextureRgba
        ));
        assert!(submission.clear_color.is_none());
        assert!(
            narrow_color_blit_submission(IrTextureCopy {
                destination_mip: 1,
                ..copy
            })
            .is_err()
        );
    }

    #[test]
    fn mip_blit_preserves_levels_extents_and_color_mask() {
        let mut commands = Vec::new();
        let rect = |width, height| crate::driver::IrRect {
            x: 0,
            y: 0,
            width,
            height,
        };
        push_mip_blit(
            &mut commands,
            7,
            2,
            rect(3, 1),
            7,
            1,
            rect(7, 3),
            IrFilterMode::Linear,
            [false; 2],
            VIRGL_FORMAT_B8G8R8A8_UNORM,
            VIRGL_FORMAT_B8G8R8A8_UNORM,
        );
        let words = dwords(&commands);
        assert_eq!(
            words,
            [
                command_header(VIRGL_CCMD_BLIT, 0, 21),
                0x10f,
                0,
                0,
                7,
                2,
                VIRGL_FORMAT_B8G8R8A8_UNORM,
                0,
                0,
                0,
                3,
                1,
                1,
                7,
                1,
                VIRGL_FORMAT_B8G8R8A8_UNORM,
                0,
                0,
                0,
                7,
                3,
                1
            ]
        );
        commands.clear();
        push_sampler_mip_view(&mut commands, 9, 7, 4);
        assert_eq!(dwords(&commands)[5], 3 << 8);
    }

    #[test]
    fn lines_use_native_primitive_tokens_with_exact_ranges() {
        for (topology, token, valid, invalid) in [
            (crate::ir::PrimitiveTopology::LineList, 1, 4, 3),
            (crate::ir::PrimitiveTopology::LineStrip, 3, 3, 1),
            (crate::ir::PrimitiveTopology::PointList, 0, 1, 0),
        ] {
            for indexed in [false, true] {
                let mut commands = Vec::new();
                push_draw_topology_parameters(&mut commands, 2, valid, indexed, -3, topology)
                    .unwrap();
                assert_eq!(
                    &dwords(&commands)[1..7],
                    &[
                        2,
                        valid as u32,
                        token,
                        u32::from(indexed),
                        1,
                        (-3i32) as u32
                    ]
                );
                for count in [0, invalid] {
                    commands.clear();
                    assert_eq!(
                        push_draw_topology_parameters(
                            &mut commands,
                            0,
                            count,
                            indexed,
                            0,
                            topology
                        ),
                        Err(HandleError::InvalidParameter)
                    );
                    assert!(commands.is_empty());
                }
            }
        }
    }

    #[test]
    fn triangle_strip_draw_preserves_index_range_and_base_vertex() {
        let mut commands = Vec::new();
        push_draw_topology_parameters(
            &mut commands,
            2,
            7,
            true,
            -3,
            crate::ir::PrimitiveTopology::TriangleStrip,
        )
        .unwrap();
        let words = dwords(&commands);
        assert_eq!(
            &words[1..7],
            &[2, 7, PIPE_PRIM_TRIANGLE_STRIP, 1, 1, (-3i32) as u32]
        );
        commands.clear();
        assert_eq!(
            push_draw_topology_parameters(
                &mut commands,
                0,
                2,
                false,
                0,
                crate::ir::PrimitiveTopology::TriangleStrip
            ),
            Err(HandleError::InvalidParameter)
        );
        assert!(commands.is_empty());
        assert_eq!(
            push_draw(&mut commands, 0, 7),
            Err(HandleError::InvalidParameter)
        );
        assert!(commands.is_empty());
    }

    #[test]
    fn triangle_fan_draw_uses_native_fan_for_indexed_and_nonindexed_vertices() {
        for indexed in [false, true] {
            let mut commands = Vec::new();
            push_draw_topology_parameters(
                &mut commands,
                2,
                5,
                indexed,
                -3,
                crate::ir::PrimitiveTopology::TriangleFan,
            )
            .unwrap();
            let words = dwords(&commands);
            // VirGL PIPE_PRIM_TRIANGLE_FAN is 6; fan connectivity cannot be
            // replaced by strip connectivity for this five-vertex draw.
            assert_eq!(
                &words[1..7],
                &[2, 5, 6, u32::from(indexed), 1, (-3i32) as u32]
            );
            commands.clear();
            assert_eq!(
                push_draw_topology_parameters(
                    &mut commands,
                    0,
                    2,
                    indexed,
                    0,
                    crate::ir::PrimitiveTopology::TriangleFan,
                ),
                Err(HandleError::InvalidParameter)
            );
            assert!(commands.is_empty());
        }
    }

    #[test]
    fn indexed_first_vertex_is_folded_into_the_index_buffer_byte_offset() {
        assert_eq!(indexed_byte_offset(2400, 6, 2), Ok(2412));
        assert_eq!(indexed_byte_offset(128, 726, 4), Ok(3032));
        assert_eq!(
            indexed_byte_offset(u32::MAX - 3, 1, 4),
            Err(HandleError::InvalidParameter)
        );
        let mut commands = Vec::new();
        push_index_buffer(
            &mut commands,
            23,
            2,
            indexed_byte_offset(2400, 6, 2).unwrap(),
        );
        assert_eq!(&dwords(&commands)[1..], &[23, 2, 2412]);
    }

    #[test]
    fn storage_buffer_view_preserves_raw_words_and_full_buffer_range() {
        let mut commands = Vec::new();
        push_buffer_sampler_view(&mut commands, 31, 9, 4096).unwrap();
        assert_eq!(&dwords(&commands)[1..6], &[31, 9, 193, 0, 1023]);
        commands.clear();
        push_buffer_sampler_view(&mut commands, 31, 9, 332928).unwrap();
        assert_eq!(&dwords(&commands)[1..6], &[31, 9, 193, 0, 83231]);
        assert_eq!(
            push_buffer_sampler_view(&mut commands, 31, 9, MAX_STORAGE_VIEW_BYTES + 4),
            Err(HandleError::InvalidParameter)
        );
    }

    #[test]
    fn mip_upload_uses_real_subresource_and_rejects_base_extent() {
        let mut upload = texture_upload(1, 1);
        upload.texture.width = 7;
        upload.texture.height = 3;
        upload.texture.mip_levels = 3;
        upload.mip_level = 1;
        upload.destination = crate::driver::IrRect {
            x: 2,
            y: 0,
            width: 1,
            height: 1,
        };
        let mut submitted = 0;
        submit_ir_texture_inline_write(7, &upload, 64, |packet| {
            let words = dwords(packet);
            assert_eq!(words[2], 1);
            assert_eq!(&words[6..11], &[2, 0, 0, 1, 1]);
            submitted += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(submitted, 1);
        upload.destination.x = 3; // Inside level zero, outside the 3x1 mip.
        assert_eq!(
            submit_ir_texture_inline_write(7, &upload, 64, |_| panic!("invalid upload submitted")),
            Err(HandleError::InvalidParameter)
        );
        upload.mip_level = 3;
        assert_eq!(
            submit_ir_texture_inline_write(7, &upload, 64, |_| panic!("unallocated mip submitted")),
            Err(HandleError::InvalidParameter)
        );
    }

    #[test]
    fn programmable_vertex_fetch_uses_locations_and_preserves_packed_formats() {
        use crate::ir::{VertexAttribute, VertexBufferLayout, VertexFormat};
        let layout = VertexBufferLayout::new(
            20,
            alloc::vec![
                VertexAttribute::new(2, VertexFormat::Unorm8x4, 12),
                VertexAttribute::new(0, VertexFormat::Float32x3, 0),
            ],
        )
        .unwrap();
        let mut commands = Vec::new();
        push_programmable_vertex_elements(
            &mut commands,
            67,
            core::slice::from_ref(&layout),
            &[2, 0],
        )
        .unwrap();
        let words = dwords(&commands);
        assert_eq!(
            words[0],
            command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_VERTEX_ELEMENTS, 9)
        );
        assert_eq!(words[1], 67);
        // Logical location 2 is dense slot 0, and location 0 is dense slot 1.
        assert_eq!(&words[2..6], &[12, 0, 0, VIRGL_FORMAT_R8G8B8A8_UNORM]);
        assert_eq!(&words[6..10], &[0, 0, 0, VIRGL_FORMAT_R32G32B32_FLOAT]);
        commands.clear();
        push_programmable_vertex_elements(&mut commands, 68, &[], &[]).unwrap();
        assert_eq!(
            dwords(&commands),
            alloc::vec![
                command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_VERTEX_ELEMENTS, 1),
                68,
            ]
        );
    }

    #[test]
    fn native_indexed_draw_keeps_index_offset_first_index_and_signed_base_vertex() {
        let mut commands = Vec::new();
        push_index_buffer(&mut commands, 23, 2, 128);
        push_draw_parameters(&mut commands, 6, 36, true, -4).unwrap();
        let words = dwords(&commands);
        assert_eq!(
            &words[..4],
            &[
                command_header(VIRGL_CCMD_SET_INDEX_BUFFER, 0, 3),
                23,
                2,
                128,
            ]
        );
        assert_eq!(
            &words[4..],
            &[
                command_header(VIRGL_CCMD_DRAW_VBO, 0, 12),
                6,
                36,
                PIPE_PRIM_TRIANGLES,
                1,
                1,
                (-4i32) as u32,
                0,
                0,
                0,
                0,
                u32::MAX,
                0,
            ]
        );
        commands.clear();
        push_draw(&mut commands, 3, 6).unwrap();
        assert_eq!(dwords(&commands)[4], 0);
        assert_eq!(dwords(&commands)[6], 0);
    }

    #[test]
    fn repeated_constant_banks_avoid_resending_and_reuse_packing_storage() {
        let constants = |value| -> Rc<[IrConstantBuffer]> {
            alloc::vec![IrConstantBuffer {
                stage: crate::ir::ShaderStage::Vertex,
                first_register: 1,
                words: alloc::vec![value; 4].into(),
            }]
            .into()
        };
        let mut bindings = ProgrammableBindings::default();
        let mut commands = Vec::new();
        let first = constants(7);
        push_programmable_constants(&mut commands, &first, None, [0; 3], &mut bindings).unwrap();
        let encoded = commands.clone();
        let storage = bindings.vertex_constants.as_ptr();
        push_programmable_constants(&mut commands, &first, None, [0; 3], &mut bindings).unwrap();
        let separate_owner = constants(7);
        assert!(!Rc::ptr_eq(&first, &separate_owner));
        push_programmable_constants(&mut commands, &separate_owner, None, [0; 3], &mut bindings)
            .unwrap();
        assert_eq!(commands, encoded);
        commands.clear();
        push_programmable_constants(&mut commands, &constants(9), None, [0; 3], &mut bindings)
            .unwrap();
        assert_eq!(bindings.vertex_constants.as_ptr(), storage);
        assert_eq!(&bindings.vertex_constants, &[0, 0, 0, 0, 9, 9, 9, 9]);
        assert_eq!(first[0].words.as_slice(), &[7; 4]);
        let mut fresh_packet = ProgrammableBindings::default();
        commands.clear();
        push_programmable_constants(&mut commands, &first, None, [0; 3], &mut fresh_packet)
            .unwrap();
        assert_eq!(commands, encoded);
    }

    #[test]
    fn first_instance_updates_only_the_vertex_constant_bank() {
        let constants: Rc<[IrConstantBuffer]> = alloc::vec![IrConstantBuffer {
            stage: crate::ir::ShaderStage::Fragment,
            first_register: 0,
            words: alloc::vec![9; 4].into(),
        }]
        .into();
        let mut bindings = ProgrammableBindings::default();
        let mut commands = Vec::new();
        push_programmable_constants(&mut commands, &constants, Some(2), [3, 0, 0], &mut bindings)
            .unwrap();
        assert_eq!(&bindings.vertex_constants[8..12], &[3, 0, 0, 0]);
        commands.clear();
        push_programmable_constants(&mut commands, &constants, Some(2), [5, 0, 0], &mut bindings)
            .unwrap();
        let words = dwords(&commands);
        assert_eq!(
            words[0],
            command_header(VIRGL_CCMD_SET_CONSTANT_BUFFER, 0, 14)
        );
        assert_eq!(&words[1..3], &[PIPE_SHADER_VERTEX, 0]);
        assert_eq!(&words[11..15], &[5, 0, 0, 0]);
        commands.clear();
        push_programmable_constants(&mut commands, &constants, Some(2), [5, 0, 0], &mut bindings)
            .unwrap();
        assert!(commands.is_empty());
    }

    #[test]
    fn texture_binding_cache_keeps_stage_and_slot_updates_independent() {
        let mut bindings = ProgrammableBindings::default();
        let mut commands = Vec::new();
        push_programmable_texture_binding(
            &mut commands,
            &mut bindings,
            PIPE_SHADER_FRAGMENT,
            0,
            17,
            23,
        )
        .unwrap();
        assert_eq!(dwords(&commands).len(), 8);
        commands.clear();
        push_programmable_texture_binding(
            &mut commands,
            &mut bindings,
            PIPE_SHADER_FRAGMENT,
            0,
            17,
            23,
        )
        .unwrap();
        assert!(commands.is_empty());
        push_programmable_texture_binding(
            &mut commands,
            &mut bindings,
            PIPE_SHADER_FRAGMENT,
            0,
            19,
            23,
        )
        .unwrap();
        assert_eq!(
            dwords(&commands),
            alloc::vec![
                command_header(VIRGL_CCMD_SET_SAMPLER_VIEWS, 0, 3),
                PIPE_SHADER_FRAGMENT,
                0,
                19
            ]
        );
        commands.clear();
        push_programmable_texture_binding(
            &mut commands,
            &mut bindings,
            PIPE_SHADER_FRAGMENT,
            0,
            19,
            29,
        )
        .unwrap();
        assert_eq!(
            dwords(&commands),
            alloc::vec![
                command_header(VIRGL_CCMD_BIND_SAMPLER_STATES, 0, 3),
                PIPE_SHADER_FRAGMENT,
                0,
                29
            ]
        );
        commands.clear();
        push_programmable_texture_binding(
            &mut commands,
            &mut bindings,
            PIPE_SHADER_VERTEX,
            0,
            19,
            29,
        )
        .unwrap();
        push_programmable_texture_binding(
            &mut commands,
            &mut bindings,
            PIPE_SHADER_FRAGMENT,
            1,
            19,
            29,
        )
        .unwrap();
        assert_eq!(dwords(&commands).len(), 16);
        assert_eq!(bindings.textures.len(), 3);
    }

    #[test]
    fn changing_a_lower_texture_slot_rebinds_higher_views() {
        let mut bindings = ProgrammableBindings::default();
        let mut commands = Vec::new();
        for (stage, slot, view) in [
            (PIPE_SHADER_VERTEX, 1, 40),
            (PIPE_SHADER_FRAGMENT, 0, 17),
            (PIPE_SHADER_FRAGMENT, 1, 19),
        ] {
            push_programmable_texture_binding(&mut commands, &mut bindings, stage, slot, view, 23)
                .unwrap();
        }
        commands.clear();
        push_programmable_texture_binding(
            &mut commands,
            &mut bindings,
            PIPE_SHADER_FRAGMENT,
            0,
            18,
            23,
        )
        .unwrap();
        push_programmable_texture_binding(
            &mut commands,
            &mut bindings,
            PIPE_SHADER_FRAGMENT,
            1,
            19,
            23,
        )
        .unwrap();
        let encoded = dwords(&commands);
        assert_eq!(
            &encoded[..8],
            &[
                command_header(VIRGL_CCMD_SET_SAMPLER_VIEWS, 0, 3),
                PIPE_SHADER_FRAGMENT,
                0,
                18,
                command_header(VIRGL_CCMD_SET_SAMPLER_VIEWS, 0, 3),
                PIPE_SHADER_FRAGMENT,
                1,
                19,
            ]
        );
        commands.clear();
        push_programmable_texture_binding(
            &mut commands,
            &mut bindings,
            PIPE_SHADER_VERTEX,
            1,
            40,
            23,
        )
        .unwrap();
        assert!(commands.is_empty());
    }

    #[test]
    fn programmable_constants_use_the_legacy_inline_constant_bank() {
        let mut commands = Vec::new();
        push_constant_words(&mut commands, PIPE_SHADER_VERTEX, &[1, 2, 3, 4]).unwrap();
        push_constant_words(&mut commands, PIPE_SHADER_FRAGMENT, &[5, 6]).unwrap();
        assert_eq!(
            dwords(&commands),
            alloc::vec![
                command_header(VIRGL_CCMD_SET_CONSTANT_BUFFER, 0, 6),
                0,
                0,
                1,
                2,
                3,
                4,
                command_header(VIRGL_CCMD_SET_CONSTANT_BUFFER, 0, 4),
                1,
                0,
                5,
                6,
            ]
        );
    }

    #[test]
    fn programmable_shader_packet_bounds_translation_and_terminates_text() {
        let source =
            "VERT\nDCL OUT[0], POSITION\nIMM[0] FLT32 {0, 0, 0, 1}\nMOV OUT[0], IMM[0]\nEND\n";
        let mut commands = Vec::new();
        push_programmable_shader(&mut commands, 71, PIPE_SHADER_VERTEX, source).unwrap();
        let words = dwords(&commands);
        assert_eq!(words[3], source.len() as u32 + 1);
        assert_eq!(words[4], source.len() as u32);
        assert_eq!(&commands[24..24 + source.len()], source.as_bytes());
        assert!(commands[24 + source.len()..].iter().all(|byte| *byte == 0));
        assert_eq!(commands.len(), 4 * (1 + (words[0] >> 16)) as usize);
        for invalid in [
            alloc::string::String::new(),
            "VERT\0END".into(),
            "x".repeat(256 * 1024 + 1),
        ] {
            let mut rejected = Vec::new();
            assert!(
                push_programmable_shader(&mut rejected, 71, PIPE_SHADER_VERTEX, &invalid).is_err()
            );
            assert!(rejected.is_empty());
        }
    }

    #[test]
    fn large_shader_continuations_reconstruct_exact_text_across_transport_packets() {
        let source = "MOV TEMP[0], TEMP[1]\n".repeat(4000);
        let mut commands = Vec::new();
        push_programmable_shader(&mut commands, 71, PIPE_SHADER_VERTEX, &source).unwrap();
        let packets = command_packet_ranges(&commands, 65536).unwrap();
        assert!(packets.len() > 1);
        let mut recovered = Vec::new();
        let mut offset = 0;
        for packet in packets {
            assert!(packet.len() <= 65536);
            while offset < packet.end {
                let header = u32::from_ne_bytes(commands[offset..offset + 4].try_into().unwrap());
                let bytes = ((header >> 16) as usize + 1) * 4;
                let words = dwords(&commands[offset..offset + 24]);
                assert_eq!(words[1], 71);
                assert_eq!(
                    words[3],
                    if recovered.is_empty() {
                        source.len() as u32 + 1
                    } else {
                        (1 << 31) | recovered.len() as u32
                    }
                );
                recovered.extend_from_slice(&commands[offset + 24..offset + bytes]);
                offset += bytes;
            }
        }
        assert_eq!(&recovered[..source.len()], source.as_bytes());
        assert!(recovered[source.len()..].iter().all(|&byte| byte == 0));
    }

    #[test]
    fn staged_vertex_packets_share_chunks_without_aliasing_and_rotate_after_texture_uploads() {
        let mut packets = crate::packets::Packets::new(512);
        // A preceding texture packet has already consumed half this chunk.
        packets.append(&[0x7b; 256]).unwrap();
        let vertex = IrVertex {
            position: [1.0, 2.0, 3.0, 4.0],
            secondary: [5.0, 6.0, 7.0, 8.0],
            tertiary: [9.0, 10.0],
        };
        let mut encoded = Vec::new();
        for _ in 0..3 {
            let mut commands = Vec::new();
            let upload = push_ir_inline_write(&mut commands, 17, &[vertex], true)
                .unwrap()
                .unwrap();
            packets.prepare(commands.len()).unwrap();
            let (arena, offset) = packets.upload_range(upload.byte_len).unwrap();
            upload.bind(&mut commands, 100 + arena as u32, offset);
            let words = dwords(&commands);
            // Inline writes and GPU copies must use the same disjoint source.
            assert_eq!(words[1], 100 + arena as u32);
            assert_eq!(words[6], offset);
            assert_eq!(words[23], 17);
            assert_eq!(words[28], 100 + arena as u32);
            assert_eq!(words[30], offset);
            assert_eq!(words[33], 40);
            assert_eq!(
                &commands[48..88],
                &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,]
                    .map(f32::to_ne_bytes)
                    .concat()
            );
            encoded.push((arena, offset));
            packets.append(&commands).unwrap();
        }
        assert_eq!(encoded, [(0, 0), (1, 0), (1, 40)]);
        let chunks = packets.finish().unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].arena, Some(0));
        assert_eq!(chunks[1].arena, Some(1));
        assert_eq!(chunks[0].bytes.len(), 400);
        assert_eq!(chunks[1].bytes.len(), 288);
    }

    #[test]
    fn synchronous_vertex_packet_writes_final_buffer_without_staging_copy() {
        let vertex = IrVertex {
            position: [0.0; 4],
            secondary: [0.0; 4],
            tertiary: [0.0; 2],
        };
        let mut commands = Vec::new();
        assert!(
            push_ir_inline_write(&mut commands, 17, &[vertex], false)
                .unwrap()
                .is_none()
        );
        assert_eq!(commands.len(), 88);
        assert_eq!(dwords(&commands)[1], 17);
        assert_eq!(dwords(&commands)[6], 0);
    }

    #[test]
    fn vertex_buffer_copies_preserve_distinct_source_ranges_and_destination_offsets() {
        let mut commands = Vec::new();
        push_ir_buffer_copy(&mut commands, 17, 4096, 23, 120, 240);
        assert_eq!(
            dwords(&commands),
            [
                command_header(VIRGL_CCMD_RESOURCE_COPY_REGION, 0, 13),
                17,
                0,
                4096,
                0,
                0,
                23,
                0,
                120,
                0,
                0,
                240,
                1,
                1,
            ]
        );
    }

    #[test]
    fn vertex_colored_alpha_masks_preserve_vertex_rgb() {
        assert!(
            IR_TEXTURE_VERTEX_COLOR_ALPHA_MASK_FRAGMENT_SHADER
                .contains("MUL OUT[0].xyz, IN[1].xyzx, CONST[0].xyzx")
        );
    }

    #[test]
    fn ir_ccw_back_culling_uses_the_upper_left_viewport_contract() {
        let flags = ir_rasterizer_flags(IrCullMode::Back, IrFrontFace::CounterClockwise);
        assert_eq!(
            flags & (3 << VIRGL_RASTERIZER_CULL_FACE_SHIFT),
            2 << VIRGL_RASTERIZER_CULL_FACE_SHIFT
        );
        assert_ne!(flags & VIRGL_RASTERIZER_FRONT_CCW, 0);

        let mut commands = Vec::new();
        push_viewport(
            &mut commands,
            Viewport::new(640, 480),
            FramebufferOrientation::UPPER_LEFT,
        );
        let words = dwords(&commands);
        assert_eq!(f32::from_bits(words[3]), -240.0);
    }

    #[test]
    fn ir_color_only_packets_keep_depth_unbound_and_disabled() {
        let mut commands = Vec::new();
        push_ir_bind_pass_state(
            &mut commands,
            11,
            &[],
            0,
            12,
            640,
            480,
            FramebufferOrientation::UPPER_LEFT,
            13,
            14,
        );
        push_ir_clear(&mut commands, Some([0.1, 0.2, 0.3, 1.0]), None);
        let words = dwords(&commands);
        let framebuffer = words
            .windows(4)
            .find(|packet| packet[0] == command_header(VIRGL_CCMD_SET_FRAMEBUFFER_STATE, 0, 3))
            .expect("framebuffer packet");
        assert_eq!(
            framebuffer,
            [
                command_header(VIRGL_CCMD_SET_FRAMEBUFFER_STATE, 0, 3),
                1,
                0,
                11
            ]
        );
        assert!(!words.windows(6).any(|packet| {
            packet[0] == command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_DSA, 5)
        }));
        let clear = words
            .windows(9)
            .find(|packet| packet[0] == command_header(VIRGL_CCMD_CLEAR, 0, 8))
            .expect("clear packet");
        assert_eq!(clear[1], PIPE_CLEAR_COLOR0);
    }

    #[test]
    fn ir_mrt_packets_bind_two_surfaces_and_independent_color_masks() {
        let extra = [IrPassColorTarget {
            format: VIRGL_FORMAT_B8G8R8A8_UNORM,
            surface_handle: 22,
            resource_id: 23,
            surface_initialized: false,
            clear: Some([0.0, 0.0, 0.2, 1.0]),
        }];
        let mut commands = Vec::new();
        push_ir_bind_pass_state(
            &mut commands,
            11,
            &extra,
            0,
            12,
            640,
            480,
            FramebufferOrientation::UPPER_LEFT,
            13,
            14,
        );
        let words = dwords(&commands);
        assert!(words.windows(5).any(|packet| packet
            == [
                command_header(VIRGL_CCMD_SET_FRAMEBUFFER_STATE, 0, 4),
                2,
                0,
                11,
                22,
            ]));

        let replace = IrBlendComponent {
            source_factor: IrBlendFactor::One,
            destination_factor: IrBlendFactor::Zero,
            operation: IrBlendOp::Add,
        };
        let blend = IrBlendState {
            color: replace,
            alpha: replace,
        };
        let pipeline = IrPipeline {
            blend_handle: 31,
            rasterizer_handle: 32,
            dsa_handle: None,
            state: IrPipelineState {
                depth_bias: [0; 2],
                depth_clamp: false,
                polygon_mode: crate::ir::PolygonMode::Fill,
                logic_op: None,
                slot: 0,
                fragment: IrFragmentProgram::Solid,
                blend,
                color_write_mask: 0xf,
                additional_color_blends: [Some((blend, 0x3)), None, None, None, None, None, None],
                cull_mode: IrCullMode::None,
                front_face: IrFrontFace::CounterClockwise,
                depth: None,
            },
            initialized: Cell::new(false),
        };
        commands.clear();
        push_ir_pipeline(&mut commands, &pipeline);
        let words = dwords(&commands);
        assert_eq!(
            words[0],
            command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_BLEND, 11)
        );
        assert_eq!(words[1], 31);
        assert_eq!(words[2], 1);
        assert_eq!(words[4] >> VIRGL_BLEND_COLORMASK_SHIFT, 0xf);
        assert_eq!(words[5] >> VIRGL_BLEND_COLORMASK_SHIFT, 0x3);
        assert_eq!(words[6..12], [0; 6]);
    }

    #[test]
    fn read_only_depth_copy_uses_depth_blit_instead_of_color_or_resource_copy() {
        let rect = crate::driver::IrRect {
            x: 0,
            y: 0,
            width: 8,
            height: 8,
        };
        let mut commands = Vec::new();
        push_depth_blit(&mut commands, 19, rect, 11, rect);
        assert_eq!(
            dwords(&commands),
            [
                command_header(VIRGL_CCMD_BLIT, 0, 21),
                0x10,
                0,
                0,
                19,
                0,
                VIRGL_FORMAT_Z32_FLOAT,
                0,
                0,
                0,
                8,
                8,
                1,
                11,
                0,
                VIRGL_FORMAT_Z32_FLOAT,
                0,
                0,
                0,
                8,
                8,
                1,
            ]
        );
    }

    #[test]
    fn ir_depth_packets_create_bind_test_write_and_clear_z32() {
        let mut commands = Vec::new();
        push_depth_surface(&mut commands, 21, 22);
        push_ir_bind_pass_state(
            &mut commands,
            11,
            &[],
            21,
            12,
            640,
            480,
            FramebufferOrientation::UPPER_LEFT,
            13,
            14,
        );
        push_ir_dsa(
            &mut commands,
            15,
            IrDepthState {
                compare: IrCompareFunction::Less,
                write_enabled: true,
            },
        );
        push_ir_clear(&mut commands, Some([0.0; 4]), Some(1.0));
        let words = dwords(&commands);
        assert_eq!(
            &words[..6],
            &[
                command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_SURFACE, 5),
                21,
                22,
                VIRGL_FORMAT_Z32_FLOAT,
                0,
                0,
            ]
        );
        let framebuffer = words
            .windows(4)
            .find(|packet| packet[0] == command_header(VIRGL_CCMD_SET_FRAMEBUFFER_STATE, 0, 3))
            .expect("framebuffer packet");
        assert_eq!(framebuffer[2], 21);
        let dsa = words
            .windows(6)
            .find(|packet| {
                packet[0] == command_header(VIRGL_CCMD_CREATE_OBJECT, VIRGL_OBJECT_DSA, 5)
            })
            .expect("DSA packet");
        assert_eq!(dsa[2], 1 | (1 << 1) | (1 << 2));
        let clear = words
            .windows(9)
            .find(|packet| packet[0] == command_header(VIRGL_CCMD_CLEAR, 0, 8))
            .expect("clear packet");
        assert_eq!(clear[1], PIPE_CLEAR_COLOR0 | PIPE_CLEAR_DEPTH);
        assert_eq!(
            u64::from(clear[6]) | (u64::from(clear[7]) << 32),
            1.0f64.to_bits()
        );
    }

    #[test]
    fn persistent_buffer_upload_encodes_byte_offset_and_payload() {
        let mut commands = Vec::new();
        let payload = [0x11_u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        push_ir_buffer_inline_write(&mut commands, 17, 4_096, &payload).unwrap();
        let words = dwords(&commands);

        assert_eq!(
            words,
            [
                command_header(VIRGL_CCMD_RESOURCE_INLINE_WRITE, 0, 13),
                17,
                0,
                0,
                0,
                0,
                4_096,
                0,
                0,
                8,
                1,
                1,
                0x4433_2211,
                0x8877_6655,
            ]
        );
    }

    #[test]
    fn layered_views_and_uploads_preserve_the_selected_layer() {
        let mut upload = texture_upload(1, 1);
        upload.texture.array_layers = 6;
        upload.texture.cube = true;
        upload.texture.mip_levels = 3;
        upload.array_layer = 5;
        let mut commands = Vec::new();
        push_ir_sampler_view(&mut commands, 9, 7, upload.texture, false);
        assert_eq!(&dwords(&commands)[3..6], &[1 | (4 << 24), 5 << 16, 2 << 8]);
        upload.texture.cube = false;
        upload.texture.format = IrTextureFormat::Depth32Float;
        commands.clear();
        push_ir_sampler_view(&mut commands, 9, 7, upload.texture, false);
        assert_eq!(dwords(&commands)[3], VIRGL_FORMAT_Z32_FLOAT | (7 << 24));
        upload.texture.format = IrTextureFormat::Bgra8;
        submit_ir_texture_inline_write(7, &upload, 128, |packet| {
            assert_eq!(dwords(packet)[8], 5);
            Ok(())
        })
        .unwrap();
        upload.array_layer = 6;
        assert_eq!(
            submit_ir_texture_inline_write(7, &upload, 128, |_| panic!(
                "out-of-range layer submitted"
            )),
            Err(HandleError::InvalidParameter)
        );
    }

    #[test]
    fn instance_vertex_elements_use_divisor_one_only_for_instance_bindings() {
        use crate::ir::{VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode};
        let layouts = [
            VertexBufferLayout::new(
                8,
                alloc::vec![VertexAttribute::new(0, VertexFormat::Float32x2, 0)],
            )
            .unwrap(),
            VertexBufferLayout::new(
                12,
                alloc::vec![
                    VertexAttribute::new(1, VertexFormat::Float32x2, 0),
                    VertexAttribute::new(2, VertexFormat::Float32, 8)
                ],
            )
            .unwrap()
            .with_step_mode(VertexStepMode::Instance),
        ];
        let mut commands = Vec::new();
        push_programmable_vertex_elements(&mut commands, 9, &layouts, &[0, 1, 2]).unwrap();
        assert_eq!(
            &dwords(&commands)[2..],
            &[0, 0, 0, 29, 0, 1, 1, 29, 8, 1, 1, 28]
        );
    }

    #[test]
    fn programmable_scalar_coverage_keeps_r32_fetch_at_offset_eight() {
        use crate::ir::{VertexAttribute, VertexBufferLayout, VertexFormat};
        let layout = VertexBufferLayout::new(
            12,
            alloc::vec![
                VertexAttribute::new(0, VertexFormat::Float32x2, 0),
                VertexAttribute::new(1, VertexFormat::Float32, 8),
            ],
        )
        .unwrap();
        let mut commands = Vec::new();
        push_programmable_vertex_elements(&mut commands, 9, &[layout], &[0, 1]).unwrap();
        assert_eq!(&dwords(&commands)[2..], &[0, 0, 0, 29, 8, 0, 0, 28]);
    }

    #[test]
    fn programmable_vertex_elements_keep_integer_and_half_inputs_in_separate_buffers() {
        use crate::ir::{VertexAttribute, VertexBufferLayout, VertexFormat};
        let layouts = [
            VertexBufferLayout::new(
                4,
                alloc::vec![VertexAttribute::new(0, VertexFormat::Uint32, 0)],
            )
            .unwrap(),
            VertexBufferLayout::new(
                16,
                alloc::vec![
                    VertexAttribute::new(1, VertexFormat::Sint16x4, 0),
                    VertexAttribute::new(2, VertexFormat::Float16x2, 8),
                    VertexAttribute::new(3, VertexFormat::Uint16x2, 12),
                ],
            )
            .unwrap(),
        ];
        let mut commands = Vec::new();
        push_programmable_vertex_elements(&mut commands, 9, &layouts, &[0, 1, 2, 3]).unwrap();
        assert_eq!(
            &dwords(&commands)[2..],
            &[0, 0, 0, 193, 0, 0, 1, 192, 8, 0, 1, 92, 12, 0, 1, 186]
        );
    }

    #[test]
    fn instanced_draw_keeps_instance_count_and_zeroes_host_base_instance() {
        let mut commands = Vec::new();
        push_instanced_draw_parameters(
            &mut commands,
            2,
            6,
            true,
            -1,
            crate::ir::PrimitiveTopology::TriangleList,
            17,
            None,
        )
        .unwrap();
        assert_eq!(
            &dwords(&commands)[1..8],
            &[2, 6, PIPE_PRIM_TRIANGLES, 1, 17, u32::MAX, 0]
        );
        commands.clear();
        assert_eq!(
            push_instanced_draw_parameters(
                &mut commands,
                0,
                3,
                false,
                0,
                crate::ir::PrimitiveTopology::TriangleList,
                0,
                None,
            ),
            Err(HandleError::InvalidParameter)
        );
        assert!(commands.is_empty());
    }

    fn texture_upload(width: u32, height: u32) -> IrTextureUpload<'static> {
        IrTextureUpload {
            texture: IrTextureSpec {
                slot: 0,
                width: width + 3,
                height: height + 5,
                mip_levels: 1,
                array_layers: 1,
                cube: false,
                sampled: true,
                render_attachment: false,
                copy_destination: true,
                present: false,
                format: IrTextureFormat::Bgra8,
            },
            mip_level: 0,
            array_layer: 0,
            storage_format: IrTextureFormat::Bgra8,
            destination: crate::driver::IrRect {
                x: 3,
                y: 5,
                width,
                height,
            },
            pixels: (0..width * height * 4)
                .map(|value| value as u8)
                .collect::<Vec<_>>()
                .into(),
        }
    }

    fn check_upload_chunks(
        upload: &IrTextureUpload<'_>,
        limit: usize,
    ) -> Vec<(u32, u32, u32, u32)> {
        let bpp = upload.storage_format.bytes_per_texel();
        let mut covered = alloc::vec![false; upload.pixels.len() / bpp];
        let mut rectangles = Vec::new();
        submit_ir_texture_inline_write(17, upload, limit, |commands| {
            assert!(commands.len() <= limit);
            let words = dwords(commands);
            assert_eq!(words[0] & 0xffff, VIRGL_CCMD_RESOURCE_INLINE_WRITE);
            assert_eq!(words[0] >> 16, words.len() as u32 - 1);
            assert_eq!(words[1], 17);
            let (x, y, width, height) = (words[6] - 3, words[7] - 5, words[9], words[10]);
            assert_eq!(words[4], width * bpp as u32);
            assert_eq!(words[5], width * height * bpp as u32);
            let data_end = 48 + words[5] as usize;
            assert!(commands[data_end..].iter().all(|byte| *byte == 0));
            assert_eq!(commands.len(), (data_end + 3) & !3);
            assert_eq!(words[8], 0);
            assert_eq!(words[11], 1);
            for row in 0..height {
                for column in 0..width {
                    let source = ((y + row) * upload.destination.width + x + column) as usize;
                    assert!(!covered[source], "a pixel must be uploaded exactly once");
                    covered[source] = true;
                    let packet = 48 + (row * width + column) as usize * bpp;
                    assert_eq!(
                        &commands[packet..packet + bpp],
                        &upload.pixels[source * bpp..source * bpp + bpp]
                    );
                }
            }
            rectangles.push((x, y, width, height));
            Ok(())
        })
        .unwrap();
        assert!(covered.into_iter().all(|pixel| pixel));
        rectangles
    }

    fn narrow_upload(format: IrTextureFormat, width: u32, height: u32) -> IrTextureUpload<'static> {
        let mut upload = texture_upload(width, height);
        upload.texture.format = format;
        upload.storage_format = format;
        upload.pixels = (0..width as usize * height as usize * format.bytes_per_texel())
            .map(|index| (index * 37 + index / 251) as u8)
            .collect::<Vec<_>>()
            .into();
        upload
    }

    #[test]
    fn native_narrow_inline_upload_uses_byte_strides_and_only_packet_tail_padding() {
        for format in [IrTextureFormat::R8, IrTextureFormat::Rg8] {
            for limit in [52, 55, 60, 64, 72] {
                check_upload_chunks(&narrow_upload(format, 7, 5), limit);
            }
            let mut upload = narrow_upload(format, 7, 5);
            upload.texture.mip_levels = 2;
            upload.texture.width *= 2;
            upload.texture.height *= 2;
            upload.texture.array_layers = 3;
            upload.mip_level = 1;
            upload.array_layer = 2;
            submit_ir_texture_inline_write(17, &upload, 128, |commands| {
                let words = dwords(commands);
                assert_eq!((words[2], words[8]), (1, 2));
                Ok(())
            })
            .unwrap();
        }
    }

    #[test]
    fn native_nv12_planes_reduce_inline_transport_without_changing_any_byte() {
        let y = narrow_upload(IrTextureFormat::R8, 854, 480);
        let uv = narrow_upload(IrTextureFormat::Rg8, 427, 240);
        assert_eq!(y.pixels.len() + uv.pixels.len(), 614_880);
        assert_eq!(check_upload_chunks(&y, 65_536).len(), 7);
        assert_eq!(check_upload_chunks(&uv, 65_536).len(), 4);
        assert_eq!(
            check_upload_chunks(&texture_upload(854, 480), 65_536).len(),
            26
        );
        assert_eq!(
            check_upload_chunks(&texture_upload(427, 240), 65_536).len(),
            7
        );
    }

    #[test]
    fn native_narrow_views_surfaces_and_mip_blits_use_one_physical_format() {
        for (logical, pipe_format) in [(IrTextureFormat::R8, 64), (IrTextureFormat::Rg8, 65)] {
            let spec = narrow_upload(logical, 7, 5).texture;
            for native in [false, true] {
                let format = ir_storage_pipe_format(logical, native);
                assert_eq!(format, if native { pipe_format } else { 1 });
                let mut commands = Vec::new();
                let swizzle = PIPE_SWIZZLE_X
                    | (if logical == IrTextureFormat::Rg8 {
                        PIPE_SWIZZLE_Y
                    } else {
                        4
                    } << 3)
                    | (4 << 6)
                    | (5 << 9);
                push_ir_sampler_view_swizzled(&mut commands, 9, 17, spec, native, swizzle);
                assert_eq!(dwords(&commands)[3], format | (2 << 24));
                assert_eq!(dwords(&commands)[6], swizzle);
                commands.clear();
                push_surface_with_format(&mut commands, 11, 17, format);
                assert_eq!(dwords(&commands)[3], format);
                commands.clear();
                let rect = crate::driver::IrRect {
                    x: 1,
                    y: 2,
                    width: 3,
                    height: 1,
                };
                push_mip_blit(
                    &mut commands,
                    17,
                    1,
                    rect,
                    19,
                    0,
                    rect,
                    IrFilterMode::Linear,
                    [false; 2],
                    format,
                    format,
                );
                assert_eq!(
                    (dwords(&commands)[6], dwords(&commands)[15]),
                    (format, format)
                );
            }
        }
    }

    #[test]
    fn texture_inline_upload_packs_complete_rows_with_a_short_tail() {
        assert_eq!(
            check_upload_chunks(&texture_upload(3, 5), 48 + 24),
            [(0, 0, 3, 2), (0, 2, 3, 2), (0, 4, 3, 1)]
        );
    }

    #[test]
    fn texture_inline_upload_splits_rows_wider_than_the_packet_limit() {
        assert_eq!(
            check_upload_chunks(&texture_upload(5, 2), 48 + 8),
            [
                (0, 0, 2, 1),
                (2, 0, 2, 1),
                (4, 0, 1, 1),
                (0, 1, 2, 1),
                (2, 1, 2, 1),
                (4, 1, 1, 1)
            ]
        );
    }

    #[test]
    fn texture_inline_upload_honors_word_alignment_and_header_length() {
        check_upload_chunks(&texture_upload(2, 2), 55);
        check_upload_chunks(&texture_upload(256, 512), 1024 * 1024);
    }

    #[test]
    fn invalid_texture_inline_upload_is_rejected_before_any_chunk() {
        let mut upload = texture_upload(3, 2);
        let mut submitted = 0;
        assert!(
            submit_ir_texture_inline_write(17, &upload, 51, |_| {
                submitted += 1;
                Ok(())
            })
            .is_err()
        );
        upload.pixels.to_mut().pop();
        assert!(
            submit_ir_texture_inline_write(17, &upload, 72, |_| {
                submitted += 1;
                Ok(())
            })
            .is_err()
        );
        assert_eq!(submitted, 0);
    }

    #[test]
    fn texture_inline_upload_stops_after_a_partial_transport_failure() {
        let mut submitted = 0;
        let result = submit_ir_texture_inline_write(17, &texture_upload(3, 5), 72, |_| {
            submitted += 1;
            if submitted == 2 {
                Err(HandleError::OutOfResources)
            } else {
                Ok(())
            }
        });
        assert!(matches!(result, Err(HandleError::OutOfResources)));
        assert_eq!(submitted, 2);
    }
}
