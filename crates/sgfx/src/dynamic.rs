//! Scarlet facade backed exclusively by installed dynamic drivers.
use crate::{BackendKind, Error, Result, ir};
use alloc::{rc::Rc, sync::Arc, vec::Vec};
use core::{fmt, marker::PhantomData, time::Duration};
pub use scarlet_os::handle::{Handle, HandleError};
use sgfx_backend_abi as abi;
use sgfx_backend_loader::{LoadedBackend, discover, driver_directories};
use sgfx_core::backend::{
    CommandExecutor, CommandSubmitter, Completion, CompletionStatus, SubmitError,
};

#[derive(Debug)]
pub enum DynamicError {
    Loader(sgfx_backend_loader::Error),
    Status(i32),
    RecordingMode,
}
impl fmt::Display for DynamicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Loader(e) => write!(f, "{e}"),
            Self::Status(s) => write!(f, "backend status {s}"),
            Self::RecordingMode => f.write_str(concat!(
                "create the dynamic session before recording commands, ",
                "or enable ResourceTable::enable_abi_commands"
            )),
        }
    }
}
fn status(code: i32) -> Result<()> {
    if code == abi::OK {
        Ok(())
    } else {
        Err(Error::Dynamic(DynamicError::Status(code)))
    }
}
fn invalid(_: ir::Error) -> Error {
    Error::Dynamic(DynamicError::Status(abi::INVALID))
}

// Core can use an older source revision of the same wire ABI. Copy the record
// fields into this driver's ABI types without reading or changing its span.
fn driver_batch(batch: ir::abi::Batch) -> abi::Batch {
    abi::Batch {
        table: batch.table,
        words: abi::Span {
            data: batch.words.data,
            len: batch.words.len,
        },
        count: batch.count,
    }
}

struct Owner {
    library: Arc<LoadedBackend>,
    raw: abi::Object,
    destroy: unsafe extern "C" fn(abi::Object),
    _local: PhantomData<Rc<()>>,
}
impl Owner {
    fn new(
        library: Arc<LoadedBackend>,
        raw: abi::Object,
        destroy: unsafe extern "C" fn(abi::Object),
    ) -> Result<Self> {
        if raw.is_null() {
            return Err(Error::Dynamic(DynamicError::Status(abi::INVALID)));
        }
        Ok(Self {
            library,
            raw,
            destroy,
            _local: PhantomData,
        })
    }
}
impl Drop for Owner {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.raw) }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Capabilities(u64);
impl Capabilities {
    /// Ordinary validated resource transitions are implicit on this ordered queue.
    pub fn supports_implicit_resource_barriers(self) -> bool {
        self.0 & abi::IMPLICIT_RESOURCE_BARRIERS != 0
    }

    /// Global resource-dependency command support in the command ABI.
    pub fn supports_global_resource_barriers(self) -> bool {
        self.0 & abi::GLOBAL_RESOURCE_BARRIERS != 0
    }
    /// Accepted buffer writes are already visible through the readback API.
    pub fn supports_immediate_buffer_readback(self) -> bool {
        self.0 & abi::IMMEDIATE_BUFFER_READBACK != 0
    }
    /// Native floating-point RGBA render targets and transfers.
    pub fn supports_float_color(self) -> bool {
        self.0 & abi::FLOAT_COLOR_ATTACHMENTS != 0
    }
    pub fn supports_depth_clamp(self) -> bool {
        self.0 & abi::DEPTH_CLAMP != 0
    }
    pub fn supports_logic_ops(self) -> bool {
        self.0 & abi::LOGIC_OPS != 0
    }
    pub fn supports_extended_draw_state(self) -> bool {
        self.0 & abi::EXTENDED_DRAW_STATE != 0
    }
    pub fn supports_depth_transfers(self) -> bool {
        self.0 & abi::DEPTH_TRANSFERS != 0
    }
    pub fn supports_shader_draw_parameters(self) -> bool {
        self.0 & abi::SHADER_DRAW_PARAMETERS != 0
    }
    pub fn supports_vertex_divisors(self) -> bool {
        self.0 & abi::VERTEX_ATTRIBUTE_DIVISORS != 0
    }
    pub fn supports_anisotropy_16(self) -> bool {
        self.0 & abi::SAMPLER_ANISOTROPY_16 != 0
    }
    pub fn supports_compute_buffers(self) -> bool {
        self.0 & abi::COMPUTE_BUFFERS != 0
    }
    pub fn supports_read_only_storage_buffers(self) -> bool {
        self.0 & abi::READ_ONLY_STORAGE_BUFFERS != 0
    }
    pub fn supports_typed_texture_views(self) -> bool {
        self.0 & abi::TYPED_TEXTURE_VIEWS != 0
    }
    pub fn supports_srgb_texture_views(self) -> bool {
        self.0 & abi::SRGB_TEXTURE_VIEWS != 0
    }
    pub fn supports_extended_vertex_formats(self) -> bool {
        self.0 & abi::EXTENDED_VERTEX_FORMATS != 0
    }
    pub fn supports_rgba8_color_attachment(self) -> bool {
        self.0 & abi::RGBA8_COLOR_ATTACHMENT != 0
    }
    pub fn supports_image_blits(self) -> bool {
        self.0 & abi::IMAGE_BLITS != 0
    }
    pub fn supports_push_constants_128(self) -> bool {
        self.0 & abi::PUSH_CONSTANTS_128 != 0
    }
    pub fn supports_push_constants_1024(self) -> bool {
        self.0 & abi::PUSH_CONSTANTS_1024 != 0
    }
    pub fn supports_color_attachments_8(self) -> bool {
        self.0 & abi::COLOR_ATTACHMENTS_8 != 0
    }
    pub fn supports_programmable_graphics(self) -> bool {
        self.0 & abi::PROGRAMMABLE_GRAPHICS != 0
    }
    pub fn supports_texture_arrays(self) -> bool {
        self.0 & abi::TEXTURE_ARRAYS != 0
    }
    pub fn supports_depth_sampling(self) -> bool {
        self.0 & abi::DEPTH_SAMPLING != 0
    }
    pub fn supports_image_mips(self) -> bool {
        self.0 & abi::IMAGE_MIPS != 0
    }

    pub fn supports_rendering(self) -> bool {
        self.0 & abi::RENDERING != 0
    }
    pub fn supports_presentation(self) -> bool {
        self.0 & abi::PRESENTATION != 0
    }
    pub fn supports_image_upload(self) -> bool {
        self.0 & abi::IMAGE_UPLOAD != 0
    }
    pub fn supports_image_readback(self) -> bool {
        self.0 & abi::IMAGE_READBACK != 0
    }
    pub fn supports_depth(self) -> bool {
        self.0 & abi::DEPTH != 0
    }
}
pub struct Device {
    owner: Owner,
    capabilities: Capabilities,
}
impl Device {
    pub fn supports(info: &gpu_raw::GpuQueryInfo) -> bool {
        info.device_state == gpu_raw::GPU_DEVICE_STATE_READY
            && info.execution_support
                & (gpu_raw::GPU_EXECUTION_SUPPORT_QUEUE | gpu_raw::GPU_EXECUTION_SUPPORT_MEMORY)
                == gpu_raw::GPU_EXECUTION_SUPPORT_QUEUE | gpu_raw::GPU_EXECUTION_SUPPORT_MEMORY
    }
    pub fn open(path: &str) -> Result<Self> {
        Self::open_with_backend(path, None)
    }
    /// Select an installed driver by manifest name, independent of compiled enums.
    pub fn open_with_backend(path: &str, preference: Option<&str>) -> Result<Self> {
        let gpu = gpu_raw::Gpu::open(path)
            .map_err(|_| Error::Dynamic(DynamicError::Status(abi::INITIALIZATION_FAILED)))?;
        let info = gpu
            .query_info()
            .map_err(|_| Error::Dynamic(DynamicError::Status(abi::INITIALIZATION_FAILED)))?;
        if !Self::supports(&info) {
            return Err(Error::Dynamic(DynamicError::Status(abi::UNSUPPORTED)));
        }
        let id = core::str::from_utf8(info.backend_id_bytes())
            .map_err(|_| Error::Dynamic(DynamicError::Status(abi::INVALID)))?;
        let manifest = discover(&driver_directories(), id, preference)
            .map_err(|e| Error::Dynamic(DynamicError::Loader(e)))?;
        let library =
            LoadedBackend::load(&manifest).map_err(|e| Error::Dynamic(DynamicError::Loader(e)))?;
        let mut raw = core::ptr::null_mut();
        let mut flags = 0;
        status(unsafe {
            (library.api.open)(abi::Span::from_slice(path.as_bytes()), &mut raw, &mut flags)
        })?;
        let destroy = library.api.drop_device;
        Ok(Self {
            owner: Owner::new(library, raw, destroy)?,
            capabilities: Capabilities(flags),
        })
    }
    pub fn backend(&self) -> BackendKind {
        backend_kind(self.backend_name())
    }
    pub fn backend_name(&self) -> &str {
        &self.owner.library.name
    }
    /// Path of the library actually loaded for this device.
    pub fn backend_library(&self) -> Option<&str> {
        Some(self.owner.library.library.as_str())
    }
    pub fn capabilities(&self) -> Capabilities {
        self.capabilities
    }
    /// Whether this plugin provides the optional low-level queue/resource API.
    pub(crate) fn query_support(&self) -> u32 {
        self.owner
            .library
            .query
            .as_ref()
            .map_or(0, |api| unsafe { (api.support)(self.owner.raw) })
    }
    pub(crate) fn supports_timestamps(&self) -> bool {
        self.owner.library.timestamp.is_some() && self.capabilities.0 & abi::GPU_TIMESTAMPS != 0
    }
    pub(crate) fn supports_driver_api(&self) -> bool {
        self.owner.library.driver.is_some()
    }
    pub fn create_context(&self) -> Result<Context> {
        let library = self.owner.library.clone();
        let mut raw = core::ptr::null_mut();
        status(unsafe { (library.api.create_context)(self.owner.raw, &mut raw) })?;
        let destroy = library.api.drop_context;
        Ok(Context {
            owner: Owner::new(library, raw, destroy)?,
        })
    }
}
fn backend_kind(name: &str) -> BackendKind {
    match name {
        "scarlet-virgl" => BackendKind::ScarletVirgl,
        "scarlet-adreno" => BackendKind::ScarletAdreno,

        name => BackendKind::Other(crate::BackendName::new(name).expect("validated driver name")),
    }
}

pub struct Context {
    owner: Owner,
}
impl Context {
    pub(crate) fn begin_query(&self, kind: u32, mask: u32) -> Result<()> {
        let api = self
            .owner
            .library
            .query
            .as_ref()
            .ok_or(Error::Dynamic(DynamicError::Status(abi::UNSUPPORTED)))?;
        status(unsafe { (api.begin)(self.owner.raw, kind, mask) })
    }
    pub(crate) fn end_query(&self, kind: u32, count: usize) -> Result<Vec<u64>> {
        let api = self
            .owner
            .library
            .query
            .as_ref()
            .ok_or(Error::Dynamic(DynamicError::Status(abi::UNSUPPORTED)))?;
        let mut values = alloc::vec![0;count];
        status(unsafe { (api.end)(self.owner.raw, kind, values.as_mut_ptr(), count) })?;
        Ok(values)
    }
    pub(crate) fn timestamp_ns(&self) -> Result<u64> {
        let api = self
            .owner
            .library
            .timestamp
            .as_ref()
            .ok_or(Error::Dynamic(DynamicError::Status(abi::UNSUPPORTED)))?;
        let mut value = 0;
        status(unsafe { (api.timestamp_ns)(self.owner.raw, &mut value) })?;
        Ok(value)
    }

    pub fn create_mapped_target_session(
        &self,
        resources: Rc<ir::ResourceTable>,
        targets: &[ir::TextureId],
    ) -> Result<MappedTargetSession> {
        let slots = targets
            .iter()
            .map(|id| resources.texture_ref(*id).map(|r| r.slot() as u32))
            .collect::<ir::Result<Vec<_>>>()
            .map_err(invalid)?;
        let library = self.owner.library.clone();
        let mut raw = core::ptr::null_mut();
        let mut capabilities = 0;
        {
            let metadata = resources.abi_snapshot().map_err(invalid)?;
            status(unsafe {
                (library.api.create_session)(
                    self.owner.raw,
                    abi::Span::from_slice(&metadata),
                    abi::Span::from_slice(&slots),
                    &mut raw,
                    &mut capabilities,
                )
            })?;
        }
        let destroy = library.api.drop_session;
        let owner = Owner::new(library, raw, destroy)?;
        let mut images = Vec::new();
        for (id, slot) in targets.iter().zip(slots) {
            let mut info = abi::ImageInfo::default();
            status(unsafe { (owner.library.api.image)(owner.raw, slot, &mut info) })?;
            let handle = unsafe { Handle::from_raw(info.handle) }
                .map_err(|_| Error::Dynamic(DynamicError::Status(abi::INVALID)))?;
            if info.reserved != 0 {
                return Err(Error::Dynamic(DynamicError::Status(abi::ABI_MISMATCH)));
            }
            images.push(Image {
                target: *id,
                width: info.width,
                height: info.height,
                handle,
            });
        }
        resources.enable_abi_commands();
        let revision = resources.abi_revision();
        Ok(MappedTargetSession {
            images,
            owner,
            resources,
            revision,
            capabilities,
        })
    }
}
struct Image {
    target: ir::TextureId,
    width: u32,
    height: u32,
    handle: Handle,
}
pub struct ImageRef<'a>(&'a Image);
impl ImageRef<'_> {
    pub fn width(&self) -> u32 {
        self.0.width
    }
    pub fn height(&self) -> u32 {
        self.0.height
    }
    pub fn shared_handle(&self) -> &Handle {
        &self.0.handle
    }
}
pub struct MappedTargetSession {
    images: Vec<Image>,
    owner: Owner,
    resources: Rc<ir::ResourceTable>,
    revision: u64,
    capabilities: u64,
}
impl MappedTargetSession {
    fn sync(&mut self) -> Result<()> {
        let revision = self.resources.abi_revision();
        if revision != self.revision {
            let metadata = self.resources.abi_snapshot().map_err(invalid)?;
            status(unsafe {
                (self.owner.library.api.sync_resources)(
                    self.owner.raw,
                    abi::Span::from_slice(&metadata),
                )
            })?;
            self.revision = revision;
        }
        Ok(())
    }
    fn batch(&mut self, commands: &ir::CommandBuffer<'_, '_>) -> Result<abi::Batch> {
        if !core::ptr::eq(commands.resources(), self.resources.as_ref()) {
            return Err(Error::ResourceDeviceMismatch);
        }
        let batch = commands
            .abi_batch()
            .ok_or(Error::Dynamic(DynamicError::RecordingMode))?;
        self.sync()?;
        Ok(driver_batch(batch))
    }
    pub fn image(&self, target: ir::TextureId) -> Result<ImageRef<'_>> {
        self.images
            .iter()
            .find(|image| image.target == target)
            .map(ImageRef)
            .ok_or(Error::Dynamic(DynamicError::Status(abi::INVALID)))
    }
    pub fn readback_bgra(
        &self,
        target: ir::TextureId,
        destination: &mut [u8],
        stride: u32,
        rect: ir::PixelRect,
    ) -> Result<()> {
        let slot = self.resources.texture_ref(target).map_err(invalid)?.slot() as u32;
        status(unsafe {
            (self.owner.library.api.readback)(
                self.owner.raw,
                slot,
                destination.as_mut_ptr(),
                destination.len(),
                stride,
                abi::Rect {
                    x: rect.x(),
                    y: rect.y(),
                    width: rect.width(),
                    height: rect.height(),
                },
            )
        })
    }
    pub fn import_shared_bgra_texture(
        &mut self,
        texture: ir::TextureId,
        handle: Handle,
    ) -> Result<()> {
        let slot = self.resources.texture_ref(texture).map_err(invalid)?.slot() as u32;
        self.sync().inspect_err(|error| {
            #[cfg(feature = "std")]
            std::eprintln!(
                "[SGFX import] stage=sync_resources slot={slot} handle={} error={error:?}",
                handle.as_raw()
            );
        })?;
        let raw = handle.as_raw();
        core::mem::forget(handle);
        status(unsafe { (self.owner.library.api.import_bgra)(self.owner.raw, slot, raw) })
            .inspect_err(|error| {
                #[cfg(feature = "std")]
                std::eprintln!("[SGFX import] stage=import_bgra slot={slot} transferred_handle={raw} error={error:?}");
            })
    }
    pub fn import_ycbcr_texture(
        &mut self,
        texture: ir::TextureId,
        handle: Handle,
        conversion: ir::YcbcrConversion,
    ) -> Result<()> {
        let import = self
            .owner
            .library
            .ycbcr
            .as_ref()
            .map(|api| api.import_ycbcr)
            .ok_or(Error::Dynamic(DynamicError::Status(abi::UNSUPPORTED)))?;
        let slot = self.resources.texture_ref(texture).map_err(invalid)?.slot() as u32;
        self.sync()?;
        let conversion = abi::YcbcrConversion {
            size: core::mem::size_of::<abi::YcbcrConversion>() as u32,
            reserved: 0,
            matrix: match conversion.matrix {
                ir::YcbcrMatrix::Bt601 => abi::YCBCR_MATRIX_BT601,
                ir::YcbcrMatrix::Bt709 => abi::YCBCR_MATRIX_BT709,
            },
            range: match conversion.range {
                ir::YcbcrRange::Limited => abi::YCBCR_RANGE_LIMITED,
                ir::YcbcrRange::Full => abi::YCBCR_RANGE_FULL,
            },
            chroma_x: match conversion.chroma_x {
                ir::ChromaLocation::Cosited => abi::YCBCR_CHROMA_COSITED,
                ir::ChromaLocation::Midpoint => abi::YCBCR_CHROMA_MIDPOINT,
            },
            chroma_y: match conversion.chroma_y {
                ir::ChromaLocation::Cosited => abi::YCBCR_CHROMA_COSITED,
                ir::ChromaLocation::Midpoint => abi::YCBCR_CHROMA_MIDPOINT,
            },
        };
        let raw = handle.as_raw();
        core::mem::forget(handle);
        // The plugin consumes the transferred handle even when it rejects the import.
        status(unsafe { import(self.owner.raw, slot, raw, conversion) })
    }
    pub fn release_imported_texture(&mut self, texture: ir::TextureId) -> Result<()> {
        let slot = self.resources.texture_ref(texture).map_err(invalid)?.slot() as u32;
        status(unsafe { (self.owner.library.api.release_import)(self.owner.raw, slot) })
    }
    pub fn executor(&mut self) -> Executor<'_> {
        Executor(self)
    }
}
pub struct Executor<'a>(&'a mut MappedTargetSession);
impl CommandExecutor for Executor<'_> {
    type Error = Error;
    fn execute<'r, 'data>(&mut self, commands: &ir::CommandBuffer<'r, 'data>) -> Result<()> {
        let batch = self.0.batch(commands)?;
        status(unsafe { (self.0.owner.library.api.execute)(self.0.owner.raw, &batch) })
    }
}
impl CommandSubmitter for Executor<'_> {
    type Submission = Submission;
    fn supports_async_submission(&self) -> bool {
        self.0.capabilities & abi::ASYNC != 0
    }
    fn submit<'r, 'data>(
        &mut self,
        commands: &ir::CommandBuffer<'r, 'data>,
    ) -> core::result::Result<Submission, SubmitError<Error, Submission>> {
        let batch = self.0.batch(commands).map_err(|e| match e {
            Error::Dynamic(DynamicError::Status(abi::BUSY)) => SubmitError::Busy,
            e => SubmitError::Rejected(e),
        })?;
        let library = self.0.owner.library.clone();
        let mut result = abi::SubmitResult::default();
        unsafe {
            (library.api.submit)(self.0.owner.raw, &batch, &mut result);
        }
        decode_submission(library, result)
    }
}
fn decode_submission(
    library: Arc<LoadedBackend>,
    result: abi::SubmitResult,
) -> core::result::Result<Submission, SubmitError<Error, Submission>> {
    if result.disposition == abi::REJECTED {
        return if result.error == abi::BUSY {
            Err(SubmitError::Busy)
        } else {
            Err(SubmitError::Rejected(Error::Dynamic(DynamicError::Status(
                result.error,
            ))))
        };
    }
    let destroy = library.api.drop_receipt;
    let receipt =
        Submission(Owner::new(library, result.receipt, destroy).map_err(SubmitError::Rejected)?);
    match result.disposition {
        abi::ACCEPTED if result.error == abi::OK => Ok(receipt),
        _ => Err(SubmitError::Failed {
            error: Error::Dynamic(DynamicError::Status(result.error)),
            completion: receipt,
        }),
    }
}

pub struct Submission(Owner);
// SAFETY: ABI v1 requires thread-safe receipt observation. The library is pinned
// and Rust ownership prevents destruction while a shared observer is using it.
unsafe impl Send for Submission {}
unsafe impl Sync for Submission {}
impl fmt::Debug for Submission {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Submission")
            .field("backend", &self.0.library.name)
            .finish_non_exhaustive()
    }
}
impl Completion for Submission {
    type Error = Error;
    fn poll(&self) -> Result<CompletionStatus> {
        self.wait(Some(Duration::ZERO))
    }
    fn wait(&self, timeout: Option<Duration>) -> Result<CompletionStatus> {
        let ns = timeout
            .map(|d| d.as_nanos().min(u128::from(u64::MAX - 1)) as u64)
            .unwrap_or(u64::MAX);
        let mut value = abi::PENDING;
        status(unsafe { (self.0.library.api.wait)(self.0.raw, ns, &mut value) })?;
        match value {
            abi::PENDING => Ok(CompletionStatus::Pending),
            abi::COMPLETE => Ok(CompletionStatus::Complete),
            _ => Err(Error::Dynamic(DynamicError::Status(abi::INVALID))),
        }
    }
}

pub(crate) mod driver;
pub(crate) use driver::{IrResources, PresentationImage, Queue};

#[cfg(test)]
mod tests {
    #[test]
    fn installed_driver_names_do_not_require_compiled_backend_variants() {
        for name in ["example-driver", "another-vendor-driver"] {
            assert_eq!(
                super::backend_kind(name),
                crate::BackendKind::Other(crate::BackendName::new(name).unwrap())
            );
        }
    }

    #[test]
    fn installed_native_drivers_keep_their_explicit_selection_identity() {
        assert_eq!(
            super::backend_kind("scarlet-virgl"),
            crate::BackendKind::ScarletVirgl
        );
        assert_eq!(
            super::backend_kind("scarlet-adreno"),
            crate::BackendKind::ScarletAdreno
        );
    }
}
