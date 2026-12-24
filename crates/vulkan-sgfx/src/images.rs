//! Bounded offscreen color/depth attachments and graphics pipeline state.

// Bound image storage and readback to 64 MiB for four-byte pixels.
pub(crate) const MAX_IMAGE_DIMENSION: u32 = 4096;

use ash::vk::{self, Handle};
use sgfx::ir;
use std::ffi::CStr;

use crate::api::{next_id, with_device, with_device_owned};

pub(crate) struct Image {
    pub id: ir::TextureId,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub flags: vk::ImageCreateFlags,
    pub usage: vk::ImageUsageFlags,
    pub bound: Option<(vk::DeviceMemory, u64)>,
    pub swapchain: Option<vk::SwapchainKHR>,
    #[cfg(target_os = "scarlet")]
    pub shared: Option<sgfx::driver::PresentationImage>,
}

impl Image {
    pub(crate) fn mip_extent(&self, mip: u32) -> Result<vk::Extent3D, vk::Result> {
        if mip >= self.mip_levels {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        Ok(vk::Extent3D {
            width: (self.extent.width >> mip).max(1),
            height: (self.extent.height >> mip).max(1),
            depth: 1,
        })
    }
    pub(crate) fn byte_size(&self) -> u64 {
        (0..self.mip_levels)
            .map(|mip| {
                let size = self.mip_extent(mip).expect("validated image mip count");
                u64::from(size.width)
                    * u64::from(size.height)
                    * u64::from(
                        texture_format(self.format)
                            .unwrap()
                            .bytes_per_pixel()
                            .expect("Vulkan supported packed format"),
                    )
                    * u64::from(self.array_layers)
            })
            .sum()
    }
    pub(crate) fn usable(&self) -> bool {
        self.bound.is_some() || self.swapchain.is_some()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ImageView {
    pub image: vk::Image,
    pub desc: ir::TextureViewDesc,
    pub components: [u8; 4],
}

pub(crate) use crate::render_pass::RenderPass;

#[derive(Clone)]
pub(crate) struct Framebuffer {
    pub imageless: Option<Vec<AttachmentInfo>>,
    pub attachments: Vec<vk::ImageView>,
    pub render_pass: RenderPass,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone)]
pub(crate) struct AttachmentInfo {
    pub flags: vk::ImageCreateFlags,
    pub usage: vk::ImageUsageFlags,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub formats: Vec<vk::Format>,
}

const UNSUPPORTED: vk::Result = vk::Result::ERROR_FEATURE_NOT_PRESENT;
const INVALID: vk::Result = vk::Result::ERROR_INITIALIZATION_FAILED;

pub(crate) fn image_usage(format: vk::Format) -> vk::ImageUsageFlags {
    match format {
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::R8_UNORM
        | vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R8G8_UNORM => {
            (if format == vk::Format::R8G8B8A8_UNORM {
                vk::ImageUsageFlags::STORAGE
            } else {
                vk::ImageUsageFlags::empty()
            }) | vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::INPUT_ATTACHMENT
                | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
        }
        vk::Format::D32_SFLOAT => {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::INPUT_ATTACHMENT
                | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT
        }
        _ => vk::ImageUsageFlags::empty(),
    }
}

pub(crate) fn valid_image_usage(usage: vk::ImageUsageFlags) -> bool {
    // Transient attachments can use ordinary device memory. Lazy allocation is
    // an optional memory type, not a requirement on the image's backing store.
    !usage.contains(vk::ImageUsageFlags::TRANSIENT_ATTACHMENT)
        || (vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::ImageUsageFlags::INPUT_ATTACHMENT
            | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT)
            .contains(usage)
}

pub(crate) fn texture_format(format: vk::Format) -> Option<ir::TextureFormat> {
    match format {
        vk::Format::R8G8B8A8_UNORM | vk::Format::A8B8G8R8_UNORM_PACK32 => {
            Some(ir::TextureFormat::Rgba8Unorm)
        }
        vk::Format::R8G8B8A8_SRGB | vk::Format::A8B8G8R8_SRGB_PACK32 => {
            Some(ir::TextureFormat::Rgba8UnormSrgb)
        }
        vk::Format::B8G8R8A8_UNORM => Some(ir::TextureFormat::Bgra8Unorm),
        vk::Format::B8G8R8A8_SRGB => Some(ir::TextureFormat::Bgra8UnormSrgb),
        vk::Format::R8_UNORM => Some(ir::TextureFormat::R8Unorm),
        vk::Format::R8G8_UNORM => Some(ir::TextureFormat::Rg8Unorm),
        vk::Format::D32_SFLOAT => Some(ir::TextureFormat::Depth32Float),
        vk::Format::R16G16B16A16_SFLOAT => Some(ir::TextureFormat::Rgba16Float),
        vk::Format::R32G32B32A32_SFLOAT => Some(ir::TextureFormat::Rgba32Float),
        _ => None,
    }
}

fn compatible_view_format_list_entry(base: vk::Format, view: vk::Format) -> bool {
    // A format list limits later view creation; listing a compatible format
    // does not require allocating a view or make its usage features supported.
    // Zink lists narrow sRGB partners even when it only creates UNORM views.
    // Keep their actual format properties and view creation unsupported until
    // the backend implements the sRGB conversion.
    if matches!(
        (base, view),
        (vk::Format::R8_UNORM, vk::Format::R8_SRGB)
            | (vk::Format::R8G8_UNORM, vk::Format::R8G8_SRGB)
    ) {
        return true;
    }
    match (texture_format(base), texture_format(view)) {
        (Some(base), Some(view)) => base.view_compatible(view),
        _ => false,
    }
}

pub(crate) fn image_aspect(format: vk::Format) -> vk::ImageAspectFlags {
    if format == vk::Format::D32_SFLOAT {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

fn status(result: Result<(), vk::Result>) -> vk::Result {
    result.err().unwrap_or(vk::Result::SUCCESS)
}

unsafe extern "system" fn create_image(
    device: vk::Device,
    info: *const vk::ImageCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    output: *mut vk::Image,
) -> vk::Result {
    if !info.is_null() && std::env::var_os("SGFX_VULKAN_TRACE").is_some() {
        let i = &*info;
        eprintln!(
            "[SGFX Vulkan] image create: format={:?} type={:?} extent={:?} mips={} layers={} samples={:?} usage={:?} flags={:?} pnext={:?}",
            i.format,
            i.image_type,
            i.extent,
            i.mip_levels,
            i.array_layers,
            i.samples,
            i.usage,
            i.flags,
            i.p_next
        );
    }
    if info.is_null() || output.is_null() {
        return INVALID;
    }
    *output = vk::Image::null();
    let info = &*info;
    let view_formats = if info.p_next.is_null() {
        None
    } else {
        let list = &*info.p_next.cast::<vk::ImageFormatListCreateInfo<'_>>();
        if list.s_type != vk::StructureType::IMAGE_FORMAT_LIST_CREATE_INFO || !list.p_next.is_null()
        {
            return UNSUPPORTED;
        }
        let formats = match crate::api::slice(list.p_view_formats, list.view_format_count) {
            Ok(v) => v.to_vec(),
            Err(e) => return e,
        };
        if std::env::var_os("SGFX_VULKAN_TRACE").is_some() {
            eprintln!(
                "[SGFX Vulkan] image format list: {formats:?} pnext={:?}",
                list.p_next
            );
        }
        if formats
            .iter()
            .any(|f| !compatible_view_format_list_entry(info.format, *f))
        {
            return UNSUPPORTED;
        }
        Some(formats)
    };
    let supported = extended_image_usage(info.format, info.flags);
    if !allocator.is_null()
        || !(vk::ImageCreateFlags::MUTABLE_FORMAT
            | vk::ImageCreateFlags::CUBE_COMPATIBLE
            | vk::ImageCreateFlags::EXTENDED_USAGE)
            .contains(info.flags)
        || info.s_type != vk::StructureType::IMAGE_CREATE_INFO
        || !matches!(
            info.image_type,
            vk::ImageType::TYPE_1D | vk::ImageType::TYPE_2D
        )
        || (info.image_type == vk::ImageType::TYPE_1D
            && (info.extent.height != 1
                || info.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)))
        || supported.is_empty()
        || info.tiling != vk::ImageTiling::OPTIMAL
        || info.samples != vk::SampleCountFlags::TYPE_1
        || info.mip_levels == 0
        || (info.mip_levels > 1
            && info
                .usage
                .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT))
        || info.array_layers == 0
        || (info.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)
            && (info.array_layers < 6 || info.extent.width != info.extent.height))
        || info.extent.depth != 1
        || info.extent.width == 0
        || info.extent.height == 0
        || info.extent.width > MAX_IMAGE_DIMENSION
        || info.extent.height > MAX_IMAGE_DIMENSION
        || info.usage.is_empty()
        || !supported.contains(info.usage)
        || !valid_image_usage(info.usage)
        || info.sharing_mode != vk::SharingMode::EXCLUSIVE
        || info.initial_layout != vk::ImageLayout::UNDEFINED
    {
        return UNSUPPORTED;
    }
    let dimension_1d = info.image_type == vk::ImageType::TYPE_1D;
    let extent = info.extent;
    let mip_levels = info.mip_levels;
    let array_layers = info.array_layers;
    let flags = info.flags;
    let format = info.format;
    let image_usage = info.usage;
    let mut usage = ir::TextureUsage::empty();
    if info.usage.contains(vk::ImageUsageFlags::STORAGE) {
        usage |= ir::TextureUsage::STORAGE;
    }
    if info
        .usage
        .intersects(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::INPUT_ATTACHMENT)
    {
        usage |= ir::TextureUsage::SAMPLED;
    }
    if info.usage.intersects(
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::ImageUsageFlags::INPUT_ATTACHMENT,
    ) {
        usage |= ir::TextureUsage::RENDER_ATTACHMENT;
    }
    if info.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
        usage |= ir::TextureUsage::COPY_SRC;
    }
    if info.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
        usage |= ir::TextureUsage::COPY_DST;
    }
    // Private GPU transfers preserve attachment views into nonzero mip levels.
    if info.mip_levels > 1 && info.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        usage |= ir::TextureUsage::COPY_SRC | ir::TextureUsage::COPY_DST;
    }
    match with_device(device, move |runtime| {
        if dimension_1d && !runtime.native_texture_1d {
            return Err(UNSUPPORTED);
        }
        let size = ir::Extent2D::new(extent.width, extent.height).map_err(|_| INVALID)?;
        // Some applications create a sampled image with STORAGE usage even
        // when this device exposes no storage-image shader support. The
        // resource can still be uploaded and sampled; an actual storage
        // binding remains subject to the backend's capability check.
        if image_usage.contains(vk::ImageUsageFlags::STORAGE)
            && !runtime.capabilities.supports_storage_images()
            && !(format == vk::Format::R8G8B8A8_UNORM
                && image_usage
                    .contains(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST))
        {
            return Err(UNSUPPORTED);
        }
        let allocation_format = if flags
            .contains(vk::ImageCreateFlags::EXTENDED_USAGE | vk::ImageCreateFlags::MUTABLE_FORMAT)
            && (image_usage.contains(vk::ImageUsageFlags::STORAGE)
                || !runtime.capabilities.supports_srgb_color_attachments())
        {
            linear_format(format)
        } else {
            format
        };
        let ir_format = texture_format(allocation_format).ok_or(UNSUPPORTED)?;
        // Cube storage has exactly six faces, and there are no cube arrays. Mesa's
        // Zink asks for 36 layers and only ever uses the first cube. Views and
        // transfers that name a later layer are refused when they are made.
        let stored_layers = if flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) {
            6
        } else {
            array_layers
        };
        // Narrow-to-RGBA transfer blits sample a swizzled view to synthesize
        // the missing color channels and alpha on the GPU.
        if image_usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
            && matches!(format, vk::Format::R8_UNORM | vk::Format::R8G8_UNORM)
        {
            usage |= ir::TextureUsage::SAMPLED;
        }
        // Transfer clears execute as GPU attachment clears. Reserve that
        // internal usage without changing the application's Vulkan usage.
        if image_usage.contains(vk::ImageUsageFlags::TRANSFER_DST)
            && mip_levels == 1
            && array_layers == 1
            && matches!(
                format,
                vk::Format::D32_SFLOAT
                    | vk::Format::R8G8B8A8_UNORM
                    | vk::Format::B8G8R8A8_UNORM
                    | vk::Format::R8_UNORM
                    | vk::Format::R8G8_UNORM
            )
        {
            usage |= ir::TextureUsage::RENDER_ATTACHMENT;
        }
        if matches!(
            format,
            vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
        ) && allocation_format == format
            && !runtime.capabilities.supports_srgb_color_attachments()
            && image_usage.intersects(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::INPUT_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
            )
        {
            return Err(UNSUPPORTED);
        }
        if (!runtime.capabilities.supports_srgb_texture_views()
            && matches!(
                format,
                vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
            ))
            || (!runtime.capabilities.supports_typed_texture_views()
                && format == vk::Format::D32_SFLOAT
                && image_usage.contains(vk::ImageUsageFlags::SAMPLED))
        {
            return Err(UNSUPPORTED);
        }
        if extent.width > runtime.capabilities.limits().max_image_dimension_2d
            || extent.height > runtime.capabilities.limits().max_image_dimension_2d
            || mip_levels > runtime.capabilities.limits().max_image_mip_levels
            || array_layers > runtime.capabilities.limits().max_image_array_layers
        {
            return Err(UNSUPPORTED);
        }
        if format == vk::Format::D32_SFLOAT
            && image_usage
                .intersects(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            && !runtime.capabilities.supports_depth_transfers()
        {
            return Err(UNSUPPORTED);
        }
        if matches!(
            format,
            vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32B32A32_SFLOAT
        ) && !runtime.capabilities.supports_float_color()
        {
            return Err(UNSUPPORTED);
        }
        let desc = ir::TextureDesc::new(ir_format, size, usage)
            .map_err(|_| INVALID)?
            .with_mip_level_count(mip_levels)
            .map_err(|_| UNSUPPORTED)?
            .with_array_layer_count(stored_layers)
            .map_err(|_| UNSUPPORTED)?
            .with_cube_compatible(flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE))
            .map_err(|_| UNSUPPORTED)?
            .with_dimension_1d(dimension_1d)
            .map_err(|_| UNSUPPORTED)?;
        let id = runtime.define_texture(desc).inspect_err(|error| {
            eprintln!(
                "[SGFX Vulkan] image resource definition failed: {error:?} live_images={}",
                runtime.resources.images.len()
            )
        })?;
        let handle = vk::Image::from_raw(next_id());
        if let Some(formats) = view_formats {
            runtime.resources.image_view_formats.insert(handle, formats);
        }
        runtime.resources.images.insert(
            handle,
            Image {
                id,
                format,
                extent,
                mip_levels,
                array_layers,
                flags,
                usage: image_usage,
                bound: None,
                swapchain: None,
                #[cfg(target_os = "scarlet")]
                shared: None,
            },
        );
        Ok(handle)
    }) {
        Ok(handle) => {
            *output = handle;
            vk::Result::SUCCESS
        }
        Err(error) => {
            if std::env::var_os("SGFX_VULKAN_TRACE").is_some() {
                eprintln!(
                    "[SGFX Vulkan] image creation failed: format={format:?} extent={extent:?} result={error:?}"
                );
            }
            error
        }
    }
}

unsafe extern "system" fn destroy_image(
    device: vk::Device,
    image: vk::Image,
    _: *const vk::AllocationCallbacks<'_>,
) {
    if image != vk::Image::null() {
        let _ = with_device_owned(device, move |runtime| runtime.retire_image(image));
    }
}

pub(crate) unsafe extern "system" fn get_image_memory_requirements(
    device: vk::Device,
    image: vk::Image,
    output: *mut vk::MemoryRequirements,
) {
    if output.is_null() {
        return;
    }
    *output = vk::MemoryRequirements::default();
    if let Ok(requirements) = with_device(device, move |runtime| {
        let image = runtime.resources.images.get(&image).ok_or(INVALID)?;
        Ok(vk::MemoryRequirements {
            size: image.byte_size(),
            alignment: 4,
            memory_type_bits: 1,
        })
    }) {
        *output = requirements;
    }
}

pub(crate) unsafe extern "system" fn bind_image_memory(
    device: vk::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
) -> vk::Result {
    let result = status(with_device(device, move |runtime| {
        if !crate::memory_allocation::permits(
            &runtime.resources,
            memory,
            crate::memory_allocation::DedicatedTarget::Image(image),
            offset,
        ) {
            return Err(INVALID);
        }
        let size = runtime
            .resources
            .images
            .get(&image)
            .ok_or(INVALID)?
            .byte_size();
        if !offset.is_multiple_of(4)
            || !crate::resources::memory_available(&runtime.resources, memory, offset, size)
        {
            return Err(INVALID);
        }
        let image = runtime.resources.images.get_mut(&image).ok_or(INVALID)?;
        if image.bound.is_some() || image.swapchain.is_some() {
            return Err(INVALID);
        }
        image.bound = Some((memory, offset));
        Ok(())
    }));
    if result != vk::Result::SUCCESS && std::env::var_os("SGFX_VULKAN_TRACE").is_some() {
        eprintln!(
            "[SGFX Vulkan] image memory binding failed: image={image:?} memory={memory:?} offset={offset} result={result:?}"
        );
    }
    result
}

unsafe extern "system" fn create_image_view(
    device: vk::Device,
    info: *const vk::ImageViewCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    output: *mut vk::ImageView,
) -> vk::Result {
    if info.is_null() || output.is_null() {
        return INVALID;
    }
    *output = vk::ImageView::null();
    let info = &*info;
    let range = info.subresource_range;
    let view_usage = if info.p_next.is_null() {
        None
    } else {
        let usage = &*info.p_next.cast::<vk::ImageViewUsageCreateInfo<'_>>();
        if usage.s_type != vk::StructureType::IMAGE_VIEW_USAGE_CREATE_INFO
            || !usage.p_next.is_null()
            || usage.usage.is_empty()
        {
            return UNSUPPORTED;
        }
        Some(usage.usage)
    };
    if !allocator.is_null()
        || !info.flags.is_empty()
        || info.s_type != vk::StructureType::IMAGE_VIEW_CREATE_INFO
        || !matches!(
            info.view_type,
            vk::ImageViewType::TYPE_1D
                | vk::ImageViewType::TYPE_1D_ARRAY
                | vk::ImageViewType::TYPE_2D
                | vk::ImageViewType::TYPE_2D_ARRAY
                | vk::ImageViewType::CUBE
        )
        || image_usage(info.format).is_empty()
        || range.aspect_mask != image_aspect(info.format)
        || range.level_count == 0
    {
        return UNSUPPORTED;
    }
    let mut components = [0, 1, 2, 3];
    for (slot, value) in [
        info.components.r,
        info.components.g,
        info.components.b,
        info.components.a,
    ]
    .into_iter()
    .enumerate()
    {
        components[slot] = match value {
            vk::ComponentSwizzle::IDENTITY => slot as u8,
            vk::ComponentSwizzle::R => 0,
            vk::ComponentSwizzle::G => 1,
            vk::ComponentSwizzle::B => 2,
            vk::ComponentSwizzle::A => 3,
            vk::ComponentSwizzle::ZERO => 4,
            vk::ComponentSwizzle::ONE => 5,
            _ => return UNSUPPORTED,
        };
    }
    let image = info.image;
    let view_type = info.view_type;
    let format = info.format;
    match with_device(device, move |runtime| {
        let data = runtime.resources.images.get(&image).ok_or(INVALID)?;
        if runtime
            .resources
            .image_view_formats
            .get(&image)
            .is_some_and(|formats| !formats.is_empty() && !formats.contains(&format))
        {
            return Err(INVALID);
        }
        if !data.usable()
            || view_usage
                .is_some_and(|u| !data.usage.contains(u) || !image_usage(format).contains(u))
            || (data.format != format && !data.flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT))
        {
            return Err(INVALID);
        }
        if view_type == vk::ImageViewType::CUBE
            && !data.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)
        {
            return Err(UNSUPPORTED);
        }
        let desc = runtime
            .table
            .texture(runtime.table.texture_ref(data.id).map_err(|_| INVALID)?)
            .map_err(|_| INVALID)?;
        let levels = if range.level_count == vk::REMAINING_MIP_LEVELS {
            data.mip_levels
                .checked_sub(range.base_mip_level)
                .ok_or(INVALID)?
        } else {
            range.level_count
        };
        let layers = if range.layer_count == vk::REMAINING_ARRAY_LAYERS {
            data.array_layers
                .checked_sub(range.base_array_layer)
                .ok_or(INVALID)?
        } else {
            range.layer_count
        };
        if !runtime.capabilities.supports_srgb_texture_views()
            && matches!(
                format,
                vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
            )
        {
            return Err(UNSUPPORTED);
        }
        if !runtime.capabilities.supports_typed_texture_views()
            && (view_type != vk::ImageViewType::TYPE_2D
                || data.format != format
                || range.base_mip_level != 0
                || levels != data.mip_levels
                || range.base_array_layer != 0
                || layers != 1
                || components != [0, 1, 2, 3])
        {
            return Err(UNSUPPORTED);
        }
        let view = ir::TextureViewDesc::new(
            desc,
            texture_format(format).ok_or(UNSUPPORTED)?,
            match view_type {
                vk::ImageViewType::TYPE_1D => ir::TextureViewDimension::D1,
                vk::ImageViewType::TYPE_1D_ARRAY => ir::TextureViewDimension::D1Array,
                vk::ImageViewType::TYPE_2D_ARRAY => ir::TextureViewDimension::D2Array,
                vk::ImageViewType::CUBE => ir::TextureViewDimension::Cube,
                _ => ir::TextureViewDimension::D2,
            },
            range.base_mip_level,
            levels,
            range.base_array_layer,
            layers,
        )
        .map_err(|_| UNSUPPORTED)?;
        let handle = vk::ImageView::from_raw(next_id());
        runtime.resources.views.insert(
            handle,
            ImageView {
                image,
                desc: view,
                components,
            },
        );
        Ok(handle)
    }) {
        Ok(handle) => {
            *output = handle;
            vk::Result::SUCCESS
        }
        Err(error) => error,
    }
}

unsafe extern "system" fn destroy_image_view(
    device: vk::Device,
    view: vk::ImageView,
    _: *const vk::AllocationCallbacks<'_>,
) {
    if view != vk::ImageView::null() {
        let _ = with_device_owned(device, move |runtime| {
            runtime.resources.views.remove(&view);
            Ok(())
        });
    }
}

pub(crate) fn insert_render_pass(
    runtime: &mut crate::runtime::Runtime,
    pass: RenderPass,
) -> Result<vk::RenderPass, vk::Result> {
    if pass
        .subpasses
        .iter()
        .any(|s| s.colors.len() > runtime.capabilities.limits().max_color_attachments as usize)
        || (pass
            .subpasses
            .iter()
            .any(|s| !s.inputs.is_empty() || s.read_only_depth)
            && !runtime.capabilities.supports_typed_texture_views())
    {
        return Err(UNSUPPORTED);
    }
    let handle = vk::RenderPass::from_raw(next_id());
    runtime.resources.render_passes.insert(handle, pass);
    Ok(handle)
}

unsafe extern "system" fn create_render_pass(
    device: vk::Device,
    info: *const vk::RenderPassCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    output: *mut vk::RenderPass,
) -> vk::Result {
    if info.is_null() || output.is_null() {
        return INVALID;
    }
    *output = vk::RenderPass::null();
    if !allocator.is_null() {
        return UNSUPPORTED;
    }
    let pass = match crate::render_pass::parse(&*info) {
        Ok(pass) => pass,
        Err(error) => return error,
    };
    match with_device(device, move |runtime| insert_render_pass(runtime, pass)) {
        Ok(handle) => {
            *output = handle;
            vk::Result::SUCCESS
        }
        Err(error) => error,
    }
}

unsafe extern "system" fn destroy_render_pass(
    device: vk::Device,
    pass: vk::RenderPass,
    _: *const vk::AllocationCallbacks<'_>,
) {
    if pass != vk::RenderPass::null() {
        let _ = with_device(device, move |runtime| {
            runtime.resources.render_passes.remove(&pass);
            Ok(())
        });
    }
}

unsafe extern "system" fn create_framebuffer(
    device: vk::Device,
    info: *const vk::FramebufferCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    output: *mut vk::Framebuffer,
) -> vk::Result {
    if info.is_null() || output.is_null() {
        return INVALID;
    }
    *output = vk::Framebuffer::null();
    let info = &*info;
    let imageless = info.flags == vk::FramebufferCreateFlags::IMAGELESS;
    let descriptions = if imageless {
        let Some(a) = info
            .p_next
            .cast::<vk::FramebufferAttachmentsCreateInfo<'_>>()
            .as_ref()
        else {
            return INVALID;
        };
        if a.s_type != vk::StructureType::FRAMEBUFFER_ATTACHMENTS_CREATE_INFO
            || !a.p_next.is_null()
            || a.attachment_image_info_count != info.attachment_count
        {
            return UNSUPPORTED;
        }
        let infos =
            match crate::api::slice(a.p_attachment_image_infos, a.attachment_image_info_count) {
                Ok(v) => v,
                Err(e) => return e,
            };
        let mut descriptions = Vec::new();
        for a in infos {
            if a.s_type != vk::StructureType::FRAMEBUFFER_ATTACHMENT_IMAGE_INFO
                || !a.p_next.is_null()
                || a.width < info.width
                || a.height < info.height
                || a.layer_count != 1
                || a.view_format_count == 0
            {
                return UNSUPPORTED;
            }
            let formats = match crate::api::slice(a.p_view_formats, a.view_format_count) {
                Ok(v) => v.to_vec(),
                Err(e) => return e,
            };
            descriptions.push(AttachmentInfo {
                flags: a.flags,
                usage: a.usage,
                width: a.width,
                height: a.height,
                layers: a.layer_count,
                formats,
            });
        }
        Some(descriptions)
    } else {
        if !info.p_next.is_null() {
            return UNSUPPORTED;
        }
        None
    };
    if !allocator.is_null()
        || !(info.flags.is_empty() || imageless)
        || info.s_type != vk::StructureType::FRAMEBUFFER_CREATE_INFO
        || !(1..=8).contains(&info.attachment_count)
        || (!imageless && info.p_attachments.is_null())
        || info.layers != 1
        || info.width == 0
        || info.height == 0
    {
        return UNSUPPORTED;
    }
    let views = if imageless {
        vec![]
    } else {
        std::slice::from_raw_parts(info.p_attachments, info.attachment_count as usize).to_vec()
    };
    let render_pass = info.render_pass;
    let (width, height) = (info.width, info.height);
    match with_device(device, move |runtime| {
        let pass = runtime
            .resources
            .render_passes
            .get(&render_pass)
            .ok_or(INVALID)?;
        if let Some(descriptions) = &descriptions {
            if descriptions.len() != pass.attachments.len()
                || descriptions
                    .iter()
                    .zip(&pass.attachments)
                    .any(|(d, a)| !d.formats.contains(&a.format))
            {
                return Err(INVALID);
            }
        } else if views.len() != pass.attachments.len() {
            return Err(INVALID);
        }
        for (index, view) in views.iter().enumerate() {
            let view = runtime.resources.views.get(view).ok_or(INVALID)?;
            let image = runtime.resources.images.get(&view.image).ok_or(INVALID)?;
            if image.format != pass.attachments[index].format || !image.usable() {
                return Err(INVALID);
            }
            if view.components != [0, 1, 2, 3]
                || image.array_layers != 1
                || !matches!(
                    view.desc.dimension(),
                    ir::TextureViewDimension::D1 | ir::TextureViewDimension::D2
                )
                || view.desc.base_mip_level() != 0
                || view.desc.mip_level_count() != 1
                || view.desc.base_array_layer() != 0
                || view.desc.array_layer_count() != 1
                || Some(view.desc.format()) != texture_format(image.format)
            {
                return Err(UNSUPPORTED);
            }
        }
        for (index, view) in views.iter().enumerate() {
            let view = runtime.resources.views.get(view).ok_or(INVALID)?;
            let image = runtime.resources.images.get(&view.image).ok_or(INVALID)?;
            let color = pass.subpasses.iter().any(|s| s.colors.contains(&index));
            let depth = pass.subpasses.iter().any(|s| s.depth == Some(index));
            let input = pass
                .subpasses
                .iter()
                .any(|s| s.inputs.contains(&Some(index)));
            let mut required = vk::ImageUsageFlags::empty();
            if color {
                required |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
            }
            if depth {
                required |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
            }
            if input {
                required |= vk::ImageUsageFlags::INPUT_ATTACHMENT;
            }
            if image.extent.width != width
                || image.extent.height != height
                || !image.usage.contains(required)
            {
                return Err(UNSUPPORTED);
            }
        }
        let render_pass = pass.clone();
        let handle = vk::Framebuffer::from_raw(next_id());
        runtime.resources.framebuffers.insert(
            handle,
            Framebuffer {
                imageless: descriptions,
                attachments: views,
                render_pass,
                width,
                height,
            },
        );
        Ok(handle)
    }) {
        Ok(handle) => {
            *output = handle;
            vk::Result::SUCCESS
        }
        Err(error) => error,
    }
}

unsafe extern "system" fn destroy_framebuffer(
    device: vk::Device,
    framebuffer: vk::Framebuffer,
    _: *const vk::AllocationCallbacks<'_>,
) {
    if framebuffer != vk::Framebuffer::null() {
        let _ = with_device(device, move |runtime| {
            runtime.resources.framebuffers.remove(&framebuffer);
            Ok(())
        });
    }
}

/// Copies shader names and handles before crossing the device worker boundary.
unsafe fn shader_stages(
    info: &vk::GraphicsPipelineCreateInfo<'_>,
) -> Result<[(vk::ShaderModule, String, crate::resources::Specialization); 2], vk::Result> {
    if !(1..=2).contains(&info.stage_count) || info.p_stages.is_null() {
        return Err(UNSUPPORTED);
    }
    let mut vertex = None;
    let mut fragment = None;
    for index in 0..info.stage_count as usize {
        let stage = &*info.p_stages.add(index);
        if stage.s_type != vk::StructureType::PIPELINE_SHADER_STAGE_CREATE_INFO
            || !stage.p_next.is_null()
            || !stage.flags.is_empty()
            || stage.p_name.is_null()
        {
            return Err(UNSUPPORTED);
        }
        let name = CStr::from_ptr(stage.p_name)
            .to_str()
            .map_err(|_| INVALID)?
            .to_owned();
        let slot = if stage.stage == vk::ShaderStageFlags::VERTEX {
            &mut vertex
        } else if stage.stage == vk::ShaderStageFlags::FRAGMENT {
            &mut fragment
        } else {
            return Err(UNSUPPORTED);
        };
        if slot
            .replace((
                stage.module,
                name,
                crate::resources::specialization(stage.p_specialization_info)?,
            ))
            .is_some()
        {
            return Err(INVALID);
        }
    }
    if fragment.is_none()
        && info
            .p_color_blend_state
            .as_ref()
            .is_none_or(|s| s.attachment_count != 0)
    {
        return Err(UNSUPPORTED);
    }
    Ok([
        vertex.ok_or(INVALID)?,
        fragment.unwrap_or((vk::ShaderModule::null(), "main".into(), Vec::new())),
    ])
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GraphicsDynamicState {
    pub viewport: Option<vk::Viewport>,
    pub scissor: Option<vk::Rect2D>,
    /// The bias comes from vkCmdSetDepthBias instead of the pipeline.
    pub depth_bias: bool,
    /// Constant from the pipeline, or `None` when vkCmdSetBlendConstants sets it.
    pub blend_constant: Option<[f32; 4]>,
}

struct GraphicsState {
    dynamic: GraphicsDynamicState,
    logic_op: Option<ir::LogicOp>,
    primitive_restart: bool,
    colors: Vec<(ir::BlendState, ir::ColorWriteMask)>,
    extent: vk::Extent2D,
    vertex: Vec<ir::VertexBufferLayout>,
    depth: Option<ir::DepthState>,
    raster: ir::RasterState,
    topology: ir::PrimitiveTopology,
}

pub(crate) fn compare(op: vk::CompareOp) -> Result<ir::CompareFunction, vk::Result> {
    Ok(match op {
        vk::CompareOp::NEVER => ir::CompareFunction::Never,
        vk::CompareOp::LESS => ir::CompareFunction::Less,
        vk::CompareOp::EQUAL => ir::CompareFunction::Equal,
        vk::CompareOp::LESS_OR_EQUAL => ir::CompareFunction::LessEqual,
        vk::CompareOp::GREATER => ir::CompareFunction::Greater,
        vk::CompareOp::NOT_EQUAL => ir::CompareFunction::NotEqual,
        vk::CompareOp::GREATER_OR_EQUAL => ir::CompareFunction::GreaterEqual,
        vk::CompareOp::ALWAYS => ir::CompareFunction::Always,
        _ => return Err(UNSUPPORTED),
    })
}

unsafe fn vertex_layout(
    vertex: &vk::PipelineVertexInputStateCreateInfo<'_>,
) -> Result<Vec<ir::VertexBufferLayout>, vk::Result> {
    if vertex.vertex_binding_description_count == 0
        && vertex.vertex_attribute_description_count == 0
    {
        return Ok(Vec::new());
    }
    if vertex.vertex_binding_description_count == 0
        || vertex.vertex_binding_description_count > ir::MAX_VERTEX_BUFFERS as u32
        || vertex.p_vertex_binding_descriptions.is_null()
        || vertex.vertex_attribute_description_count == 0
        || vertex.vertex_attribute_description_count > 16
        || vertex.p_vertex_attribute_descriptions.is_null()
    {
        return Err(UNSUPPORTED);
    }
    let mut divisors = std::collections::BTreeMap::new();
    if !vertex.p_next.is_null() {
        let d = &*vertex
            .p_next
            .cast::<vk::PipelineVertexInputDivisorStateCreateInfoEXT<'_>>();
        if d.s_type != vk::StructureType::PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT
            || !d.p_next.is_null()
            || d.vertex_binding_divisor_count > ir::MAX_VERTEX_BUFFERS as u32
            || (d.vertex_binding_divisor_count != 0 && d.p_vertex_binding_divisors.is_null())
        {
            return Err(UNSUPPORTED);
        }
        for entry in crate::api::slice(d.p_vertex_binding_divisors, d.vertex_binding_divisor_count)?
        {
            if entry.divisor == 0 || divisors.insert(entry.binding, entry.divisor).is_some() {
                return Err(UNSUPPORTED);
            }
        }
    }
    let mut buffers = std::collections::BTreeMap::new();
    for binding in std::slice::from_raw_parts(
        vertex.p_vertex_binding_descriptions,
        vertex.vertex_binding_description_count as usize,
    ) {
        if binding.binding >= ir::MAX_VERTEX_BUFFERS as u32
            || !matches!(
                binding.input_rate,
                vk::VertexInputRate::VERTEX | vk::VertexInputRate::INSTANCE
            )
            || binding.stride > 2048
            || buffers
                .insert(
                    binding.binding,
                    (binding.stride, binding.input_rate, Vec::new()),
                )
                .is_some()
        {
            return Err(UNSUPPORTED);
        }
    }
    if divisors.keys().any(|binding| {
        buffers
            .get(binding)
            .is_none_or(|(_, rate, _)| *rate != vk::VertexInputRate::INSTANCE)
    }) {
        return Err(UNSUPPORTED);
    }
    for attribute in std::slice::from_raw_parts(
        vertex.p_vertex_attribute_descriptions,
        vertex.vertex_attribute_description_count as usize,
    ) {
        if attribute.location >= 16 || attribute.offset > 2047 {
            return Err(UNSUPPORTED);
        }
        let format = match attribute.format {
            vk::Format::R32_SFLOAT => ir::VertexFormat::Float32,
            vk::Format::R32G32_SFLOAT => ir::VertexFormat::Float32x2,
            vk::Format::R32G32B32_SFLOAT => ir::VertexFormat::Float32x3,
            vk::Format::R32G32B32A32_SFLOAT => ir::VertexFormat::Float32x4,
            vk::Format::R8G8B8A8_UNORM | vk::Format::A8B8G8R8_UNORM_PACK32 => {
                ir::VertexFormat::Unorm8x4
            }
            vk::Format::R8G8B8A8_SNORM => ir::VertexFormat::Snorm8x4,
            vk::Format::R16G16_SINT => ir::VertexFormat::Sint16x2,
            vk::Format::R32G32_UINT => ir::VertexFormat::Uint32x2,
            vk::Format::R32G32B32_UINT => ir::VertexFormat::Uint32x3,
            vk::Format::R32G32B32A32_UINT => ir::VertexFormat::Uint32x4,
            vk::Format::R32G32_SINT => ir::VertexFormat::Sint32x2,
            vk::Format::R32G32B32_SINT => ir::VertexFormat::Sint32x3,
            vk::Format::R32G32B32A32_SINT => ir::VertexFormat::Sint32x4,
            vk::Format::R32_SINT => ir::VertexFormat::Sint32,
            vk::Format::R32_UINT => ir::VertexFormat::Uint32,
            vk::Format::R16G16_SFLOAT => ir::VertexFormat::Float16x2,
            vk::Format::R16G16_UINT => ir::VertexFormat::Uint16x2,
            vk::Format::R16G16B16A16_SFLOAT => ir::VertexFormat::Float16x4,
            vk::Format::R16G16B16A16_SINT => ir::VertexFormat::Sint16x4,
            vk::Format::A2B10G10R10_SNORM_PACK32 => ir::VertexFormat::Snorm10_10_10_2,
            _ => return Err(UNSUPPORTED),
        };

        let (_, _, attributes) = buffers.get_mut(&attribute.binding).ok_or(UNSUPPORTED)?;
        attributes.push(ir::VertexAttribute::new(
            attribute.location,
            format,
            attribute.offset,
        ));
    }
    buffers
        .into_iter()
        .enumerate()
        .map(|(index, (slot, (stride, rate, attributes)))| {
            if slot != index as u32 {
                return Err(UNSUPPORTED);
            }
            ir::VertexBufferLayout::new(stride, attributes)
                .map(|layout| {
                    layout
                        .with_step_mode(match rate {
                            vk::VertexInputRate::VERTEX => ir::VertexStepMode::Vertex,
                            vk::VertexInputRate::INSTANCE => ir::VertexStepMode::Instance,
                            _ => unreachable!("input rates are validated above"),
                        })
                        .with_instance_divisor(*divisors.get(&slot).unwrap_or(&1))
                        .expect("validated nonzero divisor")
                })
                .map_err(|_| UNSUPPORTED)
        })
        .collect()
}

// Vulkan's color factors use As/Ad for the alpha component. Normalize those
// aliases before passing independent RGB/alpha factors to SGFX backends.
fn logic_op(value: vk::LogicOp) -> Result<ir::LogicOp, vk::Result> {
    Ok(match value {
        vk::LogicOp::CLEAR => ir::LogicOp::Clear,
        vk::LogicOp::AND => ir::LogicOp::And,
        vk::LogicOp::AND_REVERSE => ir::LogicOp::AndReverse,
        vk::LogicOp::COPY => ir::LogicOp::Copy,
        vk::LogicOp::AND_INVERTED => ir::LogicOp::AndInverted,
        vk::LogicOp::NO_OP => ir::LogicOp::NoOp,
        vk::LogicOp::XOR => ir::LogicOp::Xor,
        vk::LogicOp::OR => ir::LogicOp::Or,
        vk::LogicOp::NOR => ir::LogicOp::Nor,
        vk::LogicOp::EQUIVALENT => ir::LogicOp::Equivalent,
        vk::LogicOp::INVERT => ir::LogicOp::Invert,
        vk::LogicOp::OR_REVERSE => ir::LogicOp::OrReverse,
        vk::LogicOp::COPY_INVERTED => ir::LogicOp::CopyInverted,
        vk::LogicOp::OR_INVERTED => ir::LogicOp::OrInverted,
        vk::LogicOp::NAND => ir::LogicOp::Nand,
        vk::LogicOp::SET => ir::LogicOp::Set,
        _ => return Err(UNSUPPORTED),
    })
}

fn blend_factor(value: vk::BlendFactor, alpha: bool) -> Result<ir::BlendFactor, vk::Result> {
    Ok(match value {
        vk::BlendFactor::ZERO => ir::BlendFactor::Zero,
        vk::BlendFactor::ONE => ir::BlendFactor::One,
        vk::BlendFactor::SRC_ALPHA => ir::BlendFactor::SourceAlpha,
        vk::BlendFactor::ONE_MINUS_SRC_ALPHA => ir::BlendFactor::OneMinusSourceAlpha,
        vk::BlendFactor::DST_ALPHA => ir::BlendFactor::DestinationAlpha,
        vk::BlendFactor::ONE_MINUS_DST_ALPHA => ir::BlendFactor::OneMinusDestinationAlpha,
        vk::BlendFactor::SRC_COLOR if alpha => ir::BlendFactor::SourceAlpha,
        vk::BlendFactor::ONE_MINUS_SRC_COLOR if alpha => ir::BlendFactor::OneMinusSourceAlpha,
        vk::BlendFactor::DST_COLOR if alpha => ir::BlendFactor::DestinationAlpha,
        vk::BlendFactor::ONE_MINUS_DST_COLOR if alpha => ir::BlendFactor::OneMinusDestinationAlpha,
        vk::BlendFactor::SRC_COLOR => ir::BlendFactor::SourceColor,
        vk::BlendFactor::ONE_MINUS_SRC_COLOR => ir::BlendFactor::OneMinusSourceColor,
        vk::BlendFactor::DST_COLOR => ir::BlendFactor::DestinationColor,
        vk::BlendFactor::ONE_MINUS_DST_COLOR => ir::BlendFactor::OneMinusDestinationColor,
        vk::BlendFactor::CONSTANT_ALPHA if !alpha => ir::BlendFactor::ConstantAlpha,
        vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA if !alpha => {
            ir::BlendFactor::OneMinusConstantAlpha
        }
        vk::BlendFactor::CONSTANT_COLOR | vk::BlendFactor::CONSTANT_ALPHA => {
            ir::BlendFactor::Constant
        }
        vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR | vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA => {
            ir::BlendFactor::OneMinusConstant
        }
        vk::BlendFactor::SRC_ALPHA_SATURATE if alpha => ir::BlendFactor::One,
        vk::BlendFactor::SRC_ALPHA_SATURATE => ir::BlendFactor::SourceAlphaSaturated,
        _ => return Err(UNSUPPORTED),
    })
}

unsafe fn graphics_state(
    info: &vk::GraphicsPipelineCreateInfo<'_>,
) -> Result<GraphicsState, vk::Result> {
    if (!info.p_next.is_null()
        && (*(info.p_next.cast::<vk::BaseInStructure<'_>>())).s_type
            != vk::StructureType::PIPELINE_RENDERING_CREATE_INFO)
        || !info.flags.is_empty()
        || info.s_type != vk::StructureType::GRAPHICS_PIPELINE_CREATE_INFO
        || !info.p_tessellation_state.is_null()
        || info.p_vertex_input_state.is_null()
        || info.p_input_assembly_state.is_null()
        || info.p_viewport_state.is_null()
        || info.p_rasterization_state.is_null()
        || info.p_multisample_state.is_null()
        || info.p_color_blend_state.is_null()
    {
        return Err(UNSUPPORTED);
    }
    let mut dynamic_viewport = false;
    let mut dynamic_scissor = false;
    let mut dynamic_depth_bias = false;
    let mut dynamic_blend_constants = false;
    let mut dynamic_line_width = false;
    if let Some(dynamic) = info.p_dynamic_state.as_ref() {
        if dynamic.s_type != vk::StructureType::PIPELINE_DYNAMIC_STATE_CREATE_INFO
            || !dynamic.p_next.is_null()
            || !dynamic.flags.is_empty()
            || dynamic.dynamic_state_count > 8
            || (dynamic.dynamic_state_count > 0 && dynamic.p_dynamic_states.is_null())
        {
            return Err(UNSUPPORTED);
        }
        for i in 0..dynamic.dynamic_state_count as usize {
            match *dynamic.p_dynamic_states.add(i) {
                vk::DynamicState::VIEWPORT if !dynamic_viewport => dynamic_viewport = true,
                vk::DynamicState::SCISSOR if !dynamic_scissor => dynamic_scissor = true,
                vk::DynamicState::DEPTH_BIAS => dynamic_depth_bias = true,
                vk::DynamicState::BLEND_CONSTANTS => dynamic_blend_constants = true,
                vk::DynamicState::LINE_WIDTH => dynamic_line_width = true,
                vk::DynamicState::STENCIL_REFERENCE
                | vk::DynamicState::STENCIL_COMPARE_MASK
                | vk::DynamicState::STENCIL_WRITE_MASK => (),
                _ => return Err(UNSUPPORTED),
            }
        }
    }
    let vertex = &*info.p_vertex_input_state;
    let assembly = &*info.p_input_assembly_state;
    let viewport = &*info.p_viewport_state;
    let raster = &*info.p_rasterization_state;
    let samples = &*info.p_multisample_state;
    let blend = &*info.p_color_blend_state;
    if vertex.s_type != vk::StructureType::PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO
        || assembly.s_type != vk::StructureType::PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO
        || viewport.s_type != vk::StructureType::PIPELINE_VIEWPORT_STATE_CREATE_INFO
        || raster.s_type != vk::StructureType::PIPELINE_RASTERIZATION_STATE_CREATE_INFO
        || samples.s_type != vk::StructureType::PIPELINE_MULTISAMPLE_STATE_CREATE_INFO
        || blend.s_type != vk::StructureType::PIPELINE_COLOR_BLEND_STATE_CREATE_INFO
        || !vertex.flags.is_empty()
        || !assembly.p_next.is_null()
        || !assembly.flags.is_empty()
        || !matches!(
            assembly.topology,
            vk::PrimitiveTopology::TRIANGLE_LIST
                | vk::PrimitiveTopology::TRIANGLE_STRIP
                | vk::PrimitiveTopology::TRIANGLE_FAN
                | vk::PrimitiveTopology::LINE_LIST
                | vk::PrimitiveTopology::LINE_STRIP
                | vk::PrimitiveTopology::POINT_LIST
        )
        || !viewport.p_next.is_null()
        || !viewport.flags.is_empty()
        || viewport.viewport_count != 1
        || viewport.scissor_count != 1
        || (!dynamic_viewport && viewport.p_viewports.is_null())
        || (!dynamic_scissor && viewport.p_scissors.is_null())
        || !raster.flags.is_empty()
        || raster.rasterizer_discard_enable != vk::FALSE
        || !matches!(
            raster.cull_mode,
            vk::CullModeFlags::NONE | vk::CullModeFlags::FRONT | vk::CullModeFlags::BACK
        )
        || (raster.depth_bias_enable == vk::TRUE
            && !dynamic_depth_bias
            && raster.depth_bias_clamp != 0.0)
        || (raster.line_width != 1.0 && !dynamic_line_width)
        || !matches!(
            raster.front_face,
            vk::FrontFace::CLOCKWISE | vk::FrontFace::COUNTER_CLOCKWISE
        )
        || !samples.p_next.is_null()
        || !samples.flags.is_empty()
        || samples.rasterization_samples != vk::SampleCountFlags::TYPE_1
        || samples.sample_shading_enable != vk::FALSE
        || samples.alpha_to_coverage_enable != vk::FALSE
        || samples.alpha_to_one_enable != vk::FALSE
        || (!samples.p_sample_mask.is_null() && *samples.p_sample_mask & 1 == 0)
        || !blend.p_next.is_null()
        || !blend.flags.is_empty()
        || blend.attachment_count > ir::MAX_COLOR_ATTACHMENTS as u32
        || (blend.attachment_count != 0 && blend.p_attachments.is_null())
    {
        return Err(UNSUPPORTED);
    }
    // Without this record depth clamping replaces clipping. With it, clipping is
    // chosen on its own, and clamping only shows once clipping is off.
    let mut depth_clamp = raster.depth_clamp_enable == vk::TRUE;
    let mut node = raster.p_next.cast::<vk::BaseInStructure<'_>>();
    while let Some(base) = node.as_ref() {
        if base.s_type != vk::StructureType::PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT
        {
            return Err(UNSUPPORTED);
        }
        depth_clamp = (*node.cast::<vk::PipelineRasterizationDepthClipStateCreateInfoEXT<'_>>())
            .depth_clip_enable
            == vk::FALSE;
        node = base.p_next;
    }
    if let Some(depth) = info.p_depth_stencil_state.as_ref()
        && (depth.s_type != vk::StructureType::PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO
            || !depth.p_next.is_null()
            || !depth.flags.is_empty()
            || !matches!(depth.depth_test_enable, vk::FALSE | vk::TRUE)
            || !matches!(depth.depth_write_enable, vk::FALSE | vk::TRUE)
            || depth.depth_bounds_test_enable != vk::FALSE
            || depth.stencil_test_enable != vk::FALSE)
    {
        return Err(UNSUPPORTED);
    }
    let depth = info
        .p_depth_stencil_state
        .as_ref()
        .map(|depth| {
            let enabled = depth.depth_test_enable == vk::TRUE;
            // Vulkan disables depth writes together with depth testing, irrespective
            // of depthWriteEnable; SGFX's explicit Always state preserves that rule.
            Ok(ir::DepthState::new(
                ir::TextureFormat::Depth32Float,
                if enabled {
                    compare(depth.depth_compare_op)?
                } else {
                    ir::CompareFunction::Always
                },
                enabled && depth.depth_write_enable == vk::TRUE,
            ))
        })
        .transpose()?;
    let view = if dynamic_viewport {
        None
    } else {
        Some(*viewport.p_viewports)
    };
    let scissor = if dynamic_scissor {
        None
    } else {
        Some(*viewport.p_scissors)
    };
    if let Some(view) = view {
        ir::Viewport::new(
            view.x,
            view.y,
            view.width,
            view.height,
            view.min_depth,
            view.max_depth,
        )
        .map_err(|_| UNSUPPORTED)?;
        if view.width > MAX_IMAGE_DIMENSION as f32 || view.height > MAX_IMAGE_DIMENSION as f32 {
            return Err(UNSUPPORTED);
        }
    }
    if scissor.is_some_and(|s| s.offset.x < 0 || s.offset.y < 0) {
        return Err(UNSUPPORTED);
    }
    let op = |v| {
        Ok(match v {
            vk::BlendOp::ADD => ir::BlendOp::Add,
            vk::BlendOp::SUBTRACT => ir::BlendOp::Subtract,
            vk::BlendOp::REVERSE_SUBTRACT => ir::BlendOp::ReverseSubtract,
            vk::BlendOp::MIN => ir::BlendOp::Min,
            vk::BlendOp::MAX => ir::BlendOp::Max,
            _ => return Err(UNSUPPORTED),
        })
    };
    let mut colors = Vec::new();
    for color in crate::api::slice(blend.p_attachments, blend.attachment_count)? {
        if !matches!(color.blend_enable, vk::FALSE | vk::TRUE)
            || !vk::ColorComponentFlags::RGBA.contains(color.color_write_mask)
        {
            return Err(UNSUPPORTED);
        }
        let blending = if color.blend_enable == vk::FALSE {
            ir::BlendState::REPLACE
        } else {
            ir::BlendState::new(
                ir::BlendComponent::new(
                    blend_factor(color.src_color_blend_factor, false)?,
                    blend_factor(color.dst_color_blend_factor, false)?,
                    op(color.color_blend_op)?,
                ),
                ir::BlendComponent::new(
                    blend_factor(color.src_alpha_blend_factor, true)?,
                    blend_factor(color.dst_alpha_blend_factor, true)?,
                    op(color.alpha_blend_op)?,
                ),
            )
        };
        colors.push((
            blending,
            ir::ColorWriteMask::from_bits(color.color_write_mask.as_raw() as u8)
                .map_err(|_| UNSUPPORTED)?,
        ));
    }
    let front = if raster.front_face == vk::FrontFace::CLOCKWISE {
        ir::FrontFace::Clockwise
    } else {
        ir::FrontFace::CounterClockwise
    };
    let cull = match raster.cull_mode {
        vk::CullModeFlags::FRONT => ir::CullMode::Front,
        vk::CullModeFlags::BACK => ir::CullMode::Back,
        _ => ir::CullMode::None,
    };
    Ok(GraphicsState {
        extent: scissor.map(|s| s.extent).unwrap_or_default(),
        dynamic: GraphicsDynamicState {
            viewport: view,
            scissor,
            depth_bias: dynamic_depth_bias && raster.depth_bias_enable == vk::TRUE,
            blend_constant: (!dynamic_blend_constants).then_some(blend.blend_constants),
        },
        logic_op: if blend.logic_op_enable == vk::TRUE {
            Some(logic_op(blend.logic_op)?)
        } else {
            None
        },
        primitive_restart: assembly.primitive_restart_enable == vk::TRUE,
        colors,
        vertex: vertex_layout(vertex)?,
        depth,
        raster: ir::RasterState::new(cull, front)
            .with_depth_clamp(depth_clamp)
            .with_polygon_mode(match raster.polygon_mode {
                vk::PolygonMode::FILL => ir::PolygonMode::Fill,
                vk::PolygonMode::LINE => ir::PolygonMode::Line,
                vk::PolygonMode::POINT => ir::PolygonMode::Point,
                _ => return Err(UNSUPPORTED),
            })
            .with_depth_bias(
                if raster.depth_bias_enable == vk::TRUE && !dynamic_depth_bias {
                    raster.depth_bias_constant_factor
                } else {
                    0.0
                },
                if raster.depth_bias_enable == vk::TRUE && !dynamic_depth_bias {
                    raster.depth_bias_slope_factor
                } else {
                    0.0
                },
            )
            .map_err(|_| UNSUPPORTED)?,
        topology: match assembly.topology {
            vk::PrimitiveTopology::TRIANGLE_STRIP => ir::PrimitiveTopology::TriangleStrip,
            vk::PrimitiveTopology::TRIANGLE_FAN => ir::PrimitiveTopology::TriangleFan,
            vk::PrimitiveTopology::TRIANGLE_LIST => ir::PrimitiveTopology::TriangleList,
            vk::PrimitiveTopology::LINE_LIST => ir::PrimitiveTopology::LineList,
            vk::PrimitiveTopology::LINE_STRIP => ir::PrimitiveTopology::LineStrip,
            vk::PrimitiveTopology::POINT_LIST => ir::PrimitiveTopology::PointList,
            _ => return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT),
        },
    })
}

unsafe extern "system" fn create_graphics_pipelines(
    device: vk::Device,
    cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    output: *mut vk::Pipeline,
) -> vk::Result {
    if infos.is_null() || output.is_null() || count == 0 {
        return INVALID;
    }
    for index in 0..count as usize {
        *output.add(index) = vk::Pipeline::null();
    }
    if !allocator.is_null() {
        return UNSUPPORTED;
    }
    // Each successful element remains usable if a later descriptor is rejected,
    // as required for Vulkan's partial-success pipeline creation contract.
    let mut first_error = None;
    for index in 0..count as usize {
        let info = &*infos.add(index);
        let parsed = graphics_state(info)
            .and_then(|extent| shader_stages(info).map(|stages| (extent, stages)));
        let (
            state,
            [
                (vertex_module, vertex_name, vertex_values),
                (fragment_module, fragment_name, fragment_values),
            ],
        ) = match parsed {
            Ok(parsed) => parsed,
            Err(error) => {
                {
                    eprintln!(
                        "[SGFX Vulkan] graphics parse: flags={:?} pnext={:?} raster={:?} depth={:?} vertex={:?}",
                        info.flags,
                        info.p_next,
                        info.p_rasterization_state.as_ref(),
                        info.p_depth_stencil_state.as_ref(),
                        info.p_vertex_input_state.as_ref()
                    );
                    if let Some(d) = info.p_dynamic_state.as_ref() {
                        eprintln!(
                            "[SGFX Vulkan] dynamic states: {:?}",
                            crate::api::slice(d.p_dynamic_states, d.dynamic_state_count)
                        );
                    }
                    eprintln!(
                        "[SGFX Vulkan] graphics parse states: assembly={:?} viewport={:?} samples={:?} blend={:?} stages={:?}",
                        info.p_input_assembly_state.as_ref(),
                        info.p_viewport_state.as_ref(),
                        info.p_multisample_state.as_ref(),
                        info.p_color_blend_state.as_ref(),
                        crate::api::slice(info.p_stages, info.stage_count)
                    );
                    if let Some(blend) = info.p_color_blend_state.as_ref() {
                        eprintln!(
                            "[SGFX Vulkan] graphics blend attachments: {:?}",
                            crate::api::slice(blend.p_attachments, blend.attachment_count)
                        );
                    }
                    if let Some(vertex) = info.p_vertex_input_state.as_ref() {
                        eprintln!(
                            "[SGFX Vulkan] graphics vertex layout: bindings={:?} attributes={:?}",
                            crate::api::slice(
                                vertex.p_vertex_binding_descriptions,
                                vertex.vertex_binding_description_count
                            ),
                            crate::api::slice(
                                vertex.p_vertex_attribute_descriptions,
                                vertex.vertex_attribute_description_count
                            )
                        );
                    }
                }
                first_error.get_or_insert(error);
                continue;
            }
        };
        let layout = info.layout;
        let dynamic_pass = match crate::api::dynamic_rendering::pipeline(info) {
            Ok(pass) => pass,
            Err(e) => {
                first_error.get_or_insert(e);
                continue;
            }
        };
        if dynamic_pass.is_some() && !crate::api::dynamic_rendering::enabled(device) {
            first_error.get_or_insert(UNSUPPORTED);
            continue;
        }
        let render_pass = info.render_pass;
        let subpass_index = info.subpass as usize;
        // Shader-module normalization already compensates for Vulkan's positive
        // viewport height. Framebuffer winding therefore maps without reversal.
        match with_device(device, move |runtime| {
            let checkpoints = crate::resources::shader_checkpoints(
                &runtime.resources,
                &[vertex_module, fragment_module],
            );
            let result = (|| {
                crate::api::bootstrap::validate_cache(&runtime.resources, cache)?;
                let pass = match &dynamic_pass {
                    Some(pass) => pass.clone(),
                    None => runtime
                        .resources
                        .render_passes
                        .get(&render_pass)
                        .ok_or(INVALID)?
                        .clone(),
                };
                let subpass = pass.subpasses.get(subpass_index).ok_or(INVALID)?;
                if subpass.colors.len() != state.colors.len() {
                    return Err(INVALID);
                }
                let mut targets = subpass
                    .colors
                    .iter()
                    .zip(&state.colors)
                    .map(|(&i, &(blend, mask))| {
                        ir::ColorTargetState::new(
                            texture_format(pass.attachments[i].format).ok_or(UNSUPPORTED)?,
                            blend,
                            mask,
                        )
                        .map_err(|_| INVALID)
                    })
                    .collect::<Result<Vec<_>, vk::Result>>()?;
                if targets.is_empty() {
                    if subpass.depth.is_none() {
                        return Err(UNSUPPORTED);
                    }
                    targets.push(
                        ir::ColorTargetState::new(
                            ir::TextureFormat::Bgra8Unorm,
                            ir::BlendState::REPLACE,
                            ir::ColorWriteMask::from_bits(0).map_err(|_| INVALID)?,
                        )
                        .map_err(|_| INVALID)?,
                    );
                }
                let capabilities = &runtime.capabilities;
                let constant_alpha = targets.iter().any(|target| target.blend().uses_constant());
                let records = state
                    .vertex
                    .iter()
                    .any(|layout| layout.stride() == 0 || !layout.attributes_within_stride());
                if (state.raster.depth_clamp() && !capabilities.supports_depth_clamp())
                    || ((state.logic_op.is_some()
                        || state.raster.polygon_mode() != ir::PolygonMode::Fill)
                        && !capabilities.supports_logic_ops())
                    || ((state.primitive_restart || constant_alpha || records)
                        && !capabilities.supports_extended_draw_state())
                {
                    return Err(UNSUPPORTED);
                }
                let target_format = targets[0].format();
                let input_depths = pass.input_depths(subpass_index);
                if state.vertex.iter().any(|v| v.instance_divisor() != 1)
                    && !runtime.capabilities.supports_vertex_divisors()
                {
                    return Err(UNSUPPORTED);
                }
                let binding_maps = runtime
                    .resources
                    .pipeline_binding_maps
                    .get(&layout)
                    .ok_or(INVALID)?
                    .clone();
                let layout = runtime
                    .resources
                    .pipeline_layouts
                    .get(&layout)
                    .ok_or(INVALID)?
                    .clone();
                let vertex_id = runtime
                    .resources
                    .shaders
                    .get_mut(&vertex_module)
                    .ok_or(INVALID)?
                    .variant_for_layout(&runtime.table, &vertex_values, &[], &binding_maps)
                    .inspect_err(|error| {
                        eprintln!("[SGFX Vulkan] vertex specialization: {error:?}");
                    })?;
                let (fragment_id, input_bindings) = if fragment_module == vk::ShaderModule::null() {
                    let id = if let Some(id) = runtime.resources.depth_only_fragment {
                        id
                    } else {
                        // Legal no-output fragment stage for the portable pass's
                        // discarded color target; Vulkan omitted this stage.
                        let desc = ir::ShaderModuleDesc::spirv(vec![
                            0x07230203,
                            0x00010000,
                            0,
                            5,
                            0,
                            (2 << 16) | 17,
                            1,
                            (3 << 16) | 14,
                            0,
                            1,
                            (5 << 16) | 15,
                            4,
                            3,
                            0x6e69616d,
                            0,
                            (3 << 16) | 16,
                            3,
                            7,
                            (2 << 16) | 19,
                            1,
                            (3 << 16) | 33,
                            2,
                            1,
                            (5 << 16) | 54,
                            1,
                            3,
                            0,
                            2,
                            (2 << 16) | 248,
                            4,
                            (1 << 16) | 253,
                            (1 << 16) | 56,
                        ])
                        .map_err(crate::resources::failure)?;
                        let id = runtime
                            .table
                            .define_shader_module(desc)
                            .map_err(crate::resources::failure)?
                            .id();
                        runtime.resources.depth_only_fragment = Some(id);
                        id
                    };
                    (id, Vec::new())
                } else {
                    let input_bindings = runtime
                        .resources
                        .shaders
                        .get(&fragment_module)
                        .ok_or(INVALID)?
                        .input_bindings()?;
                    let fragment_id = runtime
                        .resources
                        .shaders
                        .get_mut(&fragment_module)
                        .ok_or(INVALID)?
                        .variant_for_layout(
                            &runtime.table,
                            &fragment_values,
                            &input_depths,
                            &binding_maps,
                        )
                        .inspect_err(|error| {
                            eprintln!("[SGFX Vulkan] fragment specialization: {error:?}");
                        })?;
                    (fragment_id, input_bindings)
                };
                let vertex = ir::ShaderEntryPoint::new(
                    runtime
                        .table
                        .shader_module_ref(vertex_id)
                        .map_err(|_| INVALID)?,
                    ir::ShaderStage::Vertex,
                    vertex_name,
                )
                .map_err(|_| INVALID)?;
                let fragment = ir::ShaderEntryPoint::new(
                    runtime
                        .table
                        .shader_module_ref(fragment_id)
                        .map_err(|_| INVALID)?,
                    ir::ShaderStage::Fragment,
                    fragment_name,
                )
                .map_err(|_| INVALID)?;
                let mut desc = ir::ProgrammableRenderPipelineDesc::new(
                    vertex.clone(),
                    fragment.clone(),
                    crate::spirv::specialize_layout(
                        &runtime.table,
                        &layout,
                        &[&vertex, &fragment],
                    )?,
                    target_format,
                    None,
                    state.topology,
                    targets[0].blend(),
                    state.raster,
                )
                .map_err(|_| INVALID)?
                .with_vertex_buffers(state.vertex)
                .map_err(|_| INVALID)?
                .with_color_targets(targets)
                .map_err(|_| INVALID)?
                .with_logic_op(state.logic_op)
                .with_primitive_restart(state.primitive_restart);
                if subpass.read_only_depth && state.depth.is_some_and(|d| d.write_enabled()) {
                    return Err(INVALID);
                }
                if subpass.depth.is_some() {
                    desc = desc
                        .with_depth_state(state.depth.ok_or(UNSUPPORTED)?)
                        .map_err(|_| INVALID)?;
                }
                // Without a depth attachment Vulkan skips the depth test, so the
                // pipeline's depth state has nothing to apply to.
                let id = runtime
                    .table
                    .define_programmable_render_pipeline(desc)
                    .map_err(crate::resources::failure)?
                    .id();
                if let Err(error) = runtime.cache.validate_programmable_render_pipeline(id) {
                    let error = crate::resources::backend_failure(error);
                    crate::resources::retire_ir_pipeline(
                        runtime,
                        crate::resources::Pipeline::Graphics(id),
                    )?;
                    return Err(error);
                }
                let handle = vk::Pipeline::from_raw(next_id());
                runtime
                    .resources
                    .pipelines
                    .insert(handle, crate::resources::Pipeline::Graphics(id));
                runtime
                    .resources
                    .graphics_subpasses
                    .insert(handle, (pass, subpass_index));
                runtime
                    .resources
                    .graphics_inputs
                    .insert(handle, input_bindings);
                runtime
                    .resources
                    .graphics_extents
                    .insert(handle, state.extent);
                runtime
                    .resources
                    .graphics_state
                    .insert(handle, state.dynamic);
                Ok(handle)
            })();
            if result.is_err() {
                crate::resources::rollback_shader_variants(runtime, &checkpoints)?;
            }
            result
        }) {
            Ok(handle) => *output.add(index) = handle,
            Err(error) => {
                {
                    eprintln!("[SGFX Vulkan] graphics compilation: {error:?}");
                }
                first_error.get_or_insert(error);
            }
        }
    }
    first_error.unwrap_or(vk::Result::SUCCESS)
}

pub(crate) fn lookup(name: &CStr) -> vk::PFN_vkVoidFunction {
    macro_rules! function {
        ($name:ident, $ty:ident) => {
            Some(unsafe { std::mem::transmute::<vk::$ty, unsafe extern "system" fn()>($name) })
        };
    }
    match name.to_bytes() {
        b"vkCreateImage" => function!(create_image, PFN_vkCreateImage),
        b"vkDestroyImage" => function!(destroy_image, PFN_vkDestroyImage),
        b"vkGetImageMemoryRequirements" => function!(
            get_image_memory_requirements,
            PFN_vkGetImageMemoryRequirements
        ),
        b"vkBindImageMemory" => function!(bind_image_memory, PFN_vkBindImageMemory),
        b"vkCreateImageView" => function!(create_image_view, PFN_vkCreateImageView),
        b"vkDestroyImageView" => function!(destroy_image_view, PFN_vkDestroyImageView),
        b"vkCreateRenderPass" => function!(create_render_pass, PFN_vkCreateRenderPass),
        b"vkDestroyRenderPass" => function!(destroy_render_pass, PFN_vkDestroyRenderPass),
        b"vkCreateFramebuffer" => function!(create_framebuffer, PFN_vkCreateFramebuffer),
        b"vkDestroyFramebuffer" => function!(destroy_framebuffer, PFN_vkDestroyFramebuffer),
        b"vkCreateGraphicsPipelines" => {
            function!(create_graphics_pipelines, PFN_vkCreateGraphicsPipelines)
        }
        _ => None,
    }
}

pub(crate) fn extended_image_usage(
    format: vk::Format,
    flags: vk::ImageCreateFlags,
) -> vk::ImageUsageFlags {
    let mut usage = image_usage(format);
    if flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE) {
        usage |= image_usage(linear_format(format));
    }
    usage
}

/// The format that stores the same texels without the sRGB transfer function.
pub(crate) fn linear_format(format: vk::Format) -> vk::Format {
    match format {
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        other => other,
    }
}

/// The format in which a color view renders, when it can be an attachment.
///
/// An sRGB image that was created with extended usage also renders through its
/// linear views, which needs no sRGB attachment support.
pub(crate) fn attachment_format(
    image: vk::Format,
    view: ir::TextureFormat,
    srgb_attachments: bool,
) -> Option<vk::Format> {
    let format = [image, linear_format(image)]
        .into_iter()
        .find(|&f| texture_format(f) == Some(view))?;
    (srgb_attachments || linear_format(format) == format).then_some(format)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_blend_factors_preserve_rgb_and_normalize_alpha_aliases() {
        for (factor, rgb, alpha) in [
            (
                vk::BlendFactor::SRC_COLOR,
                ir::BlendFactor::SourceColor,
                ir::BlendFactor::SourceAlpha,
            ),
            (
                vk::BlendFactor::ONE_MINUS_SRC_COLOR,
                ir::BlendFactor::OneMinusSourceColor,
                ir::BlendFactor::OneMinusSourceAlpha,
            ),
            (
                vk::BlendFactor::DST_COLOR,
                ir::BlendFactor::DestinationColor,
                ir::BlendFactor::DestinationAlpha,
            ),
            (
                vk::BlendFactor::ONE_MINUS_DST_COLOR,
                ir::BlendFactor::OneMinusDestinationColor,
                ir::BlendFactor::OneMinusDestinationAlpha,
            ),
        ] {
            assert_eq!(blend_factor(factor, false), Ok(rgb));
            assert_eq!(blend_factor(factor, true), Ok(alpha));
        }
        assert_eq!(
            blend_factor(vk::BlendFactor::CONSTANT_ALPHA, false),
            Ok(ir::BlendFactor::ConstantAlpha)
        );
        assert_eq!(
            blend_factor(vk::BlendFactor::CONSTANT_ALPHA, true),
            Ok(ir::BlendFactor::Constant)
        );
        assert_eq!(
            blend_factor(vk::BlendFactor::SRC_ALPHA_SATURATE, false),
            Ok(ir::BlendFactor::SourceAlphaSaturated)
        );
        assert_eq!(
            blend_factor(vk::BlendFactor::SRC_ALPHA_SATURATE, true),
            Ok(ir::BlendFactor::One)
        );
        for alpha in [false, true] {
            assert_eq!(
                blend_factor(vk::BlendFactor::CONSTANT_COLOR, alpha),
                Ok(ir::BlendFactor::Constant)
            );
            assert_eq!(
                blend_factor(vk::BlendFactor::SRC1_COLOR, alpha),
                Err(UNSUPPORTED)
            );
        }
    }

    #[test]
    fn narrow_srgb_format_list_metadata_does_not_enable_unsupported_views() {
        for (linear, srgb) in [
            (vk::Format::R8_UNORM, vk::Format::R8_SRGB),
            (vk::Format::R8G8_UNORM, vk::Format::R8G8_SRGB),
        ] {
            assert!(compatible_view_format_list_entry(linear, linear));
            assert!(compatible_view_format_list_entry(linear, srgb));
            assert!(texture_format(srgb).is_none());
            assert!(image_usage(srgb).is_empty());
            assert!(!compatible_view_format_list_entry(
                linear,
                vk::Format::R8G8B8A8_UNORM
            ));
            assert!(!compatible_view_format_list_entry(
                linear,
                vk::Format::UNDEFINED
            ));
        }
        assert!(!compatible_view_format_list_entry(
            vk::Format::R8_UNORM,
            vk::Format::R8G8_SRGB
        ));
        assert!(!compatible_view_format_list_entry(
            vk::Format::R8G8_UNORM,
            vk::Format::R8_SRGB
        ));
    }

    #[test]
    fn skia_instance_layout_keeps_distinct_rates_and_all_packed_attributes() {
        let bindings = [
            vk::VertexInputBindingDescription {
                binding: 0,
                stride: 48,
                input_rate: vk::VertexInputRate::VERTEX,
            },
            vk::VertexInputBindingDescription {
                binding: 1,
                stride: 60,
                input_rate: vk::VertexInputRate::INSTANCE,
            },
        ];
        let attributes = (0..8)
            .map(|location| vk::VertexInputAttributeDescription {
                location,
                binding: u32::from(location >= 3),
                format: match location {
                    6 => vk::Format::R32G32_SFLOAT,
                    7 => vk::Format::R8G8B8A8_UNORM,
                    _ => vk::Format::R32G32B32A32_SFLOAT,
                },
                offset: match location {
                    0..=2 => location * 16,
                    3..=5 => (location - 3) * 16,
                    6 => 48,
                    _ => 56,
                },
            })
            .collect::<Vec<_>>();
        let info = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let layouts = unsafe { vertex_layout(&info) }.unwrap();
        assert_eq!(layouts[0].step_mode(), ir::VertexStepMode::Vertex);
        assert_eq!(layouts[1].step_mode(), ir::VertexStepMode::Instance);
        assert_eq!(layouts[0].stride(), 48);
        assert_eq!(layouts[1].stride(), 60);
        assert_eq!(layouts[0].attributes().len(), 3);
        assert_eq!(layouts[1].attributes().len(), 5);
        assert_eq!(
            layouts[1].attributes()[4],
            ir::VertexAttribute::new(7, ir::VertexFormat::Unorm8x4, 56)
        );
    }

    #[test]
    fn skia_xy_plus_scalar_coverage_preserves_the_twelve_byte_stride() {
        let bindings = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: 12,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attributes = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32_SFLOAT,
                offset: 8,
            },
        ];
        let info = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let parsed = unsafe { vertex_layout(&info) }.unwrap().remove(0);
        assert_eq!(parsed.stride(), 12);
        assert_eq!(
            parsed.attributes()[0],
            ir::VertexAttribute::new(0, ir::VertexFormat::Float32x2, 0)
        );
        assert_eq!(
            parsed.attributes()[1],
            ir::VertexAttribute::new(1, ir::VertexFormat::Float32, 8)
        );
        // Stride 0 repeats one record for every vertex.
        let constant = [vk::VertexInputBindingDescription {
            stride: 0,
            ..bindings[0]
        }];
        let info = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&constant)
            .vertex_attribute_descriptions(&attributes);
        let parsed = unsafe { vertex_layout(&info) }.unwrap().remove(0);
        assert_eq!(parsed.stride(), 0);
        assert_eq!(parsed.attributes()[1].offset(), 8);
    }

    #[test]
    fn interleaved_vertex_layout_is_bounded_and_formats_are_preserved() {
        let bindings = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: 28,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let mut attributes = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 12,
            },
        ];
        let info = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let parsed = unsafe { vertex_layout(&info) }.unwrap().remove(0);
        assert_eq!(parsed.stride(), 28);
        assert_eq!(parsed.attributes()[0].format(), ir::VertexFormat::Float32x3);
        assert_eq!(parsed.attributes()[1].offset(), 12);
        attributes[1].location = 0;
        let duplicate = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        assert_eq!(unsafe { vertex_layout(&duplicate) }, Err(UNSUPPORTED));
        attributes[1].location = 1;
        // Records may overlap: the stride does not have to cover every attribute.
        attributes[1].offset = 16;
        let overlapping = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let parsed = unsafe { vertex_layout(&overlapping) }.unwrap().remove(0);
        assert_eq!(parsed.stride(), 28);
        assert_eq!(parsed.attributes()[1].offset(), 16);
        attributes[1].offset = 2048;
        let distant = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        assert_eq!(unsafe { vertex_layout(&distant) }, Err(UNSUPPORTED));
        attributes[1].offset = 12;
        let bindings = [vk::VertexInputBindingDescription {
            input_rate: vk::VertexInputRate::from_raw(99),
            ..bindings[0]
        }];
        let instanced = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        assert_eq!(unsafe { vertex_layout(&instanced) }, Err(UNSUPPORTED));
    }

    #[test]
    fn skia_glyph_coordinates_keep_unsigned_16_bit_vertex_fetch() {
        let bindings = [vk::VertexInputBindingDescription {
            binding: 0,
            stride: 16,
            input_rate: vk::VertexInputRate::VERTEX,
        }];
        let attributes = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R8G8B8A8_UNORM,
                offset: 8,
            },
            vk::VertexInputAttributeDescription {
                location: 2,
                binding: 0,
                format: vk::Format::R16G16_UINT,
                offset: 12,
            },
        ];
        let info = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let parsed = unsafe { vertex_layout(&info) }.unwrap();
        assert_eq!(
            parsed[0].attributes()[2].format(),
            ir::VertexFormat::Uint16x2
        );
        assert_eq!(parsed[0].attributes()[2].offset(), 12);
        assert_eq!(parsed[0].stride(), 16);
    }

    #[test]
    fn depth_and_culling_translate_without_enabling_stencil_or_bounds() {
        let vertex = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let views = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissors = [vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: 64,
                height: 64,
            },
        }];
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&views)
            .scissors(&scissors);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::BACK)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let attachments = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let mut depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        let base = vk::GraphicsPipelineCreateInfo::default()
            .vertex_input_state(&vertex)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .color_blend_state(&blend);
        let parsed = unsafe { graphics_state(&base.depth_stencil_state(&depth)) }.unwrap();
        assert_eq!(
            parsed.depth.unwrap(),
            ir::DepthState::new(
                ir::TextureFormat::Depth32Float,
                ir::CompareFunction::Less,
                true
            )
        );
        assert_eq!(
            parsed.raster,
            ir::RasterState::new(ir::CullMode::Back, ir::FrontFace::Clockwise)
        );
        depth.depth_test_enable = vk::FALSE;
        let parsed = unsafe { graphics_state(&base.depth_stencil_state(&depth)) }.unwrap();
        assert_eq!(
            parsed.depth.unwrap(),
            ir::DepthState::new(
                ir::TextureFormat::Depth32Float,
                ir::CompareFunction::Always,
                false
            )
        );
        depth.depth_bounds_test_enable = vk::TRUE;
        assert!(unsafe { graphics_state(&base.depth_stencil_state(&depth)) }.is_err());
        depth.depth_bounds_test_enable = vk::FALSE;
        depth.stencil_test_enable = vk::TRUE;
        assert!(unsafe { graphics_state(&base.depth_stencil_state(&depth)) }.is_err());

        // Zink declares these dynamic states even for its zero-bias blit
        // pipeline. Static bias factors are ignored when bias is dynamic;
        // vkCmdSetDepthBias separately rejects any nonzero command values.
        depth.stencil_test_enable = vk::FALSE;
        depth.depth_test_enable = vk::FALSE;
        let mut biased_raster = raster.depth_bias_enable(true);
        let dynamics = [
            vk::DynamicState::LINE_WIDTH,
            vk::DynamicState::DEPTH_BIAS,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
        ];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamics);
        for depth_enabled in [vk::FALSE, vk::TRUE] {
            depth.depth_test_enable = depth_enabled;
            assert!(
                unsafe {
                    graphics_state(
                        &base
                            .rasterization_state(&biased_raster)
                            .depth_stencil_state(&depth),
                    )
                }
                .is_ok()
            );
            assert!(
                unsafe {
                    graphics_state(
                        &base
                            .rasterization_state(&biased_raster)
                            .depth_stencil_state(&depth)
                            .dynamic_state(&dynamic),
                    )
                }
                .is_ok()
            );
        }
        biased_raster.depth_bias_constant_factor = 1.0;
        assert!(
            unsafe {
                graphics_state(
                    &base
                        .rasterization_state(&biased_raster)
                        .depth_stencil_state(&depth),
                )
            }
            .is_ok()
        );
        assert!(
            unsafe {
                graphics_state(
                    &base
                        .rasterization_state(&biased_raster)
                        .depth_stencil_state(&depth)
                        .dynamic_state(&dynamic),
                )
            }
            .is_ok()
        );
        let fan_assembly = assembly.topology(vk::PrimitiveTopology::TRIANGLE_FAN);
        let parsed = unsafe {
            graphics_state(
                &base
                    .input_assembly_state(&fan_assembly)
                    .dynamic_state(&dynamic),
            )
        }
        .unwrap();
        assert_eq!(parsed.topology, ir::PrimitiveTopology::TriangleFan);
        for (topology, expected) in [
            (
                vk::PrimitiveTopology::LINE_LIST,
                ir::PrimitiveTopology::LineList,
            ),
            (
                vk::PrimitiveTopology::LINE_STRIP,
                ir::PrimitiveTopology::LineStrip,
            ),
        ] {
            let line_assembly = assembly.topology(topology);
            let line_base = base
                .input_assembly_state(&line_assembly)
                .dynamic_state(&dynamic);
            assert_eq!(
                unsafe { graphics_state(&line_base) }.unwrap().topology,
                expected
            );
            let wide = raster.line_width(2.0);
            let fixed_line = base
                .input_assembly_state(&line_assembly)
                .rasterization_state(&wide);
            assert!(unsafe { graphics_state(&fixed_line) }.is_err());
            let restarted = line_assembly.primitive_restart_enable(true);
            let parsed = unsafe { graphics_state(&base.input_assembly_state(&restarted)) }.unwrap();
            assert!(parsed.primitive_restart);
        }
        let adjacency = assembly.topology(vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY);
        assert!(unsafe { graphics_state(&base.input_assembly_state(&adjacency)) }.is_err());
    }
}

#[cfg(test)]
mod srgb_attachment_tests {
    use super::*;

    #[test]
    fn extended_srgb_images_render_only_through_linear_views_without_native_support() {
        let srgb = vk::Format::R8G8B8A8_SRGB;
        let unorm = vk::Format::R8G8B8A8_UNORM;
        let encoded = ir::TextureFormat::Rgba8UnormSrgb;
        let linear = ir::TextureFormat::Rgba8Unorm;
        assert_eq!(attachment_format(srgb, linear, false), Some(unorm));
        assert_eq!(attachment_format(srgb, encoded, false), None);
        assert_eq!(attachment_format(srgb, encoded, true), Some(srgb));
        assert_eq!(attachment_format(unorm, linear, false), Some(unorm));
        assert_eq!(attachment_format(unorm, encoded, true), None);
        assert_eq!(
            attachment_format(unorm, ir::TextureFormat::Bgra8Unorm, true),
            None
        );
    }
}
