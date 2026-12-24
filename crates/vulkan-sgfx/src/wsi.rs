//! Vulkan WSI backed by the selected SGFX presentation device.

#[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
use crate::linux_wsi as platform_wsi;
#[cfg(target_os = "scarlet")]
use crate::sws_wsi as platform_wsi;
use ash::vk::{self, Handle};
use sgfx::ir;
use std::{
    collections::HashMap,
    ffi::CStr,
    sync::{Mutex, MutexGuard, OnceLock},
};

#[cfg(target_os = "macos")]
use std::ffi::c_void;

#[cfg(target_os = "macos")]
use crate::api::wait_queue_semaphores;
use crate::api::{next_id, signal_acquire_sync, with_device, with_queue};

#[cfg(target_os = "scarlet")]
type PlatformSurface = std::sync::Arc<platform_wsi::SurfaceWindow>;
#[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
type PlatformSurface = platform_wsi::SurfaceWindow;

const INVALID: vk::Result = vk::Result::ERROR_INITIALIZATION_FAILED;
const UNSUPPORTED: vk::Result = vk::Result::ERROR_FEATURE_NOT_PRESENT;
const MAX_SWAPCHAIN_IMAGES: u32 = 8;

#[cfg(target_os = "macos")]
#[link(name = "objc")]
unsafe extern "C" {
    fn sel_registerName(name: *const std::ffi::c_char) -> *mut c_void;
    fn objc_msgSend(receiver: *mut c_void, selector: *mut c_void) -> *mut c_void;
}

#[cfg(target_os = "macos")]
pub(crate) unsafe extern "system" fn create_macos_surface(
    instance: vk::Instance,
    info: *const vk::MacOSSurfaceCreateInfoMVK<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    output: *mut vk::SurfaceKHR,
) -> vk::Result {
    if output.is_null() {
        return INVALID;
    }
    *output = vk::SurfaceKHR::null();
    let Some(info) = info.as_ref() else {
        return INVALID;
    };
    if info.s_type != vk::StructureType::MACOS_SURFACE_CREATE_INFO_MVK
        || !info.p_next.is_null()
        || !info.flags.is_empty()
        || info.p_view.is_null()
        || !allocator.is_null()
        || !crate::instance::instance_valid(instance)
    {
        return UNSUPPORTED;
    }
    // VK_MVK_macos_surface supplies an NSView backed by a CAMetalLayer.
    let layer = objc_msgSend(info.p_view.cast_mut(), sel_registerName(c"layer".as_ptr()));
    if layer.is_null() {
        return INVALID;
    }
    let metal = vk::MetalSurfaceCreateInfoEXT::default().layer(layer.cast());
    create_metal_surface(instance, &metal, allocator, output)
}

#[derive(Clone)]
struct Surface {
    instance: usize,
    #[cfg(target_os = "macos")]
    layer: usize,
    #[cfg(any(
        target_os = "scarlet",
        all(target_os = "linux", feature = "scarlet-wsi")
    ))]
    window: PlatformSurface,
}

fn surfaces() -> MutexGuard<'static, HashMap<vk::SurfaceKHR, Surface>> {
    static SURFACES: OnceLock<Mutex<HashMap<vk::SurfaceKHR, Surface>>> = OnceLock::new();
    SURFACES
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn surface_for_physical(
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
) -> Result<Surface, vk::Result> {
    let surface = surfaces().get(&surface).cloned().ok_or(INVALID)?;
    if crate::instance::physical_instance(physical) != Some(surface.instance) {
        return Err(INVALID);
    }
    Ok(surface)
}

pub(crate) fn destroy_instance_surfaces(instance: vk::Instance) {
    let instance = instance.as_raw() as usize;
    surfaces().retain(|_, surface| surface.instance != instance);
}

#[cfg(target_os = "macos")]
pub(crate) unsafe extern "system" fn create_metal_surface(
    instance: vk::Instance,
    info: *const vk::MetalSurfaceCreateInfoEXT<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    output: *mut vk::SurfaceKHR,
) -> vk::Result {
    if output.is_null() {
        return INVALID;
    }
    unsafe { *output = vk::SurfaceKHR::null() };
    if info.is_null() || !allocator.is_null() || !crate::instance::instance_valid(instance) {
        return INVALID;
    }
    let info = unsafe { &*info };
    if info.s_type != vk::StructureType::METAL_SURFACE_CREATE_INFO_EXT
        || !info.p_next.is_null()
        || !info.flags.is_empty()
        || info.p_layer.is_null()
    {
        return UNSUPPORTED;
    }
    let handle = vk::SurfaceKHR::from_raw(next_id());
    surfaces().insert(
        handle,
        Surface {
            instance: instance.as_raw() as usize,
            layer: info.p_layer.cast::<c_void>() as usize,
        },
    );
    unsafe { *output = handle };
    vk::Result::SUCCESS
}

pub(crate) unsafe extern "system" fn destroy_surface(
    instance: vk::Instance,
    surface: vk::SurfaceKHR,
    _allocator: *const vk::AllocationCallbacks<'_>,
) {
    if surface == vk::SurfaceKHR::null() {
        return;
    }
    let instance = instance.as_raw() as usize;
    let mut registry = surfaces();
    if registry
        .get(&surface)
        .is_some_and(|surface| surface.instance == instance)
    {
        registry.remove(&surface);
    }
}

pub(crate) unsafe extern "system" fn get_physical_device_surface_support(
    physical: vk::PhysicalDevice,
    queue_family: u32,
    surface: vk::SurfaceKHR,
    output: *mut vk::Bool32,
) -> vk::Result {
    if output.is_null() {
        return INVALID;
    }
    unsafe { *output = vk::FALSE };
    if surface_for_physical(physical, surface).is_err() || queue_family != 0 {
        return INVALID;
    }
    unsafe { *output = vk::TRUE };
    vk::Result::SUCCESS
}

pub(crate) unsafe extern "system" fn get_physical_device_surface_capabilities(
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    output: *mut vk::SurfaceCapabilitiesKHR,
) -> vk::Result {
    if output.is_null() {
        return INVALID;
    }
    unsafe { *output = vk::SurfaceCapabilitiesKHR::default() };
    let _surface = match surface_for_physical(physical, surface) {
        Ok(surface) => surface,
        Err(error) => return error,
    };
    let Some(_adapter) = crate::instance::physical_adapter(physical) else {
        return INVALID;
    };
    let maximum = _adapter
        .capabilities()
        .limits()
        .max_image_dimension_2d
        .min(crate::images::MAX_IMAGE_DIMENSION);
    #[cfg(any(
        target_os = "scarlet",
        all(target_os = "linux", feature = "scarlet-wsi")
    ))]
    let (current_extent, min_extent, max_extent) = match _surface.window.extents(maximum) {
        Ok(extents) => extents,
        Err(error) => return error,
    };
    unsafe {
        *output = vk::SurfaceCapabilitiesKHR {
            min_image_count: 2,
            max_image_count: MAX_SWAPCHAIN_IMAGES,
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            current_extent,
            #[cfg(target_os = "macos")]
            current_extent: vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            },
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            min_image_extent: min_extent,
            #[cfg(target_os = "macos")]
            min_image_extent: vk::Extent2D {
                width: 1,
                height: 1,
            },
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            max_image_extent: max_extent,
            #[cfg(target_os = "macos")]
            max_image_extent: vk::Extent2D {
                width: maximum,
                height: maximum,
            },
            max_image_array_layers: 1,
            supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY,
            current_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
            supported_composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
            supported_usage_flags: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        };
    }
    vk::Result::SUCCESS
}

pub(crate) unsafe fn enumerate<T: Copy>(
    values: &[T],
    count: *mut u32,
    output: *mut T,
) -> vk::Result {
    if count.is_null() {
        return INVALID;
    }
    if output.is_null() {
        unsafe { *count = values.len() as u32 };
        return vk::Result::SUCCESS;
    }
    let capacity = unsafe { *count } as usize;
    let written = capacity.min(values.len());
    for (index, value) in values.iter().take(written).enumerate() {
        unsafe { *output.add(index) = *value };
    }
    unsafe { *count = written as u32 };
    if written < values.len() {
        vk::Result::INCOMPLETE
    } else {
        vk::Result::SUCCESS
    }
}

pub(crate) unsafe extern "system" fn get_physical_device_surface_formats(
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    count: *mut u32,
    output: *mut vk::SurfaceFormatKHR,
) -> vk::Result {
    if surface_for_physical(physical, surface).is_err() {
        if !count.is_null() {
            unsafe { *count = 0 };
        }
        return INVALID;
    }
    let Some(adapter) = crate::instance::physical_adapter(physical) else {
        return INVALID;
    };
    let capabilities = adapter.capabilities();
    let mut formats = Vec::with_capacity(2);
    if capabilities.supports_bgra8_color_attachment() {
        formats.push(vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        });
    }
    #[cfg(target_os = "macos")]
    if capabilities.supports_rgba8_color_attachment() {
        formats.push(vk::SurfaceFormatKHR {
            format: vk::Format::R8G8B8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        });
    }
    unsafe { enumerate(&formats, count, output) }
}

pub(crate) unsafe extern "system" fn get_physical_device_surface_present_modes(
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    count: *mut u32,
    output: *mut vk::PresentModeKHR,
) -> vk::Result {
    if surface_for_physical(physical, surface).is_err() {
        if !count.is_null() {
            unsafe { *count = 0 };
        }
        return INVALID;
    }
    unsafe { enumerate(&[vk::PresentModeKHR::FIFO], count, output) }
}

pub(crate) struct Swapchain {
    #[cfg(feature = "frame-capture")]
    capture: crate::frame_capture::Capture,
    surface: vk::SurfaceKHR,
    format: vk::Format,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
    physical_images: Vec<sgfx::driver::PresentationImage>,
    acquired: Vec<bool>,
    pending_present: Vec<bool>,
    present_error: Option<vk::Result>,
    next_image: usize,
    #[cfg(target_os = "macos")]
    window: sgfx::driver::WindowContext,
    #[cfg(any(
        target_os = "scarlet",
        all(target_os = "linux", feature = "scarlet-wsi")
    ))]
    window: platform_wsi::Window,
}

fn swapchain_usage(usage: vk::ImageUsageFlags) -> ir::TextureUsage {
    let mut result = ir::TextureUsage::RENDER_ATTACHMENT | ir::TextureUsage::PRESENT;
    #[cfg(feature = "frame-capture")]
    if crate::frame_capture::enabled() {
        result |= ir::TextureUsage::COPY_SRC;
    }
    // Presentation images already carry a sampled backend allocation and a
    // mapped sampler view. Preserve this usage in the logical IR descriptor
    // so Kopper can sample or read back a previous swapchain image.
    if usage.contains(vk::ImageUsageFlags::SAMPLED) {
        result |= ir::TextureUsage::SAMPLED;
    }
    if usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
        result |= ir::TextureUsage::COPY_SRC;
    }
    if usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
        result |= ir::TextureUsage::COPY_DST;
    }
    result
}

fn remove_swapchain_images(
    runtime: &mut crate::runtime::Runtime,
    images: &[vk::Image],
) -> Result<(), vk::Result> {
    runtime.in_flight.wait();
    for image in images {
        if let Some(id) = runtime.resources.images.get(image).map(|data| data.id) {
            // Unmap borrowed presentation storage before retiring the slot.
            // The swapchain retains physical ownership until cleanup completes.
            runtime.cache.unmap_presentation_image(id);
            runtime
                .cache
                .release_texture(id)
                .map_err(crate::runtime::backend_failure)?;
            runtime
                .table
                .release_texture(id)
                .map_err(crate::resources::failure)?;
            runtime.resources.images.remove(image);
            runtime.resources.image_view_formats.remove(image);
        }
    }
    Ok(())
}

pub(crate) unsafe extern "system" fn create_swapchain(
    device: vk::Device,
    info: *const vk::SwapchainCreateInfoKHR<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    output: *mut vk::SwapchainKHR,
) -> vk::Result {
    if output.is_null() {
        return INVALID;
    }
    unsafe { *output = vk::SwapchainKHR::null() };
    if info.is_null() || !allocator.is_null() {
        return INVALID;
    }
    let info = unsafe { &*info };
    if std::env::var_os("SGFX_VULKAN_TRACE").is_some() {
        eprintln!(
            "[SGFX Vulkan] swapchain create: format={:?} extent={:?} count={} usage={:?} flags={:?} pnext={:?} present={:?} transform={:?} alpha={:?} families={} family_ptr={:?}",
            info.image_format,
            info.image_extent,
            info.min_image_count,
            info.image_usage,
            info.flags,
            info.p_next,
            info.present_mode,
            info.pre_transform,
            info.composite_alpha,
            info.queue_family_index_count,
            info.p_queue_family_indices
        );
    }
    let Some(surface) = surfaces().get(&info.surface).cloned() else {
        return vk::Result::ERROR_SURFACE_LOST_KHR;
    };
    let supported_usage = crate::images::image_usage(info.image_format);
    if info.s_type != vk::StructureType::SWAPCHAIN_CREATE_INFO_KHR
        || !info.p_next.is_null()
        || !info.flags.is_empty()
        || !(2..=MAX_SWAPCHAIN_IMAGES).contains(&info.min_image_count)
        || !matches!(
            info.image_format,
            vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
        )
        || info.image_color_space != vk::ColorSpaceKHR::SRGB_NONLINEAR
        || info.image_extent.width == 0
        || info.image_extent.height == 0
        || info.image_extent.width > crate::images::MAX_IMAGE_DIMENSION
        || info.image_extent.height > crate::images::MAX_IMAGE_DIMENSION
        || info.image_array_layers != 1
        || info.image_usage.is_empty()
        || !supported_usage.contains(info.image_usage)
        || info.image_sharing_mode != vk::SharingMode::EXCLUSIVE
        || info.queue_family_index_count != 0
        || !info.p_queue_family_indices.is_null()
        || info.pre_transform != vk::SurfaceTransformFlagsKHR::IDENTITY
        || info.composite_alpha != vk::CompositeAlphaFlagsKHR::OPAQUE
        || info.present_mode != vk::PresentModeKHR::FIFO
    {
        return UNSUPPORTED;
    }
    #[cfg(any(
        target_os = "scarlet",
        all(target_os = "linux", feature = "scarlet-wsi")
    ))]
    {
        let (_, min, max) = match surface.window.extents(crate::images::MAX_IMAGE_DIMENSION) {
            Ok(extents) => extents,
            Err(error) => return error,
        };
        if info.image_extent.width < min.width
            || info.image_extent.height < min.height
            || info.image_extent.width > max.width
            || info.image_extent.height > max.height
        {
            return vk::Result::ERROR_OUT_OF_DATE_KHR;
        }
        if info.image_format != vk::Format::B8G8R8A8_UNORM {
            return UNSUPPORTED;
        }
    }
    let image_count = info.min_image_count;
    let format = info.image_format;
    let extent = info.image_extent;
    let surface_handle = info.surface;
    let usage = swapchain_usage(info.image_usage);
    let image_usage = info.image_usage;
    let old_swapchain = info.old_swapchain;
    let swapchain = vk::SwapchainKHR::from_raw(next_id());
    let result = with_device(device, move |runtime| {
        if old_swapchain != vk::SwapchainKHR::null()
            && runtime
                .resources
                .swapchains
                .get(&old_swapchain)
                .is_none_or(|old| old.surface != surface_handle)
        {
            return Err(vk::Result::ERROR_OUT_OF_DATE_KHR);
        }
        let ir_format = crate::images::texture_format(format).ok_or(UNSUPPORTED)?;
        #[cfg(target_os = "macos")]
        // SAFETY: the Vulkan surface contract keeps the CAMetalLayer alive.
        let window = unsafe {
            runtime.device.create_metal_window_context(
                surface.layer as *mut c_void,
                extent.width,
                extent.height,
                false,
            )
        }
        .map_err(crate::runtime::backend_failure)?;
        #[cfg(any(
            target_os = "scarlet",
            all(target_os = "linux", feature = "scarlet-wsi")
        ))]
        let mut window = platform_wsi::Window::new(surface.window, extent)?;
        let size = ir::Extent2D::new(extent.width, extent.height).map_err(|_| INVALID)?;
        let mut images = Vec::with_capacity(image_count as usize);
        let mut physical_images = Vec::with_capacity(image_count as usize);
        for _ in 0..image_count {
            let desc = ir::TextureDesc::new(ir_format, size, usage).map_err(|_| INVALID)?;
            let id = match runtime.define_texture(desc) {
                Ok(id) => id,
                Err(error) => {
                    remove_swapchain_images(runtime, &images)?;
                    return Err(error);
                }
            };
            let physical = match runtime.device.create_presentation_image(
                extent.width,
                extent.height,
                ir_format,
            ) {
                Ok(image) => image,
                Err(error) => {
                    runtime
                        .table
                        .release_texture(id)
                        .map_err(crate::resources::failure)?;
                    remove_swapchain_images(runtime, &images)?;
                    return Err(crate::runtime::backend_failure(error));
                }
            };
            if let Err(error) = runtime.cache.map_presentation_image(id, &physical) {
                runtime
                    .table
                    .release_texture(id)
                    .map_err(crate::resources::failure)?;
                remove_swapchain_images(runtime, &images)?;
                return Err(crate::runtime::backend_failure(error));
            }
            let image = vk::Image::from_raw(next_id());
            runtime.resources.images.insert(
                image,
                crate::images::Image {
                    mip_levels: 1,
                    array_layers: 1,
                    flags: vk::ImageCreateFlags::empty(),
                    id,
                    format,
                    extent: vk::Extent3D {
                        width: extent.width,
                        height: extent.height,
                        depth: 1,
                    },
                    usage: image_usage,
                    bound: None,
                    swapchain: Some(swapchain),
                    #[cfg(target_os = "scarlet")]
                    shared: None,
                },
            );
            images.push(image);
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            if let Err(error) = window.register(&physical) {
                remove_swapchain_images(runtime, &images)?;
                return Err(error);
            }
            physical_images.push(physical);
        }
        runtime.resources.swapchains.insert(
            swapchain,
            Swapchain {
                #[cfg(feature = "frame-capture")]
                capture: Default::default(),
                surface: surface_handle,
                format,
                extent,
                acquired: vec![false; images.len()],
                pending_present: vec![false; images.len()],
                present_error: None,
                images,
                physical_images,
                next_image: 0,
                window,
            },
        );
        Ok(())
    });
    match result {
        Ok(()) => {
            unsafe { *output = swapchain };
            vk::Result::SUCCESS
        }
        Err(error) => error,
    }
}

pub(crate) unsafe extern "system" fn destroy_swapchain(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    _allocator: *const vk::AllocationCallbacks<'_>,
) {
    if swapchain == vk::SwapchainKHR::null() {
        return;
    }
    let _ = with_device(device, move |runtime| {
        if let Some(images) = runtime
            .resources
            .swapchains
            .get(&swapchain)
            .map(|data| data.images.clone())
        {
            remove_swapchain_images(runtime, &images)?;
            runtime.resources.swapchains.remove(&swapchain);
        }
        Ok(())
    });
}

pub(crate) unsafe extern "system" fn get_swapchain_images(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    count: *mut u32,
    output: *mut vk::Image,
) -> vk::Result {
    if count.is_null() {
        return INVALID;
    }
    match with_device(device, move |runtime| {
        runtime
            .resources
            .swapchains
            .get(&swapchain)
            .map(|swapchain| swapchain.images.clone())
            .ok_or(INVALID)
    }) {
        Ok(images) => unsafe { enumerate(&images, count, output) },
        Err(error) => {
            unsafe { *count = 0 };
            error
        }
    }
}

pub(crate) unsafe extern "system" fn acquire_next_image(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    timeout: u64,
    semaphore: vk::Semaphore,
    fence: vk::Fence,
    output: *mut u32,
) -> vk::Result {
    let _frame = crate::frame_profile::Span::new("acquire", "acquire_image");
    if output.is_null() {
        return INVALID;
    }
    unsafe { *output = u32::MAX };
    let started = std::time::Instant::now();
    let index = loop {
        let result = with_device(device, move |runtime| {
            let swapchain = runtime
                .resources
                .swapchains
                .get_mut(&swapchain)
                .ok_or(vk::Result::ERROR_OUT_OF_DATE_KHR)?;
            if let Some(error) = swapchain.present_error {
                return Err(error);
            }
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            swapchain.window.dispatch()?;
            for offset in 0..swapchain.images.len() {
                let index = (swapchain.next_image + offset) % swapchain.images.len();
                if !swapchain.acquired[index] && {
                    #[cfg(any(
                        target_os = "scarlet",
                        all(target_os = "linux", feature = "scarlet-wsi")
                    ))]
                    {
                        swapchain.window.available(index)
                    }
                    #[cfg(target_os = "macos")]
                    {
                        true
                    }
                } {
                    swapchain.acquired[index] = true;
                    swapchain.next_image = (index + 1) % swapchain.images.len();
                    return Ok(index as u32);
                }
            }
            Err(vk::Result::NOT_READY)
        });
        match result {
            Ok(index) => break index,
            Err(vk::Result::NOT_READY) => {
                if timeout == 0 {
                    return vk::Result::NOT_READY;
                }
                let delay = if timeout == u64::MAX {
                    std::time::Duration::from_millis(1)
                } else {
                    let elapsed = started.elapsed().as_nanos();
                    if elapsed >= u128::from(timeout) {
                        return vk::Result::TIMEOUT;
                    }
                    std::time::Duration::from_nanos(
                        (u128::from(timeout) - elapsed).min(1_000_000) as u64
                    )
                };
                // Keep the driver worker available to present and complete
                // submissions while waiting for a compositor release.
                std::thread::sleep(delay);
            }
            Err(error) => return error,
        }
    };
    if let Err(error) = signal_acquire_sync(device, semaphore, fence) {
        let _ = with_device(device, move |runtime| {
            if let Some(swapchain) = runtime.resources.swapchains.get_mut(&swapchain) {
                swapchain.acquired[index as usize] = false;
            }
            Ok(())
        });
        return error;
    }
    unsafe { *output = index };
    vk::Result::SUCCESS
}

/// Presentation regions only hint at what changed; every present damages the
/// whole image, which is always correct. Mesa Kopper chains them for
/// eglSwapBuffersWithDamage without checking for VK_KHR_incremental_present.
unsafe fn present_chain_supported(mut next: *const std::ffi::c_void) -> bool {
    while !next.is_null() {
        let node = unsafe { &*next.cast::<vk::BaseInStructure<'_>>() };
        if node.s_type != vk::StructureType::PRESENT_REGIONS_KHR {
            return false;
        }
        next = node.p_next.cast();
    }
    true
}

pub(crate) unsafe extern "system" fn queue_present(
    queue: vk::Queue,
    info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    let _frame = crate::frame_profile::Span::new("present", "queue_present");
    if info.is_null() {
        return INVALID;
    }
    let info = unsafe { &*info };
    if info.s_type != vk::StructureType::PRESENT_INFO_KHR
        || !unsafe { present_chain_supported(info.p_next) }
        || info.swapchain_count == 0
        || info.swapchain_count > MAX_SWAPCHAIN_IMAGES
        || info.wait_semaphore_count > 64
        || info.p_swapchains.is_null()
        || info.p_image_indices.is_null()
        || (info.wait_semaphore_count != 0 && info.p_wait_semaphores.is_null())
    {
        return UNSUPPORTED;
    }
    #[cfg(any(
        target_os = "scarlet",
        all(target_os = "linux", feature = "scarlet-wsi")
    ))]
    {
        let mut packet = Presentation {
            queue,
            count: info.swapchain_count as usize,
            images: [(vk::SwapchainKHR::null(), 0); MAX_SWAPCHAIN_IMAGES as usize],
        };
        for i in 0..packet.count {
            packet.images[i] = unsafe { (*info.p_swapchains.add(i), *info.p_image_indices.add(i)) };
        }
        // Packet validation and semaphore retention do not need the device
        // resource worker. Keep queue acceptance independent of an earlier
        // backend submission; image validation runs in FIFO order on the worker.
        for (position, &(handle, _)) in packet.images[..packet.count].iter().enumerate() {
            if packet.images[..position]
                .iter()
                .any(|(previous, _)| *previous == handle)
            {
                return INVALID;
            }
        }
        let waits = if info.wait_semaphore_count == 0 {
            &[][..]
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    info.p_wait_semaphores,
                    info.wait_semaphore_count as usize,
                )
            }
        };
        let result = crate::api::enqueue_presentation(queue, waits, packet);
        let result = result.err().unwrap_or(vk::Result::SUCCESS);
        if !info.p_results.is_null() {
            for i in 0..packet.count {
                unsafe { *info.p_results.add(i) = result };
            }
        }
        result
    }
    #[cfg(not(any(
        target_os = "scarlet",
        all(target_os = "linux", feature = "scarlet-wsi")
    )))]
    {
        let waits = if info.wait_semaphore_count == 0 {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    info.p_wait_semaphores,
                    info.wait_semaphore_count as usize,
                )
            }
            .to_vec()
        };
        let swapchains =
            unsafe { std::slice::from_raw_parts(info.p_swapchains, info.swapchain_count as usize) }
                .to_vec();
        let indices = unsafe {
            std::slice::from_raw_parts(info.p_image_indices, info.swapchain_count as usize)
        }
        .to_vec();
        let frame_wait = crate::frame_profile::Span::new("wait", "present_semaphores");
        if let Err(error) = wait_queue_semaphores(queue, &waits) {
            return error;
        }
        drop(frame_wait);
        #[cfg(any(
            target_os = "scarlet",
            all(target_os = "linux", feature = "scarlet-wsi")
        ))]
        if waits.is_empty() {
            // Wait semaphores already establish completion of the image writes.
            // Draining the whole queue after consuming them also waits for later,
            // unrelated uploads. Retain the conservative drain only without waits.
            let result = unsafe { crate::api::queue_wait_idle(queue) };
            if result != vk::Result::SUCCESS {
                return result;
            }
        }
        let mut results = Vec::with_capacity(swapchains.len());
        for (&handle, &index) in swapchains.iter().zip(&indices) {
            let result = present_one(queue, handle, index);
            results.push(result.err().unwrap_or(vk::Result::SUCCESS));
        }
        if !info.p_results.is_null() {
            for (index, result) in results.iter().enumerate() {
                unsafe { *info.p_results.add(index) = *result };
            }
        }
        results
            .into_iter()
            .find(|result| *result != vk::Result::SUCCESS)
            .unwrap_or(vk::Result::SUCCESS)
    }
}

fn present_one(queue: vk::Queue, handle: vk::SwapchainKHR, index: u32) -> Result<(), vk::Result> {
    loop {
        let result = with_queue(queue, move |runtime| {
            let swapchain = runtime
                .resources
                .swapchains
                .get_mut(&handle)
                .ok_or(vk::Result::ERROR_OUT_OF_DATE_KHR)?;
            let index = index as usize;
            if index >= swapchain.images.len() || !swapchain.acquired[index] {
                return Err(INVALID);
            }
            debug_assert_eq!(
                crate::images::texture_format(swapchain.format),
                Some(swapchain.physical_images[index].image_format())
            );
            debug_assert_eq!(
                swapchain.extent,
                vk::Extent2D {
                    width: swapchain.physical_images[index].width(),
                    height: swapchain.physical_images[index].height(),
                }
            );
            #[cfg(feature = "frame-capture")]
            {
                let image = runtime
                    .resources
                    .images
                    .get(&swapchain.images[index])
                    .ok_or(INVALID)?
                    .id;
                swapchain.capture.presented(
                    &runtime.queue,
                    &mut runtime.cache,
                    image,
                    swapchain.format,
                    swapchain.extent,
                    handle.as_raw(),
                );
            }
            #[cfg(target_os = "macos")]
            let result = swapchain
                .window
                .present(&swapchain.physical_images[index])
                .map_err(present_error);
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            let result = swapchain.window.present(index);
            if result.is_ok() {
                swapchain.acquired[index] = false;
                swapchain.pending_present[index] = false;
                crate::progress::presented(handle.as_raw());
            }
            result
        });
        if result == Err(vk::Result::NOT_READY) {
            // FIFO waits for the Wayland frame callback on the calling
            // thread. Release the worker between checks so other driver
            // calls can still finish and query fences while it waits.
            std::thread::sleep(std::time::Duration::from_millis(1));
        } else {
            break result;
        }
    }
}

#[cfg(any(
    target_os = "scarlet",
    all(target_os = "linux", feature = "scarlet-wsi")
))]
#[derive(Clone, Copy)]
pub(crate) struct Presentation {
    queue: vk::Queue,
    count: usize,
    images: [(vk::SwapchainKHR, u32); MAX_SWAPCHAIN_IMAGES as usize],
}
/// Wait until every window can take another FIFO frame.
#[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
pub(crate) fn wait_until_presentable(packet: &Presentation) -> Result<(), vk::Result> {
    let packet = *packet;
    loop {
        let ready = with_queue(packet.queue, move |runtime| {
            for &(handle, _) in &packet.images[..packet.count] {
                let swapchain = runtime
                    .resources
                    .swapchains
                    .get_mut(&handle)
                    .ok_or(vk::Result::ERROR_OUT_OF_DATE_KHR)?;
                swapchain.window.dispatch()?;
                if !swapchain.window.frame_ready() {
                    return Ok(false);
                }
            }
            Ok(true)
        })?;
        if ready {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[cfg(any(
    target_os = "scarlet",
    all(target_os = "linux", feature = "scarlet-wsi")
))]
pub(crate) fn execute_presentation(packet: Presentation) -> Result<(), vk::Result> {
    with_queue(packet.queue, move |runtime| {
        for &(handle, index) in &packet.images[..packet.count] {
            let swapchain = runtime
                .resources
                .swapchains
                .get_mut(&handle)
                .ok_or(vk::Result::ERROR_OUT_OF_DATE_KHR)?;
            if let Some(error) = swapchain.present_error {
                return Err(error);
            }
            swapchain.window.dispatch()?;
            let i = index as usize;
            if i >= swapchain.images.len() || !swapchain.acquired[i] || swapchain.pending_present[i]
            {
                return Err(INVALID);
            }
        }
        for &(handle, index) in &packet.images[..packet.count] {
            runtime
                .resources
                .swapchains
                .get_mut(&handle)
                .ok_or(INVALID)?
                .pending_present[index as usize] = true;
        }
        Ok(())
    })?;

    for &(handle, index) in &packet.images[..packet.count] {
        present_one(packet.queue, handle, index)?;
    }
    Ok(())
}
#[cfg(any(
    target_os = "scarlet",
    all(target_os = "linux", feature = "scarlet-wsi")
))]
pub(crate) fn fail_presentation(packet: Presentation, error: vk::Result) {
    let _ = with_queue(packet.queue, move |runtime| {
        for &(handle, _) in &packet.images[..packet.count] {
            if let Some(swapchain) = runtime.resources.swapchains.get_mut(&handle) {
                swapchain.present_error = Some(error);
            }
        }
        Ok(())
    });
}

#[cfg(target_os = "macos")]
fn present_error(error: sgfx::Error) -> vk::Result {
    match crate::runtime::backend_failure(error) {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY => vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        vk::Result::ERROR_DEVICE_LOST => vk::Result::ERROR_DEVICE_LOST,
        _ => vk::Result::ERROR_OUT_OF_DATE_KHR,
    }
}

pub(crate) fn lookup_physical(name: &CStr) -> vk::PFN_vkVoidFunction {
    macro_rules! entry {
        ($function:ident, $signature:ty) => {{
            let function: $signature = $function;
            Some(unsafe {
                std::mem::transmute::<$signature, unsafe extern "system" fn()>(function)
            })
        }};
    }
    match name.to_bytes() {
        b"vkGetPhysicalDeviceSurfaceSupportKHR" => entry!(
            get_physical_device_surface_support,
            vk::PFN_vkGetPhysicalDeviceSurfaceSupportKHR
        ),
        b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR" => entry!(
            get_physical_device_surface_capabilities,
            vk::PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR
        ),
        b"vkGetPhysicalDeviceSurfaceFormatsKHR" => entry!(
            get_physical_device_surface_formats,
            vk::PFN_vkGetPhysicalDeviceSurfaceFormatsKHR
        ),
        b"vkGetPhysicalDeviceSurfacePresentModesKHR" => entry!(
            get_physical_device_surface_present_modes,
            vk::PFN_vkGetPhysicalDeviceSurfacePresentModesKHR
        ),
        #[cfg(target_os = "scarlet")]
        b"vkGetPhysicalDevicePresentRectanglesKHR" => entry!(
            physical_present_rectangles,
            vk::PFN_vkGetPhysicalDevicePresentRectanglesKHR
        ),
        _ => None,
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn metal_surface_reports_a_bounded_fifo_swapchain_contract() {
        unsafe {
            let extensions = [
                vk::KHR_SURFACE_NAME.as_ptr(),
                vk::EXT_METAL_SURFACE_NAME.as_ptr(),
            ];
            let create = vk::InstanceCreateInfo::default().enabled_extension_names(&extensions);
            let mut instance = vk::Instance::null();
            assert_eq!(
                crate::instance::create_instance(&create, std::ptr::null(), &mut instance,),
                vk::Result::SUCCESS
            );
            let layer = std::ptr::dangling::<vk::CAMetalLayer>();
            let info = vk::MetalSurfaceCreateInfoEXT::default().layer(layer);
            let mut surface = vk::SurfaceKHR::null();
            assert_eq!(
                create_metal_surface(instance, &info, std::ptr::null(), &mut surface),
                vk::Result::SUCCESS
            );
            let mut count = 0;
            assert_eq!(
                crate::instance::enumerate_physical_devices(
                    instance,
                    &mut count,
                    std::ptr::null_mut(),
                ),
                vk::Result::SUCCESS
            );
            if count != 0 {
                let mut physicals = vec![vk::PhysicalDevice::null(); count as usize];
                assert_eq!(
                    crate::instance::enumerate_physical_devices(
                        instance,
                        &mut count,
                        physicals.as_mut_ptr(),
                    ),
                    vk::Result::SUCCESS
                );
                let physical = physicals[0];
                let mut supported = vk::FALSE;
                assert_eq!(
                    get_physical_device_surface_support(physical, 0, surface, &mut supported),
                    vk::Result::SUCCESS
                );
                assert_eq!(supported, vk::TRUE);
                let mut capabilities = vk::SurfaceCapabilitiesKHR::default();
                assert_eq!(
                    get_physical_device_surface_capabilities(physical, surface, &mut capabilities,),
                    vk::Result::SUCCESS
                );
                assert_eq!(capabilities.min_image_count, 2);
                assert!(
                    capabilities
                        .supported_usage_flags
                        .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                );
                let mut formats = 0;
                assert_eq!(
                    get_physical_device_surface_formats(
                        physical,
                        surface,
                        &mut formats,
                        std::ptr::null_mut(),
                    ),
                    vk::Result::SUCCESS
                );
                assert_ne!(formats, 0);
                let mut modes = 0;
                assert_eq!(
                    get_physical_device_surface_present_modes(
                        physical,
                        surface,
                        &mut modes,
                        std::ptr::null_mut(),
                    ),
                    vk::Result::SUCCESS
                );
                assert_eq!(modes, 1);
            }
            destroy_surface(instance, surface, std::ptr::null());
            crate::instance::destroy_instance(instance, std::ptr::null());
        }
    }
}

#[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
pub(crate) fn insert_display_surface(
    instance: vk::Instance,
    extent: vk::Extent2D,
) -> Result<vk::SurfaceKHR, vk::Result> {
    let window = crate::display::SurfaceWindow::new(extent)?;
    Ok(insert_platform_surface(
        instance,
        platform_wsi::SurfaceWindow::Display(window),
    ))
}

#[cfg(any(
    target_os = "scarlet",
    all(target_os = "linux", feature = "scarlet-wsi")
))]
pub(crate) fn insert_platform_surface(
    instance: vk::Instance,
    window: PlatformSurface,
) -> vk::SurfaceKHR {
    let handle = vk::SurfaceKHR::from_raw(next_id());
    surfaces().insert(
        handle,
        Surface {
            instance: instance.as_raw() as usize,
            window,
        },
    );
    handle
}

#[cfg(target_os = "scarlet")]
pub(crate) unsafe extern "system" fn acquire_next_image2(
    device: vk::Device,
    info: *const vk::AcquireNextImageInfoKHR<'_>,
    output: *mut u32,
) -> vk::Result {
    let Some(info) = info.as_ref() else {
        return INVALID;
    };
    if info.s_type != vk::StructureType::ACQUIRE_NEXT_IMAGE_INFO_KHR
        || !info.p_next.is_null()
        || info.device_mask != 1
    {
        return UNSUPPORTED;
    }
    acquire_next_image(
        device,
        info.swapchain,
        info.timeout,
        info.semaphore,
        info.fence,
        output,
    )
}

#[cfg(target_os = "scarlet")]
pub(crate) unsafe extern "system" fn device_group_present_capabilities(
    device: vk::Device,
    output: *mut vk::DeviceGroupPresentCapabilitiesKHR<'_>,
) -> vk::Result {
    let Some(output) = output.as_mut() else {
        return INVALID;
    };
    if output.s_type != vk::StructureType::DEVICE_GROUP_PRESENT_CAPABILITIES_KHR
        || !output.p_next.is_null()
    {
        return UNSUPPORTED;
    }
    if let Err(error) = with_device(device, |_| Ok(())) {
        return error;
    }
    output.present_mask = [0; vk::MAX_DEVICE_GROUP_SIZE];
    output.present_mask[0] = 1;
    output.modes = vk::DeviceGroupPresentModeFlagsKHR::LOCAL;
    vk::Result::SUCCESS
}

#[cfg(target_os = "scarlet")]
pub(crate) unsafe extern "system" fn device_group_surface_present_modes(
    device: vk::Device,
    surface: vk::SurfaceKHR,
    output: *mut vk::DeviceGroupPresentModeFlagsKHR,
) -> vk::Result {
    if output.is_null() || !surfaces().contains_key(&surface) {
        return INVALID;
    }
    if let Err(error) = with_device(device, |_| Ok(())) {
        return error;
    }
    *output = vk::DeviceGroupPresentModeFlagsKHR::LOCAL;
    vk::Result::SUCCESS
}

#[cfg(target_os = "scarlet")]
unsafe extern "system" fn physical_present_rectangles(
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    count: *mut u32,
    output: *mut vk::Rect2D,
) -> vk::Result {
    let surface = match surface_for_physical(physical, surface) {
        Ok(surface) => surface,
        Err(error) => return error,
    };
    let extent = match surface.window.size() {
        Ok(extent) => extent,
        Err(error) => return error,
    };
    enumerate(
        &[vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent,
        }],
        count,
        output,
    )
}

#[cfg(test)]
mod presentation_tests {
    use super::*;

    #[test]
    fn present_without_wait_semaphores_reaches_queue_validation() {
        let chains = [vk::SwapchainKHR::null()];
        let indices = [0];
        let info = vk::PresentInfoKHR::default()
            .swapchains(&chains)
            .image_indices(&indices);
        assert!(info.p_wait_semaphores.is_null());
        // A null, zero-length wait list is legal. An invalid queue is rejected
        // after parsing it rather than constructing an invalid Rust slice.
        assert_eq!(
            unsafe { queue_present(vk::Queue::null(), &info) },
            vk::Result::ERROR_DEVICE_LOST
        );
    }
}
