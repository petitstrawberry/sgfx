//! Loader-facing instance and physical-device ABI for the experimental SGFX ICD.
//!
//! The API version describes the entry-point ABI, not Vulkan conformance. Unsupported
//! features, extensions, formats, and image configurations are never advertised.

use ash::vk::{self, Handle};
use sgfx::driver::{Adapter, DeviceType};
use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

const LOADER_MAGIC: usize = 0x01cd_c0de;

// The loader replaces this first word with its own dispatch table pointer.
#[repr(C)]
struct InstanceObject {
    loader_word: UnsafeCell<usize>,
}

#[repr(C)]
struct PhysicalObject {
    loader_word: UnsafeCell<usize>,
}

struct InstanceRecord {
    api_version: u32,
    #[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
    egl_presentation: bool,
    _instance: Box<InstanceObject>,
    physical_devices: Vec<PhysicalRecord>,
}

struct PhysicalRecord {
    object: Box<PhysicalObject>,
}

impl PhysicalRecord {
    fn id(&self) -> usize {
        std::ptr::from_ref(self.object.as_ref()) as usize
    }
}

#[derive(Default)]
struct Instances {
    instances: HashMap<usize, InstanceRecord>,
    physical_devices: HashMap<usize, Adapter>,
    physical_owners: HashMap<usize, usize>,
}

fn instances() -> MutexGuard<'static, Instances> {
    static INSTANCES: OnceLock<Mutex<Instances>> = OnceLock::new();
    INSTANCES
        .get_or_init(|| Mutex::new(Instances::default()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

// Without negotiation, the legacy loader interface requires API-version checks.
static LOADER_INTERFACE: AtomicU32 = AtomicU32::new(1);

pub(crate) fn physical_valid(physical: vk::PhysicalDevice) -> bool {
    instances()
        .physical_devices
        .contains_key(&(physical.as_raw() as usize))
}

pub(crate) fn physical_adapter(physical: vk::PhysicalDevice) -> Option<Adapter> {
    instances()
        .physical_devices
        .get(&(physical.as_raw() as usize))
        .cloned()
}

pub(crate) fn instance_valid(instance: vk::Instance) -> bool {
    instances()
        .instances
        .contains_key(&(instance.as_raw() as usize))
}

#[cfg(any(
    target_os = "scarlet",
    target_os = "macos",
    all(target_os = "linux", feature = "scarlet-wsi")
))]
pub(crate) fn physical_instance(physical: vk::PhysicalDevice) -> Option<usize> {
    instances()
        .physical_owners
        .get(&(physical.as_raw() as usize))
        .copied()
}

/// Whether this instance serves EGL through Mesa Zink. eglSwapBuffers must
/// commit the wl_surface before it returns: toolkits change the buffer scale,
/// window geometry and configure acknowledgement around that commit.
#[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
pub(crate) fn egl_presentation(physical: vk::PhysicalDevice) -> bool {
    let instances = instances();
    instances
        .physical_owners
        .get(&(physical.as_raw() as usize))
        .and_then(|owner| instances.instances.get(owner))
        .is_some_and(|instance| instance.egl_presentation)
}

/// Negotiate a loader interface with dispatchable-object initialization support.
///
/// # Safety
/// `version` must point to a writable loader interface version.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(
    version: *mut u32,
) -> vk::Result {
    if version.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let supported = unsafe { *version }.min(5);
    if supported < 2 {
        return vk::Result::ERROR_INCOMPATIBLE_DRIVER;
    }
    unsafe { *version = supported };
    LOADER_INTERFACE.store(supported, Ordering::Relaxed);
    vk::Result::SUCCESS
}

/// Return the entry points understood by this ICD.
///
/// # Safety
/// `name` must be null or point to a valid, nul-terminated entry-point name.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    unsafe { get_instance_proc_addr(instance, name) }
}

/// Return physical-device extension entry points supported by this ICD.
///
/// # Safety
/// The arguments follow the Vulkan loader's physical-device lookup ABI.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn vk_icdGetPhysicalDeviceProcAddr(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if name.is_null() || !instance_valid(instance) {
        return None;
    }
    #[cfg(any(
        target_os = "scarlet",
        target_os = "macos",
        all(target_os = "linux", feature = "scarlet-wsi")
    ))]
    {
        let name = unsafe { CStr::from_ptr(name) };
        let function =
            crate::wsi::lookup_physical(name).or_else(|| crate::properties2::lookup(name));
        #[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
        let function = function
            .or_else(|| crate::display::lookup(name))
            .or_else(|| crate::linux_wsi::lookup(name));
        #[cfg(target_os = "scarlet")]
        let function = function.or_else(|| crate::scarlet_surface::lookup_physical(name));
        function
    }
    #[cfg(not(any(
        target_os = "scarlet",
        target_os = "macos",
        all(target_os = "linux", feature = "scarlet-wsi")
    )))]
    None
}

// Assigning the declared Vulkan signature before erasure catches ABI mismatches.
macro_rules! procedure {
    ($function:expr, $signature:ty) => {{
        let function: $signature = $function;
        Some(unsafe { std::mem::transmute::<$signature, unsafe extern "system" fn()>(function) })
    }};
}

pub(crate) unsafe extern "system" fn get_instance_proc_addr(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if name.is_null() {
        return None;
    }
    let name = unsafe { CStr::from_ptr(name) };
    // Only global commands are visible before instance creation.
    match name.to_bytes() {
        b"vkEnumerateInstanceVersion" => {
            return procedure!(
                enumerate_instance_version,
                vk::PFN_vkEnumerateInstanceVersion
            );
        }
        b"vkCreateInstance" => return procedure!(create_instance, vk::PFN_vkCreateInstance),
        b"vkEnumerateInstanceExtensionProperties" => {
            return procedure!(
                enumerate_instance_extension_properties,
                vk::PFN_vkEnumerateInstanceExtensionProperties
            );
        }
        b"vkEnumerateInstanceLayerProperties" => {
            return procedure!(
                enumerate_instance_layer_properties,
                vk::PFN_vkEnumerateInstanceLayerProperties
            );
        }
        b"vkGetInstanceProcAddr" => {
            return procedure!(get_instance_proc_addr, vk::PFN_vkGetInstanceProcAddr);
        }
        _ => {}
    }
    if !instances()
        .instances
        .contains_key(&(instance.as_raw() as usize))
    {
        return None;
    }
    match name.to_bytes() {
        b"vkEnumeratePhysicalDeviceGroups" => {
            if instances().instances[&(instance.as_raw() as usize)].api_version
                < vk::API_VERSION_1_1
            {
                return None;
            }
            procedure!(
                enumerate_physical_device_groups,
                vk::PFN_vkEnumeratePhysicalDeviceGroups
            )
        }
        b"vkDestroyInstance" => procedure!(destroy_instance, vk::PFN_vkDestroyInstance),
        b"vkEnumeratePhysicalDevices" => {
            procedure!(
                enumerate_physical_devices,
                vk::PFN_vkEnumeratePhysicalDevices
            )
        }
        b"vkGetPhysicalDeviceFeatures" => procedure!(
            get_physical_device_features,
            vk::PFN_vkGetPhysicalDeviceFeatures
        ),
        b"vkGetPhysicalDeviceProperties" => procedure!(
            get_physical_device_properties,
            vk::PFN_vkGetPhysicalDeviceProperties
        ),
        b"vkGetPhysicalDeviceMemoryProperties" => procedure!(
            get_physical_device_memory_properties,
            vk::PFN_vkGetPhysicalDeviceMemoryProperties
        ),
        b"vkGetPhysicalDeviceQueueFamilyProperties" => procedure!(
            get_physical_device_queue_family_properties,
            vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties
        ),
        b"vkGetPhysicalDeviceFormatProperties" => procedure!(
            get_physical_device_format_properties,
            vk::PFN_vkGetPhysicalDeviceFormatProperties
        ),
        b"vkGetPhysicalDeviceImageFormatProperties" => procedure!(
            get_physical_device_image_format_properties,
            vk::PFN_vkGetPhysicalDeviceImageFormatProperties
        ),
        b"vkGetPhysicalDeviceSparseImageFormatProperties" => procedure!(
            get_physical_device_sparse_image_format_properties,
            vk::PFN_vkGetPhysicalDeviceSparseImageFormatProperties
        ),
        b"vkEnumerateDeviceExtensionProperties" => procedure!(
            enumerate_device_extension_properties,
            vk::PFN_vkEnumerateDeviceExtensionProperties
        ),
        b"vkEnumerateDeviceLayerProperties" => procedure!(
            enumerate_device_layer_properties,
            vk::PFN_vkEnumerateDeviceLayerProperties
        ),
        #[cfg(target_os = "macos")]
        b"vkCreateMetalSurfaceEXT" => {
            procedure!(
                crate::wsi::create_metal_surface,
                vk::PFN_vkCreateMetalSurfaceEXT
            )
        }
        #[cfg(target_os = "macos")]
        b"vkCreateMacOSSurfaceMVK" => procedure!(
            crate::wsi::create_macos_surface,
            vk::PFN_vkCreateMacOSSurfaceMVK
        ),
        #[cfg(any(
            target_os = "scarlet",
            target_os = "macos",
            all(target_os = "linux", feature = "scarlet-wsi")
        ))]
        b"vkDestroySurfaceKHR" => {
            procedure!(crate::wsi::destroy_surface, vk::PFN_vkDestroySurfaceKHR)
        }
        #[cfg(any(
            target_os = "scarlet",
            target_os = "macos",
            all(target_os = "linux", feature = "scarlet-wsi")
        ))]
        b"vkGetPhysicalDeviceSurfaceSupportKHR" => procedure!(
            crate::wsi::get_physical_device_surface_support,
            vk::PFN_vkGetPhysicalDeviceSurfaceSupportKHR
        ),
        #[cfg(any(
            target_os = "scarlet",
            target_os = "macos",
            all(target_os = "linux", feature = "scarlet-wsi")
        ))]
        b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR" => procedure!(
            crate::wsi::get_physical_device_surface_capabilities,
            vk::PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR
        ),
        #[cfg(any(
            target_os = "scarlet",
            target_os = "macos",
            all(target_os = "linux", feature = "scarlet-wsi")
        ))]
        b"vkGetPhysicalDeviceSurfaceFormatsKHR" => procedure!(
            crate::wsi::get_physical_device_surface_formats,
            vk::PFN_vkGetPhysicalDeviceSurfaceFormatsKHR
        ),
        #[cfg(any(
            target_os = "scarlet",
            target_os = "macos",
            all(target_os = "linux", feature = "scarlet-wsi")
        ))]
        b"vkGetPhysicalDeviceSurfacePresentModesKHR" => procedure!(
            crate::wsi::get_physical_device_surface_present_modes,
            vk::PFN_vkGetPhysicalDeviceSurfacePresentModesKHR
        ),
        _ => {
            if crate::properties2::is_core(name)
                && instances().instances[&(instance.as_raw() as usize)].api_version
                    < vk::API_VERSION_1_1
            {
                return None;
            }
            if let Some(function) = crate::properties2::lookup(name) {
                return Some(function);
            }
            #[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
            if let Some(function) = crate::display::lookup(name) {
                return Some(function);
            }
            #[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
            if let Some(function) = crate::linux_wsi::lookup(name) {
                return Some(function);
            }
            #[cfg(target_os = "scarlet")]
            if let Some(function) =
                crate::scarlet_surface::lookup(name).or_else(|| crate::wsi::lookup_physical(name))
            {
                return Some(function);
            }
            crate::api::lookup_device(name)
        }
    }
}

unsafe extern "system" fn enumerate_physical_device_groups(
    instance: vk::Instance,
    count: *mut u32,
    output: *mut vk::PhysicalDeviceGroupProperties<'_>,
) -> vk::Result {
    if count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let registry = instances();
    let Some(record) = registry.instances.get(&(instance.as_raw() as usize)) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let total = record.physical_devices.len() as u32;
    if output.is_null() {
        *count = total;
        return vk::Result::SUCCESS;
    }
    let capacity = *count;
    for (index, physical) in record
        .physical_devices
        .iter()
        .take(capacity as usize)
        .enumerate()
    {
        let out = &mut *output.add(index);
        out.physical_device_count = 1;
        out.physical_devices = [vk::PhysicalDevice::null(); vk::MAX_DEVICE_GROUP_SIZE];
        out.physical_devices[0] = vk::PhysicalDevice::from_raw(physical.id() as u64);
        out.subset_allocation = vk::FALSE;
    }
    *count = capacity.min(total);
    if capacity < total {
        vk::Result::INCOMPLETE
    } else {
        vk::Result::SUCCESS
    }
}

unsafe extern "system" fn enumerate_instance_version(out: *mut u32) -> vk::Result {
    let Some(out) = out.as_mut() else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    *out = vk::API_VERSION_1_2;
    vk::Result::SUCCESS
}

pub(crate) unsafe extern "system" fn create_instance(
    info: *const vk::InstanceCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    output: *mut vk::Instance,
) -> vk::Result {
    if output.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    unsafe { *output = vk::Instance::null() };
    if info.is_null() || !allocator.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let info = unsafe { &*info };
    if info.s_type != vk::StructureType::INSTANCE_CREATE_INFO {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if info.enabled_layer_count != 0 {
        return vk::Result::ERROR_LAYER_NOT_PRESENT;
    }
    let extensions = match enabled_instance_extensions(info) {
        Ok(extensions) => extensions,
        Err(error) => return error,
    };
    let portability = extensions.contains(&vk::KHR_PORTABILITY_ENUMERATION_NAME);
    let allowed_flags = if portability {
        vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR
    } else {
        vk::InstanceCreateFlags::empty()
    };
    if !allowed_flags.contains(info.flags) {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    }
    // Loader-owned pNext structures may accompany creation. The supported
    // instance extensions do not add application records consumed here.
    if !info.p_application_info.is_null() && LOADER_INTERFACE.load(Ordering::Relaxed) < 5 {
        let version = unsafe { (*info.p_application_info).api_version };
        if version != 0
            && (vk::api_version_variant(version) != 0
                || vk::api_version_major(version) != 1
                || vk::api_version_minor(version) > 2)
        {
            return vk::Result::ERROR_INCOMPATIBLE_DRIVER;
        }
    }
    let sgfx_instance = match sgfx::driver::Instance::new() {
        Ok(instance) => instance,
        Err(_) => return vk::Result::ERROR_INITIALIZATION_FAILED,
    };
    let instance = Box::new(InstanceObject {
        loader_word: UnsafeCell::new(LOADER_MAGIC),
    });
    let instance_id = std::ptr::from_ref(instance.as_ref()) as usize;
    let physical_devices: Vec<_> = sgfx_instance
        .adapters()
        .iter()
        .map(|_| PhysicalRecord {
            object: Box::new(PhysicalObject {
                loader_word: UnsafeCell::new(LOADER_MAGIC),
            }),
        })
        .collect();
    let api_version = info
        .p_application_info
        .as_ref()
        .map_or(vk::API_VERSION_1_0, |info| {
            info.api_version
                .clamp(vk::API_VERSION_1_0, vk::API_VERSION_1_2)
        });
    #[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
    let egl_presentation = info.p_application_info.as_ref().is_some_and(|info| {
        !info.p_engine_name.is_null() && CStr::from_ptr(info.p_engine_name) == c"mesa zink"
    });
    let record = InstanceRecord {
        api_version,
        #[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
        egl_presentation,
        _instance: instance,
        physical_devices,
    };
    let mut registry = instances();
    for (physical, adapter) in record
        .physical_devices
        .iter()
        .zip(sgfx_instance.adapters().iter().cloned())
    {
        registry.physical_devices.insert(physical.id(), adapter);
        registry.physical_owners.insert(physical.id(), instance_id);
    }
    registry.instances.insert(instance_id, record);
    unsafe { *output = vk::Instance::from_raw(instance_id as u64) };
    vk::Result::SUCCESS
}

pub(crate) unsafe extern "system" fn destroy_instance(
    instance: vk::Instance,
    _allocator: *const vk::AllocationCallbacks<'_>,
) {
    let mut registry = instances();
    if let Some(record) = registry.instances.remove(&(instance.as_raw() as usize)) {
        for physical in &record.physical_devices {
            registry.physical_devices.remove(&physical.id());
            registry.physical_owners.remove(&physical.id());
        }
    }
    #[cfg(any(
        target_os = "scarlet",
        target_os = "macos",
        all(target_os = "linux", feature = "scarlet-wsi")
    ))]
    crate::wsi::destroy_instance_surfaces(instance);
}

pub(crate) unsafe extern "system" fn enumerate_physical_devices(
    instance: vk::Instance,
    count: *mut u32,
    output: *mut vk::PhysicalDevice,
) -> vk::Result {
    if count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let registry = instances();
    let Some(record) = registry.instances.get(&(instance.as_raw() as usize)) else {
        unsafe { *count = 0 };
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let available = record.physical_devices.len();
    if output.is_null() {
        unsafe { *count = available as u32 };
        return vk::Result::SUCCESS;
    }
    let capacity = unsafe { *count } as usize;
    let written = capacity.min(available);
    for (index, physical) in record.physical_devices.iter().take(written).enumerate() {
        unsafe {
            *output.add(index) = vk::PhysicalDevice::from_raw(physical.id() as u64);
        }
    }
    unsafe { *count = written as u32 };
    if written < available {
        vk::Result::INCOMPLETE
    } else {
        vk::Result::SUCCESS
    }
}

fn instance_extensions() -> &'static [(&'static CStr, u32)] {
    #[cfg(target_os = "scarlet")]
    {
        &[
            (vk::KHR_SURFACE_NAME, vk::KHR_SURFACE_SPEC_VERSION),
            (crate::scarlet_surface::INSTANCE_EXTENSION_NAME, 1),
        ]
    }

    #[cfg(target_os = "macos")]
    {
        &[
            (vk::KHR_SURFACE_NAME, vk::KHR_SURFACE_SPEC_VERSION),
            (
                vk::MVK_MACOS_SURFACE_NAME,
                vk::MVK_MACOS_SURFACE_SPEC_VERSION,
            ),
            (
                vk::EXT_METAL_SURFACE_NAME,
                vk::EXT_METAL_SURFACE_SPEC_VERSION,
            ),
            (
                vk::KHR_PORTABILITY_ENUMERATION_NAME,
                vk::KHR_PORTABILITY_ENUMERATION_SPEC_VERSION,
            ),
        ]
    }
    #[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
    {
        &[
            (vk::KHR_SURFACE_NAME, vk::KHR_SURFACE_SPEC_VERSION),
            (vk::KHR_DISPLAY_NAME, vk::KHR_DISPLAY_SPEC_VERSION),
            (
                vk::KHR_WAYLAND_SURFACE_NAME,
                vk::KHR_WAYLAND_SURFACE_SPEC_VERSION,
            ),
            (
                vk::KHR_GET_PHYSICAL_DEVICE_PROPERTIES2_NAME,
                vk::KHR_GET_PHYSICAL_DEVICE_PROPERTIES2_SPEC_VERSION,
            ),
            (
                vk::KHR_EXTERNAL_MEMORY_CAPABILITIES_NAME,
                vk::KHR_EXTERNAL_MEMORY_CAPABILITIES_SPEC_VERSION,
            ),
        ]
    }
    #[cfg(not(any(
        target_os = "scarlet",
        target_os = "macos",
        all(target_os = "linux", feature = "scarlet-wsi")
    )))]
    &[]
}

fn device_extensions() -> &'static [(&'static CStr, u32)] {
    #[cfg(any(target_os = "macos", all(target_os = "linux", feature = "scarlet-wsi")))]
    {
        &[
            (vk::KHR_SWAPCHAIN_NAME, vk::KHR_SWAPCHAIN_SPEC_VERSION),
            #[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
            (vk::KHR_MAINTENANCE1_NAME, vk::KHR_MAINTENANCE1_SPEC_VERSION),
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            (vk::KHR_MAINTENANCE2_NAME, vk::KHR_MAINTENANCE2_SPEC_VERSION),
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            (vk::KHR_MULTIVIEW_NAME, vk::KHR_MULTIVIEW_SPEC_VERSION),
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            (
                vk::KHR_CREATE_RENDERPASS2_NAME,
                vk::KHR_CREATE_RENDERPASS2_SPEC_VERSION,
            ),
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            (
                vk::KHR_IMAGELESS_FRAMEBUFFER_NAME,
                vk::KHR_IMAGELESS_FRAMEBUFFER_SPEC_VERSION,
            ),
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            (
                vk::KHR_IMAGE_FORMAT_LIST_NAME,
                vk::KHR_IMAGE_FORMAT_LIST_SPEC_VERSION,
            ),
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            (
                vk::KHR_DESCRIPTOR_UPDATE_TEMPLATE_NAME,
                vk::KHR_DESCRIPTOR_UPDATE_TEMPLATE_SPEC_VERSION,
            ),
            (
                vk::KHR_TIMELINE_SEMAPHORE_NAME,
                vk::KHR_TIMELINE_SEMAPHORE_SPEC_VERSION,
            ),
            (
                vk::KHR_SYNCHRONIZATION2_NAME,
                vk::KHR_SYNCHRONIZATION2_SPEC_VERSION,
            ),
            (
                vk::KHR_DYNAMIC_RENDERING_NAME,
                vk::KHR_DYNAMIC_RENDERING_SPEC_VERSION,
            ),
            (
                vk::KHR_DRAW_INDIRECT_COUNT_NAME,
                vk::KHR_DRAW_INDIRECT_COUNT_SPEC_VERSION,
            ),
            (
                vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME,
                vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_SPEC_VERSION,
            ),
            (
                vk::KHR_PUSH_DESCRIPTOR_NAME,
                vk::KHR_PUSH_DESCRIPTOR_SPEC_VERSION,
            ),
            (
                vk::EXT_HOST_QUERY_RESET_NAME,
                vk::EXT_HOST_QUERY_RESET_SPEC_VERSION,
            ),
            (
                vk::EXT_DEPTH_CLIP_ENABLE_NAME,
                vk::EXT_DEPTH_CLIP_ENABLE_SPEC_VERSION,
            ),
            (
                vk::EXT_CUSTOM_BORDER_COLOR_NAME,
                vk::EXT_CUSTOM_BORDER_COLOR_SPEC_VERSION,
            ),
            (
                vk::EXT_NON_SEAMLESS_CUBE_MAP_NAME,
                vk::EXT_NON_SEAMLESS_CUBE_MAP_SPEC_VERSION,
            ),
        ]
    }
    #[cfg(target_os = "scarlet")]
    {
        &[
            (
                vk::KHR_PUSH_DESCRIPTOR_NAME,
                vk::KHR_PUSH_DESCRIPTOR_SPEC_VERSION,
            ),
            (
                vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME,
                vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_SPEC_VERSION,
            ),
            (crate::scarlet_image::DEVICE_EXTENSION_NAME, 1),
            (vk::KHR_SWAPCHAIN_NAME, vk::KHR_SWAPCHAIN_SPEC_VERSION),
            (vk::KHR_MAINTENANCE1_NAME, vk::KHR_MAINTENANCE1_SPEC_VERSION),
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            (vk::KHR_MAINTENANCE2_NAME, vk::KHR_MAINTENANCE2_SPEC_VERSION),
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            (vk::KHR_MULTIVIEW_NAME, vk::KHR_MULTIVIEW_SPEC_VERSION),
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            (
                vk::KHR_CREATE_RENDERPASS2_NAME,
                vk::KHR_CREATE_RENDERPASS2_SPEC_VERSION,
            ),
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            (
                vk::KHR_IMAGELESS_FRAMEBUFFER_NAME,
                vk::KHR_IMAGELESS_FRAMEBUFFER_SPEC_VERSION,
            ),
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            (
                vk::KHR_IMAGE_FORMAT_LIST_NAME,
                vk::KHR_IMAGE_FORMAT_LIST_SPEC_VERSION,
            ),
            #[cfg(any(
                target_os = "scarlet",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            (
                vk::KHR_DESCRIPTOR_UPDATE_TEMPLATE_NAME,
                vk::KHR_DESCRIPTOR_UPDATE_TEMPLATE_SPEC_VERSION,
            ),
            (
                vk::KHR_TIMELINE_SEMAPHORE_NAME,
                vk::KHR_TIMELINE_SEMAPHORE_SPEC_VERSION,
            ),
            (
                vk::KHR_SYNCHRONIZATION2_NAME,
                vk::KHR_SYNCHRONIZATION2_SPEC_VERSION,
            ),
            (
                vk::KHR_DYNAMIC_RENDERING_NAME,
                vk::KHR_DYNAMIC_RENDERING_SPEC_VERSION,
            ),
            (
                vk::KHR_DRAW_INDIRECT_COUNT_NAME,
                vk::KHR_DRAW_INDIRECT_COUNT_SPEC_VERSION,
            ),
            (
                vk::EXT_HOST_QUERY_RESET_NAME,
                vk::EXT_HOST_QUERY_RESET_SPEC_VERSION,
            ),
            (
                vk::EXT_DEPTH_CLIP_ENABLE_NAME,
                vk::EXT_DEPTH_CLIP_ENABLE_SPEC_VERSION,
            ),
            (
                vk::EXT_CUSTOM_BORDER_COLOR_NAME,
                vk::EXT_CUSTOM_BORDER_COLOR_SPEC_VERSION,
            ),
            (
                vk::EXT_NON_SEAMLESS_CUBE_MAP_NAME,
                vk::EXT_NON_SEAMLESS_CUBE_MAP_SPEC_VERSION,
            ),
        ]
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "scarlet",
        all(target_os = "linux", feature = "scarlet-wsi")
    )))]
    &[
        (
            vk::KHR_TIMELINE_SEMAPHORE_NAME,
            vk::KHR_TIMELINE_SEMAPHORE_SPEC_VERSION,
        ),
        (
            vk::KHR_SYNCHRONIZATION2_NAME,
            vk::KHR_SYNCHRONIZATION2_SPEC_VERSION,
        ),
    ]
}

unsafe fn enabled_instance_extensions<'a>(
    info: &'a vk::InstanceCreateInfo<'_>,
) -> Result<Vec<&'a CStr>, vk::Result> {
    if info.enabled_extension_count > 64
        || (info.enabled_extension_count != 0 && info.pp_enabled_extension_names.is_null())
    {
        return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
    }
    let names = if info.enabled_extension_count == 0 {
        &[][..]
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.pp_enabled_extension_names,
                info.enabled_extension_count as usize,
            )
        }
    };
    let mut extensions = Vec::with_capacity(names.len());
    for &name in names {
        if name.is_null() {
            return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
        }
        let name = unsafe { CStr::from_ptr(name) };
        if !instance_extensions()
            .iter()
            .any(|(supported, _)| *supported == name)
        {
            return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
        }
        extensions.push(name);
    }
    Ok(extensions)
}

unsafe fn enumerate_extensions(
    extensions: &[(&CStr, u32)],
    count: *mut u32,
    output: *mut vk::ExtensionProperties,
) -> vk::Result {
    if count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if output.is_null() {
        unsafe { *count = extensions.len() as u32 };
        return vk::Result::SUCCESS;
    }
    let capacity = unsafe { *count } as usize;
    let written = capacity.min(extensions.len());
    for (index, (name, version)) in extensions.iter().take(written).enumerate() {
        let mut property = vk::ExtensionProperties {
            spec_version: *version,
            ..Default::default()
        };
        let bytes = name.to_bytes_with_nul();
        for (slot, byte) in property.extension_name.iter_mut().zip(bytes) {
            *slot = *byte as c_char;
        }
        unsafe { *output.add(index) = property };
    }
    unsafe { *count = written as u32 };
    if written < extensions.len() {
        vk::Result::INCOMPLETE
    } else {
        vk::Result::SUCCESS
    }
}

unsafe extern "system" fn enumerate_instance_extension_properties(
    layer: *const c_char,
    count: *mut u32,
    output: *mut vk::ExtensionProperties,
) -> vk::Result {
    if !layer.is_null() {
        if !count.is_null() {
            unsafe { *count = 0 };
        }
        return vk::Result::ERROR_LAYER_NOT_PRESENT;
    }
    unsafe { enumerate_extensions(instance_extensions(), count, output) }
}

unsafe extern "system" fn enumerate_instance_layer_properties(
    count: *mut u32,
    _output: *mut vk::LayerProperties,
) -> vk::Result {
    if count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    unsafe { *count = 0 };
    vk::Result::SUCCESS
}

unsafe extern "system" fn enumerate_device_extension_properties(
    physical: vk::PhysicalDevice,
    layer: *const c_char,
    count: *mut u32,
    output: *mut vk::ExtensionProperties,
) -> vk::Result {
    if !physical_valid(physical) {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if !layer.is_null() {
        if !count.is_null() {
            unsafe { *count = 0 };
        }
        return vk::Result::ERROR_LAYER_NOT_PRESENT;
    }
    unsafe { enumerate_extensions(device_extensions(), count, output) }
}

unsafe extern "system" fn enumerate_device_layer_properties(
    physical: vk::PhysicalDevice,
    count: *mut u32,
    output: *mut vk::LayerProperties,
) -> vk::Result {
    if !physical_valid(physical) {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    unsafe { enumerate_instance_layer_properties(count, output) }
}

pub(crate) unsafe extern "system" fn get_physical_device_features(
    physical: vk::PhysicalDevice,
    output: *mut vk::PhysicalDeviceFeatures,
) {
    if !output.is_null() {
        let mut features = vk::PhysicalDeviceFeatures::default();
        if let Some(adapter) = physical_adapter(physical) {
            let capabilities = adapter.capabilities();
            features.sampler_anisotropy = u32::from(capabilities.supports_anisotropy_16());
            features.depth_clamp = u32::from(capabilities.supports_depth_clamp());
            features.logic_op = u32::from(capabilities.supports_logic_ops());
            features.fill_mode_non_solid = features.logic_op;
            features.occlusion_query_precise = u32::from(adapter.query_support() & 2 != 0);
            features.pipeline_statistics_query = u32::from(adapter.query_support() & 4 != 0);
            features.multi_draw_indirect = u32::from(capabilities.supports_programmable_graphics());
            features.draw_indirect_first_instance = features.multi_draw_indirect;
            // The Scarlet VirGL backend preserves each color target's blend
            // state, including separate RGB/alpha equations and write masks.
            // Do not infer this support for other backends from their limits.
            features.independent_blend = u32::from(
                adapter.info().backend() == sgfx::BackendKind::ScarletVirgl
                    && capabilities.supports_programmable_graphics()
                    && capabilities.limits().max_color_attachments > 1,
            );
        }
        unsafe { *output = features };
    }
}

pub(crate) unsafe extern "system" fn get_physical_device_properties(
    physical: vk::PhysicalDevice,
    output: *mut vk::PhysicalDeviceProperties,
) {
    if output.is_null() {
        return;
    }
    let mut properties = vk::PhysicalDeviceProperties::default();
    if let Some(adapter) = physical_adapter(physical) {
        let info = adapter.info();
        let capabilities = adapter.capabilities();
        let limits = capabilities.limits();
        properties.api_version =
            if cfg!(target_os = "scarlet") && info.backend() == sgfx::BackendKind::ScarletVirgl {
                if capabilities.supports_shader_draw_parameters()
                    && capabilities.supports_vertex_divisors()
                    && capabilities.supports_anisotropy_16()
                    && capabilities.supports_compute()
                    && capabilities.supports_depth_transfers()
                {
                    vk::API_VERSION_1_2
                } else {
                    vk::API_VERSION_1_1
                }
            } else {
                vk::API_VERSION_1_0
            };
        properties.driver_version = vk::make_api_version(0, 0, 1, 0);
        properties.vendor_id = info.vendor_id();
        properties.device_id = info.device_id();
        properties.device_type = match info.device_type() {
            DeviceType::Integrated => vk::PhysicalDeviceType::INTEGRATED_GPU,
            DeviceType::Discrete => vk::PhysicalDeviceType::DISCRETE_GPU,
            DeviceType::Cpu => vk::PhysicalDeviceType::CPU,
            DeviceType::Virtual => vk::PhysicalDeviceType::VIRTUAL_GPU,
            DeviceType::Other => vk::PhysicalDeviceType::OTHER,
        };
        let name = format!("SGFX Vulkan ({})", info.name());
        let name_capacity = properties.device_name.len().saturating_sub(1);
        for (slot, byte) in properties
            .device_name
            .iter_mut()
            .take(name_capacity)
            .zip(name.bytes())
        {
            *slot = byte as c_char;
        }
        properties.pipeline_cache_uuid = *b"sgfx-headless-v1";
        let storage_buffers = capabilities.supports_storage_buffers();
        let compute = capabilities.supports_compute();
        let graphics = capabilities.supports_graphics();
        properties.limits = vk::PhysicalDeviceLimits {
            max_sampler_anisotropy: if capabilities.supports_anisotropy_16() {
                16.0
            } else {
                1.0
            },
            max_draw_indirect_count: 4096,
            max_sampler_lod_bias: if capabilities.supports_extended_draw_state() {
                16.0
            } else {
                0.0
            },
            timestamp_period: if adapter.supports_timestamps() {
                1.0
            } else {
                0.0
            },
            timestamp_compute_and_graphics: u32::from(adapter.supports_timestamps()),
            max_image_dimension1_d: if info.backend() == sgfx::BackendKind::ScarletVirgl {
                limits
                    .max_image_dimension_2d
                    .min(crate::images::MAX_IMAGE_DIMENSION)
            } else {
                0
            },
            max_image_dimension2_d: limits
                .max_image_dimension_2d
                .min(crate::images::MAX_IMAGE_DIMENSION),
            max_image_array_layers: limits.max_image_array_layers,
            max_image_dimension_cube: if limits.max_image_array_layers >= 6 {
                limits
                    .max_image_dimension_2d
                    .min(crate::images::MAX_IMAGE_DIMENSION)
            } else {
                0
            },
            max_uniform_buffer_range: limits.max_uniform_buffer_range,
            // Format feature bits separately decide which texel-view formats
            // are shader-accessible. Bound view metadata uses this byte budget.
            max_texel_buffer_elements: limits.max_storage_buffer_range / 4,
            max_storage_buffer_range: if storage_buffers {
                limits.max_storage_buffer_range
            } else {
                0
            },
            max_memory_allocation_count: crate::resources::MAX_MEMORY_ALLOCATIONS as u32,
            buffer_image_granularity: 256,
            max_bound_descriptor_sets: limits.max_bound_descriptor_sets,
            max_per_stage_descriptor_input_attachments: if capabilities
                .supports_typed_texture_views()
            {
                8
            } else {
                0
            },
            max_descriptor_set_input_attachments: if capabilities.supports_typed_texture_views() {
                8
            } else {
                0
            },
            max_per_stage_descriptor_samplers: if graphics { 16 } else { 0 },
            max_per_stage_descriptor_sampled_images: if graphics { 16 } else { 0 },
            max_descriptor_set_samplers: if graphics { 16 } else { 0 },
            max_descriptor_set_sampled_images: if graphics { 16 } else { 0 },
            max_per_stage_descriptor_storage_images: limits.max_storage_images_per_stage,
            max_descriptor_set_storage_images: limits.max_storage_images_per_stage,
            max_per_stage_descriptor_uniform_buffers: limits.max_uniform_buffers_per_stage,
            max_per_stage_descriptor_storage_buffers: if storage_buffers {
                limits.max_storage_buffers_per_stage
            } else {
                0
            },
            max_per_stage_resources: limits
                .max_uniform_buffers_per_stage
                .saturating_add(limits.max_storage_buffers_per_stage)
                .saturating_add(limits.max_color_attachments),
            max_descriptor_set_uniform_buffers_dynamic: limits.max_uniform_buffers_per_stage,
            max_descriptor_set_storage_buffers_dynamic: if storage_buffers {
                limits.max_storage_buffers_per_stage
            } else {
                0
            },
            max_descriptor_set_uniform_buffers: limits.max_uniform_buffers_per_stage,
            max_descriptor_set_storage_buffers: if storage_buffers {
                limits.max_storage_buffers_per_stage
            } else {
                0
            },
            max_vertex_input_attributes: if graphics {
                limits.max_vertex_attributes
            } else {
                0
            },
            max_vertex_input_bindings: if capabilities.supports_vertex_buffers() {
                limits.max_vertex_buffers
            } else {
                0
            },
            max_vertex_input_attribute_offset: limits.max_vertex_buffer_stride.saturating_sub(1),
            max_vertex_input_binding_stride: limits.max_vertex_buffer_stride,
            max_draw_indexed_index_value: u32::MAX,
            max_push_constants_size: limits.max_push_constants_size,
            max_vertex_output_components: limits.max_inter_stage_components,
            max_fragment_input_components: limits.max_inter_stage_components,
            max_fragment_output_attachments: limits.max_color_attachments,
            max_fragment_combined_output_resources: limits.max_color_attachments.saturating_add(
                if storage_buffers {
                    limits.max_storage_buffers_per_stage
                } else {
                    0
                },
            ),
            max_compute_shared_memory_size: if compute {
                limits.max_compute_shared_memory_size
            } else {
                0
            },
            max_compute_work_group_count: if compute {
                limits.max_compute_work_group_count
            } else {
                [0; 3]
            },
            max_compute_work_group_invocations: if compute {
                limits.max_compute_work_group_invocations
            } else {
                0
            },
            max_compute_work_group_size: if compute {
                limits.max_compute_work_group_size
            } else {
                [0; 3]
            },
            sub_pixel_precision_bits: 4,
            sub_texel_precision_bits: 4,
            mipmap_precision_bits: 4,
            max_viewports: 1,
            max_viewport_dimensions: [limits
                .max_image_dimension_2d
                .min(crate::images::MAX_IMAGE_DIMENSION); 2],
            viewport_bounds_range: [-8192.0, 8191.0],
            min_memory_map_alignment: 8,
            min_uniform_buffer_offset_alignment: u64::from(
                limits.min_uniform_buffer_offset_alignment.max(16),
            ),
            min_texel_buffer_offset_alignment: u64::from(
                limits.min_storage_buffer_offset_alignment.max(4),
            ),
            min_storage_buffer_offset_alignment: u64::from(
                limits.min_storage_buffer_offset_alignment.max(4),
            ),
            max_framebuffer_width: limits
                .max_image_dimension_2d
                .min(crate::images::MAX_IMAGE_DIMENSION),
            max_framebuffer_height: limits
                .max_image_dimension_2d
                .min(crate::images::MAX_IMAGE_DIMENSION),
            max_framebuffer_layers: 1,
            framebuffer_color_sample_counts: vk::SampleCountFlags::TYPE_1,
            framebuffer_depth_sample_counts: vk::SampleCountFlags::TYPE_1,
            max_color_attachments: limits
                .max_color_attachments
                .min(sgfx::ir::MAX_COLOR_ATTACHMENTS as u32),
            max_sample_mask_words: 1,
            discrete_queue_priorities: 1,
            point_size_range: [1.0, 1.0],
            line_width_range: [1.0, 1.0],
            optimal_buffer_copy_offset_alignment: 4,
            optimal_buffer_copy_row_pitch_alignment: 256,
            non_coherent_atom_size: 1,
            ..Default::default()
        };
    }
    unsafe { *output = properties };
}

pub(crate) unsafe extern "system" fn get_physical_device_memory_properties(
    physical: vk::PhysicalDevice,
    output: *mut vk::PhysicalDeviceMemoryProperties,
) {
    if output.is_null() {
        return;
    }
    let mut properties = vk::PhysicalDeviceMemoryProperties::default();
    if physical_valid(physical) {
        properties.memory_type_count = 1;
        properties.memory_types[0] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 0,
        };
        properties.memory_heap_count = 1;
        properties.memory_heaps[0] = vk::MemoryHeap {
            size: crate::memory_budget::heap_size() as u64,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
    }
    unsafe { *output = properties };
}

pub(crate) unsafe extern "system" fn get_physical_device_queue_family_properties(
    physical: vk::PhysicalDevice,
    count: *mut u32,
    output: *mut vk::QueueFamilyProperties,
) {
    if count.is_null() {
        return;
    }
    let Some(adapter) = physical_adapter(physical) else {
        unsafe { *count = 0 };
        return;
    };
    if output.is_null() {
        unsafe { *count = 1 };
    } else if unsafe { *count } != 0 {
        let capabilities = adapter.capabilities();
        let mut queue_flags = vk::QueueFlags::empty();
        if capabilities.supports_graphics() {
            queue_flags |= vk::QueueFlags::GRAPHICS;
        }
        if capabilities.supports_compute() {
            queue_flags |= vk::QueueFlags::COMPUTE;
        }
        if capabilities.supports_transfer() {
            queue_flags |= vk::QueueFlags::TRANSFER;
        }
        unsafe {
            *output = vk::QueueFamilyProperties {
                queue_flags,
                queue_count: 1,
                timestamp_valid_bits: if physical_adapter(physical)
                    .is_some_and(|a| a.supports_timestamps())
                {
                    64
                } else {
                    0
                },
                min_image_transfer_granularity: vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
            };
            *count = 1;
        }
    }
}

pub(crate) unsafe extern "system" fn get_physical_device_format_properties(
    physical: vk::PhysicalDevice,
    format: vk::Format,
    output: *mut vk::FormatProperties,
) {
    if output.is_null() {
        return;
    }
    let mut properties = vk::FormatProperties::default();
    let Some(adapter) = physical_adapter(physical) else {
        unsafe { *output = properties };
        return;
    };
    let capabilities = adapter.capabilities();
    if matches!(
        format,
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32B32A32_SFLOAT
    ) && capabilities.supports_float_color()
    {
        properties.optimal_tiling_features = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
            | vk::FormatFeatureFlags::COLOR_ATTACHMENT
            | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND;
    }
    let srgb = matches!(
        format,
        vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
    );
    if srgb && !capabilities.supports_srgb_texture_views() {
        unsafe { *output = properties };
        return;
    }
    if (capabilities.supports_rgba8_color_attachment()
        && matches!(
            format,
            vk::Format::R8G8B8A8_UNORM
                | vk::Format::R8G8B8A8_SRGB
                | vk::Format::R8_UNORM
                | vk::Format::R8G8_UNORM
        ))
        || (capabilities.supports_bgra8_color_attachment()
            && matches!(
                format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
            ))
    {
        properties.optimal_tiling_features = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        if !srgb || capabilities.supports_srgb_color_attachments() {
            properties.optimal_tiling_features |= vk::FormatFeatureFlags::COLOR_ATTACHMENT
                | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND;
        }
    }
    if capabilities.supports_image_blits()
        && matches!(
            format,
            vk::Format::R8G8B8A8_UNORM
                | vk::Format::B8G8R8A8_UNORM
                | vk::Format::R8_UNORM
                | vk::Format::R8G8_UNORM
        )
    {
        properties.optimal_tiling_features |=
            vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST;
    }
    if capabilities.supports_depth32_attachment() && format == vk::Format::D32_SFLOAT {
        properties.optimal_tiling_features = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
            | if capabilities.supports_typed_texture_views() {
                vk::FormatFeatureFlags::SAMPLED_IMAGE
            } else {
                vk::FormatFeatureFlags::empty()
            };
    }
    if capabilities.supports_storage_images() && format == vk::Format::R8G8B8A8_UNORM {
        properties.optimal_tiling_features |= vk::FormatFeatureFlags::STORAGE_IMAGE;
    }
    #[cfg(any(
        target_os = "scarlet",
        all(target_os = "linux", feature = "scarlet-wsi")
    ))]
    for (usage, feature) in [
        (
            vk::ImageUsageFlags::TRANSFER_SRC,
            vk::FormatFeatureFlags::TRANSFER_SRC,
        ),
        (
            vk::ImageUsageFlags::TRANSFER_DST,
            vk::FormatFeatureFlags::TRANSFER_DST,
        ),
    ] {
        let mut image_properties = vk::ImageFormatProperties::default();
        if unsafe {
            get_physical_device_image_format_properties(
                physical,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                vk::ImageCreateFlags::empty(),
                &mut image_properties,
            )
        } == vk::Result::SUCCESS
        {
            properties.optimal_tiling_features |= feature;
        }
    }
    if capabilities.supports_storage_buffers()
        && matches!(
            format,
            vk::Format::R8_SINT
                | vk::Format::R32_SINT
                | vk::Format::R32_UINT
                | vk::Format::R32_SFLOAT
        )
    {
        properties.buffer_features |= vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER;
    }
    if capabilities.supports_extended_vertex_formats()
        && matches!(
            format,
            vk::Format::R32_SINT
                | vk::Format::R32_UINT
                | vk::Format::R32G32_UINT
                | vk::Format::R32G32B32_UINT
                | vk::Format::R32G32B32A32_UINT
                | vk::Format::R32G32_SINT
                | vk::Format::R32G32B32_SINT
                | vk::Format::R32G32B32A32_SINT
                | vk::Format::R16G16_SFLOAT
                | vk::Format::R16G16_UINT
                | vk::Format::R16G16_SINT
                | vk::Format::R8G8B8A8_SNORM
                | vk::Format::R16G16B16A16_SFLOAT
                | vk::Format::R16G16B16A16_SINT
                | vk::Format::A2B10G10R10_SNORM_PACK32
                | vk::Format::A8B8G8R8_UNORM_PACK32
        )
    {
        properties.buffer_features |= vk::FormatFeatureFlags::VERTEX_BUFFER;
    }
    if capabilities.supports_vertex_buffers()
        && matches!(
            format,
            vk::Format::R32_SFLOAT
                | vk::Format::R32G32_SFLOAT
                | vk::Format::R32G32B32_SFLOAT
                | vk::Format::R32G32B32A32_SFLOAT
                | vk::Format::R8G8B8A8_UNORM
        )
    {
        properties.buffer_features |= vk::FormatFeatureFlags::VERTEX_BUFFER;
    }
    unsafe { *output = properties };
}

pub(crate) unsafe extern "system" fn get_physical_device_image_format_properties(
    physical: vk::PhysicalDevice,
    format: vk::Format,
    image_type: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
    output: *mut vk::ImageFormatProperties,
) -> vk::Result {
    if output.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    unsafe { *output = vk::ImageFormatProperties::default() };
    let Some(adapter) = physical_adapter(physical) else {
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    };
    let capabilities = adapter.capabilities();
    let mut supported_usage = crate::images::extended_image_usage(format, flags);
    if matches!(
        format,
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32B32A32_SFLOAT
    ) && !capabilities.supports_float_color()
    {
        supported_usage = vk::ImageUsageFlags::empty();
    }

    if !capabilities.supports_storage_images() {
        supported_usage &= !vk::ImageUsageFlags::STORAGE;
    }
    if !capabilities.supports_srgb_texture_views()
        && matches!(
            format,
            vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
        )
    {
        supported_usage = vk::ImageUsageFlags::empty();
    }
    if !capabilities.supports_srgb_color_attachments()
        && !flags
            .contains(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE)
        && matches!(
            format,
            vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
        )
    {
        supported_usage &= !(vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::INPUT_ATTACHMENT
            | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT);
    }
    if !capabilities.supports_typed_texture_views() && format == vk::Format::D32_SFLOAT {
        supported_usage &= !vk::ImageUsageFlags::SAMPLED;
    }
    if matches!(
        format,
        vk::Format::R8G8B8A8_UNORM
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::R8_UNORM
            | vk::Format::R8G8_UNORM
    ) {
        let color_attachment = match format {
            vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::R8_UNORM
            | vk::Format::R8G8_UNORM => capabilities.supports_rgba8_color_attachment(),
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
                capabilities.supports_bgra8_color_attachment()
            }
            _ => false,
        };
        if !color_attachment {
            supported_usage &= !vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        if !capabilities.supports_image_readback() {
            supported_usage &= !vk::ImageUsageFlags::TRANSFER_SRC;
        }
        if !capabilities.supports_transfer() {
            supported_usage &=
                !(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
        }
    } else if format == vk::Format::D32_SFLOAT && !capabilities.supports_depth32_attachment() {
        supported_usage = vk::ImageUsageFlags::empty();
    }
    if format == vk::Format::D32_SFLOAT && !capabilities.supports_depth_transfers() {
        supported_usage &= !(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
    }
    if supported_usage.is_empty()
        || !(image_type == vk::ImageType::TYPE_2D
            || (image_type == vk::ImageType::TYPE_1D
                && adapter.info().backend() == sgfx::BackendKind::ScarletVirgl
                && !flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)))
        || tiling != vk::ImageTiling::OPTIMAL
        || !(vk::ImageCreateFlags::MUTABLE_FORMAT
            | vk::ImageCreateFlags::CUBE_COMPATIBLE
            | vk::ImageCreateFlags::EXTENDED_USAGE)
            .contains(flags)
        || (flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE)
            && capabilities.limits().max_image_array_layers < 6)
        || usage.is_empty()
        || !supported_usage.contains(usage)
        || !crate::images::valid_image_usage(usage)
    {
        return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
    }
    unsafe {
        let max_dimension = capabilities
            .limits()
            .max_image_dimension_2d
            .min(crate::images::MAX_IMAGE_DIMENSION);
        *output = vk::ImageFormatProperties {
            max_extent: vk::Extent3D {
                width: max_dimension,
                height: if image_type == vk::ImageType::TYPE_1D {
                    1
                } else {
                    max_dimension
                },
                depth: 1,
            },
            max_mip_levels: if usage.intersects(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT) {
                1
            } else {
                capabilities
                    .limits()
                    .max_image_mip_levels
                    .min(max_dimension.ilog2() + 1)
            },
            max_array_layers: capabilities.limits().max_image_array_layers,
            sample_counts: vk::SampleCountFlags::TYPE_1,
            max_resource_size: crate::resources::MAX_ALLOCATION,
        }
    };
    vk::Result::SUCCESS
}

unsafe extern "system" fn get_physical_device_sparse_image_format_properties(
    _physical: vk::PhysicalDevice,
    _format: vk::Format,
    _image_type: vk::ImageType,
    _samples: vk::SampleCountFlags,
    _usage: vk::ImageUsageFlags,
    _tiling: vk::ImageTiling,
    count: *mut u32,
    _output: *mut vk::SparseImageFormatProperties,
) {
    if !count.is_null() {
        unsafe { *count = 0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    fn new_instance() -> vk::Instance {
        let mut instance = vk::Instance::null();
        assert_eq!(
            unsafe {
                create_instance(
                    &vk::InstanceCreateInfo::default(),
                    ptr::null(),
                    &mut instance,
                )
            },
            vk::Result::SUCCESS
        );
        instance
    }

    #[test]
    fn lookup_respects_instance_scope_and_unsupported_commands() {
        unsafe {
            assert!(
                get_instance_proc_addr(vk::Instance::null(), c"vkCreateInstance".as_ptr())
                    .is_some()
            );
            assert!(
                get_instance_proc_addr(vk::Instance::null(), c"vkDestroyInstance".as_ptr())
                    .is_none()
            );
            assert!(get_instance_proc_addr(vk::Instance::null(), ptr::null()).is_none());
            let instance = new_instance();
            for name in [
                c"vkEnumeratePhysicalDevices",
                c"vkGetPhysicalDeviceFeatures",
                c"vkGetPhysicalDeviceProperties",
                c"vkGetPhysicalDeviceMemoryProperties",
                c"vkGetPhysicalDeviceQueueFamilyProperties",
                c"vkGetPhysicalDeviceFormatProperties",
                c"vkGetPhysicalDeviceImageFormatProperties",
                c"vkGetPhysicalDeviceSparseImageFormatProperties",
                c"vkEnumerateDeviceExtensionProperties",
            ] {
                assert!(
                    get_instance_proc_addr(instance, name.as_ptr()).is_some(),
                    "{name:?}"
                );
            }
            #[cfg(any(
                target_os = "scarlet",
                target_os = "macos",
                all(target_os = "linux", feature = "scarlet-wsi")
            ))]
            assert!(get_instance_proc_addr(instance, c"vkCreateSwapchainKHR".as_ptr()).is_some());
            #[cfg(not(any(
                target_os = "macos",
                all(target_os = "linux", feature = "scarlet-wsi")
            )))]
            assert!(get_instance_proc_addr(instance, c"vkCreateSwapchainKHR".as_ptr()).is_none());
            #[cfg(all(target_os = "linux", feature = "scarlet-wsi"))]
            for name in [
                c"vkGetPhysicalDeviceDisplayPropertiesKHR",
                c"vkGetPhysicalDeviceDisplayPlanePropertiesKHR",
                c"vkGetDisplayPlaneSupportedDisplaysKHR",
                c"vkGetDisplayModePropertiesKHR",
                c"vkCreateDisplayModeKHR",
                c"vkGetDisplayPlaneCapabilitiesKHR",
                c"vkCreateDisplayPlaneSurfaceKHR",
            ] {
                assert!(get_instance_proc_addr(vk::Instance::null(), name.as_ptr()).is_none());
                assert!(
                    get_instance_proc_addr(instance, name.as_ptr()).is_some(),
                    "{name:?}"
                );
            }
            assert!(
                get_instance_proc_addr(instance, c"vkGetPhysicalDeviceFeatures2".as_ptr())
                    .is_none()
            );
            destroy_instance(instance, ptr::null());
            assert!(get_instance_proc_addr(instance, c"vkDestroyInstance".as_ptr()).is_none());
        }
    }

    #[test]
    fn core11_instance_queries_have_version_scope_and_single_device_groups() {
        unsafe {
            let mut version = 0;
            assert_eq!(
                enumerate_instance_version(&mut version),
                vk::Result::SUCCESS
            );
            assert_eq!(version, vk::API_VERSION_1_2);
            let application = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
            let mut instance = vk::Instance::null();
            assert_eq!(
                create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&application),
                    ptr::null(),
                    &mut instance
                ),
                vk::Result::SUCCESS
            );
            assert!(
                get_instance_proc_addr(instance, c"vkGetPhysicalDeviceFeatures2".as_ptr())
                    .is_some()
            );
            assert!(
                get_instance_proc_addr(instance, c"vkEnumeratePhysicalDeviceGroups".as_ptr())
                    .is_some()
            );
            let mut count = 0;
            assert_eq!(
                enumerate_physical_device_groups(instance, &mut count, ptr::null_mut()),
                vk::Result::SUCCESS
            );
            let mut groups = vec![vk::PhysicalDeviceGroupProperties::default(); count as usize];
            assert_eq!(
                enumerate_physical_device_groups(instance, &mut count, groups.as_mut_ptr()),
                vk::Result::SUCCESS
            );
            for group in groups {
                assert_eq!(group.physical_device_count, 1);
                assert!(physical_valid(group.physical_devices[0]));
                assert_eq!(group.subset_allocation, vk::FALSE);
            }
            destroy_instance(instance, ptr::null());
        }
    }

    #[test]
    fn enumeration_obeys_capacity_and_physical_lifetime() {
        unsafe {
            let instance = new_instance();
            assert_eq!(*(instance.as_raw() as *const usize), LOADER_MAGIC);
            let mut count = 0;
            assert_eq!(
                enumerate_physical_devices(instance, &mut count, ptr::null_mut()),
                vk::Result::SUCCESS
            );
            let available = count;
            count = 0;
            let mut physical = vk::PhysicalDevice::null();
            assert_eq!(
                enumerate_physical_devices(instance, &mut count, &mut physical),
                if available == 0 {
                    vk::Result::SUCCESS
                } else {
                    vk::Result::INCOMPLETE
                }
            );
            assert_eq!(physical, vk::PhysicalDevice::null());
            let sentinel = vk::PhysicalDevice::from_raw(0x1234);
            let mut devices = vec![vk::PhysicalDevice::null(); available as usize + 1];
            devices[available as usize] = sentinel;
            count = available + 1;
            assert_eq!(
                enumerate_physical_devices(instance, &mut count, devices.as_mut_ptr()),
                vk::Result::SUCCESS
            );
            assert_eq!(count, available);
            assert_eq!(devices[available as usize], sentinel);
            for &device in &devices[..available as usize] {
                assert!(physical_valid(device));
                assert_eq!(*(device.as_raw() as *const usize), LOADER_MAGIC);
            }
            destroy_instance(instance, ptr::null());
            for &device in &devices[..available as usize] {
                assert!(!physical_valid(device));
            }
            assert!(!physical_valid(sentinel));
            assert_eq!(
                enumerate_physical_devices(instance, &mut count, ptr::null_mut()),
                vk::Result::ERROR_INITIALIZATION_FAILED
            );
            assert_eq!(count, 0);
        }
    }

    #[test]
    fn unsupported_extensions_and_image_configuration_are_rejected() {
        unsafe {
            let extensions = [c"VK_EXT_not_supported".as_ptr()];
            let info = vk::InstanceCreateInfo::default().enabled_extension_names(&extensions);
            let mut output = vk::Instance::from_raw(0x1234);
            assert_eq!(
                create_instance(&info, ptr::null(), &mut output),
                vk::Result::ERROR_EXTENSION_NOT_PRESENT
            );
            assert_eq!(output, vk::Instance::null());
            let instance = new_instance();
            let mut count = 0;
            assert_eq!(
                enumerate_physical_devices(instance, &mut count, ptr::null_mut()),
                vk::Result::SUCCESS
            );
            if count == 0 {
                destroy_instance(instance, ptr::null());
                return;
            }
            count = 1;
            let mut physical = vk::PhysicalDevice::null();
            assert_eq!(
                enumerate_physical_devices(instance, &mut count, &mut physical),
                vk::Result::SUCCESS
            );
            let mut image = vk::ImageFormatProperties::default();
            assert_eq!(
                get_physical_device_image_format_properties(
                    physical,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageType::TYPE_2D,
                    vk::ImageTiling::OPTIMAL,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageCreateFlags::empty(),
                    &mut image
                ),
                vk::Result::SUCCESS
            );
            assert!(image.max_mip_levels > 1);
            assert_eq!(
                get_physical_device_image_format_properties(
                    physical,
                    vk::Format::R8G8B8A8_UNORM,
                    vk::ImageType::TYPE_2D,
                    vk::ImageTiling::OPTIMAL,
                    vk::ImageUsageFlags::STORAGE,
                    vk::ImageCreateFlags::SPARSE_BINDING,
                    &mut image
                ),
                vk::Result::ERROR_FORMAT_NOT_SUPPORTED
            );
            assert_eq!(image.max_mip_levels, 0);
            let mut formats = vk::FormatProperties::default();
            get_physical_device_format_properties(physical, vk::Format::D32_SFLOAT, &mut formats);
            assert_eq!(
                formats.optimal_tiling_features,
                vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE
            );
            assert_eq!(
                get_physical_device_image_format_properties(
                    physical,
                    vk::Format::D32_SFLOAT,
                    vk::ImageType::TYPE_2D,
                    vk::ImageTiling::OPTIMAL,
                    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                    vk::ImageCreateFlags::empty(),
                    &mut image,
                ),
                vk::Result::SUCCESS
            );
            assert_eq!(
                get_physical_device_image_format_properties(
                    physical,
                    vk::Format::D32_SFLOAT,
                    vk::ImageType::TYPE_2D,
                    vk::ImageTiling::OPTIMAL,
                    vk::ImageUsageFlags::TRANSFER_SRC,
                    vk::ImageCreateFlags::empty(),
                    &mut image,
                ),
                vk::Result::ERROR_FORMAT_NOT_SUPPORTED
            );
            get_physical_device_format_properties(
                physical,
                vk::Format::R32G32B32_SFLOAT,
                &mut formats,
            );
            assert_eq!(
                formats.buffer_features,
                vk::FormatFeatureFlags::VERTEX_BUFFER
            );
            assert!(formats.optimal_tiling_features.is_empty());
            get_physical_device_format_properties(physical, vk::Format::R32_SFLOAT, &mut formats);
            assert_eq!(
                formats.buffer_features,
                vk::FormatFeatureFlags::VERTEX_BUFFER
                    | vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER
            );
            assert!(formats.optimal_tiling_features.is_empty());

            count = 10;
            assert_eq!(
                enumerate_device_extension_properties(
                    physical,
                    ptr::null(),
                    &mut count,
                    ptr::null_mut()
                ),
                vk::Result::SUCCESS
            );
            assert_eq!(count, device_extensions().len() as u32);
            destroy_instance(instance, ptr::null());
        }
    }
}
