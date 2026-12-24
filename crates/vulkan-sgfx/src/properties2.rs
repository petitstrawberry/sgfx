//! Vulkan 1.0 KHR property queries, including Wine's adapter identification.
//! External memory has no export/import capability; advertising the query
//! extension does not advertise any usable external handle type.
use ash::vk;
use std::ffi::CStr;

unsafe extern "system" fn properties(
    physical: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceProperties2<'_>,
) {
    let Some(out) = (unsafe { out.as_mut() }) else {
        return;
    };
    unsafe {
        crate::instance::get_physical_device_properties(physical, &mut out.properties);
    }
    let mut node = out.p_next.cast::<vk::BaseOutStructure<'_>>();
    for _ in 0..64 {
        let Some(base) = (unsafe { node.as_mut() }) else {
            break;
        };
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES {
            let p = &mut *node.cast::<vk::PhysicalDeviceVulkan11Properties<'_>>();
            *p = vk::PhysicalDeviceVulkan11Properties {
                p_next: p.p_next,
                device_uuid: device_uuid(&out.properties),
                driver_uuid: *b"sgfx-vulkan-v001",
                subgroup_size: 1,
                point_clipping_behavior: vk::PointClippingBehavior::ALL_CLIP_PLANES,
                max_per_set_descriptors: sgfx::ir::MAX_BINDINGS_PER_GROUP as u32,
                max_memory_allocation_size: crate::resources::MAX_ALLOCATION,
                ..Default::default()
            };
        }
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES {
            let p = &mut *node.cast::<vk::PhysicalDeviceMaintenance3Properties<'_>>();
            p.max_per_set_descriptors = sgfx::ir::MAX_BINDINGS_PER_GROUP as u32;
            p.max_memory_allocation_size = crate::resources::MAX_ALLOCATION;
        }
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_PROPERTIES {
            let p = &mut *node.cast::<vk::PhysicalDeviceSubgroupProperties<'_>>();
            *p = vk::PhysicalDeviceSubgroupProperties {
                p_next: p.p_next,
                subgroup_size: 1,
                ..Default::default()
            };
        }
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES {
            let p = &mut *node.cast::<vk::PhysicalDeviceVulkan12Properties<'_>>();
            *p = vk::PhysicalDeviceVulkan12Properties {
                p_next: p.p_next,
                max_timeline_semaphore_value_difference: u64::MAX,
                framebuffer_integer_color_sample_counts: vk::SampleCountFlags::TYPE_1,
                ..Default::default()
            };
            for (dst, src) in p.driver_name.iter_mut().zip(b"SGFX") {
                *dst = *src as _;
            }
            for (dst, src) in p
                .driver_info
                .iter_mut()
                .zip(b"Experimental non-conformant ICD")
            {
                *dst = *src as _;
            }
        }
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_ID_PROPERTIES {
            let id = unsafe { &mut *node.cast::<vk::PhysicalDeviceIDProperties<'_>>() };
            id.device_uuid = device_uuid(&out.properties);
            id.driver_uuid = *b"sgfx-vulkan-v001";
            id.device_luid = [0; vk::LUID_SIZE];
            id.device_node_mask = 0;
            id.device_luid_valid = vk::FALSE;
        }
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES {
            (*node.cast::<vk::PhysicalDeviceTimelineSemaphoreProperties<'_>>())
                .max_timeline_semaphore_value_difference = u64::MAX;
        }
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT
        {
            (*node.cast::<vk::PhysicalDeviceVertexAttributeDivisorPropertiesEXT<'_>>())
                .max_vertex_attrib_divisor = if crate::instance::physical_adapter(physical)
                .is_some_and(|a| a.capabilities().supports_vertex_divisors())
            {
                u32::MAX
            } else {
                1
            };
        }
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT {
            (*node.cast::<vk::PhysicalDeviceCustomBorderColorPropertiesEXT<'_>>())
                .max_custom_border_color_samplers = sgfx::ir::MAX_SAMPLERS as u32;
        }
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR {
            (*node.cast::<vk::PhysicalDevicePushDescriptorPropertiesKHR<'_>>())
                .max_push_descriptors = (sgfx::ir::MAX_BINDINGS_PER_GROUP / 2) as u32;
        }
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES {
            let mv = &mut *node.cast::<vk::PhysicalDeviceMultiviewProperties<'_>>();
            mv.max_multiview_view_count = 0;
            mv.max_multiview_instance_index = 0;
        }
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES {
            (*node.cast::<vk::PhysicalDevicePointClippingProperties<'_>>())
                .point_clipping_behavior = vk::PointClippingBehavior::ALL_CLIP_PLANES;
        }
        node = base.p_next;
    }
}
fn device_uuid(properties: &vk::PhysicalDeviceProperties) -> [u8; vk::UUID_SIZE] {
    let mut a = 0xcbf29ce484222325u64;
    let mut b = 0x84222325cbf29ce4u64;
    for byte in properties
        .vendor_id
        .to_le_bytes()
        .into_iter()
        .chain(properties.device_id.to_le_bytes())
        .chain(
            properties
                .device_name
                .iter()
                .map(|byte| byte.to_ne_bytes()[0]),
        )
    {
        a = (a ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        b = (b ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    }
    let mut uuid = [0; vk::UUID_SIZE];
    uuid[..8].copy_from_slice(&a.to_le_bytes());
    uuid[8..].copy_from_slice(&b.to_le_bytes());
    uuid
}
unsafe extern "system" fn features(
    physical: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceFeatures2<'_>,
) {
    if let Some(out) = unsafe { out.as_mut() } {
        unsafe {
            crate::instance::get_physical_device_features(physical, &mut out.features);
            let mut node = out.p_next.cast::<vk::BaseOutStructure<'_>>();
            for _ in 0..64 {
                let Some(base) = node.as_mut() else {
                    break;
                };
                let tag = base.s_type;
                let next = base.p_next;
                if tag == vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT {
                    let f = &mut *node
                        .cast::<vk::PhysicalDeviceVertexAttributeDivisorFeaturesEXT<'_>>();
                    f.vertex_attribute_instance_rate_divisor = u32::from(
                        crate::instance::physical_adapter(physical)
                            .is_some_and(|a| a.capabilities().supports_vertex_divisors()),
                    );
                    f.vertex_attribute_instance_rate_zero_divisor = vk::FALSE;
                }
                if tag == vk::StructureType::PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES {
                    (*node.cast::<vk::PhysicalDeviceHostQueryResetFeatures<'_>>())
                        .host_query_reset = u32::from(
                        crate::instance::physical_adapter(physical)
                            .is_some_and(|a| a.supports_timestamps() || a.query_support() != 0),
                    );
                }
                let (depth_clip, draw_state) =
                    crate::instance::physical_adapter(physical).map_or((0, 0), |a| {
                        let c = a.capabilities();
                        (
                            u32::from(c.supports_depth_clamp()),
                            u32::from(c.supports_extended_draw_state()),
                        )
                    });
                if tag == vk::StructureType::PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT {
                    (*node.cast::<vk::PhysicalDeviceDepthClipEnableFeaturesEXT<'_>>())
                        .depth_clip_enable = depth_clip;
                }
                if tag == vk::StructureType::PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT {
                    let f = &mut *node.cast::<vk::PhysicalDeviceCustomBorderColorFeaturesEXT<'_>>();
                    f.custom_border_colors = draw_state;
                    f.custom_border_color_without_format = f.custom_border_colors;
                }
                if tag == vk::StructureType::PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT {
                    (*node.cast::<vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT<'_>>())
                        .non_seamless_cube_map = draw_state;
                }
                if tag == vk::StructureType::PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES {
                    (*node.cast::<vk::PhysicalDeviceDynamicRenderingFeatures<'_>>())
                        .dynamic_rendering =
                        u32::from(crate::instance::physical_adapter(physical).is_some());
                }
                if tag == vk::StructureType::PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES {
                    (*node.cast::<vk::PhysicalDeviceSynchronization2Features<'_>>())
                        .synchronization2 =
                        u32::from(crate::instance::physical_adapter(physical).is_some());
                }
                if tag == vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES {
                    (*node.cast::<vk::PhysicalDeviceTimelineSemaphoreFeatures<'_>>())
                        .timeline_semaphore =
                        u32::from(crate::instance::physical_adapter(physical).is_some());
                }
                if tag == vk::StructureType::PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES {
                    (*node.cast::<vk::PhysicalDeviceImagelessFramebufferFeatures<'_>>())
                        .imageless_framebuffer =
                        u32::from(crate::instance::physical_adapter(physical).is_some());
                }
                macro_rules! disabled {
                    ($kind:ident, $ty:ident) => {
                        if tag == vk::StructureType::$kind {
                            let value = &mut *node.cast::<vk::$ty<'_>>();
                            let next = value.p_next;
                            *value = vk::$ty::default();
                            value.p_next = next;
                        }
                    };
                }
                disabled!(
                    PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                    PhysicalDeviceVulkan11Features
                );
                if tag == vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES {
                    let value = &mut *node.cast::<vk::PhysicalDeviceVulkan12Features<'_>>();
                    *value = core12_features(physical);
                    value.p_next = next.cast();
                }
                disabled!(
                    PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
                    PhysicalDevice16BitStorageFeatures
                );
                disabled!(
                    PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES,
                    PhysicalDeviceVariablePointersFeatures
                );
                disabled!(
                    PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES,
                    PhysicalDeviceSamplerYcbcrConversionFeatures
                );
                disabled!(
                    PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES,
                    PhysicalDeviceProtectedMemoryFeatures
                );
                disabled!(
                    PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES,
                    PhysicalDeviceShaderDrawParametersFeatures
                );
                let draw = u32::from(
                    crate::instance::physical_adapter(physical)
                        .is_some_and(|a| a.capabilities().supports_shader_draw_parameters()),
                );
                if tag == vk::StructureType::PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES {
                    (*node.cast::<vk::PhysicalDeviceShaderDrawParametersFeatures<'_>>())
                        .shader_draw_parameters = draw;
                }
                if tag == vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES {
                    (*node.cast::<vk::PhysicalDeviceVulkan11Features<'_>>())
                        .shader_draw_parameters = draw;
                }

                if tag == vk::StructureType::PHYSICAL_DEVICE_MULTIVIEW_FEATURES {
                    let mv = &mut *node.cast::<vk::PhysicalDeviceMultiviewFeatures<'_>>();
                    mv.multiview = 0;
                    mv.multiview_geometry_shader = 0;
                    mv.multiview_tessellation_shader = 0;
                }
                node = next;
            }
        }
    }
}

/// Aggregate queries must report the same implementation as the individual
/// promoted feature records. Unimplemented fields are explicitly cleared.
pub(crate) fn core12_features(
    physical: vk::PhysicalDevice,
) -> vk::PhysicalDeviceVulkan12Features<'static> {
    let adapter = crate::instance::physical_adapter(physical);
    vk::PhysicalDeviceVulkan12Features::default()
        .timeline_semaphore(adapter.is_some())
        .imageless_framebuffer(adapter.is_some())
        .host_query_reset(
            adapter
                .as_ref()
                .is_some_and(|a| a.supports_timestamps() || a.query_support() != 0),
        )
        .draw_indirect_count(
            adapter
                .as_ref()
                .is_some_and(|a| a.capabilities().supports_programmable_graphics()),
        )
}

pub(crate) fn core12_request_supported(f: &vk::PhysicalDeviceVulkan12Features<'_>) -> bool {
    let mut unsupported = *f;
    unsupported.timeline_semaphore = vk::FALSE;
    unsupported.host_query_reset = vk::FALSE;
    unsupported.draw_indirect_count = vk::FALSE;
    unsupported.imageless_framebuffer = vk::FALSE;
    // All members from samplerMirrorClampToEdge to subgroupBroadcastDynamicId
    // are consecutive VkBool32s; exclude the header and trailing C padding.
    let count = (std::mem::offset_of!(
        vk::PhysicalDeviceVulkan12Features<'_>,
        subgroup_broadcast_dynamic_id
    ) - std::mem::offset_of!(
        vk::PhysicalDeviceVulkan12Features<'_>,
        sampler_mirror_clamp_to_edge
    )) / 4
        + 1;
    unsafe { std::slice::from_raw_parts(&unsupported.sampler_mirror_clamp_to_edge, count) }
        .iter()
        .all(|&v| v == vk::FALSE)
        && [
            f.timeline_semaphore,
            f.host_query_reset,
            f.draw_indirect_count,
            f.imageless_framebuffer,
        ]
        .into_iter()
        .all(|v| matches!(v, vk::FALSE | vk::TRUE))
}
unsafe extern "system" fn memory(
    physical: vk::PhysicalDevice,
    out: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
) {
    if let Some(out) = unsafe { out.as_mut() } {
        unsafe {
            crate::instance::get_physical_device_memory_properties(
                physical,
                &mut out.memory_properties,
            );
        }
    }
}
unsafe extern "system" fn format(
    physical: vk::PhysicalDevice,
    format: vk::Format,
    out: *mut vk::FormatProperties2<'_>,
) {
    if let Some(out) = unsafe { out.as_mut() } {
        unsafe {
            crate::instance::get_physical_device_format_properties(
                physical,
                format,
                &mut out.format_properties,
            );
        }
    }
}
unsafe extern "system" fn image_format(
    physical: vk::PhysicalDevice,
    info: *const vk::PhysicalDeviceImageFormatInfo2<'_>,
    out: *mut vk::ImageFormatProperties2<'_>,
) -> vk::Result {
    let (Some(info), Some(out)) = (unsafe { info.as_ref() }, unsafe { out.as_mut() }) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    out.image_format_properties = vk::ImageFormatProperties::default();
    let mut node = info.p_next.cast::<vk::BaseInStructure<'_>>();
    for _ in 0..64 {
        let Some(base) = (unsafe { node.as_ref() }) else {
            break;
        };
        if base.s_type == vk::StructureType::PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO {
            let external =
                unsafe { &*node.cast::<vk::PhysicalDeviceExternalImageFormatInfo<'_>>() };
            if !external.handle_type.is_empty() {
                return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
        node = base.p_next;
    }
    let mut node = out.p_next.cast::<vk::BaseOutStructure<'_>>();
    for _ in 0..64 {
        let Some(base) = (unsafe { node.as_mut() }) else {
            break;
        };
        if base.s_type == vk::StructureType::EXTERNAL_IMAGE_FORMAT_PROPERTIES {
            unsafe {
                (*node.cast::<vk::ExternalImageFormatProperties<'_>>())
                    .external_memory_properties = vk::ExternalMemoryProperties::default();
            }
        }
        node = base.p_next;
    }
    unsafe {
        crate::instance::get_physical_device_image_format_properties(
            physical,
            info.format,
            info.ty,
            info.tiling,
            info.usage,
            info.flags,
            &mut out.image_format_properties,
        )
    }
}
unsafe extern "system" fn queues(
    physical: vk::PhysicalDevice,
    count: *mut u32,
    out: *mut vk::QueueFamilyProperties2<'_>,
) {
    if count.is_null() {
        return;
    }
    if out.is_null() {
        unsafe {
            crate::instance::get_physical_device_queue_family_properties(
                physical,
                count,
                std::ptr::null_mut(),
            );
        }
    } else if unsafe { *count } != 0 {
        let mut capacity = 1;
        unsafe {
            crate::instance::get_physical_device_queue_family_properties(
                physical,
                &mut capacity,
                &mut (*out).queue_family_properties,
            );
            *count = capacity;
        }
    }
}
unsafe extern "system" fn sparse(
    _physical: vk::PhysicalDevice,
    _info: *const vk::PhysicalDeviceSparseImageFormatInfo2<'_>,
    count: *mut u32,
    _out: *mut vk::SparseImageFormatProperties2<'_>,
) {
    if !count.is_null() {
        unsafe {
            *count = 0;
        }
    }
}
unsafe extern "system" fn external_buffer(
    _physical: vk::PhysicalDevice,
    _info: *const vk::PhysicalDeviceExternalBufferInfo<'_>,
    out: *mut vk::ExternalBufferProperties<'_>,
) {
    if let Some(out) = unsafe { out.as_mut() } {
        out.external_memory_properties = vk::ExternalMemoryProperties::default();
    }
}

unsafe extern "system" fn external_fence(
    _physical: vk::PhysicalDevice,
    _info: *const vk::PhysicalDeviceExternalFenceInfo<'_>,
    out: *mut vk::ExternalFenceProperties<'_>,
) {
    if let Some(out) = unsafe { out.as_mut() } {
        out.external_fence_features = vk::ExternalFenceFeatureFlags::empty();
        out.export_from_imported_handle_types = vk::ExternalFenceHandleTypeFlags::empty();
        out.compatible_handle_types = vk::ExternalFenceHandleTypeFlags::empty();
    }
}
unsafe extern "system" fn external_semaphore(
    _physical: vk::PhysicalDevice,
    _info: *const vk::PhysicalDeviceExternalSemaphoreInfo<'_>,
    out: *mut vk::ExternalSemaphoreProperties<'_>,
) {
    if let Some(out) = unsafe { out.as_mut() } {
        out.external_semaphore_features = vk::ExternalSemaphoreFeatureFlags::empty();
        out.export_from_imported_handle_types = vk::ExternalSemaphoreHandleTypeFlags::empty();
        out.compatible_handle_types = vk::ExternalSemaphoreHandleTypeFlags::empty();
    }
}

pub(crate) fn is_core(name: &CStr) -> bool {
    matches!(
        name.to_bytes(),
        b"vkGetPhysicalDeviceProperties2"
            | b"vkGetPhysicalDeviceFeatures2"
            | b"vkGetPhysicalDeviceMemoryProperties2"
            | b"vkGetPhysicalDeviceFormatProperties2"
            | b"vkGetPhysicalDeviceImageFormatProperties2"
            | b"vkGetPhysicalDeviceQueueFamilyProperties2"
            | b"vkGetPhysicalDeviceSparseImageFormatProperties2"
            | b"vkGetPhysicalDeviceExternalBufferProperties"
            | b"vkGetPhysicalDeviceExternalFenceProperties"
            | b"vkGetPhysicalDeviceExternalSemaphoreProperties"
    )
}

pub(crate) fn lookup(name: &CStr) -> vk::PFN_vkVoidFunction {
    macro_rules! entry {
        ($function:path, $signature:ty) => {{
            let function: $signature = $function;
            Some(unsafe {
                std::mem::transmute::<$signature, unsafe extern "system" fn()>(function)
            })
        }};
    }
    match name.to_bytes() {
        b"vkGetPhysicalDeviceProperties2" | b"vkGetPhysicalDeviceProperties2KHR" => {
            entry!(properties, vk::PFN_vkGetPhysicalDeviceProperties2)
        }
        b"vkGetPhysicalDeviceFeatures2" | b"vkGetPhysicalDeviceFeatures2KHR" => {
            entry!(features, vk::PFN_vkGetPhysicalDeviceFeatures2)
        }
        b"vkGetPhysicalDeviceMemoryProperties2" | b"vkGetPhysicalDeviceMemoryProperties2KHR" => {
            entry!(memory, vk::PFN_vkGetPhysicalDeviceMemoryProperties2)
        }
        b"vkGetPhysicalDeviceFormatProperties2" | b"vkGetPhysicalDeviceFormatProperties2KHR" => {
            entry!(format, vk::PFN_vkGetPhysicalDeviceFormatProperties2)
        }
        b"vkGetPhysicalDeviceImageFormatProperties2"
        | b"vkGetPhysicalDeviceImageFormatProperties2KHR" => entry!(
            image_format,
            vk::PFN_vkGetPhysicalDeviceImageFormatProperties2
        ),
        b"vkGetPhysicalDeviceQueueFamilyProperties2"
        | b"vkGetPhysicalDeviceQueueFamilyProperties2KHR" => {
            entry!(queues, vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties2)
        }
        b"vkGetPhysicalDeviceSparseImageFormatProperties2"
        | b"vkGetPhysicalDeviceSparseImageFormatProperties2KHR" => entry!(
            sparse,
            vk::PFN_vkGetPhysicalDeviceSparseImageFormatProperties2
        ),
        b"vkGetPhysicalDeviceExternalBufferProperties"
        | b"vkGetPhysicalDeviceExternalBufferPropertiesKHR" => entry!(
            external_buffer,
            vk::PFN_vkGetPhysicalDeviceExternalBufferProperties
        ),
        b"vkGetPhysicalDeviceExternalFenceProperties"
        | b"vkGetPhysicalDeviceExternalFencePropertiesKHR" => entry!(
            external_fence,
            vk::PFN_vkGetPhysicalDeviceExternalFenceProperties
        ),
        b"vkGetPhysicalDeviceExternalSemaphoreProperties"
        | b"vkGetPhysicalDeviceExternalSemaphorePropertiesKHR" => entry!(
            external_semaphore,
            vk::PFN_vkGetPhysicalDeviceExternalSemaphoreProperties
        ),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aggregate_properties_report_allocation_budget_and_keep_aliases_in_sync() {
        unsafe {
            let mut maintenance = vk::PhysicalDeviceMaintenance3Properties::default();
            let mut v11 = vk::PhysicalDeviceVulkan11Properties::default();
            let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
            let mut timeline = vk::PhysicalDeviceTimelineSemaphoreProperties::default();
            let mut out = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut maintenance)
                .push_next(&mut v11)
                .push_next(&mut v12)
                .push_next(&mut timeline);
            properties(vk::PhysicalDevice::null(), &mut out);
            assert_eq!(
                v11.max_memory_allocation_size,
                crate::resources::MAX_ALLOCATION
            );
            assert_eq!(
                v11.max_memory_allocation_size,
                maintenance.max_memory_allocation_size
            );
            assert_eq!(
                v11.max_per_set_descriptors,
                maintenance.max_per_set_descriptors
            );
            assert_eq!(
                v12.max_timeline_semaphore_value_difference,
                timeline.max_timeline_semaphore_value_difference
            );
            assert_eq!(v12.conformance_version.major, 0);
            assert!(!v11.p_next.is_null());
            assert!(!v12.p_next.is_null());
        }
    }
    #[test]
    fn core12_query_clears_unsupported_fields_without_breaking_chain() {
        unsafe {
            let mut tail = vk::PhysicalDeviceMultiviewFeatures::default().multiview(true);
            let mut aggregate = vk::PhysicalDeviceVulkan12Features::default()
                .timeline_semaphore(true)
                .host_query_reset(true)
                .buffer_device_address(true)
                .descriptor_indexing(true)
                .imageless_framebuffer(true)
                .draw_indirect_count(true);
            let next = (&mut tail as *mut vk::PhysicalDeviceMultiviewFeatures<'_>).cast();
            let mut out = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut tail)
                .push_next(&mut aggregate);
            features(vk::PhysicalDevice::null(), &mut out);
            assert_eq!(aggregate.p_next, next);
            assert_eq!(aggregate.timeline_semaphore, vk::FALSE);
            assert_eq!(aggregate.host_query_reset, vk::FALSE);
            assert_eq!(aggregate.draw_indirect_count, vk::FALSE);
            assert_eq!(aggregate.imageless_framebuffer, vk::FALSE);
            assert_eq!(aggregate.buffer_device_address, vk::FALSE);
            assert_eq!(aggregate.descriptor_indexing, vk::FALSE);
            assert_eq!(tail.multiview, vk::FALSE);
        }
    }
    #[test]
    fn core12_requests_reject_unsupported_and_malformed_feature_bits() {
        let mut f = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .host_query_reset(true)
            .draw_indirect_count(true)
            .imageless_framebuffer(true);
        assert!(core12_request_supported(&f));
        f.buffer_device_address = vk::TRUE;
        assert!(!core12_request_supported(&f));
        f.buffer_device_address = vk::FALSE;
        f.timeline_semaphore = 2;
        assert!(!core12_request_supported(&f));
    }
    #[test]
    fn unsupported_core11_features_are_zeroed_and_keep_the_chain() {
        unsafe {
            let mut ycbcr = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default()
                .sampler_ycbcr_conversion(true);
            let mut features11 = vk::PhysicalDeviceVulkan11Features::default()
                .protected_memory(true)
                .shader_draw_parameters(true);
            let mut out = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut ycbcr)
                .push_next(&mut features11);
            features(vk::PhysicalDevice::null(), &mut out);
            assert_eq!(features11.protected_memory, vk::FALSE);
            assert_eq!(features11.shader_draw_parameters, vk::FALSE);
            assert!(!features11.p_next.is_null());
            assert_eq!(ycbcr.sampler_ycbcr_conversion, vk::FALSE);
        }
    }
    #[test]
    fn uuid_is_stable_and_does_not_depend_on_instance_handles() {
        let mut properties = vk::PhysicalDeviceProperties {
            vendor_id: 0x1234,
            device_id: 7,
            ..Default::default()
        };
        let uuid = device_uuid(&properties);
        assert_ne!(uuid, [0; vk::UUID_SIZE]);
        assert_eq!(uuid, device_uuid(&properties));
        properties.device_id = 8;
        assert_ne!(uuid, device_uuid(&properties));
    }
    #[test]
    fn external_sync_queries_clear_unsupported_capabilities_without_changing_headers() {
        let mut fence = vk::ExternalFenceProperties::default()
            .external_fence_features(vk::ExternalFenceFeatureFlags::EXPORTABLE)
            .compatible_handle_types(vk::ExternalFenceHandleTypeFlags::OPAQUE_FD);
        let mut semaphore = vk::ExternalSemaphoreProperties::default()
            .external_semaphore_features(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE)
            .export_from_imported_handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
        unsafe {
            external_fence(vk::PhysicalDevice::null(), std::ptr::null(), &mut fence);
            external_semaphore(vk::PhysicalDevice::null(), std::ptr::null(), &mut semaphore);
        }
        assert!(fence.external_fence_features.is_empty());
        assert!(fence.compatible_handle_types.is_empty());
        assert!(semaphore.external_semaphore_features.is_empty());
        assert!(semaphore.export_from_imported_handle_types.is_empty());
        assert_eq!(fence.s_type, vk::StructureType::EXTERNAL_FENCE_PROPERTIES);
        assert_eq!(
            semaphore.s_type,
            vk::StructureType::EXTERNAL_SEMAPHORE_PROPERTIES
        );
    }
    #[test]
    fn unsupported_external_memory_is_not_advertised_or_accepted() {
        let input = vk::PhysicalDeviceExternalBufferInfo::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let mut output = vk::ExternalBufferProperties::default();
        output.external_memory_properties.external_memory_features =
            vk::ExternalMemoryFeatureFlags::EXPORTABLE;
        unsafe {
            external_buffer(vk::PhysicalDevice::null(), &input, &mut output);
        }
        assert!(
            output
                .external_memory_properties
                .external_memory_features
                .is_empty()
        );
        assert_eq!(output.s_type, vk::StructureType::EXTERNAL_BUFFER_PROPERTIES);
        let mut external = vk::PhysicalDeviceExternalImageFormatInfo::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let input = vk::PhysicalDeviceImageFormatInfo2::default().push_next(&mut external);
        let mut output = vk::ImageFormatProperties2::default();
        assert_eq!(
            unsafe { image_format(vk::PhysicalDevice::null(), &input, &mut output) },
            vk::Result::ERROR_FORMAT_NOT_SUPPORTED
        );
    }
}
