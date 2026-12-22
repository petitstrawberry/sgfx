#![cfg(feature = "programmable")]

use sgfx_codegen_virgl::programmable::{compile_shader, validate_shader_module};
use sgfx_core::ir::{ShaderModuleDesc, ShaderStage};

const CUBE: &str = r#"
struct Transform { mvp: mat4x4<f32>, };
@group(0) @binding(0) var<uniform> transform: Transform;
struct Output { @builtin(position) position: vec4<f32>, @location(0) color: vec3<f32> };
@vertex fn vs_main(@location(0) position: vec3<f32>, @location(1) color: vec3<f32>) -> Output {
    var output: Output;
    output.position = transform.mvp * vec4<f32>(position, 1.0);
    output.color = color;
    return output;
}
@fragment fn fs_main(input: Output) -> @location(0) vec4<f32> { return vec4<f32>(input.color, 1.0); }
"#;
const TEXTURED: &str = r#"
@group(1) @binding(4) var image: texture_2d<f32>;
@group(2) @binding(7) var filtering: sampler;
fn sample(uv: vec2<f32>) -> vec4<f32> { return textureSample(image, filtering, uv); }
@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return sample(uv) * vec4<f32>(0.5, 1.0, 1.0, 1.0);
}
"#;
fn wgsl(source: &str) -> ShaderModuleDesc {
    ShaderModuleDesc::wgsl(source.into()).unwrap()
}

#[test]
fn fragment_input_interpolation_controls_tgsi_independently_of_vertex_output() {
    for vertex_interpolation in ["flat", "linear", "perspective"] {
        for (fragment_interpolation, tgsi) in [
            ("flat", "CONSTANT"),
            ("linear", "LINEAR"),
            ("perspective", "PERSPECTIVE"),
        ] {
            let source = format!(
                "struct VertexOutput {{
                    @builtin(position) position: vec4<f32>,
                    @location(0) @interpolate({vertex_interpolation}) value: vec4<f32>,
                 }};
                 @vertex fn vs(@location(0) position: vec3<f32>) -> VertexOutput {{
                    return VertexOutput(vec4<f32>(position, 1.0), vec4<f32>(position, 1.0));
                 }}
                 @fragment fn fs(@location(0) @interpolate({fragment_interpolation}) value: vec4<f32>) -> @location(0) vec4<f32> {{
                    return value;
                 }}"
            );
            for module in [wgsl(&source), spirv(&source)] {
                let vertex = compile_shader(&module, ShaderStage::Vertex, "vs").unwrap();
                let fragment = compile_shader(&module, ShaderStage::Fragment, "fs").unwrap();
                assert!(
                    vertex
                        .tgsi
                        .lines()
                        .any(|line| line == "DCL OUT[1], GENERIC[0]")
                );
                assert!(
                    fragment
                        .tgsi
                        .contains(&format!("DCL IN[0], GENERIC[0], {tgsi}"))
                );
            }
        }
    }
}

#[test]
fn spirv_point_size_preserves_value_without_aliasing_last_user_varying() {
    // WGSL has no point_size spelling; construct the valid SPIR-V interface
    // through Naga instead of substituting a shader-specific constant.
    let mut module = naga::front::wgsl::parse_str(
        r#"
        struct Output {
            @builtin(position) position: vec4<f32>,
            @location(15) color: vec4<f32>,
            @location(14) point_size: f32,
        }
        @vertex fn main(@location(0) value: vec4<f32>) -> Output {
            return Output(vec4(value.xyz, 1.0), value, value.w + 0.5);
        }
    "#,
    )
    .unwrap();
    let result_type = module.entry_points[0].function.result.as_ref().unwrap().ty;
    let mut result = module.types[result_type].clone();
    let naga::TypeInner::Struct {
        ref mut members, ..
    } = result.inner
    else {
        panic!("expected result struct");
    };
    members
        .iter_mut()
        .find(|m| m.name.as_deref() == Some("point_size"))
        .unwrap()
        .binding = Some(naga::Binding::BuiltIn(naga::BuiltIn::PointSize));
    module.types.replace(result_type, result);
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    let mut options = naga::back::spv::Options::default();
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    let desc = ShaderModuleDesc::spirv(
        naga::back::spv::write_vec(&module, &info, &options, None).unwrap(),
    )
    .unwrap();
    let shader = compile_shader(&desc, ShaderStage::Vertex, "main").unwrap();
    assert_eq!(shader.output_locations, vec![15]);
    assert!(shader.tgsi.contains("DCL OUT[16], GENERIC[15]"));
    assert!(shader.tgsi.contains("DCL OUT[17], PSIZE"));
    assert!(
        shader
            .tgsi
            .lines()
            .any(|line| line.contains("MOV OUT[17].x, TEMP["))
    );
    assert!(shader.tgsi.contains("ADD "));
    if let Ok(directory) = std::env::var("SGFX_TGSI_EXPORT_DIR") {
        std::fs::write(
            std::path::Path::new(&directory).join("point-size.vert.tgsi"),
            &shader.tgsi,
        )
        .unwrap();
    }
}

#[test]
fn front_facing_converts_signed_float_face_to_boolean_mask() {
    let source = r#"
        @fragment fn main(@builtin(front_facing) front: bool,
                          @builtin(position) position: vec4<f32>,
                          @location(15) color: vec4<f32>) -> @location(0) vec4<f32> {
            return select(-color, color, front) + position * 0.0;
        }
    "#;
    for desc in [wgsl(source), spirv(source)] {
        let shader = compile_shader(&desc, ShaderStage::Fragment, "main").unwrap();
        assert!(shader.tgsi.contains("DCL IN[15], GENERIC[15]"));
        assert!(shader.tgsi.contains("DCL IN[16], POSITION, LINEAR"));
        assert!(shader.tgsi.contains("DCL IN[17], FACE, CONSTANT"));
        // 0 < FACE: +1 front is true, -1 back is false; result is a UINT mask.
        let comparison = shader
            .tgsi
            .lines()
            .find(|line| line.contains("FSLT "))
            .unwrap();
        assert!(comparison.contains(", IMM["));
        assert!(comparison.ends_with(", IN[17].xxxx"));
        assert!(shader.tgsi.contains("UCMP "));
        if let Ok(directory) = std::env::var("SGFX_TGSI_EXPORT_DIR") {
            std::fs::write(
                std::path::Path::new(&directory).join("front-facing.frag.tgsi"),
                &shader.tgsi,
            )
            .unwrap();
        }
    }
}

#[test]
fn deferred_lighting_shaders_lower_multiple_outputs_and_depth_loads() {
    let source = wgsl(
        r#"
        struct GBuffer { @location(0) color: vec4<f32>, @location(1) normal: vec4<f32> }
        @fragment fn geometry() -> GBuffer {
            return GBuffer(vec4(0.25, 0.0, 0.0, 1.0), vec4(0.0, 0.5, 0.9, 1.0));
        }
        @group(0) @binding(0) var color: texture_2d<f32>;
        @group(0) @binding(1) var normal: texture_2d<f32>;
        @group(0) @binding(2) var depth: texture_depth_2d;
        @fragment fn lighting(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
            let xy = vec2<i32>(p.xy);
            return vec4(textureLoad(color, xy, 0).r,
                        textureLoad(normal, xy, 0).g,
                        textureLoad(depth, xy, 0), 1.0);
        }
    "#,
    );
    let geometry = compile_shader(&source, ShaderStage::Fragment, "geometry").unwrap();
    assert_eq!(geometry.output_locations, vec![0, 1]);
    assert!(geometry.tgsi.contains("COLOR[0]"));
    assert!(geometry.tgsi.contains("COLOR[1]"));
    let lighting = compile_shader(&source, ShaderStage::Fragment, "lighting").unwrap();
    assert_eq!(lighting.textures.len(), 3);
    assert!(lighting.tgsi.contains("TXF"));
}

#[test]
fn reflect_builtin_lowers_for_stk_lighting_shaders() {
    let module = wgsl(
        r#"@fragment fn main(@location(0) incident: vec3<f32>,
                             @location(1) normal: vec3<f32>) -> @location(0) vec4<f32> {
            return vec4<f32>(reflect(incident, normal), 1.0);
        }"#,
    );
    let compiled = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
    assert!(compiled.tgsi.contains("SUB"));
}

#[test]
fn transpose_nonsquare_matrix_lowers_for_stk_lighting_shaders() {
    let module = wgsl(
        r#"@fragment fn main(@location(0) first: vec3<f32>,
                             @location(1) second: vec3<f32>) -> @location(0) vec4<f32> {
            let transposed = transpose(mat2x3<f32>(first, second));
            return vec4<f32>(transposed[0], transposed[1]);
        }"#,
    );
    let compiled = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
    assert!(compiled.tgsi.contains("COLOR[0]"));
}

#[test]
fn lighting_loop_preserves_continue_and_break() {
    let module = wgsl(
        r#"@fragment fn main(@location(0) skip: i32) -> @location(0) vec4<f32> {
            var sum = 0;
            for (var i = 0; i < 4; i = i + 1) {
                if (i == skip) { continue; }
                if (i == 3) { break; }
                sum = sum + i;
            }
            return vec4<f32>(f32(sum), 0.0, 0.0, 1.0);
        }"#,
    );
    let compiled = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
    assert_eq!(compiled.tgsi.matches("BGNLOOP").count(), 2);
    assert_eq!(compiled.tgsi.matches("ENDLOOP").count(), 2);
    assert!(compiled.tgsi.contains("BRK"));
}

#[test]
fn sign_builtin_lowers_for_stk_spot_lights() {
    let module = wgsl(
        r#"@fragment fn main(@location(0) scale: f32) -> @location(0) vec4<f32> {
            return vec4<f32>(sign(scale), 0.0, 0.0, 1.0);
        }"#,
    );
    let compiled = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
    assert!(compiled.tgsi.contains("SGE"));
    assert!(compiled.tgsi.contains("SUB"));
}

#[test]
fn conditional_return_exits_lighting_loop() {
    let module = wgsl(
        r#"fn light(limit: i32) -> i32 {
            for (var i = 0; i < 4; i = i + 1) {
                if (i == limit) { return i; }
            }
            return -1;
        }
        @fragment fn main(@location(0) limit: i32) -> @location(0) vec4<f32> {
            return vec4<f32>(f32(light(limit)), 0.0, 0.0, 1.0);
        }"#,
    );
    let compiled = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
    assert!(compiled.tgsi.contains("BGNLOOP"));
    assert!(compiled.tgsi.contains("BRK"));
    assert!(compiled.tgsi.contains("ELSE"));
}

#[test]
fn image_size_and_mip_level_queries_lower_for_stk_displacement() {
    let module = wgsl(
        r#"@group(0) @binding(0) var image: texture_2d<f32>;
        @fragment fn main() -> @location(0) vec4<f32> {
            let size = textureDimensions(image, 0);
            let levels = textureNumLevels(image);
            return vec4<f32>(f32(size.x), f32(size.y), f32(levels), 1.0);
        }"#,
    );
    let compiled = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
    assert_eq!(compiled.tgsi.matches("TXQ").count(), 1);
    assert!(
        compiled
            .tgsi
            .lines()
            .any(|line| line.contains("TXQ ") && line.contains(".xy,"))
    );
    assert_eq!(compiled.image_query_levels.len(), 1);
    assert!(compiled.tgsi.contains("CONST[0]"));
}

#[test]
fn relational_any_and_all_lower_for_stk_reflections() {
    let module = wgsl(
        r#"@fragment fn main(@location(0) a: vec2<i32>,
                             @location(1) b: vec2<i32>) -> @location(0) vec4<f32> {
            let changed = any(a != b);
            let same = all(a == b);
            return vec4<f32>(select(0.0, 1.0, changed), select(0.0, 1.0, same), 0.0, 1.0);
        }"#,
    );
    let compiled = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
    assert!(compiled.tgsi.contains("OR"));
    assert!(compiled.tgsi.contains("AND"));
}

#[test]
fn smoothstep_lowers_for_stk_displacement_mask() {
    let module = wgsl(
        r#"@fragment fn main(@location(0) value: vec3<f32>) -> @location(0) vec4<f32> {
            return vec4<f32>(smoothstep(vec3<f32>(0.1), vec3<f32>(0.9), value), 1.0);
        }"#,
    );
    let compiled = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
    assert!(compiled.tgsi.contains("DIV"));
    assert!(compiled.tgsi.contains("MIN"));
    assert!(compiled.tgsi.contains("MAX"));
}

#[test]
fn readonly_storage_arrays_preserve_struct_matrix_layout_and_dynamic_indices() {
    let source = r#"
struct Object { translation: vec3<f32>, joint: u32, transform: mat3x3<f32> };
@group(1) @binding(1) var<storage, read> objects: array<Object>;
@group(1) @binding(2) var<storage, read> joints: array<mat4x4<f32>>;
@vertex fn main(@location(0) position: vec3<f32>, @builtin(instance_index) instance: u32) -> @builtin(position) vec4<f32> {
    let object = objects[instance];
    return joints[object.joint] * vec4<f32>(object.transform * position + object.translation, 1.0);
}"#;
    for module in [wgsl(source), spirv(source)] {
        let shader = compile_shader(&module, ShaderStage::Vertex, "main").unwrap();
        assert_eq!(shader.storage_buffers.len(), 2);
        assert_eq!(
            (
                shader.storage_buffers[0].group,
                shader.storage_buffers[0].binding
            ),
            (1, 1)
        );
        assert_eq!(shader.storage_buffers[1].first_register, 1);
        assert_eq!(shader.first_instance_register, Some(2));
        assert!(shader.tgsi.lines().any(|line| {
            line.contains("UADD") && line.contains("SV[1]") && line.contains("CONST[2]")
        }));
        assert!(shader.tgsi.contains("DCL SVIEW[0], BUFFER, UINT"));
        assert!(shader.tgsi.contains("DCL SVIEW[1], BUFFER, UINT"));
        assert!(shader.tgsi.contains("UINT32 { 64, 64, 64, 64 }"));
        assert!(shader.tgsi.contains("UINT32 { 48, 48, 48, 48 }"));
        assert!(shader.tgsi.contains("USLT"));
        assert!(shader.tgsi.contains("TXF"));
        if let Ok(directory) = std::env::var("SGFX_TGSI_EXPORT_DIR") {
            std::fs::write(
                std::path::Path::new(&directory).join("storage.vert.tgsi"),
                &shader.tgsi,
            )
            .unwrap();
        }
    }
}

#[test]
fn quaternion_color_and_signed_index_math_compile_for_wgsl_and_spirv() {
    let source = r#"
@vertex fn main(@location(0) p: vec3<f32>, @location(1) q: vec4<f32>, @location(2) joint: i32) -> @builtin(position) vec4<f32> {
    let rotated = p + 2.0 * cross(cross(p, q.xyz) + q.w * p, q.xyz);
    let t = step(0.5, p.x);
    return vec4<f32>(mix(p, rotated, t), f32(max(joint, 0) + 1));
}"#;
    for module in [wgsl(source), spirv(source)] {
        let shader = compile_shader(&module, ShaderStage::Vertex, "main").unwrap();
        assert!(shader.tgsi.contains("IMAX"));
        assert!(shader.tgsi.contains("SGE"));
        assert!(shader.tgsi.contains("MUL"));
        assert!(shader.tgsi.contains("SUB"));
    }
}
fn spirv(source: &str) -> ShaderModuleDesc {
    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::PUSH_CONSTANT,
    )
    .validate(&module)
    .unwrap();
    let mut options = naga::back::spv::Options::default();
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    ShaderModuleDesc::spirv(naga::back::spv::write_vec(&module, &info, &options, None).unwrap())
        .unwrap()
}
fn vulkan_normalized_spirv(source: &str) -> ShaderModuleDesc {
    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    let words =
        naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
            .unwrap();
    let adjusted = naga::front::spv::Frontend::new(
        words.into_iter(),
        &naga::front::spv::Options {
            adjust_coordinate_space: true,
            strict_capabilities: true,
            block_ctx_dump_prefix: None,
        },
    )
    .parse()
    .unwrap();
    let adjusted_info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&adjusted)
    .unwrap();
    let mut options = naga::back::spv::Options {
        lang_version: (1, 0),
        ..Default::default()
    };
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    ShaderModuleDesc::spirv(
        naga::back::spv::write_vec(&adjusted, &adjusted_info, &options, None).unwrap(),
    )
    .unwrap()
}

#[test]
fn cube_wgsl_and_spirv_compile_with_uniform_and_typed_interfaces() {
    for shader in [wgsl(CUBE), spirv(CUBE)] {
        validate_shader_module(&shader).unwrap();
        let vertex = compile_shader(&shader, ShaderStage::Vertex, "vs_main").unwrap();
        let fragment = compile_shader(&shader, ShaderStage::Fragment, "fs_main").unwrap();
        assert_eq!(vertex.input_locations, vec![0, 1]);
        assert_eq!(vertex.output_locations, vec![0]);
        assert_eq!(fragment.input_locations, vec![0]);
        assert_eq!(vertex.uniform_buffers.len(), 1);
        let binding = &vertex.uniform_buffers[0];
        assert_eq!(
            (
                binding.group,
                binding.binding,
                binding.first_register,
                binding.size
            ),
            (0, 0, 0, 64)
        );
        assert!(fragment.uniform_buffers.is_empty());
        assert!(vertex.tgsi.contains("DCL CONST[0..3]"));
        assert!(vertex.tgsi.contains("CONST[3]"));
        assert!(vertex.tgsi.contains("MUL"));
        assert!(vertex.tgsi.contains("SUB OUT[0].z"));
        assert_eq!(vertex.outputs[0].components, fragment.inputs[0].components);
    }
}

#[test]
fn vulkan_normalized_cube_spirv_compiles() {
    let shader = vulkan_normalized_spirv(CUBE);
    compile_shader(&shader, ShaderStage::Vertex, "vs_main").unwrap();
    compile_shader(&shader, ShaderStage::Fragment, "fs_main").unwrap();
}

#[test]
fn separate_texture_and_sampler_pairs_lower_for_wgsl_and_spirv() {
    for module in [wgsl(TEXTURED), spirv(TEXTURED)] {
        let shader = compile_shader(&module, ShaderStage::Fragment, "fs_main").unwrap();
        assert_eq!(shader.textures.len(), 1);
        let pair = &shader.textures[0];
        assert_eq!(
            (
                pair.slot,
                pair.image_group,
                pair.image_binding,
                pair.sampler_group,
                pair.sampler_binding
            ),
            (0, 1, 4, 2, 7)
        );
        assert!(shader.tgsi.contains("DCL SAMP[0]"));
        assert!(shader.tgsi.contains("DCL SVIEW[0], 2D, FLOAT"));
        assert!(shader.tgsi.contains("TEX "));
        assert!(shader.tgsi.contains("MUL"));
    }
}

#[test]
fn srgb_decode_flags_follow_sampler_slots_after_storage_buffers() {
    let module = wgsl(
        r#"
        @group(0) @binding(0) var<storage, read> weights: array<u32>;
        @group(0) @binding(1) var image: texture_2d<f32>;
        @group(0) @binding(2) var filtering: sampler;
        @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
            return textureSample(image, filtering, uv) * f32(weights[0]);
        }
        "#,
    );
    let shader = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
    assert_eq!(shader.storage_buffers.len(), 1);
    assert_eq!(shader.textures.len(), 1);
    assert_eq!(shader.textures[0].slot, 1);
    let register = shader.srgb_view_flags_register.unwrap();
    assert!(shader.tgsi.contains(&format!("UIF CONST[{register}].yyyy")));
    assert!(shader.tgsi.contains(&format!("DCL CONST[0..{register}]")));
    assert_eq!(shader.tgsi.matches("POW ").count(), 3);
    if let Ok(directory) = std::env::var("SGFX_TGSI_EXPORT_DIR") {
        std::fs::write(
            std::path::Path::new(&directory).join("srgb-storage.frag.tgsi"),
            &shader.tgsi,
        )
        .unwrap();
    }
}

#[test]
fn image_mip_level_query_uses_descriptor_metadata() {
    let source = r#"
@group(1) @binding(2) var image: texture_2d<f32>;
@fragment fn main() -> @location(0) vec4<f32> {
    return vec4<f32>(f32(textureNumLevels(image)), 0.0, 0.0, 1.0);
}"#;
    let shader = compile_shader(&wgsl(source), ShaderStage::Fragment, "main").unwrap();
    assert_eq!(shader.image_query_levels.len(), 1);
    assert_eq!(shader.image_query_levels[0].group, 1);
    assert_eq!(shader.image_query_levels[0].binding, 2);
    assert!(shader.tgsi.contains("CONST[0]"));
    assert!(!shader.tgsi.contains("TXQ"));
}

#[test]
fn image_size_query_does_not_request_unsupported_mip_level_extension() {
    let source = r#"
@group(0) @binding(0) var image: texture_2d<f32>;
@fragment fn main() -> @location(0) vec4<f32> {
    let size = textureDimensions(image, 0);
    return vec4<f32>(vec2<f32>(size), 0.0, 1.0);
}"#;
    let shader = compile_shader(&wgsl(source), ShaderStage::Fragment, "main").unwrap();
    assert!(
        shader
            .tgsi
            .lines()
            .any(|line| line.contains("TXQ ") && line.contains(".xy,"))
    );
    assert!(
        !shader
            .tgsi
            .lines()
            .any(|line| line.contains("TXQ ") && line.contains(".xyzw,"))
    );
}

#[test]
fn explicit_lod_sampling_and_multiple_pairs_have_distinct_slots() {
    let source = r#"
@group(0) @binding(0) var a: texture_2d<f32>;
@group(0) @binding(1) var b: texture_2d<f32>;
@group(0) @binding(2) var s: sampler;
@fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return textureSampleLevel(a, s, uv, 0.0) + textureSampleLevel(b, s, uv, 0.0);
}"#;
    for module in [wgsl(source), spirv(source)] {
        let shader = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
        assert_eq!(
            shader
                .textures
                .iter()
                .map(|b| (b.slot, b.image_binding, b.sampler_binding))
                .collect::<Vec<_>>(),
            vec![(0, 0, 2), (1, 1, 2)]
        );
        assert_eq!(shader.tgsi.matches("TXL ").count(), 2);
    }
}

#[test]
fn uniform_byte_layout_and_stage_register_mapping_are_reflected() {
    let source = r#"
struct U { a: f32, b: vec3<f32>, c: mat4x4<f32> };
@group(2) @binding(5) var<uniform> right: U;
@group(0) @binding(7) var<uniform> left: U;
@vertex fn vertex(@location(0) p: vec4<f32>) -> @builtin(position) vec4<f32> {
    return right.c * p + vec4<f32>(left.b, left.a);
}"#;
    let shader = compile_shader(&wgsl(source), ShaderStage::Vertex, "vertex").unwrap();
    assert_eq!(
        shader
            .uniform_buffers
            .iter()
            .map(|b| (b.group, b.binding, b.first_register, b.size))
            .collect::<Vec<_>>(),
        vec![(0, 7, 0, 96), (2, 5, 6, 96)]
    );
    assert!(shader.tgsi.contains("CONST[1].xxxx")); // vec3 starts at byte 16.
    assert!(shader.tgsi.contains("CONST[8].xxxx")); // second buffer + matrix byte offset.
}

#[test]
fn uniform_required_size_tracks_scalar_and_vector_reads_without_trailing_padding() {
    for (expression, required_size) in [
        ("vec4<f32>(uniforms.values[0].x)", 4),
        ("vec4<f32>(uniforms.values[0].y)", 8),
        ("vec4<f32>(uniforms.values[0].z)", 12),
        ("vec4<f32>(uniforms.values[1].y)", 24),
        ("vec4<f32>(uniforms.values[1].z)", 28),
        ("vec4<f32>(uniforms.values[1].w)", 32),
        ("uniforms.values[1]", 32),
    ] {
        let source = format!(
            r#"
struct Uniforms {{ values: array<vec4<f32>, 2> }};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@fragment fn main() -> @location(0) vec4<f32> {{ return {expression}; }}
"#
        );
        for module in [wgsl(&source), spirv(&source)] {
            let shader = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
            let binding = &shader.uniform_buffers[0];
            assert_eq!(binding.size, 32, "{expression}");
            assert_eq!(binding.required_size, required_size, "{expression}");
            assert!(shader.tgsi.contains("DCL CONST[0..1]"));
        }
    }
}

#[test]
fn uniform_required_size_covers_aggregate_loads_and_dynamic_index_candidates() {
    for (body, required_size) in [
        ("let all = uniforms; return vec4<f32>(all.values[0].x);", 32),
        ("return uniforms.values[index];", 32),
        ("return vec4<f32>(uniforms.values[index].y);", 24),
        ("return vec4<f32>(uniforms.values[1][index]);", 32),
    ] {
        let source = format!(
            r#"
struct Uniforms {{ values: array<vec4<f32>, 2> }};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@fragment fn main(@location(0) @interpolate(flat) index: u32) -> @location(0) vec4<f32> {{
    {body}
}}
"#
        );
        for module in [wgsl(&source), spirv(&source)] {
            let shader = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
            let binding = &shader.uniform_buffers[0];
            assert_eq!(binding.size, 32, "{body}");
            assert_eq!(binding.required_size, required_size, "{body}");
        }
    }
}

#[test]
fn uniform_required_sizes_are_relative_to_each_binding_and_exclude_push_constants() {
    let source = r#"
struct Uniforms { values: array<vec4<f32>, 2> };
struct Push { value: vec4<f32> };
@group(2) @binding(1) var<uniform> right: Uniforms;
@group(0) @binding(7) var<uniform> left: Uniforms;
var<push_constant> push: Push;
@fragment fn main() -> @location(0) vec4<f32> {
    return vec4<f32>(left.values[0].y + right.values[1].y) + push.value;
}
"#;
    for module in [wgsl(source), spirv(source)] {
        let shader = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
        assert_eq!(
            shader
                .uniform_buffers
                .iter()
                .map(|binding| (
                    binding.group,
                    binding.binding,
                    binding.first_register,
                    binding.size,
                    binding.required_size
                ))
                .collect::<Vec<_>>(),
            vec![(0, 7, 0, 32, 8), (2, 1, 2, 32, 24)]
        );
        assert_eq!(shader.push_constants.unwrap().first_register, 4);
    }
}

#[test]
fn push_constants_follow_uniforms_and_preserve_each_stage_byte_layout() {
    let source = r#"
struct Uniforms { matrix: mat4x4<f32> };
struct Push { bias: vec3<f32>, gain: f32 };
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
var<push_constant> push: Push;
@vertex fn vertex(@location(0) p: vec4<f32>) -> @builtin(position) vec4<f32> {
    return uniforms.matrix * p + vec4<f32>(push.bias, push.gain);
}
@fragment fn fragment() -> @location(0) vec4<f32> {
    return vec4<f32>(push.bias * push.gain, 1.0);
}"#;
    for module in [wgsl(source), spirv(source)] {
        validate_shader_module(&module).unwrap();
        let vertex = compile_shader(&module, ShaderStage::Vertex, "vertex").unwrap();
        let fragment = compile_shader(&module, ShaderStage::Fragment, "fragment").unwrap();
        assert_eq!(vertex.uniform_buffers[0].first_register, 0);
        assert_eq!(vertex.uniform_buffers[0].size, 64);
        let push = vertex.push_constants.unwrap();
        assert_eq!((push.first_register, push.size), (4, 16));
        assert!(vertex.tgsi.contains("DCL CONST[0..4]"));
        assert!(vertex.tgsi.contains("CONST[4].wwww"));
        let push = fragment.push_constants.unwrap();
        assert_eq!((push.first_register, push.size), (0, 16));
        assert!(fragment.uniform_buffers.is_empty());
        assert!(fragment.tgsi.contains("CONST[0].wwww"));
    }
}

#[test]
fn push_constant_limits_are_checked_before_emitting_a_shader() {
    let source = |vectors: u32| {
        format!(
            r#"
struct Push {{ values: array<vec4<f32>, {vectors}> }};
var<push_constant> push: Push;
@vertex fn main(@location(0) p: vec4<f32>) -> @builtin(position) vec4<f32> {{
    return p + push.values[{}];
}}"#,
            vectors - 1
        )
    };
    let largest = source(64);
    for module in [wgsl(&largest), spirv(&largest)] {
        let shader = compile_shader(&module, ShaderStage::Vertex, "main").unwrap();
        let push = shader.push_constants.unwrap();
        assert_eq!((push.first_register, push.size), (0, 1024));
        assert!(shader.tgsi.contains("CONST[63]"));
    }
    let oversized = source(65);
    for module in [wgsl(&oversized), spirv(&oversized)] {
        let error = compile_shader(&module, ShaderStage::Vertex, "main").unwrap_err();
        assert!(
            error.0.contains("push-constant block exceeds 1024 bytes"),
            "{error}"
        );
    }
}

#[test]
fn actual_shader_operations_and_constants_change_the_program() {
    let source = r#"@fragment fn fragment(@location(0) color: vec3<f32>) -> @location(0) vec4<f32> {
      let adjusted = color.bgr * 0.25 + vec3<f32>(0.125);
      return vec4<f32>(adjusted, 1.0);
    }"#;
    let a = compile_shader(&wgsl(source), ShaderStage::Fragment, "fragment").unwrap();
    let b = compile_shader(
        &wgsl(&source.replace("0.25", "0.75")),
        ShaderStage::Fragment,
        "fragment",
    )
    .unwrap();
    assert_ne!(a.tgsi, b.tgsi);
    assert!(a.tgsi.contains("IN[0].zzzz"));
    assert!(a.tgsi.contains("MUL"));
    assert!(a.tgsi.contains("ADD"));
    assert!(a.tgsi.contains("2.500000000e-1"));
}

#[test]
fn helper_calls_and_value_snapshots_lower_without_reusing_mutated_storage() {
    let source = r#"
fn adjust(v: vec4<f32>) -> vec4<f32> { return v * vec4<f32>(0.5, 1.0, 1.0, 1.0); }
@vertex fn vertex(@location(0) p: vec4<f32>) -> @builtin(position) vec4<f32> {
    var a = p;
    let before = a;
    a.x = 0.25;
    return adjust(before + a);
}"#;
    for shader in [wgsl(source), spirv(source)] {
        let result = compile_shader(&shader, ShaderStage::Vertex, "vertex").unwrap();
        assert!(result.tgsi.contains("MUL"));
        assert!(result.tgsi.contains("ADD"));
    }
}

#[test]
fn bounded_dynamic_reads_compile_for_fullscreen_vertex_arrays_and_components() {
    let source = r#"
@vertex fn main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec4<f32>, 3>(
        vec4<f32>(-1.0, -1.0, 0.0, 1.0),
        vec4<f32>(3.0, -1.0, 0.0, 1.0),
        vec4<f32>(-1.0, 3.0, 0.0, 1.0));
    let selected = &positions[index % 3u];
    positions[0].z = 0.5;
    let current = *selected;
    let component = current[index % 2u];
    return vec4<f32>(current.xy, component * 0.0 + current.z, current.w);
}"#;
    for module in [wgsl(source), spirv(source)] {
        let shader = compile_shader(&module, ShaderStage::Vertex, "main").unwrap();
        assert!(shader.input_locations.is_empty());
        assert!(shader.tgsi.contains("VERTEXID"));
        assert!(shader.tgsi.contains("USEQ"));
        assert!(shader.tgsi.contains("UCMP"));
    }
}

#[test]
fn unsupported_shaders_fail_instead_of_emitting_a_compatibility_shader() {
    let cases = [
        (
            "@compute @workgroup_size(256) fn main() {}",
            ShaderStage::Compute,
            "workgroup size",
        ),
        (
            "@group(0) @binding(0) var<storage,read_write> x:array<vec4<f32>>; @vertex fn main()->@builtin(position) vec4<f32>{x[0]=vec4<f32>(1.0); return x[0];}",
            ShaderStage::Vertex,
            "resource address space",
        ),
    ];
    for (source, stage, reason) in cases {
        let error = compile_shader(&wgsl(source), stage, "main").unwrap_err();
        assert!(error.0.contains(reason), "{error}");
    }
    assert!(validate_shader_module(&wgsl("this is not WGSL")).is_err());
    assert!(compile_shader(&wgsl(CUBE), ShaderStage::Vertex, "missing").is_err());
}

/// Emit the exact tested compiler output for external Mesa parser/renderer QA.
#[test]
#[ignore = "writes TGSI fixtures for the external virglrenderer acceptance harness"]
fn export_tgsi_acceptance_fixtures() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/virgl-compiler-shaders");
    std::fs::create_dir_all(&directory).unwrap();
    for (format, source) in [("wgsl", wgsl(LAYERED)), ("spirv", spirv(LAYERED))] {
        let shader = compile_shader(&source, ShaderStage::Fragment, "main").unwrap();
        std::fs::write(
            directory.join(format!("layered-{format}.frag.tgsi")),
            shader.tgsi,
        )
        .unwrap();
    }
    for (format, source) in [("wgsl", wgsl(TEXTURED)), ("spirv", spirv(TEXTURED))] {
        let shader = compile_shader(&source, ShaderStage::Fragment, "fs_main").unwrap();
        std::fs::write(
            directory.join(format!("textured-{format}.frag.tgsi")),
            shader.tgsi,
        )
        .unwrap();
    }
    for (format, source) in [("wgsl", wgsl(CUBE)), ("spirv", spirv(CUBE))] {
        for (stage, entry, suffix) in [
            (ShaderStage::Vertex, "vs_main", "vert"),
            (ShaderStage::Fragment, "fs_main", "frag"),
        ] {
            let shader = compile_shader(&source, stage, entry).unwrap();
            std::fs::write(
                directory.join(format!("cube-{format}.{suffix}.tgsi")),
                shader.tgsi,
            )
            .unwrap();
        }
    }
}

const LAYERED: &str = r#"
@group(0) @binding(0) var cube: texture_cube<f32>;
@group(0) @binding(1) var layers: texture_2d_array<f32>;
@group(0) @binding(2) var depth: texture_depth_2d;
@group(0) @binding(3) var linear: sampler;
@group(0) @binding(4) var compare: sampler_comparison;
@fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let a = textureSample(cube, linear, vec3<f32>(uv, 1.0));
    let b = textureSample(layers, linear, uv, 2);
    let c = textureSampleCompare(depth, compare, uv, 0.5);
    let d = textureLoad(layers, vec2<i32>(uv * 16.0), 1, 0);
    let e = textureLoad(depth, vec2<i32>(uv * 16.0), 0);
    return a + b + d + vec4<f32>(c + e);
}
"#;

#[test]
fn cube_array_depth_comparison_and_texel_loads_preserve_binding_types() {
    use sgfx_core::ir::TextureViewDimension;
    for module in [wgsl(LAYERED), spirv(LAYERED)] {
        let shader = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
        assert_eq!(shader.textures.len(), 5);
        assert!(
            shader
                .textures
                .iter()
                .any(|b| b.dimension == TextureViewDimension::Cube && b.uses_sampler)
        );
        assert!(
            shader
                .textures
                .iter()
                .any(|b| b.dimension == TextureViewDimension::D2Array && !b.uses_sampler)
        );
        assert!(
            shader
                .textures
                .iter()
                .any(|b| b.depth && b.comparison && b.sampler_binding == 4)
        );
        assert!(shader.textures.iter().any(|b| b.depth && !b.uses_sampler));
        assert_eq!(shader.tgsi.matches("TXF ").count(), 2);
        for target in ["CUBE", "2D_ARRAY", "SHADOW2D"] {
            assert!(shader.tgsi.contains(target));
        }
    }
}

// Execute the straight-line scalar TGSI emitted by the math fixtures. The
// oracle uses IEEE f32 arithmetic and bit masks, independently of Naga's
// matrix layout and expression lowering. Host-driver acceptance is separate.
fn evaluate_math_tgsi(tgsi: &str, inputs: &[[f32; 4]]) -> [f32; 4] {
    evaluate_constant_tgsi(tgsi, inputs, &[])
}

fn evaluate_constant_tgsi(tgsi: &str, inputs: &[[f32; 4]], constants: &[[f32; 4]]) -> [f32; 4] {
    use std::collections::HashMap;
    let mut registers: HashMap<String, [u32; 4]> = HashMap::new();
    for (index, input) in inputs.iter().enumerate() {
        registers.insert(format!("IN[{index}]"), input.map(f32::to_bits));
    }
    for (index, value) in constants.iter().enumerate() {
        registers.insert(format!("CONST[{index}]"), value.map(f32::to_bits));
    }
    fn components(registers: &HashMap<String, [u32; 4]>, operand: &str) -> [u32; 4] {
        let (register, swizzle) = operand.rsplit_once('.').unwrap_or((operand, "xyzw"));
        let resolved;
        let register = if let Some(offset) = register
            .strip_prefix("CONST[ADDR[0].x+")
            .and_then(|v| v.strip_suffix(']'))
        {
            let index = registers["ADDR[0]"][0] + offset.parse::<u32>().unwrap();
            resolved = format!("CONST[{index}]");
            assert!(
                registers.contains_key(&resolved),
                "out-of-bounds constant read: {resolved}"
            );
            resolved.as_str()
        } else {
            register
        };
        let value = registers.get(register).copied().unwrap_or([0; 4]);
        let indices: Vec<_> = swizzle.chars().map(|c| "xyzw".find(c).unwrap()).collect();
        std::array::from_fn(|i| value[indices[i % indices.len()]])
    }
    for line in tgsi.lines() {
        if let Some(immediate) = line.strip_prefix("IMM[") {
            let (index, body) = immediate.split_once(']').unwrap();
            let (kind, values) = body.trim().split_once(" {").unwrap();
            let values: Vec<_> = values
                .trim_end_matches('}')
                .split(',')
                .map(|v| match kind {
                    "FLT32" => v.trim().parse::<f32>().unwrap().to_bits(),
                    "UINT32" => v.trim().parse::<u32>().unwrap(),
                    "INT32" => v.trim().parse::<i32>().unwrap() as u32,
                    _ => panic!("unexpected immediate {line}"),
                })
                .collect();
            registers.insert(format!("IMM[{index}]"), values.try_into().unwrap());
            continue;
        }
        let Some((_, instruction)) = line.trim().split_once(": ") else {
            continue;
        };
        if instruction == "END" {
            break;
        }
        let (opcode, operands) = instruction.split_once(' ').unwrap();
        let operands: Vec<_> = operands.split(", ").collect();
        let source: Vec<_> = operands
            .iter()
            .skip(1)
            .map(|op| components(&registers, op))
            .collect();
        let (register, mask) = operands[0].split_once('.').unwrap_or((operands[0], "xyzw"));
        let output = registers.entry(register.into()).or_insert([0; 4]);
        for component in mask.chars().map(|c| "xyzw".find(c).unwrap()) {
            let f = |arg: usize| f32::from_bits(source[arg][component]);
            let bits = match opcode {
                "MOV" | "UARL" => source[0][component],
                "UMUL" => source[0][component].wrapping_mul(source[1][component]),
                "ADD" => (f(0) + f(1)).to_bits(),
                "SUB" => (f(0) - f(1)).to_bits(),
                "MUL" => (f(0) * f(1)).to_bits(),
                "DIV" => (f(0) / f(1)).to_bits(),
                "FMA" => f(0).mul_add(f(1), f(2)).to_bits(),
                "EX2" => f(0).exp2().to_bits(),
                "LG2" => f(0).log2().to_bits(),
                "AND" => source[0][component] & source[1][component],
                "USEQ" => {
                    if source[0][component] == source[1][component] {
                        u32::MAX
                    } else {
                        0
                    }
                }
                "USLT" => {
                    if source[0][component] < source[1][component] {
                        u32::MAX
                    } else {
                        0
                    }
                }
                "UCMP" => {
                    if source[0][component] != 0 {
                        source[1][component]
                    } else {
                        source[2][component]
                    }
                }
                _ => panic!("unsupported test instruction {instruction}"),
            };
            output[component] = bits;
        }
    }
    registers["OUT[0]"].map(f32::from_bits)
}

fn module_spirv(module: &naga::Module) -> ShaderModuleDesc {
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(module)
    .unwrap();
    let mut options = naga::back::spv::Options::default();
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    ShaderModuleDesc::spirv(naga::back::spv::write_vec(module, &info, &options, None).unwrap())
        .unwrap()
}

#[test]
fn fused_multiply_add_is_not_replaced_with_unfused_mad() {
    for source in [
        r#"@fragment fn main(@location(0) a:vec4<f32>, @location(1) b:vec4<f32>, @location(2) c:vec4<f32>) -> @location(0) vec4<f32> {
            return fma(a,b,c);
        }"#,
        r#"@fragment fn main(@location(0) a:vec4<f32>, @location(1) b:vec4<f32>, @location(2) c:vec4<f32>) -> @location(0) vec4<f32> {
            return vec4<f32>(fma(a.x,b.x,c.x), fma(a.y,b.y,c.y), fma(a.z,b.z,c.z), fma(a.w,b.w,c.w));
        }"#,
    ] {
        let a = [1.0 + f32::EPSILON, -3.25, 8.0, 0.125];
        let b = [1.0 - f32::EPSILON, 2.0, -0.25, 16.0];
        let c = [-1.0, 0.125, 1.0, 0.5];
        let expected = std::array::from_fn(|i| a[i].mul_add(b[i], c[i]));
        assert_ne!(expected[0], a[0] * b[0] + c[0]);
        for module in [wgsl(source), spirv(source)] {
            let shader = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
            assert!(shader.tgsi.contains("FMA "));
            assert!(!shader.tgsi.contains("MAD "));
            assert_eq!(evaluate_math_tgsi(&shader.tgsi, &[a, b, c]), expected);
        }
    }
}

#[test]
fn skia_color_transfer_exp_log_preserve_lanes() {
    let source = r#"@fragment fn main(@location(0) a:vec4<f32>) -> @location(0) vec4<f32> {
        return vec4<f32>(exp(a.xy), log(a.zw));
    }"#;
    let a = [-1.5_f32, 0.75, 2.5, 0.5];
    let expected = [a[0].exp(), a[1].exp(), a[2].ln(), a[3].ln()];
    for module in [wgsl(source), spirv(source)] {
        let shader = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
        let result = evaluate_math_tgsi(&shader.tgsi, &[a]);
        for i in 0..4 {
            assert!((result[i] - expected[i]).abs() < 1e-6, "{result:?}");
        }
    }
}

#[test]
fn skia_inverse_preserves_column_major_transform_and_determinant() {
    // WGSL has no inverse builtin. Emit the actual SPIR-V MatrixInverse op
    // after replacing its shape-compatible transpose node in validated IR.
    for size in 2..=4 {
        let args = (0..size)
            .map(|i| format!("@location({i}) c{i}:vec{size}<f32>"))
            .collect::<Vec<_>>()
            .join(",");
        let columns = (0..size)
            .map(|i| format!("c{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let source = format!(
            "@fragment fn main({args}) -> @location(0) vec4<f32> {{
            let m = mat{size}x{size}<f32>({columns}); let n = transpose(m);
            return vec4<f32>(n[0][0], n[0][1], n[1][0], determinant(m)); }}"
        );
        let mut module = naga::front::wgsl::parse_str(&source).unwrap();
        for (_, expression) in module.entry_points[0].function.expressions.iter_mut() {
            if let naga::Expression::Math { fun, .. } = expression
                && *fun == naga::MathFunction::Transpose
            {
                *fun = naga::MathFunction::Inverse;
            }
        }
        let shader = compile_shader(&module_spirv(&module), ShaderStage::Fragment, "main").unwrap();
        // A nonsymmetric upper-triangular block exposes accidental transpose.
        let mut columns = vec![[0.0; 4]; size];
        for (i, column) in columns.iter_mut().enumerate() {
            column[i] = if i == 0 { 2.0 } else { 4.0 };
        }
        columns[1][0] = 3.0;
        columns[0][1] = 1.0;
        let expected = if size == 4 {
            // All cofactors contribute; reference inverse from exact rational
            // elimination of [[2,3,1,1],[1,4,2,0],[0,1,3,2],[2,0,1,5]].
            columns = vec![
                [2.0, 1.0, 0.0, 2.0],
                [3.0, 4.0, 1.0, 0.0],
                [1.0, 2.0, 3.0, 1.0],
                [1.0, 0.0, 2.0, 5.0],
            ];
            [2.0, -1.0, -5.0 / 3.0, 21.0]
        } else {
            [0.8, -0.2, -0.6, 5.0 * 4.0_f32.powi(size as i32 - 2)]
        };
        let result = evaluate_math_tgsi(&shader.tgsi, &columns);
        for i in 0..4 {
            assert!(
                (result[i] - expected[i]).abs() < 1e-6,
                "size={size}, {result:?}"
            );
        }
    }
}

#[test]
fn skia_infinity_tags_distinguish_nan_finite_and_signed_infinity() {
    for fun in [
        naga::RelationalFunction::IsInf,
        naga::RelationalFunction::IsNan,
    ] {
        let mut module = naga::front::wgsl::parse_str(
            r#"
            @fragment fn main(@location(0) value: vec4<f32>) -> @location(0) vec4<f32> {
                let classified = value == value;
                return select(vec4<f32>(0.0), vec4<f32>(1.0), classified);
            }"#,
        )
        .unwrap();
        for (_, expression) in module.entry_points[0].function.expressions.iter_mut() {
            if let naga::Expression::Binary {
                op: naga::BinaryOperator::Equal,
                left,
                ..
            } = *expression
            {
                *expression = naga::Expression::Relational {
                    fun,
                    argument: left,
                };
            }
        }
        let shader = compile_shader(&module_spirv(&module), ShaderStage::Fragment, "main").unwrap();
        let value = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_1234),
            -1.5,
        ];
        let expected = if fun == naga::RelationalFunction::IsInf {
            [1.0, 1.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 1.0, 0.0]
        };
        assert_eq!(evaluate_math_tgsi(&shader.tgsi, &[value]), expected);
    }
}

#[test]
fn push_constant_reads_require_root_members_but_not_explicit_unused_padding() {
    for (source, size, ranges) in [
        (
            r#"struct Push { adjust:vec4<f32>, atlas:vec2<f32>, spare:vec2<u32> };
            var<push_constant> pc:Push;
            @vertex fn main(@location(0) p:vec2<f32>)->@builtin(position) vec4<f32> {
                return vec4<f32>(p * pc.atlas + pc.adjust.xy, 0, 1);
            }"#,
            32,
            vec![0..16, 16..24],
        ),
        (
            r#"struct Push { leading:vec4<f32>, adjust:vec4<f32>, trailing:vec4<u32> };
            var<push_constant> pc:Push;
            @vertex fn main(@location(0) p:vec2<f32>)->@builtin(position) vec4<f32> {
                return vec4<f32>(p + pc.adjust.x, 0, 1);
            }"#,
            48,
            std::iter::once(16..32).collect(),
        ),
        (
            r#"struct Coordinates { transform:mat2x2<f32>, unused:vec4<u32> };
                struct Push { leading:vec4<f32>, coords:Coordinates, trailing:vec4<u32> };
                var<push_constant> pc:Push;
                @vertex fn main(@location(0) p:vec2<f32>)->@builtin(position) vec4<f32> {
                    return vec4<f32>(p + pc.coords.transform[0][0], 0, 1);
                }"#,
            64,
            std::iter::once(16..32).collect(),
        ),
        (
            r#"struct Push { leading:vec4<f32>, values:array<vec4<f32>,3>, trailing:vec4<u32> };
            var<push_constant> pc:Push;
            @vertex fn main(@location(0) p:vec2<f32>)->@builtin(position) vec4<f32> {
                return pc.values[u32(p.x) % 3u];
            }"#,
            80,
            std::iter::once(16..64).collect(),
        ),
    ] {
        for module in [wgsl(source), spirv(source)] {
            let shader = compile_shader(&module, ShaderStage::Vertex, "main").unwrap();
            let push = shader.push_constants.unwrap();
            assert_eq!(push.size, size);
            assert_eq!(
                push.required_size,
                ranges.iter().map(|range| range.end).max().unwrap()
            );
            assert_eq!(push.required_ranges, ranges);
        }
    }
}

#[test]
fn scalar_float_vertex_input_keeps_one_lane_and_float_reflection() {
    use sgfx_codegen_virgl::programmable::IoScalar;
    use sgfx_core::ir::VertexFormat;
    let source = r#"
    struct Output { @builtin(position) position: vec4<f32>, @location(0) coverage: f32 };
    @vertex fn vs(@location(0) position: vec2<f32>, @location(1) coverage: f32) -> Output {
        return Output(vec4<f32>(position, 0.0, 1.0), coverage);
    }
    @fragment fn fs(@location(0) coverage: f32) -> @location(0) vec4<f32> {
        return vec4<f32>(coverage, 0.0, 0.0, 1.0);
    }
    "#;
    for module in [wgsl(source), spirv(source)] {
        let shader = compile_shader(&module, ShaderStage::Vertex, "vs").unwrap();
        assert_eq!(
            shader.vertex_inputs,
            [(0, VertexFormat::Float32x2), (1, VertexFormat::Float32)]
        );
        let input = shader.inputs.iter().find(|i| i.location == 1).unwrap();
        assert_eq!(input.components, 1);
        assert_eq!(input.scalar, IoScalar::Float);
        assert!(shader.tgsi.contains("DCL IN[1]"));
    }
}

#[test]
fn angle_conversions_and_fragment_depth_use_float_multiplication_and_position_z() {
    let source = wgsl(
        r#"
        struct Result { @location(0) color: vec4<f32>, @builtin(frag_depth) depth: f32 }
        @fragment fn main(@builtin(position) p: vec4<f32>) -> Result {
            let angle = degrees(radians(p.xy));
            return Result(vec4<f32>(angle, 0.0, 1.0), p.z * 0.5);
        }
    "#,
    );
    let shader = compile_shader(&source, ShaderStage::Fragment, "main").unwrap();
    assert!(shader.tgsi.contains("DCL OUT[16], POSITION"));
    assert!(shader.tgsi.contains("OUT[16].z"));
    assert!(shader.tgsi.matches("MUL ").count() >= 3);
}

#[test]
fn dynamic_local_composite_stores_preserve_writable_pointer_components() {
    let source = wgsl(
        r#"
        @fragment fn main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
            var values = array<vec2<f32>, 4>(vec2<f32>(1.0), vec2<f32>(2.0), vec2<f32>(3.0), vec2<f32>(4.0));
            let i = u32(p.x) & 3u;
            values[i].y = values[(i+1u)&3u].x + 7.0;
            return vec4<f32>(values[i], 0.0, 1.0);
        }
    "#,
    );
    let shader = compile_shader(&source, ShaderStage::Fragment, "main").unwrap();
    assert!(shader.tgsi.matches("UIF ").count() >= 4);
    assert!(shader.tgsi.contains("USEQ "));
}

#[test]
fn explicit_sampling_gradients_keep_both_derivative_vectors() {
    let source = wgsl(
        r#"
        @group(0) @binding(0) var image: texture_2d<f32>;
        @group(0) @binding(1) var filtering: sampler;
        @fragment fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
            return textureSampleGrad(image, filtering, uv, vec2<f32>(0.125, 0.0), vec2<f32>(0.0, 0.25));
        }
    "#,
    );
    let shader = compile_shader(&source, ShaderStage::Fragment, "main").unwrap();
    let line = shader
        .tgsi
        .lines()
        .find(|line| line.contains(": TXD "))
        .unwrap();
    assert_eq!(line.matches(',').count(), 5);
}

#[test]
fn large_uniform_array_indexing_is_bounded_and_constant_cost() {
    // Covers the 65-tap blur kernel and arrays with multi-register elements.
    for stride in [1usize, 2] {
        let (element, access) = if stride == 1 {
            ("vec4<f32>", "")
        } else {
            ("mat2x4<f32>", "[1]")
        };
        let source = format!(
            r#"
struct Uniforms {{ prefix: vec4<f32>, values: array<{element}, 65> }};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@fragment fn main(@location(0) @interpolate(flat) index: u32) -> @location(0) vec4<f32> {{
    return uniforms.values[index]{access};
}}
"#
        );
        let constants: Vec<_> = (0..1 + 65 * stride)
            .map(|i| [i as f32, i as f32 + 0.25, -1.0, 1.0])
            .collect();
        for module in [wgsl(&source), spirv(&source)] {
            let shader = compile_shader(&module, ShaderStage::Fragment, "main").unwrap();
            assert_eq!(
                shader.uniform_buffers[0].required_size as usize,
                constants.len() * 16
            );
            assert!(
                shader.tgsi.lines().count() < 60,
                "array lookup expanded to a selection chain"
            );
            for index in [0, 1, 32, 64, 65, u32::MAX] {
                let result =
                    evaluate_constant_tgsi(&shader.tgsi, &[[f32::from_bits(index); 4]], &constants);
                let expected = if index < 65 {
                    constants[1 + index as usize * stride + stride - 1]
                } else {
                    [0.0; 4]
                };
                assert_eq!(result, expected, "stride={stride}, index={index}");
            }
        }
    }
}
