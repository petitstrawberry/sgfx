//! Checks of shaders without a device, for browsers: those report errors
//! asynchronously, when the call that caused them has long returned.
use super::*;

/// The stages and names of the entry points of a checked shader.
pub(super) struct EntryPoints(Vec<(naga::ShaderStage, String)>);

impl EntryPoints {
    pub fn require(&self, stage: ir::ShaderStage, name: &str) -> Result<()> {
        let stage = match stage {
            ir::ShaderStage::Vertex => naga::ShaderStage::Vertex,
            ir::ShaderStage::Fragment => naga::ShaderStage::Fragment,
            ir::ShaderStage::Compute => naga::ShaderStage::Compute,
        };
        if self
            .0
            .iter()
            .any(|entry| entry.0 == stage && entry.1 == name)
        {
            Ok(())
        } else {
            Err(Error::Validation(format!(
                "shader has no {stage:?} entry point named {name}"
            )))
        }
    }
}

/// Parse and validate a shader for a device without optional features.
pub(super) fn check(source: &ir::ShaderSource) -> Result<EntryPoints> {
    let module = match source {
        ir::ShaderSource::Wgsl(source) => naga::front::wgsl::parse_str(source)
            .map_err(|error| Error::Validation(error.emit_to_string(source)))?,
        ir::ShaderSource::SpirV(words) => naga::front::spv::Frontend::new(
            words.iter().copied(),
            &naga::front::spv::Options {
                adjust_coordinate_space: false,
                ..Default::default()
            },
        )
        .parse()
        .map_err(|error| Error::Validation(format!("shader: {error}")))?,
    };
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|error| Error::Validation(format!("shader: {}", error.into_inner())))?;
    let entries = module.entry_points.into_iter();
    Ok(EntryPoints(
        entries.map(|entry| (entry.stage, entry.name)).collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = "
        @group(0) @binding(0) var<uniform> color: vec4<f32>;
        @vertex fn corner(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
            return vec4(f32(index), 0.0, 0.0, 1.0);
        }
        @fragment fn fill() -> @location(0) vec4<f32> { return color; }
    ";

    fn wgsl(source: &str) -> ir::ShaderSource {
        let desc = ir::ShaderModuleDesc::wgsl(source.into()).unwrap();
        desc.source().clone()
    }

    #[test]
    fn faults_are_found_without_a_device() {
        assert!(check(&wgsl(SOURCE)).is_ok());
        for faulty in [
            // Not WGSL, a type error, and a stage input that does not exist.
            "fn {",
            "@fragment fn fill() -> @location(0) vec4<f32> { return 1u; }",
            "@fragment fn fill(@builtin(vertex_index) i: u32) -> @location(0) vec4<f32> {
                return vec4(f32(i));
            }",
            // Push constants are an extension that browsers do not have.
            "var<push_constant> color: vec4<f32>;
            @fragment fn fill() -> @location(0) vec4<f32> { return color; }",
        ] {
            assert!(
                matches!(check(&wgsl(faulty)), Err(Error::Validation(_))),
                "{faulty}"
            );
        }
    }

    #[test]
    fn entry_points_need_the_right_name_and_stage() {
        let entries = check(&wgsl(SOURCE)).unwrap();
        assert!(entries.require(ir::ShaderStage::Vertex, "corner").is_ok());
        assert!(entries.require(ir::ShaderStage::Fragment, "fill").is_ok());
        assert!(
            entries
                .require(ir::ShaderStage::Fragment, "corner")
                .is_err()
        );
        assert!(entries.require(ir::ShaderStage::Vertex, "other").is_err());
    }
}
