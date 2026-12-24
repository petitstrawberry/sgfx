//! Portable render-pipeline descriptors and draw state.

use alloc::vec::Vec;

use super::{Color, Error, Result, TextureFormat, Transform};

/// Maximum attributes accepted by one portable vertex-buffer layout.
pub const MAX_VERTEX_ATTRIBUTES: usize = 16;
/// Maximum vertex buffer slots in a programmable pipeline.
pub const MAX_VERTEX_BUFFERS: usize = 8;

/// Comparison applied between an incoming fragment depth and stored depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareFunction {
    /// Never pass the comparison.
    Never,
    /// Pass when the incoming value is less than the stored value.
    Less,
    /// Pass when both values are equal.
    Equal,
    /// Pass when the incoming value is less than or equal to the stored value.
    LessEqual,
    /// Pass when the incoming value is greater than the stored value.
    Greater,
    /// Pass when the values are not equal.
    NotEqual,
    /// Pass when the incoming value is greater than or equal to the stored value.
    GreaterEqual,
    /// Always pass the comparison.
    Always,
}

/// Portable depth-test and depth-write pipeline state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthState {
    format: TextureFormat,
    compare: CompareFunction,
    write_enabled: bool,
}

impl DepthState {
    /// Construct depth-test and depth-write state.
    ///
    /// # Arguments
    ///
    /// * `format` - Required render-pass depth attachment format.
    /// * `compare` - Comparison applied to incoming fragment depth.
    /// * `write_enabled` - Whether passing fragments update stored depth.
    ///
    /// # Returns
    /// The requested portable depth state.
    pub const fn new(format: TextureFormat, compare: CompareFunction, write_enabled: bool) -> Self {
        Self {
            format,
            compare,
            write_enabled,
        }
    }

    /// Return the required depth attachment format.
    ///
    /// # Returns
    /// The configured depth texture format.
    pub const fn format(self) -> TextureFormat {
        self.format
    }

    /// Return the depth comparison function.
    ///
    /// # Returns
    /// The configured comparison.
    pub const fn compare(self) -> CompareFunction {
        self.compare
    }

    /// Return whether passing fragments write depth.
    ///
    /// # Returns
    /// `true` when depth writes are enabled.
    pub const fn write_enabled(self) -> bool {
        self.write_enabled
    }
}

/// Format of one vertex attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexFormat {
    /// One 32-bit signed integer.
    Sint32,
    /// One 32-bit unsigned integer.
    Uint32,
    /// Two 16-bit floating-point components, widened during vertex fetch.
    Float16x2,
    /// Four 16-bit floating-point components, widened during vertex fetch.
    Float16x4,
    /// Four 16-bit signed integer components, widened during vertex fetch.
    Sint16x4,
    /// Signed normalized R, G, B, A in low-to-high 10, 10, 10, 2 bits.
    Snorm10_10_10_2,
    /// Two 32-bit floating-point components.
    Float32x2,
    /// Three 32-bit floating-point components.
    Float32x3,
    /// Four 32-bit floating-point components.
    Float32x4,
    /// Four normalized unsigned 8-bit components.
    Unorm8x4,
    /// Two 16-bit unsigned integers, widened during vertex fetch.
    Uint16x2,
    /// One 32-bit floating-point component.
    Float32,
    /// Four normalized signed 8-bit components.
    Snorm8x4,
    /// Two signed 16-bit integer components.
    Sint16x2,
    /// 2 widened 32-bit integer components.
    Uint32x2,
    /// 3 widened 32-bit integer components.
    Uint32x3,
    /// 4 widened 32-bit integer components.
    Uint32x4,
    /// 2 widened 32-bit integer components.
    Sint32x2,
    /// 3 widened 32-bit integer components.
    Sint32x3,
    /// 4 widened 32-bit integer components.
    Sint32x4,
}

impl VertexFormat {
    /// Return the byte size of one attribute value.
    ///
    /// # Returns
    ///
    /// The packed format size in bytes.
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::Float32x2 | Self::Uint32x2 | Self::Sint32x2 => 8,
            Self::Float32x3 | Self::Uint32x3 | Self::Sint32x3 => 12,
            Self::Float32x4 | Self::Uint32x4 | Self::Sint32x4 => 16,
            Self::Float32
            | Self::Unorm8x4
            | Self::Sint32
            | Self::Uint32
            | Self::Float16x2
            | Self::Snorm10_10_10_2
            | Self::Uint16x2
            | Self::Snorm8x4
            | Self::Sint16x2 => 4,
            Self::Float16x4 | Self::Sint16x4 => 8,
        }
    }
}

/// One attribute within an interleaved vertex buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexAttribute {
    location: u32,
    format: VertexFormat,
    offset: u32,
}

impl VertexAttribute {
    /// Construct a vertex attribute.
    ///
    /// # Arguments
    ///
    /// * `location` - Shader-visible attribute location.
    /// * `format` - Packed attribute format.
    /// * `offset` - Byte offset within one vertex.
    ///
    /// # Returns
    /// The attribute; layout construction validates its range.
    pub const fn new(location: u32, format: VertexFormat, offset: u32) -> Self {
        Self {
            location,
            format,
            offset,
        }
    }
    /// Return the shader-visible location.
    ///
    /// # Returns
    /// The location number.
    pub const fn location(self) -> u32 {
        self.location
    }
    /// Return the packed format.
    ///
    /// # Returns
    /// The attribute format.
    pub const fn format(self) -> VertexFormat {
        self.format
    }
    /// Return the byte offset within each vertex.
    ///
    /// # Returns
    /// The byte offset.
    pub const fn offset(self) -> u32 {
        self.offset
    }
}

/// Advance an interleaved attribute record by vertex or by instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexStepMode {
    /// Fetch using the draw's vertex index.
    Vertex,
    /// Fetch using the draw's instance index, with divisor one.
    Instance,
}

/// Owned validated description of one interleaved vertex buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexBufferLayout {
    stride: u32,
    attributes: Vec<VertexAttribute>,
    step_mode: VertexStepMode,
    instance_divisor: u32,
}

impl VertexBufferLayout {
    /// Construct a validated interleaved vertex-buffer layout.
    ///
    /// # Arguments
    ///
    /// * `stride` - Bytes between consecutive records. Zero repeats one record.
    /// * `attributes` - Owned attributes contained in every vertex.
    ///
    /// # Returns
    /// The layout, or [`Error::InvalidDescriptor`] for empty or over-limit
    /// attributes, duplicate locations, or overflowing offsets. An attribute may
    /// extend past `stride`, so consecutive records can overlap.
    pub fn new(stride: u32, attributes: Vec<VertexAttribute>) -> Result<Self> {
        if attributes.is_empty() || attributes.len() > MAX_VERTEX_ATTRIBUTES {
            return Err(Error::InvalidDescriptor);
        }
        for (index, attribute) in attributes.iter().enumerate() {
            if attribute
                .offset
                .checked_add(attribute.format.byte_size())
                .is_none()
                || attributes[..index]
                    .iter()
                    .any(|other| other.location == attribute.location)
            {
                return Err(Error::InvalidDescriptor);
            }
        }
        Ok(Self {
            stride,
            attributes,
            step_mode: VertexStepMode::Vertex,
            instance_divisor: 1,
        })
    }

    /// Select per-vertex or per-instance fetch. Instance stepping uses divisor one.
    pub fn with_step_mode(mut self, step_mode: VertexStepMode) -> Self {
        self.step_mode = step_mode;
        if step_mode == VertexStepMode::Vertex {
            self.instance_divisor = 1;
        }
        self
    }

    /// Set the number of instances sharing each record. Zero divisors are unsupported.
    pub fn with_instance_divisor(mut self, divisor: u32) -> Result<Self> {
        if divisor == 0 || (self.step_mode == VertexStepMode::Vertex && divisor != 1) {
            return Err(Error::InvalidDescriptor);
        }
        self.instance_divisor = divisor;
        Ok(self)
    }
    /// Number of instances sharing each per-instance attribute record.
    pub const fn instance_divisor(&self) -> u32 {
        self.instance_divisor
    }

    /// Return the index used to advance records in this binding.
    pub const fn step_mode(&self) -> VertexStepMode {
        self.step_mode
    }

    /// Return the interleaved byte stride.
    ///
    /// # Returns
    /// The stride, which is zero when every record is the first one.
    pub const fn stride(&self) -> u32 {
        self.stride
    }
    /// Return whether every attribute lies inside one record.
    pub fn attributes_within_stride(&self) -> bool {
        self.attributes
            .iter()
            .all(|attribute| attribute.offset + attribute.format.byte_size() <= self.stride)
    }
    /// Return the owned-layout attributes.
    ///
    /// # Returns
    /// Attributes in their declared order.
    pub fn attributes(&self) -> &[VertexAttribute] {
        &self.attributes
    }
}

/// Primitive assembly topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimitiveTopology {
    /// Assemble independent triangles.
    TriangleList,
    /// Assemble connected triangles, alternating the winding of each triangle.
    TriangleStrip,
    /// Assemble triangles sharing the first vertex, in input order.
    TriangleFan,
    /// Assemble independent pairs of vertices as one-pixel lines.
    LineList,
    /// Assemble connected one-pixel lines between consecutive vertices.
    LineStrip,
    /// Assemble individual points.
    PointList,
}

impl PrimitiveTopology {
    pub(crate) const fn accepts_count(self, count: u32) -> bool {
        match self {
            Self::TriangleList => count != 0 && count.is_multiple_of(3),
            Self::TriangleStrip | Self::TriangleFan => count >= 3,
            Self::LineList => count != 0 && count.is_multiple_of(2),
            Self::LineStrip => count >= 2,
            Self::PointList => count != 0,
        }
    }

    /// Drop the vertices of an incomplete trailing primitive.
    ///
    /// # Returns
    /// The largest drawable count not above `count`, or zero.
    pub const fn whole_primitives(self, count: u32) -> u32 {
        let count = match self {
            Self::TriangleList => count - count % 3,
            Self::LineList => count - count % 2,
            _ => count,
        };
        if self.accepts_count(count) { count } else { 0 }
    }
}

/// Format of indices in an index buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexFormat {
    /// Unsigned 16-bit indices.
    Uint16,
    /// Unsigned 32-bit indices.
    Uint32,
}

impl IndexFormat {
    /// Return the byte size of one index.
    ///
    /// # Returns
    /// The encoded index size in bytes.
    pub const fn byte_size(self) -> u64 {
        match self {
            Self::Uint16 => 2,
            Self::Uint32 => 4,
        }
    }
}

/// Portable fragment operation supported by the logical IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FragmentProgram {
    /// Emit the draw uniform color.
    Solid,
    /// Emit interpolated vertex color modulated by the draw uniform color.
    VertexColor,
    /// Sample one texture using the specified alpha interpretation.
    Texture(TextureSampleMode),
    /// Sample one texture and modulate it by interpolated vertex color.
    ///
    /// Location `1` supplies the color and location `2` supplies the texture
    /// coordinates. The draw uniform color is applied after both values.
    TextureVertexColor(TextureSampleMode),
}

/// Alpha interpretation for a sampled texture fragment program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureSampleMode {
    /// Use sampled red, green, blue, and alpha components.
    Rgba,
    /// Use sampled RGB and treat alpha as one.
    RgbIgnoreAlpha,
    /// Use sampled alpha as a coverage mask for uniform color.
    AlphaMask,
}

/// Per-draw uniforms shared by the portable fragment programs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawUniforms {
    transform: Transform,
    color: Color,
}

impl DrawUniforms {
    /// Construct per-draw transform and color uniforms.
    ///
    /// # Arguments
    ///
    /// * `transform` - Finite general 4×4 transform.
    /// * `color` - Finite color multiplier.
    ///
    /// # Returns
    /// The requested uniforms.
    pub const fn new(transform: Transform, color: Color) -> Self {
        Self { transform, color }
    }
    /// Return the transform.
    ///
    /// # Returns
    /// The general draw transform.
    pub const fn transform(self) -> Transform {
        self.transform
    }
    /// Return the color multiplier.
    ///
    /// # Returns
    /// The finite draw color.
    pub const fn color(self) -> Color {
        self.color
    }
}

/// Source or destination factor in a blend component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendFactor {
    /// Factor zero.
    Zero,
    /// Factor one.
    One,
    /// Source alpha factor.
    SourceAlpha,
    /// One minus source alpha factor.
    OneMinusSourceAlpha,
    /// Destination alpha factor.
    DestinationAlpha,
    /// One minus destination alpha factor.
    OneMinusDestinationAlpha,
    /// Source color per channel, using source alpha for the alpha component.
    SourceColor,
    /// One minus source color per channel (including alpha).
    OneMinusSourceColor,
    /// Destination color per channel, using destination alpha for alpha.
    DestinationColor,
    /// One minus destination color per channel (including alpha).
    OneMinusDestinationColor,
    /// Pass blend constant per channel, using its alpha for the alpha component.
    Constant,
    /// One minus the pass blend constant per channel (including alpha).
    OneMinusConstant,
    /// Alpha of the pass blend constant for every channel.
    ConstantAlpha,
    /// One minus the alpha of the pass blend constant for every channel.
    OneMinusConstantAlpha,
    /// Minimum of source alpha and one minus destination alpha for color, and
    /// one for the alpha component.
    SourceAlphaSaturated,
}

impl BlendFactor {
    /// Return whether this factor reads the pass blend constant.
    pub const fn uses_constant(self) -> bool {
        matches!(
            self,
            Self::Constant
                | Self::OneMinusConstant
                | Self::ConstantAlpha
                | Self::OneMinusConstantAlpha
        )
    }
}

/// Bitwise operation applied to normalized integer color outputs, in place of
/// blending. `s` is the source and `d` the destination value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicOp {
    /// All bits zero.
    Clear,
    /// `s & d`.
    And,
    /// `s & !d`.
    AndReverse,
    /// `s`.
    Copy,
    /// `!s & d`.
    AndInverted,
    /// `d`.
    NoOp,
    /// `s ^ d`.
    Xor,
    /// `s | d`.
    Or,
    /// `!(s | d)`.
    Nor,
    /// `!(s ^ d)`.
    Equivalent,
    /// `!d`.
    Invert,
    /// `s | !d`.
    OrReverse,
    /// `!s`.
    CopyInverted,
    /// `!s | d`.
    OrInverted,
    /// `!(s & d)`.
    Nand,
    /// All bits one.
    Set,
}

/// Arithmetic operation for a blend component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendOp {
    /// Add source and destination terms.
    Add,
    /// Subtract destination from source.
    Subtract,
    /// Subtract source from destination.
    ReverseSubtract,
    /// Take the minimum unscaled source and destination.
    Min,
    /// Take the maximum unscaled source and destination.
    Max,
}

/// Blend factors and operation for color or alpha.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlendComponent {
    source_factor: BlendFactor,
    destination_factor: BlendFactor,
    operation: BlendOp,
}

impl BlendComponent {
    /// Construct one blend component.
    ///
    /// # Arguments
    ///
    /// * `source_factor` - Multiplier for source output.
    /// * `destination_factor` - Multiplier for destination output.
    /// * `operation` - Arithmetic operation.
    ///
    /// # Returns
    /// The requested blend component.
    pub const fn new(
        source_factor: BlendFactor,
        destination_factor: BlendFactor,
        operation: BlendOp,
    ) -> Self {
        Self {
            source_factor,
            destination_factor,
            operation,
        }
    }
    /// Return the source multiplier.
    ///
    /// # Returns
    /// The configured source factor.
    pub const fn source_factor(self) -> BlendFactor {
        self.source_factor
    }
    /// Return the destination multiplier.
    ///
    /// # Returns
    /// The configured destination factor.
    pub const fn destination_factor(self) -> BlendFactor {
        self.destination_factor
    }
    /// Return the blend arithmetic operation.
    ///
    /// # Returns
    /// The configured operation.
    pub const fn operation(self) -> BlendOp {
        self.operation
    }
}

/// Complete independent color and alpha blend configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlendState {
    color: BlendComponent,
    alpha: BlendComponent,
}

impl BlendState {
    /// Replace destination color and alpha with source output.
    pub const REPLACE: Self = Self {
        color: BlendComponent::new(BlendFactor::One, BlendFactor::Zero, BlendOp::Add),
        alpha: BlendComponent::new(BlendFactor::One, BlendFactor::Zero, BlendOp::Add),
    };
    /// Source-over blending for straight-alpha source RGB.
    pub const SOURCE_OVER_STRAIGHT_ALPHA: Self = Self {
        color: BlendComponent::new(
            BlendFactor::SourceAlpha,
            BlendFactor::OneMinusSourceAlpha,
            BlendOp::Add,
        ),
        alpha: BlendComponent::new(
            BlendFactor::One,
            BlendFactor::OneMinusSourceAlpha,
            BlendOp::Add,
        ),
    };
    /// Destination-in masking by source alpha.
    pub const DESTINATION_IN: Self = Self {
        color: BlendComponent::new(BlendFactor::Zero, BlendFactor::SourceAlpha, BlendOp::Add),
        alpha: BlendComponent::new(BlendFactor::Zero, BlendFactor::SourceAlpha, BlendOp::Add),
    };

    /// Construct a blend state from independent color and alpha components.
    ///
    /// # Arguments
    ///
    /// * `color` - RGB blend component.
    /// * `alpha` - Alpha blend component.
    ///
    /// # Returns
    /// The requested blend state.
    pub const fn new(color: BlendComponent, alpha: BlendComponent) -> Self {
        Self { color, alpha }
    }
    /// Return the RGB blend component.
    ///
    /// # Returns
    /// The color component.
    pub const fn color(self) -> BlendComponent {
        self.color
    }
    /// Return the alpha blend component.
    ///
    /// # Returns
    /// The alpha component.
    pub const fn alpha(self) -> BlendComponent {
        self.alpha
    }
    /// Return whether any factor reads the pass blend constant.
    pub const fn uses_constant(self) -> bool {
        self.color.source_factor.uses_constant()
            || self.color.destination_factor.uses_constant()
            || self.alpha.source_factor.uses_constant()
            || self.alpha.destination_factor.uses_constant()
    }
}

/// Triangle faces discarded by rasterization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CullMode {
    /// Rasterize both faces.
    None,
    /// Discard front-facing triangles.
    Front,
    /// Discard back-facing triangles.
    Back,
}

/// Winding direction treated as front-facing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrontFace {
    /// Clockwise winding is front-facing.
    Clockwise,
    /// Counter-clockwise winding is front-facing.
    CounterClockwise,
}

/// How a triangle covers pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolygonMode {
    /// Cover the interior.
    Fill,
    /// Draw only the edges, as one-pixel lines.
    Line,
    /// Draw only the vertices, as points.
    Point,
}

/// Rasterization state for one render pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RasterState {
    bias_bits: [u32; 2],
    cull_mode: CullMode,
    front_face: FrontFace,
    depth_clamp: bool,
    polygon_mode: PolygonMode,
}

impl RasterState {
    /// Construct rasterization state.
    ///
    /// # Arguments
    ///
    /// * `cull_mode` - Faces to discard.
    /// * `front_face` - Winding treated as front-facing.
    ///
    /// # Returns
    /// The requested raster state.
    pub const fn new(cull_mode: CullMode, front_face: FrontFace) -> Self {
        Self {
            cull_mode,
            front_face,
            bias_bits: [0; 2],
            depth_clamp: false,
            polygon_mode: PolygonMode::Fill,
        }
    }
    /// Clamp fragment depth to the viewport range instead of clipping
    /// primitives at the near and far planes.
    pub const fn with_depth_clamp(mut self, depth_clamp: bool) -> Self {
        self.depth_clamp = depth_clamp;
        self
    }
    /// Select how triangles cover pixels.
    pub const fn with_polygon_mode(mut self, polygon_mode: PolygonMode) -> Self {
        self.polygon_mode = polygon_mode;
        self
    }
    /// Return how triangles cover pixels.
    pub const fn polygon_mode(self) -> PolygonMode {
        self.polygon_mode
    }
    /// Return whether depth is clamped instead of clipped.
    pub const fn depth_clamp(self) -> bool {
        self.depth_clamp
    }
    /// Set finite constant and slope depth bias, with no clamp.
    pub fn with_depth_bias(mut self, constant: f32, slope: f32) -> Result<Self> {
        if !constant.is_finite() || !slope.is_finite() {
            return Err(Error::InvalidValue);
        }
        self.bias_bits = [
            if constant == 0.0 {
                0
            } else {
                constant.to_bits()
            },
            if slope == 0.0 { 0 } else { slope.to_bits() },
        ];
        Ok(self)
    }
    /// Return constant and slope depth bias.
    pub const fn depth_bias(self) -> [f32; 2] {
        [
            f32::from_bits(self.bias_bits[0]),
            f32::from_bits(self.bias_bits[1]),
        ]
    }
    /// Return the face-culling mode.
    ///
    /// # Returns
    /// The configured culling mode.
    pub const fn cull_mode(self) -> CullMode {
        self.cull_mode
    }
    /// Return the front-face winding.
    ///
    /// # Returns
    /// The configured front-face winding.
    pub const fn front_face(self) -> FrontFace {
        self.front_face
    }
}

/// Owned portable descriptor for a render pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderPipelineDesc {
    target_format: TextureFormat,
    topology: PrimitiveTopology,
    vertex_buffer: VertexBufferLayout,
    fragment: FragmentProgram,
    blend: BlendState,
    raster: RasterState,
    depth: Option<DepthState>,
}

impl RenderPipelineDesc {
    /// Construct an owned render-pipeline descriptor.
    ///
    /// # Arguments
    ///
    /// * `target_format` - Required color attachment format.
    /// * `topology` - Primitive topology.
    /// * `vertex_buffer` - Owned interleaved vertex layout.
    /// * `fragment` - Portable fragment program.
    /// * `blend` - Color and alpha blend state.
    /// * `raster` - Face and winding state.
    ///
    /// # Returns
    /// The requested owned descriptor, or [`Error::InvalidDescriptor`] when
    /// the target is not a color format or portable vertex conventions are absent.
    /// Location `0` is position and
    /// must use `Float32x2`, `Float32x3`, or `Float32x4`. `VertexColor`
    /// requires location `1` as `Float32x3`, `Float32x4`, or `Unorm8x4`; `Texture` requires
    /// location `1` as `Float32x2` texture coordinates; `TextureVertexColor` requires
    /// location `1` as color and location `2` as `Float32x2` texture coordinates.
    pub fn new(
        target_format: TextureFormat,
        topology: PrimitiveTopology,
        vertex_buffer: VertexBufferLayout,
        fragment: FragmentProgram,
        blend: BlendState,
        raster: RasterState,
    ) -> Result<Self> {
        if target_format == TextureFormat::Depth32Float
            || vertex_buffer.step_mode() != VertexStepMode::Vertex
            || vertex_buffer.stride() == 0
            || !vertex_buffer.attributes_within_stride()
            || blend.uses_constant()
            || raster.depth_clamp()
            || raster.polygon_mode() != PolygonMode::Fill
        {
            return Err(Error::InvalidDescriptor);
        }
        let position = vertex_buffer
            .attributes()
            .iter()
            .find(|attribute| attribute.location() == 0)
            .map(|attribute| attribute.format());
        if !matches!(
            position,
            Some(VertexFormat::Float32x2 | VertexFormat::Float32x3 | VertexFormat::Float32x4)
        ) {
            return Err(Error::InvalidDescriptor);
        }
        let location_one = vertex_buffer
            .attributes()
            .iter()
            .find(|attribute| attribute.location() == 1)
            .map(|attribute| attribute.format());
        let location_two = vertex_buffer
            .attributes()
            .iter()
            .find(|attribute| attribute.location() == 2)
            .map(|attribute| attribute.format());
        let fragment_attributes_are_valid = match fragment {
            FragmentProgram::Solid => true,
            FragmentProgram::VertexColor => matches!(
                location_one,
                Some(VertexFormat::Float32x3 | VertexFormat::Float32x4 | VertexFormat::Unorm8x4)
            ),
            FragmentProgram::Texture(_) => matches!(location_one, Some(VertexFormat::Float32x2)),
            FragmentProgram::TextureVertexColor(_) => {
                matches!(
                    location_one,
                    Some(
                        VertexFormat::Float32x3 | VertexFormat::Float32x4 | VertexFormat::Unorm8x4
                    )
                ) && matches!(location_two, Some(VertexFormat::Float32x2))
            }
        };
        if !fragment_attributes_are_valid {
            return Err(Error::InvalidDescriptor);
        }
        Ok(Self {
            target_format,
            topology,
            vertex_buffer,
            fragment,
            blend,
            raster,
            depth: None,
        })
    }

    /// Configure depth testing for this pipeline.
    ///
    /// # Arguments
    ///
    /// * `depth` - Depth attachment format, comparison, and write state.
    ///
    /// # Returns
    /// The updated pipeline descriptor, or [`Error::InvalidDescriptor`] when
    /// the requested format is not a depth format.
    pub fn with_depth_state(mut self, depth: DepthState) -> Result<Self> {
        if depth.format() != TextureFormat::Depth32Float {
            return Err(Error::InvalidDescriptor);
        }
        self.depth = Some(depth);
        Ok(self)
    }

    /// Configure depth testing through the depth-stencil pipeline slot.
    ///
    /// Scarlet currently exposes depth without stencil; this discoverable
    /// alias leaves room for stencil state in a future compatible API.
    ///
    /// # Arguments
    ///
    /// * `depth` - Depth attachment format, comparison, and write state.
    ///
    /// # Returns
    /// The updated pipeline descriptor, or [`Error::InvalidDescriptor`] when
    /// the requested format is not a depth format.
    pub fn with_depth_stencil(self, depth: DepthState) -> Result<Self> {
        self.with_depth_state(depth)
    }
    /// Return the required color attachment format.
    ///
    /// # Returns
    /// The target texture format.
    pub const fn target_format(&self) -> TextureFormat {
        self.target_format
    }
    /// Return primitive assembly topology.
    ///
    /// # Returns
    /// The configured topology.
    pub const fn topology(&self) -> PrimitiveTopology {
        self.topology
    }
    /// Return the vertex-buffer layout.
    ///
    /// # Returns
    /// The owned layout by shared reference.
    pub const fn vertex_buffer(&self) -> &VertexBufferLayout {
        &self.vertex_buffer
    }
    /// Return the fragment program.
    ///
    /// # Returns
    /// The portable fragment operation.
    pub const fn fragment(&self) -> FragmentProgram {
        self.fragment
    }
    /// Return blend state.
    ///
    /// # Returns
    /// The configured blend state.
    pub const fn blend(&self) -> BlendState {
        self.blend
    }
    /// Replace the immutable face, winding and depth-bias state.
    pub fn with_raster_state(mut self, raster: RasterState) -> Self {
        self.raster = raster;
        self
    }
    /// Return rasterization state.
    pub const fn raster(&self) -> RasterState {
        self.raster
    }

    /// Return optional depth-test and depth-write state.
    ///
    /// # Returns
    /// The configured depth state, or `None` when depth testing is disabled.
    pub const fn depth_state(&self) -> Option<DepthState> {
        self.depth
    }
}

#[cfg(test)]
mod whole_primitive_tests {
    use super::*;

    #[test]
    fn incomplete_trailing_primitives_are_dropped() {
        for (topology, counts) in [
            (PrimitiveTopology::TriangleList, [0, 0, 0, 3, 3, 3, 6]),
            (PrimitiveTopology::TriangleStrip, [0, 0, 0, 3, 4, 5, 6]),
            (PrimitiveTopology::TriangleFan, [0, 0, 0, 3, 4, 5, 6]),
            (PrimitiveTopology::LineList, [0, 0, 2, 2, 4, 4, 6]),
            (PrimitiveTopology::LineStrip, [0, 0, 2, 3, 4, 5, 6]),
        ] {
            for (count, expected) in counts.into_iter().enumerate() {
                let whole = topology.whole_primitives(count as u32);
                assert_eq!(whole, expected, "{topology:?} {count}");
                assert!(whole == 0 || topology.accepts_count(whole));
            }
        }
    }
}
