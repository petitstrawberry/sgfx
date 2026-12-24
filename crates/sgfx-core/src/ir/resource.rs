//! Logical resource descriptors, validated resource tables, and branded references.

use alloc::{rc::Rc, vec::Vec};
use core::cell::{Cell, RefCell};
use core::fmt;
use core::ops::{BitOr, BitOrAssign};
use core::sync::atomic::{AtomicUsize, Ordering};

use super::pipeline::RenderPipelineDesc;
use super::{
    BindGroupDesc, ComputePipelineDesc, Error, Extent2D, PixelRect, ProgrammableRenderPipelineDesc,
    Result, ShaderModuleDesc,
};

/// Maximum textures held by one [`ResourceTable`].
pub const MAX_TEXTURES: usize = 8_192;
/// Maximum buffers held by one [`ResourceTable`].
pub const MAX_BUFFERS: usize = 4_096;
/// Maximum samplers held by one [`ResourceTable`].
pub const MAX_SAMPLERS: usize = 1024;
/// Maximum render pipelines held by one [`ResourceTable`].
pub const MAX_RENDER_PIPELINES: usize = 256;
/// Maximum graphics and compute shader modules held by one shared table.
/// Shader capacity is separate: one graphics pipeline can retain two modules,
/// and several frontend contexts share a Vulkan device's resource table.
pub const MAX_SHADER_MODULES: usize = 1_024;
/// Maximum programmable render pipelines held by one shared table.
/// Resource reloads may keep the previous pipeline set live during replacement.
pub const MAX_PROGRAMMABLE_RENDER_PIPELINES: usize = 512;
/// Maximum compute pipelines held by one shared table.
pub const MAX_COMPUTE_PIPELINES: usize = 256;
/// Maximum immutable bind-group definitions held by one resource table.
pub const MAX_BIND_GROUP_DEFINITIONS: usize = 32_768;

static NEXT_RESOURCE_TABLE_ID: AtomicUsize = AtomicUsize::new(1);

/// Portable texture pixel format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureFormat {
    /// Eight-bit blue, green, red, and alpha channels.
    Bgra8Unorm,
    /// Eight-bit BGRA channels with sRGB transfer for color channels.
    Bgra8UnormSrgb,
    /// Eight-bit red, green, blue, and alpha channels.
    Rgba8Unorm,
    /// Eight-bit RGBA channels with sRGB transfer for color channels.
    Rgba8UnormSrgb,
    /// One eight-bit normalized red channel.
    R8Unorm,
    /// Two eight-bit normalized red and green channels.
    Rg8Unorm,
    /// Two-plane 8-bit 4:2:0 Y plus interleaved CbCr, sampled with an explicit conversion.
    /// Currently import-only: one mip, one layer, and SAMPLED usage.
    Nv12,
    /// One 32-bit floating-point depth component.
    Depth32Float,
    /// Four half-precision floating-point color components.
    Rgba16Float,
    /// Four full-precision floating-point color components.
    Rgba32Float,
}

impl TextureFormat {
    /// Color blits preserve components, including narrow color expansion to RGBA/BGRA.
    pub const fn blit_compatible(self, other: Self) -> bool {
        matches!(
            (self, other),
            (
                Self::Rgba8Unorm | Self::Bgra8Unorm,
                Self::Rgba8Unorm | Self::Bgra8Unorm
            ) | (Self::Rgba16Float, Self::Rgba16Float)
                | (Self::Rgba32Float, Self::Rgba32Float)
                | (Self::R8Unorm, Self::R8Unorm)
                | (Self::Rg8Unorm, Self::Rg8Unorm)
                | (
                    Self::R8Unorm | Self::Rg8Unorm,
                    Self::Rgba8Unorm | Self::Bgra8Unorm
                )
        )
    }
    /// Return the number of bytes per tightly packed pixel.
    ///
    /// # Returns
    ///
    /// The packed byte size, or `None` for a multi-plane format.
    pub const fn bytes_per_pixel(self) -> Option<u32> {
        match self {
            Self::Bgra8Unorm
            | Self::Rgba8Unorm
            | Self::Bgra8UnormSrgb
            | Self::Rgba8UnormSrgb
            | Self::Depth32Float => Some(4),
            Self::Rgba16Float => Some(8),
            Self::Rgba32Float => Some(16),
            Self::R8Unorm => Some(1),
            Self::Rg8Unorm => Some(2),
            Self::Nv12 => None,
        }
    }

    /// Whether one texture allocation can be viewed in the other format.
    pub const fn view_compatible(self, other: Self) -> bool {
        matches!(
            (self, other),
            (
                Self::Bgra8Unorm | Self::Bgra8UnormSrgb,
                Self::Bgra8Unorm | Self::Bgra8UnormSrgb
            ) | (
                Self::Rgba8Unorm | Self::Rgba8UnormSrgb,
                Self::Rgba8Unorm | Self::Rgba8UnormSrgb
            ) | (Self::Rgba16Float, Self::Rgba16Float)
                | (Self::Rgba32Float, Self::Rgba32Float)
                | (Self::R8Unorm, Self::R8Unorm)
                | (Self::Rg8Unorm, Self::Rg8Unorm)
                | (Self::Depth32Float, Self::Depth32Float)
        )
    }
}

/// Bitflag-like allowed operations for a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureUsage(u8);

impl TextureUsage {
    /// Allow shader sampling.
    pub const SAMPLED: Self = Self(1 << 0);
    /// Allow use as a render-pass color or depth attachment.
    pub const RENDER_ATTACHMENT: Self = Self(1 << 1);
    /// Allow use as a texture copy source.
    pub const COPY_SRC: Self = Self(1 << 2);
    /// Allow use as a texture upload or copy destination.
    pub const COPY_DST: Self = Self(1 << 3);
    /// Allow eventual presentation by a backend.
    pub const PRESENT: Self = Self(1 << 4);
    /// Allow write-only shader storage access to RGBA8 texels.
    pub const STORAGE: Self = Self(1 << 5);

    /// Return no usage flags.
    ///
    /// # Returns
    ///
    /// An empty usage set.
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Return whether all flags in `other` are present.
    ///
    /// # Arguments
    ///
    /// * `other` - Flags to test.
    ///
    /// # Returns
    ///
    /// `true` when every requested flag is set.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Combine this usage set with another.
    ///
    /// # Arguments
    ///
    /// * `other` - Flags to add.
    ///
    /// # Returns
    ///
    /// The union of both usage sets.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOr for TextureUsage {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}
impl BitOrAssign for TextureUsage {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = self.union(rhs);
    }
}

/// Encoded YCbCr matrix used when sampling a multi-plane image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YcbcrMatrix {
    Bt601,
    Bt709,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YcbcrRange {
    Limited,
    Full,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaLocation {
    Cosited,
    Midpoint,
}
/// Immutable sampling conversion, independent of decoder and storage modifier.
/// Produces encoded RGB; it does not perform transfer-function or gamut mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YcbcrConversion {
    pub matrix: YcbcrMatrix,
    pub range: YcbcrRange,
    pub chroma_x: ChromaLocation,
    pub chroma_y: ChromaLocation,
}

/// Validated descriptor for a logical texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    format: TextureFormat,
    extent: Extent2D,
    usage: TextureUsage,
    mip_level_count: u32,
    array_layer_count: u32,
    cube_compatible: bool,
    dimension_1d: bool,
}

impl TextureDesc {
    /// Construct a texture descriptor.
    ///
    /// # Arguments
    ///
    /// * `format` - Pixel format.
    /// * `extent` - Non-zero texture dimensions.
    /// * `usage` - Allowed texture operations.
    ///
    /// # Returns
    ///
    /// A descriptor, or [`Error::InvalidDescriptor`] for empty usage or a
    /// depth format carrying storage or presentation usage.
    pub const fn new(format: TextureFormat, extent: Extent2D, usage: TextureUsage) -> Result<Self> {
        if (matches!(format, TextureFormat::Nv12) && usage.0 != TextureUsage::SAMPLED.0)
            || usage.0 == 0
            || (usage.contains(TextureUsage::STORAGE)
                && !matches!(format, TextureFormat::Rgba8Unorm))
            || (matches!(format, TextureFormat::Depth32Float)
                && usage.0
                    & !(TextureUsage::RENDER_ATTACHMENT.0
                        | TextureUsage::SAMPLED.0
                        | TextureUsage::COPY_SRC.0
                        | TextureUsage::COPY_DST.0)
                    != 0)
        {
            Err(Error::InvalidDescriptor)
        } else {
            Ok(Self {
                format,
                extent,
                usage,
                mip_level_count: 1,
                array_layer_count: 1,
                cube_compatible: false,
                dimension_1d: false,
            })
        }
    }

    /// Return the pixel format.
    ///
    /// # Returns
    /// The texture format.
    pub const fn format(self) -> TextureFormat {
        self.format
    }
    /// Return the dimensions.
    ///
    /// # Returns
    /// The non-zero texture extent.
    pub const fn extent(self) -> Extent2D {
        self.extent
    }
    /// Return allowed operations.
    ///
    /// # Returns
    /// The texture usage flags.
    pub const fn usage(self) -> TextureUsage {
        self.usage
    }

    /// Declare a complete or partial 2D mip chain. Render attachments and
    /// storage bindings continue to use level zero; sampled bindings use the
    /// complete declared chain. Depth and presentation images retain
    /// one level in this portable subset.
    pub fn with_mip_level_count(mut self, count: u32) -> Result<Self> {
        let maximum = self.extent.width().max(self.extent.height()).ilog2() + 1;
        if count == 0
            || count > maximum
            || (count > 1
                && (matches!(
                    self.format,
                    TextureFormat::Depth32Float | TextureFormat::Nv12
                ) || self.usage.contains(TextureUsage::PRESENT)))
        {
            return Err(Error::InvalidDescriptor);
        }
        self.mip_level_count = count;
        Ok(self)
    }

    /// Return the number of declared mip levels.
    pub const fn mip_level_count(self) -> u32 {
        self.mip_level_count
    }

    /// Set the number of independent 2D layers in this allocation.
    pub fn with_array_layer_count(mut self, count: u32) -> Result<Self> {
        if count == 0
            || count > 2048
            || (count != 1
                && (self.usage.contains(TextureUsage::PRESENT)
                    || self.format == TextureFormat::Nv12))
            || (self.cube_compatible && count < 6)
        {
            return Err(Error::InvalidDescriptor);
        }
        self.array_layer_count = count;
        Ok(self)
    }

    /// Return the number of 2D layers.
    pub const fn array_layer_count(self) -> u32 {
        self.array_layer_count
    }

    /// Preserve cube-compatible allocation intent for backends whose physical
    /// cube and array texture targets differ. The first six square layers form
    /// a cube; this does not change layer ordering or texel storage.
    pub fn with_cube_compatible(mut self, compatible: bool) -> Result<Self> {
        if compatible
            && (self.dimension_1d
                || self.array_layer_count < 6
                || self.extent.width() != self.extent.height())
        {
            return Err(Error::InvalidDescriptor);
        }
        self.cube_compatible = compatible;
        Ok(self)
    }

    /// Select one-dimensional coordinates over a height-one allocation.
    pub fn with_dimension_1d(mut self, dimension_1d: bool) -> Result<Self> {
        if dimension_1d
            && (self.extent.height() != 1
                || self.cube_compatible
                || self.format == TextureFormat::Nv12
                || self.usage.contains(TextureUsage::PRESENT))
        {
            return Err(Error::InvalidDescriptor);
        }
        self.dimension_1d = dimension_1d;
        Ok(self)
    }

    /// Whether this allocation has one-dimensional coordinates.
    pub const fn dimension_1d(self) -> bool {
        self.dimension_1d
    }

    /// Return whether the allocation must permit cube sampling.
    pub const fn cube_compatible(self) -> bool {
        self.cube_compatible
    }

    /// Return the checked dimensions of a mip level, including odd-sized
    /// chains and dimensions clamped to one texel.
    pub fn mip_extent(self, level: u32) -> Result<Extent2D> {
        if level >= self.mip_level_count {
            return Err(Error::OutOfBounds);
        }
        Extent2D::new(
            (self.extent.width() >> level).max(1),
            (self.extent.height() >> level).max(1),
        )
    }

    /// Return the tightly packed byte size of every declared mip level.
    pub fn byte_size(self) -> Result<u64> {
        let mut size = 0u64;
        for level in 0..self.mip_level_count {
            let extent = self.mip_extent(level)?;
            let pixels = u64::from(extent.width())
                .checked_mul(u64::from(extent.height()))
                .ok_or(Error::Overflow)?;
            let bytes = if self.format == TextureFormat::Nv12 {
                let chroma = u64::from(extent.width().div_ceil(2))
                    .checked_mul(u64::from(extent.height().div_ceil(2)))
                    .and_then(|v| v.checked_mul(2))
                    .ok_or(Error::Overflow)?;
                pixels.checked_add(chroma).ok_or(Error::Overflow)?
            } else {
                pixels
                    .checked_mul(u64::from(
                        self.format
                            .bytes_per_pixel()
                            .ok_or(Error::InvalidDescriptor)?,
                    ))
                    .ok_or(Error::Overflow)?
            };
            size = size.checked_add(bytes).ok_or(Error::Overflow)?;
        }
        size.checked_mul(u64::from(self.array_layer_count))
            .ok_or(Error::Overflow)
    }
}

/// Bitflag-like allowed operations for a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferUsage(u8);

impl BufferUsage {
    /// Allow use as a vertex buffer.
    pub const VERTEX: Self = Self(1 << 0);
    /// Allow use as an index buffer.
    pub const INDEX: Self = Self(1 << 1);
    /// Allow use as a copy source.
    pub const COPY_SRC: Self = Self(1 << 2);
    /// Allow writes through upload commands.
    pub const COPY_DST: Self = Self(1 << 3);
    /// Allow shader uniform reads.
    pub const UNIFORM: Self = Self(1 << 4);
    /// Allow shader storage reads and writes.
    pub const STORAGE: Self = Self(1 << 5);
    /// Return no usage flags.
    ///
    /// # Returns
    /// An empty usage set.
    pub const fn empty() -> Self {
        Self(0)
    }
    /// Return whether all flags in `other` are present.
    ///
    /// # Arguments
    ///
    /// * `other` - Flags to test.
    ///
    /// # Returns
    /// `true` when every requested flag is set.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
    /// Combine this usage set with another.
    ///
    /// # Arguments
    ///
    /// * `other` - Flags to add.
    ///
    /// # Returns
    /// The union of both usage sets.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOr for BufferUsage {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}
impl BitOrAssign for BufferUsage {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = self.union(rhs);
    }
}

/// Validated descriptor for a logical buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDesc {
    size: u64,
    usage: BufferUsage,
}

impl BufferDesc {
    /// Construct a buffer descriptor.
    ///
    /// # Arguments
    ///
    /// * `size` - Non-zero size in bytes.
    /// * `usage` - Allowed buffer operations.
    ///
    /// # Returns
    /// A descriptor, or [`Error::InvalidDescriptor`] for empty size or usage.
    pub const fn new(size: u64, usage: BufferUsage) -> Result<Self> {
        if size == 0 || usage.0 == 0 {
            Err(Error::InvalidDescriptor)
        } else {
            Ok(Self { size, usage })
        }
    }
    /// Return the size in bytes.
    ///
    /// # Returns
    /// The non-zero buffer size.
    pub const fn size(self) -> u64 {
        self.size
    }
    /// Return allowed operations.
    ///
    /// # Returns
    /// The buffer usage flags.
    pub const fn usage(self) -> BufferUsage {
        self.usage
    }
}

/// Texture filtering mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterMode {
    /// Select the nearest texel.
    Nearest,
    /// Linearly filter neighboring texels.
    Linear,
}

/// Texture coordinate addressing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddressMode {
    /// Clamp coordinates to the edge texel.
    ClampToEdge,
    /// Repeat the texture.
    Repeat,
    /// Repeat while mirroring every other copy.
    MirrorRepeat,
    /// Clamp to a transparent black border, including zero alpha.
    ClampToBorder,
}

/// Portable logical sampler descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SamplerDesc {
    min_filter: FilterMode,
    mag_filter: FilterMode,
    address_u: AddressMode,
    address_v: AddressMode,
    mip_filter: FilterMode,
    min_lod_bits: u32,
    max_lod_bits: u32,
    compare: Option<super::CompareFunction>,
    anisotropy: u8,
    lod_bias_bits: u32,
    border_color: [u32; 4],
    seamless_cube: bool,
}

impl SamplerDesc {
    /// Construct a sampler descriptor.
    ///
    /// # Arguments
    ///
    /// * `min_filter` - Minification filter.
    /// * `mag_filter` - Magnification filter.
    /// * `address_u` - Horizontal addressing.
    /// * `address_v` - Vertical addressing.
    ///
    /// # Returns
    /// A portable sampler descriptor.
    pub const fn new(
        min_filter: FilterMode,
        mag_filter: FilterMode,
        address_u: AddressMode,
        address_v: AddressMode,
    ) -> Self {
        Self {
            min_filter,
            mag_filter,
            address_u,
            address_v,
            mip_filter: FilterMode::Nearest,
            min_lod_bits: 0,
            max_lod_bits: 0,
            compare: None,
            anisotropy: 1,
            lod_bias_bits: 0,
            border_color: [0; 4],
            seamless_cube: true,
        }
    }
    /// Return the minification filter.
    ///
    /// # Returns
    /// The configured filter.
    pub const fn min_filter(self) -> FilterMode {
        self.min_filter
    }
    /// Return the magnification filter.
    ///
    /// # Returns
    /// The configured filter.
    pub const fn mag_filter(self) -> FilterMode {
        self.mag_filter
    }
    /// Return horizontal addressing.
    ///
    /// # Returns
    /// The configured U-coordinate mode.
    pub const fn address_u(self) -> AddressMode {
        self.address_u
    }
    /// Return vertical addressing.
    ///
    /// # Returns
    /// The configured V-coordinate mode.
    pub const fn address_v(self) -> AddressMode {
        self.address_v
    }

    /// Set mip filtering and a finite, ordered LOD interval. Keeping
    /// floating values as validated bits preserves descriptor equality.
    pub fn with_mip_filter(
        mut self,
        filter: FilterMode,
        min_lod: f32,
        max_lod: f32,
    ) -> Result<Self> {
        if !min_lod.is_finite() || !max_lod.is_finite() || max_lod < min_lod {
            return Err(Error::InvalidValue);
        }
        self.mip_filter = filter;
        self.min_lod_bits = if min_lod == 0.0 { 0 } else { min_lod.to_bits() };
        self.max_lod_bits = if max_lod == 0.0 { 0 } else { max_lod.to_bits() };
        Ok(self)
    }
    /// Set the maximum anisotropy. One disables anisotropic filtering.
    pub fn with_anisotropy(mut self, maximum: u8) -> Result<Self> {
        if !(1..=16).contains(&maximum) {
            return Err(Error::InvalidValue);
        }
        self.anisotropy = maximum;
        Ok(self)
    }
    /// Maximum anisotropic sampling ratio, between one and sixteen.
    pub const fn anisotropy(self) -> u8 {
        self.anisotropy
    }

    /// Add a finite bias to the level of detail before it is clamped.
    pub fn with_lod_bias(mut self, bias: f32) -> Result<Self> {
        if !bias.is_finite() {
            return Err(Error::InvalidValue);
        }
        self.lod_bias_bits = if bias == 0.0 { 0 } else { bias.to_bits() };
        Ok(self)
    }
    /// Return the level-of-detail bias.
    pub const fn lod_bias(self) -> f32 {
        f32::from_bits(self.lod_bias_bits)
    }

    /// Set the color [`AddressMode::ClampToBorder`] reads outside the texture.
    ///
    /// The four components are kept as raw bits: floating-point for float and
    /// normalized textures, integers for integer textures. The default, zero,
    /// is transparent black for both.
    pub const fn with_border_color(mut self, color: [u32; 4]) -> Self {
        self.border_color = color;
        self
    }
    /// Return the raw bits of the border color.
    pub const fn border_color(self) -> [u32; 4] {
        self.border_color
    }

    /// Choose whether filtering crosses the edges between cube faces.
    pub const fn with_seamless_cube(mut self, seamless: bool) -> Self {
        self.seamless_cube = seamless;
        self
    }
    /// Return whether filtering crosses the edges between cube faces.
    pub const fn seamless_cube(self) -> bool {
        self.seamless_cube
    }

    /// Return mip-level filtering.
    pub const fn mip_filter(self) -> FilterMode {
        self.mip_filter
    }
    /// Return the minimum LOD.
    pub const fn min_lod(self) -> f32 {
        f32::from_bits(self.min_lod_bits)
    }
    /// Return the maximum LOD.
    pub const fn max_lod(self) -> f32 {
        f32::from_bits(self.max_lod_bits)
    }

    /// Enable depth-reference comparison, or disable it with `None`.
    pub const fn with_compare(mut self, compare: Option<super::CompareFunction>) -> Self {
        self.compare = compare;
        self
    }

    /// Return the depth-reference comparison performed during sampling.
    pub const fn compare(self) -> Option<super::CompareFunction> {
        self.compare
    }
}

/// Borrowed pixel data and layout for one texture upload.
#[derive(Debug, Clone, Copy)]
pub struct TextureWrite<'data> {
    destination: PixelRect,
    bytes_per_row: u32,
    data: &'data [u8],
    mip_level: u32,
    array_layer: u32,
}

impl<'data> TextureWrite<'data> {
    /// Construct a texture upload description.
    ///
    /// # Arguments
    ///
    /// * `destination` - Non-empty destination rectangle.
    /// * `bytes_per_row` - Source byte stride, validated against the texture format when recorded.
    /// * `data` - Borrowed source bytes.
    ///
    /// # Returns
    /// The upload description, or [`Error::InvalidValue`] for a zero stride.
    pub const fn new(
        destination: PixelRect,
        bytes_per_row: u32,
        data: &'data [u8],
    ) -> Result<Self> {
        if bytes_per_row == 0 {
            Err(Error::InvalidValue)
        } else {
            Ok(Self {
                destination,
                bytes_per_row,
                data,
                mip_level: 0,
                array_layer: 0,
            })
        }
    }
    /// Return the destination rectangle.
    ///
    /// # Returns
    /// The upload destination.
    pub const fn destination(self) -> PixelRect {
        self.destination
    }
    /// Return the source row stride.
    ///
    /// # Returns
    /// Bytes between source row starts.
    pub const fn bytes_per_row(self) -> u32 {
        self.bytes_per_row
    }
    /// Return the borrowed source bytes.
    ///
    /// # Returns
    /// The source byte slice.
    pub const fn data(self) -> &'data [u8] {
        self.data
    }
    /// Select a destination mip level; recording validates it against the texture.
    pub const fn with_mip_level(mut self, level: u32) -> Self {
        self.mip_level = level;
        self
    }
    /// Return the destination mip level.
    pub const fn mip_level(self) -> u32 {
        self.mip_level
    }

    /// Select one destination layer; recording validates its bounds.
    pub const fn with_array_layer(mut self, layer: u32) -> Self {
        self.array_layer = layer;
        self
    }

    /// Return the destination layer.
    pub const fn array_layer(self) -> u32 {
        self.array_layer
    }
}

/// Table that owns validated logical resource descriptors.
pub struct ResourceTable {
    pub(crate) id: usize,
    pub(crate) textures: RefCell<Vec<TextureSlot>>,
    pub(crate) free_texture: Cell<Option<usize>>,
    pub(crate) buffers: RefCell<Vec<BufferSlot>>,
    pub(crate) free_buffer: Cell<Option<usize>>,
    pub(crate) samplers: RefCell<Vec<SamplerDesc>>,
    pub(crate) pipelines: RefCell<Vec<RenderPipelineDesc>>,
    pub(crate) shader_modules: RefCell<Vec<ProgramSlot<ShaderModuleDesc>>>,
    pub(crate) free_shader_module: Cell<Option<usize>>,
    pub(crate) bind_groups: RefCell<Vec<BindGroupSlot>>,
    pub(crate) free_bind_group: Cell<Option<usize>>,
    pub(crate) compute_pipelines: RefCell<Vec<ProgramSlot<ComputePipelineDesc>>>,
    pub(crate) free_compute_pipeline: Cell<Option<usize>>,
    #[cfg(feature = "backend-abi")]
    pub(crate) abi: super::abi::State,
    pub(crate) programmable_pipelines:
        RefCell<Vec<ProgramSlot<Rc<ProgrammableRenderPipelineDesc>>>>,
    pub(crate) free_programmable_pipeline: Cell<Option<usize>>,
}

pub(crate) struct TextureSlot {
    pub(crate) descriptor: Option<TextureDesc>,
    pub(crate) generation: u64,
    pub(crate) next_free: Option<usize>,
}

pub(crate) struct BufferSlot {
    pub(crate) descriptor: Option<BufferDesc>,
    pub(crate) generation: u64,
    pub(crate) next_free: Option<usize>,
}

pub(crate) struct BindGroupSlot {
    pub(crate) descriptor: Option<Rc<BindGroupDesc>>,
    pub(crate) generation: u64,
    pub(crate) next_free: Option<usize>,
}

pub(crate) struct ProgramSlot<T> {
    pub(crate) descriptor: Option<T>,
    pub(crate) generation: u64,
    pub(crate) next_free: Option<usize>,
}

impl ResourceTable {
    /// Construct an empty resource table.
    ///
    /// # Returns
    /// An empty table with bounded resource categories.
    pub fn new() -> Self {
        Self {
            id: NEXT_RESOURCE_TABLE_ID.fetch_add(1, Ordering::Relaxed),
            #[cfg(feature = "backend-abi")]
            abi: super::abi::State::new(),
            textures: RefCell::new(Vec::new()),
            free_texture: Cell::new(None),
            buffers: RefCell::new(Vec::new()),
            free_buffer: Cell::new(None),
            samplers: RefCell::new(Vec::new()),
            pipelines: RefCell::new(Vec::new()),
            shader_modules: RefCell::new(Vec::new()),
            free_shader_module: Cell::new(None),
            bind_groups: RefCell::new(Vec::new()),
            free_bind_group: Cell::new(None),
            compute_pipelines: RefCell::new(Vec::new()),
            free_compute_pipeline: Cell::new(None),
            programmable_pipelines: RefCell::new(Vec::new()),
            free_programmable_pipeline: Cell::new(None),
        }
    }

    /// Define a texture descriptor and return its table-branded reference.
    ///
    /// # Arguments
    ///
    /// * `desc` - Validated texture descriptor.
    ///
    /// # Returns
    /// A texture reference, or a bounded-allocation error.
    pub fn define_texture(&self, desc: TextureDesc) -> Result<TextureRef<'_>> {
        let mut textures = self.textures.borrow_mut();
        if let Some(index) = self.free_texture.get() {
            let slot = &mut textures[index];
            self.free_texture.set(slot.next_free.take());
            slot.descriptor = Some(desc);
            #[cfg(feature = "backend-abi")]
            self.abi_changed();
            return Ok(TextureRef {
                owner: self,
                index,
                generation: slot.generation,
            });
        }
        if textures.len() >= MAX_TEXTURES {
            return Err(Error::ResourceLimitExceeded);
        }
        textures.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        let index = textures.len();
        textures.push(TextureSlot {
            descriptor: Some(desc),
            generation: 0,
            next_free: None,
        });
        #[cfg(feature = "backend-abi")]
        self.abi_changed();
        Ok(TextureRef {
            owner: self,
            index,
            generation: 0,
        })
    }

    /// Retire a texture identity so its bounded slot can be reused safely.
    /// References from an earlier generation no longer resolve.
    pub fn release_texture(&self, id: TextureId) -> Result<()> {
        self.texture_ref(id)?;
        let mut textures = self.textures.borrow_mut();
        let slot = &mut textures[id.index];
        let next_generation = slot
            .generation
            .checked_add(1)
            .ok_or(Error::ResourceLimitExceeded)?;
        slot.descriptor = None;
        slot.generation = next_generation;
        slot.next_free = self.free_texture.get();
        self.free_texture.set(Some(id.index));
        #[cfg(feature = "backend-abi")]
        self.abi_changed();
        Ok(())
    }
    /// Define a buffer descriptor and return its table-branded reference.
    ///
    /// # Arguments
    ///
    /// * `desc` - Validated buffer descriptor.
    ///
    /// # Returns
    /// A buffer reference, or a bounded-allocation error.
    pub fn define_buffer(&self, desc: BufferDesc) -> Result<BufferRef<'_>> {
        let mut buffers = self.buffers.borrow_mut();
        if let Some(index) = self.free_buffer.get() {
            let slot = &mut buffers[index];
            self.free_buffer.set(slot.next_free.take());
            slot.descriptor = Some(desc);
            #[cfg(feature = "backend-abi")]
            self.abi_changed();
            return Ok(BufferRef {
                owner: self,
                index,
                generation: slot.generation,
            });
        }
        if buffers.len() >= MAX_BUFFERS {
            return Err(Error::ResourceLimitExceeded);
        }
        buffers.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        let index = buffers.len();
        buffers.push(BufferSlot {
            descriptor: Some(desc),
            generation: 0,
            next_free: None,
        });
        #[cfg(feature = "backend-abi")]
        self.abi_changed();
        Ok(BufferRef {
            owner: self,
            index,
            generation: 0,
        })
    }

    /// Retire a buffer identity so its bounded slot can be reused safely.
    /// References from an earlier generation no longer resolve.
    pub fn release_buffer(&self, id: BufferId) -> Result<()> {
        self.buffer_ref(id)?;
        let mut buffers = self.buffers.borrow_mut();
        let slot = &mut buffers[id.index];
        let next_generation = slot
            .generation
            .checked_add(1)
            .ok_or(Error::ResourceLimitExceeded)?;
        slot.descriptor = None;
        slot.generation = next_generation;
        slot.next_free = self.free_buffer.get();
        self.free_buffer.set(Some(id.index));
        #[cfg(feature = "backend-abi")]
        self.abi_changed();
        Ok(())
    }
    /// Define a sampler descriptor and return its table-branded reference.
    ///
    /// # Arguments
    ///
    /// * `desc` - Sampler descriptor.
    ///
    /// # Returns
    /// A sampler reference, or a bounded-allocation error.
    pub fn define_sampler(&self, desc: SamplerDesc) -> Result<SamplerRef<'_>> {
        let index = self.push(&self.samplers, desc, MAX_SAMPLERS)?;
        Ok(SamplerRef { owner: self, index })
    }
    /// Define a render-pipeline descriptor and return its table-branded reference.
    ///
    /// # Arguments
    ///
    /// * `desc` - Validated owned pipeline descriptor.
    ///
    /// # Returns
    /// A pipeline reference, or a bounded-allocation error.
    pub fn define_render_pipeline(
        &self,
        desc: RenderPipelineDesc,
    ) -> Result<RenderPipelineRef<'_>> {
        let index = self.push(&self.pipelines, desc, MAX_RENDER_PIPELINES)?;
        Ok(RenderPipelineRef { owner: self, index })
    }

    /// Resolve a persistent texture identity into a borrowed table reference.
    ///
    /// # Arguments
    ///
    /// * `id` - Identity previously obtained from [`TextureRef::id`].
    ///
    /// # Returns
    ///
    /// A reference branded with this borrow of the owning table, or
    /// [`Error::ResourceTableMismatch`] when `id` belongs to another table.
    pub fn texture_ref(&self, id: TextureId) -> Result<TextureRef<'_>> {
        if id.owner != self.id {
            return Err(Error::ResourceTableMismatch);
        }
        let textures = self.textures.borrow();
        if textures
            .get(id.index)
            .is_none_or(|slot| slot.generation != id.generation || slot.descriptor.is_none())
        {
            return Err(Error::InvalidDescriptor);
        }
        Ok(TextureRef {
            owner: self,
            index: id.index,
            generation: id.generation,
        })
    }

    /// Resolve a persistent buffer identity into a borrowed table reference.
    ///
    /// # Arguments
    ///
    /// * `id` - Identity previously obtained from [`BufferRef::id`].
    ///
    /// # Returns
    ///
    /// A reference branded with this borrow of the owning table, or
    /// [`Error::ResourceTableMismatch`] when `id` belongs to another table.
    pub fn buffer_ref(&self, id: BufferId) -> Result<BufferRef<'_>> {
        if id.owner != self.id {
            return Err(Error::ResourceTableMismatch);
        }
        let buffers = self.buffers.borrow();
        if buffers
            .get(id.index)
            .is_none_or(|slot| slot.generation != id.generation || slot.descriptor.is_none())
        {
            return Err(Error::InvalidDescriptor);
        }
        Ok(BufferRef {
            owner: self,
            index: id.index,
            generation: id.generation,
        })
    }

    /// Resolve a persistent sampler identity into a borrowed table reference.
    ///
    /// # Arguments
    ///
    /// * `id` - Identity previously obtained from [`SamplerRef::id`].
    ///
    /// # Returns
    ///
    /// A reference branded with this borrow of the owning table, or
    /// [`Error::ResourceTableMismatch`] when `id` belongs to another table.
    pub fn sampler_ref(&self, id: SamplerId) -> Result<SamplerRef<'_>> {
        self.validate_id(id.owner, id.index, &self.samplers)?;
        Ok(SamplerRef {
            owner: self,
            index: id.index,
        })
    }

    /// Resolve a persistent pipeline identity into a borrowed table reference.
    ///
    /// # Arguments
    ///
    /// * `id` - Identity previously obtained from [`RenderPipelineRef::id`].
    ///
    /// # Returns
    ///
    /// A reference branded with this borrow of the owning table, or
    /// [`Error::ResourceTableMismatch`] when `id` belongs to another table.
    pub fn render_pipeline_ref(&self, id: RenderPipelineId) -> Result<RenderPipelineRef<'_>> {
        self.validate_id(id.owner, id.index, &self.pipelines)?;
        Ok(RenderPipelineRef {
            owner: self,
            index: id.index,
        })
    }

    /// Define an immutable shader module and return its branded reference.
    pub fn define_shader_module(&self, desc: ShaderModuleDesc) -> Result<ShaderModuleRef<'_>> {
        let (index, generation) = self.define_program_slot(
            &self.shader_modules,
            &self.free_shader_module,
            MAX_SHADER_MODULES,
            desc,
        )?;
        Ok(ShaderModuleRef {
            owner: self,
            index,
            generation,
        })
    }
    /// Resolve a persistent shader module identity in its owning table.
    pub fn shader_module_ref(&self, id: ShaderModuleId) -> Result<ShaderModuleRef<'_>> {
        self.validate_program_id(id.owner, id.index, id.generation, &self.shader_modules)?;
        Ok(ShaderModuleRef {
            owner: self,
            index: id.index,
            generation: id.generation,
        })
    }
    /// Return an owned copy of a validated shader module descriptor.
    pub fn shader_module(&self, reference: ShaderModuleRef<'_>) -> Result<ShaderModuleDesc> {
        if !core::ptr::eq(reference.owner, self) {
            return Err(Error::ResourceTableMismatch);
        }
        self.shader_modules
            .borrow()
            .get(reference.index)
            .filter(|slot| slot.generation == reference.generation)
            .and_then(|slot| slot.descriptor.clone())
            .ok_or(Error::InvalidDescriptor)
    }
    /// Define an immutable bind group and return its branded reference.
    pub fn define_bind_group(&self, desc: BindGroupDesc) -> Result<BindGroupRef<'_>> {
        desc.validate(self)?;
        let mut groups = self.bind_groups.borrow_mut();
        if let Some(index) = self.free_bind_group.get() {
            let slot = &mut groups[index];
            self.free_bind_group.set(slot.next_free.take());
            slot.descriptor = Some(Rc::new(desc));
            #[cfg(feature = "backend-abi")]
            self.abi_changed();
            return Ok(BindGroupRef {
                owner: self,
                index,
                generation: slot.generation,
            });
        }
        if groups.len() >= MAX_BIND_GROUP_DEFINITIONS {
            return Err(Error::ResourceLimitExceeded);
        }
        groups.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        let index = groups.len();
        groups.push(BindGroupSlot {
            descriptor: Some(Rc::new(desc)),
            generation: 0,
            next_free: None,
        });
        #[cfg(feature = "backend-abi")]
        self.abi_changed();
        Ok(BindGroupRef {
            owner: self,
            index,
            generation: 0,
        })
    }
    /// Retire a bind-group identity so its bounded slot can be reused safely.
    /// Previously recorded commands and references using this identity become
    /// invalid. Shared descriptor snapshots remain valid independently.
    pub fn release_bind_group(&self, id: BindGroupId) -> Result<()> {
        self.bind_group_ref(id)?;
        let mut groups = self.bind_groups.borrow_mut();
        let slot = &mut groups[id.index];
        let next_generation = slot
            .generation
            .checked_add(1)
            .ok_or(Error::ResourceLimitExceeded)?;
        slot.descriptor = None;
        slot.generation = next_generation;
        slot.next_free = self.free_bind_group.get();
        self.free_bind_group.set(Some(id.index));
        #[cfg(feature = "backend-abi")]
        self.abi_changed();
        Ok(())
    }
    /// Resolve a persistent bind group identity in its owning table.
    pub fn bind_group_ref(&self, id: BindGroupId) -> Result<BindGroupRef<'_>> {
        if id.owner != self.id {
            return Err(Error::ResourceTableMismatch);
        }
        if self
            .bind_groups
            .borrow()
            .get(id.index)
            .is_none_or(|slot| slot.generation != id.generation || slot.descriptor.is_none())
        {
            return Err(Error::InvalidDescriptor);
        }
        Ok(BindGroupRef {
            owner: self,
            index: id.index,
            generation: id.generation,
        })
    }
    /// Return an owned copy of a validated bind group descriptor.
    pub fn bind_group(&self, reference: BindGroupRef<'_>) -> Result<BindGroupDesc> {
        self.bind_group_shared(reference)
            .map(|desc| (*desc).clone())
    }
    /// Return shared immutable binding metadata without copying its entries.
    /// The table qualification is checked on every call. The returned value
    /// remains valid while further definitions grow the table.
    pub fn bind_group_shared(&self, reference: BindGroupRef<'_>) -> Result<Rc<BindGroupDesc>> {
        if !core::ptr::eq(reference.owner, self) {
            return Err(Error::ResourceTableMismatch);
        }
        self.bind_groups
            .borrow()
            .get(reference.index)
            .filter(|slot| slot.generation == reference.generation)
            .and_then(|slot| slot.descriptor.clone())
            .ok_or(Error::InvalidDescriptor)
    }
    /// Define an immutable compute pipeline and return its branded reference.
    pub fn define_compute_pipeline(
        &self,
        desc: ComputePipelineDesc,
    ) -> Result<ComputePipelineRef<'_>> {
        self.shader_module_ref(desc.shader().module())?;
        let (index, generation) = self.define_program_slot(
            &self.compute_pipelines,
            &self.free_compute_pipeline,
            MAX_COMPUTE_PIPELINES,
            desc,
        )?;
        Ok(ComputePipelineRef {
            owner: self,
            index,
            generation,
        })
    }
    /// Resolve a persistent compute pipeline identity in its owning table.
    pub fn compute_pipeline_ref(&self, id: ComputePipelineId) -> Result<ComputePipelineRef<'_>> {
        self.validate_program_id(id.owner, id.index, id.generation, &self.compute_pipelines)?;
        Ok(ComputePipelineRef {
            owner: self,
            index: id.index,
            generation: id.generation,
        })
    }
    /// Return an owned copy of a validated compute pipeline descriptor.
    pub fn compute_pipeline(
        &self,
        reference: ComputePipelineRef<'_>,
    ) -> Result<ComputePipelineDesc> {
        if !core::ptr::eq(reference.owner, self) {
            return Err(Error::ResourceTableMismatch);
        }
        self.compute_pipelines
            .borrow()
            .get(reference.index)
            .filter(|slot| slot.generation == reference.generation)
            .and_then(|slot| slot.descriptor.clone())
            .ok_or(Error::InvalidDescriptor)
    }
    /// Define an immutable programmable render pipeline and return its branded reference.
    pub fn define_programmable_render_pipeline(
        &self,
        desc: ProgrammableRenderPipelineDesc,
    ) -> Result<ProgrammableRenderPipelineRef<'_>> {
        self.shader_module_ref(desc.vertex().module())?;
        self.shader_module_ref(desc.fragment().module())?;
        let (index, generation) = self.define_program_slot(
            &self.programmable_pipelines,
            &self.free_programmable_pipeline,
            MAX_PROGRAMMABLE_RENDER_PIPELINES,
            Rc::new(desc),
        )?;
        Ok(ProgrammableRenderPipelineRef {
            owner: self,
            index,
            generation,
        })
    }
    /// Resolve a persistent programmable render pipeline identity in its owning table.
    pub fn programmable_render_pipeline_ref(
        &self,
        id: ProgrammableRenderPipelineId,
    ) -> Result<ProgrammableRenderPipelineRef<'_>> {
        self.validate_program_id(
            id.owner,
            id.index,
            id.generation,
            &self.programmable_pipelines,
        )?;
        Ok(ProgrammableRenderPipelineRef {
            owner: self,
            index: id.index,
            generation: id.generation,
        })
    }
    /// Return an owned copy of a validated programmable render pipeline descriptor.
    pub fn programmable_render_pipeline(
        &self,
        reference: ProgrammableRenderPipelineRef<'_>,
    ) -> Result<ProgrammableRenderPipelineDesc> {
        self.programmable_render_pipeline_shared(reference)
            .map(|desc| (*desc).clone())
    }
    /// Return shared immutable pipeline metadata without copying its layout
    /// or vertex attributes. Ownership validation is identical to the copying
    /// getter and no table borrow is retained while the descriptor is used.
    pub fn programmable_render_pipeline_shared(
        &self,
        reference: ProgrammableRenderPipelineRef<'_>,
    ) -> Result<Rc<ProgrammableRenderPipelineDesc>> {
        if !core::ptr::eq(reference.owner, self) {
            return Err(Error::ResourceTableMismatch);
        }
        self.programmable_pipelines
            .borrow()
            .get(reference.index)
            .filter(|slot| slot.generation == reference.generation)
            .and_then(|slot| slot.descriptor.clone())
            .ok_or(Error::InvalidDescriptor)
    }

    /// Retire a shader only after all logical pipelines referencing it retire.
    /// Backend cache retirement and accepted-work completion must precede this call.
    pub fn release_shader_module(&self, id: ShaderModuleId) -> Result<()> {
        self.shader_module_ref(id)?;
        if self.compute_pipelines.borrow().iter().any(|slot| {
            slot.descriptor
                .as_ref()
                .is_some_and(|p| p.shader().module() == id)
        }) || self.programmable_pipelines.borrow().iter().any(|slot| {
            slot.descriptor
                .as_ref()
                .is_some_and(|p| p.vertex().module() == id || p.fragment().module() == id)
        }) {
            return Err(Error::InvalidDescriptor);
        }
        self.release_program_slot(&self.shader_modules, &self.free_shader_module, id.index)
    }

    /// Retire this generation after backend resources and accepted work retire.
    /// Existing recordings and references become invalid, even if its slot is reused.
    pub fn release_compute_pipeline(&self, id: ComputePipelineId) -> Result<()> {
        self.compute_pipeline_ref(id)?;
        self.release_program_slot(
            &self.compute_pipelines,
            &self.free_compute_pipeline,
            id.index,
        )
    }

    /// Retire this generation after backend resources and accepted work retire.
    /// Shared immutable descriptor snapshots retain their metadata, not a live identity.
    pub fn release_programmable_render_pipeline(
        &self,
        id: ProgrammableRenderPipelineId,
    ) -> Result<()> {
        self.programmable_render_pipeline_ref(id)?;
        self.release_program_slot(
            &self.programmable_pipelines,
            &self.free_programmable_pipeline,
            id.index,
        )
    }

    fn define_program_slot<T>(
        &self,
        slots: &RefCell<Vec<ProgramSlot<T>>>,
        free: &Cell<Option<usize>>,
        maximum: usize,
        descriptor: T,
    ) -> Result<(usize, u64)> {
        let mut slots = slots.borrow_mut();
        let result = if let Some(index) = free.get() {
            let slot = &mut slots[index];
            free.set(slot.next_free.take());
            slot.descriptor = Some(descriptor);
            (index, slot.generation)
        } else {
            if slots.len() >= maximum {
                return Err(Error::ResourceLimitExceeded);
            }
            slots.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
            let index = slots.len();
            slots.push(ProgramSlot {
                descriptor: Some(descriptor),
                generation: 0,
                next_free: None,
            });
            (index, 0)
        };
        #[cfg(feature = "backend-abi")]
        self.abi_changed();
        Ok(result)
    }

    fn release_program_slot<T>(
        &self,
        slots: &RefCell<Vec<ProgramSlot<T>>>,
        free: &Cell<Option<usize>>,
        index: usize,
    ) -> Result<()> {
        let mut slots = slots.borrow_mut();
        let slot = &mut slots[index];
        let next_generation = slot
            .generation
            .checked_add(1)
            .ok_or(Error::ResourceLimitExceeded)?;
        slot.descriptor = None;
        slot.generation = next_generation;
        slot.next_free = free.get();
        free.set(Some(index));
        #[cfg(feature = "backend-abi")]
        self.abi_changed();
        Ok(())
    }

    fn validate_program_id<T>(
        &self,
        owner: usize,
        index: usize,
        generation: u64,
        slots: &RefCell<Vec<ProgramSlot<T>>>,
    ) -> Result<()> {
        if owner != self.id {
            return Err(Error::ResourceTableMismatch);
        }
        if slots
            .borrow()
            .get(index)
            .is_none_or(|slot| slot.generation != generation || slot.descriptor.is_none())
        {
            return Err(Error::InvalidDescriptor);
        }
        Ok(())
    }

    pub(super) fn push<T>(
        &self,
        items: &RefCell<Vec<T>>,
        value: T,
        maximum: usize,
    ) -> Result<usize> {
        let mut items = items.borrow_mut();
        if items.len() >= maximum {
            return Err(Error::ResourceLimitExceeded);
        }
        items.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        let index = items.len();
        items.push(value);
        #[cfg(feature = "backend-abi")]
        self.abi_changed();
        Ok(index)
    }

    fn validate_id<T>(&self, owner: usize, index: usize, items: &RefCell<Vec<T>>) -> Result<()> {
        if owner != self.id {
            return Err(Error::ResourceTableMismatch);
        }
        if items.borrow().get(index).is_none() {
            return Err(Error::InvalidDescriptor);
        }
        Ok(())
    }
    /// Return the validated descriptor for a texture reference.
    ///
    /// # Arguments
    ///
    /// * `reference` - Texture reference branded by this resource table.
    ///
    /// # Returns
    ///
    /// The texture descriptor, or an error when the reference belongs to a
    /// different table or no longer identifies a defined resource.
    pub fn texture(&self, reference: TextureRef<'_>) -> Result<TextureDesc> {
        if !core::ptr::eq(reference.owner, self) {
            return Err(Error::ResourceTableMismatch);
        }
        self.textures
            .borrow()
            .get(reference.index)
            .filter(|slot| slot.generation == reference.generation)
            .and_then(|slot| slot.descriptor)
            .ok_or(Error::InvalidDescriptor)
    }
    /// Return the validated descriptor for a buffer reference.
    ///
    /// # Arguments
    ///
    /// * `reference` - Buffer reference branded by this resource table.
    ///
    /// # Returns
    ///
    /// The buffer descriptor, or an error when the reference belongs to a
    /// different table or no longer identifies a defined resource.
    pub fn buffer(&self, reference: BufferRef<'_>) -> Result<BufferDesc> {
        if !core::ptr::eq(reference.owner, self) {
            return Err(Error::ResourceTableMismatch);
        }
        self.buffers
            .borrow()
            .get(reference.index)
            .filter(|slot| slot.generation == reference.generation)
            .and_then(|slot| slot.descriptor)
            .ok_or(Error::InvalidDescriptor)
    }
    /// Return the validated descriptor for a sampler reference.
    ///
    /// # Arguments
    ///
    /// * `reference` - Sampler reference branded by this resource table.
    ///
    /// # Returns
    ///
    /// The sampler descriptor, or an error when the reference belongs to a
    /// different table or no longer identifies a defined resource.
    pub fn sampler(&self, reference: SamplerRef<'_>) -> Result<SamplerDesc> {
        if !core::ptr::eq(reference.owner, self) {
            return Err(Error::ResourceTableMismatch);
        }
        self.samplers
            .borrow()
            .get(reference.index)
            .copied()
            .ok_or(Error::InvalidDescriptor)
    }
    /// Borrow a validated pipeline descriptor without cloning its owned layout.
    pub(crate) fn with_pipeline<T>(
        &self,
        reference: RenderPipelineRef<'_>,
        access: impl FnOnce(&RenderPipelineDesc) -> T,
    ) -> Result<T> {
        if !core::ptr::eq(reference.owner, self) {
            return Err(Error::ResourceTableMismatch);
        }
        let pipelines = self.pipelines.borrow();
        let descriptor = pipelines
            .get(reference.index)
            .ok_or(Error::InvalidDescriptor)?;
        Ok(access(descriptor))
    }

    /// Return a cloned render-pipeline descriptor for a backend lowerer.
    ///
    /// # Arguments
    ///
    /// * `reference` - Render-pipeline reference branded by this resource table.
    ///
    /// # Returns
    ///
    /// The owned pipeline descriptor, or an error when the reference belongs
    /// to another table or no longer identifies a defined resource.
    pub fn render_pipeline(&self, reference: RenderPipelineRef<'_>) -> Result<RenderPipelineDesc> {
        self.with_pipeline(reference, Clone::clone)
    }
    pub(crate) fn same_texture(&self, left: TextureRef<'_>, right: TextureRef<'_>) -> Result<bool> {
        self.texture(left)?;
        self.texture(right)?;
        Ok(left.index == right.index && left.generation == right.generation)
    }
}

impl Default for ResourceTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Reference to a texture retained by one [`ResourceTable`].
#[derive(Clone, Copy)]
pub struct TextureRef<'r> {
    pub(crate) owner: &'r ResourceTable,
    pub(crate) index: usize,
    pub(crate) generation: u64,
}
/// Reference to a buffer retained by one [`ResourceTable`].
#[derive(Clone, Copy)]
pub struct BufferRef<'r> {
    pub(crate) owner: &'r ResourceTable,
    pub(crate) index: usize,
    pub(crate) generation: u64,
}
/// Reference to a sampler retained by one [`ResourceTable`].
#[derive(Clone, Copy)]
pub struct SamplerRef<'r> {
    pub(crate) owner: &'r ResourceTable,
    pub(crate) index: usize,
}
/// Reference to a render pipeline retained by one [`ResourceTable`].
#[derive(Clone, Copy)]
pub struct RenderPipelineRef<'r> {
    pub(crate) owner: &'r ResourceTable,
    pub(crate) index: usize,
}

/// Persistent table-qualified identity of a logical texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureId {
    pub(crate) owner: usize,
    pub(crate) index: usize,
    pub(crate) generation: u64,
}

/// Persistent table-qualified identity of a logical buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferId {
    pub(crate) owner: usize,
    pub(crate) index: usize,
    pub(crate) generation: u64,
}

/// Persistent table-qualified identity of a logical sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerId {
    pub(crate) owner: usize,
    pub(crate) index: usize,
}

/// Persistent table-qualified identity of a logical render pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RenderPipelineId {
    pub(crate) owner: usize,
    pub(crate) index: usize,
}

impl TextureRef<'_> {
    /// Return the backend resource slot assigned by the owning table.
    ///
    /// # Returns
    ///
    /// A stable slot until this texture is retired.
    pub const fn slot(self) -> usize {
        self.index
    }

    /// Return whether this reference belongs to `resources`.
    ///
    /// # Arguments
    ///
    /// * `resources` - Resource table to compare with this branded reference.
    ///
    /// # Returns
    ///
    /// `true` when the reference was created by `resources`.
    pub fn belongs_to(self, resources: &ResourceTable) -> bool {
        core::ptr::eq(self.owner, resources)
    }

    /// Return an owned identity that may outlive this table borrow.
    ///
    /// # Returns
    ///
    /// The table-qualified texture identity. Resolve it with
    /// [`ResourceTable::texture_ref`] when recording a later command buffer.
    pub const fn id(self) -> TextureId {
        TextureId {
            owner: self.owner.id,
            index: self.index,
            generation: self.generation,
        }
    }
}

impl BufferRef<'_> {
    /// Return the backend resource slot assigned by the owning table.
    ///
    /// # Returns
    ///
    /// A stable slot for the lifetime of the resource table.
    pub const fn slot(self) -> usize {
        self.index
    }

    /// Return an owned identity that may outlive this table borrow.
    ///
    /// # Returns
    ///
    /// The table-qualified buffer identity. Resolve it with
    /// [`ResourceTable::buffer_ref`] when recording a later command buffer.
    pub const fn id(self) -> BufferId {
        BufferId {
            owner: self.owner.id,
            index: self.index,
            generation: self.generation,
        }
    }
}

impl SamplerRef<'_> {
    /// Return the backend resource slot assigned by the owning table.
    ///
    /// # Returns
    ///
    /// A stable slot for the lifetime of the resource table.
    pub const fn slot(self) -> usize {
        self.index
    }

    /// Return an owned identity that may outlive this table borrow.
    ///
    /// # Returns
    ///
    /// The table-qualified sampler identity. Resolve it with
    /// [`ResourceTable::sampler_ref`] when recording a later command buffer.
    pub const fn id(self) -> SamplerId {
        SamplerId {
            owner: self.owner.id,
            index: self.index,
        }
    }
}

impl RenderPipelineRef<'_> {
    /// Return the backend resource slot assigned by the owning table.
    ///
    /// # Returns
    ///
    /// A stable slot for the lifetime of the resource table.
    pub const fn slot(self) -> usize {
        self.index
    }

    /// Return an owned identity that may outlive this table borrow.
    ///
    /// # Returns
    ///
    /// The table-qualified pipeline identity. Resolve it with
    /// [`ResourceTable::render_pipeline_ref`] when recording a later command
    /// buffer.
    pub const fn id(self) -> RenderPipelineId {
        RenderPipelineId {
            owner: self.owner.id,
            index: self.index,
        }
    }
}

macro_rules! impl_resource_ref_traits {
    ($reference:ident) => {
        impl fmt::Debug for $reference<'_> {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(concat!(stringify!($reference), "(..)"))
            }
        }

        impl PartialEq for $reference<'_> {
            fn eq(&self, other: &Self) -> bool {
                core::ptr::eq(self.owner, other.owner) && self.index == other.index
            }
        }

        impl Eq for $reference<'_> {}
    };
}

impl fmt::Debug for TextureRef<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("TextureRef(..)")
    }
}
impl PartialEq for TextureRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        core::ptr::eq(self.owner, other.owner)
            && self.index == other.index
            && self.generation == other.generation
    }
}
impl Eq for TextureRef<'_> {}
impl_resource_ref_traits!(BufferRef);
impl_resource_ref_traits!(SamplerRef);
impl_resource_ref_traits!(RenderPipelineRef);

macro_rules! impl_program_ref_traits {
    ($reference:ident) => {
        impl fmt::Debug for $reference<'_> {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(concat!(stringify!($reference), "(..)"))
            }
        }
        impl PartialEq for $reference<'_> {
            fn eq(&self, other: &Self) -> bool {
                core::ptr::eq(self.owner, other.owner)
                    && self.index == other.index
                    && self.generation == other.generation
            }
        }
        impl Eq for $reference<'_> {}
    };
}

/// Borrowed reference to an immutable shader module.
#[derive(Clone, Copy)]
pub struct ShaderModuleRef<'r> {
    pub(crate) owner: &'r ResourceTable,
    pub(crate) index: usize,
    pub(crate) generation: u64,
}
/// Persistent table-qualified shader module identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShaderModuleId {
    pub(crate) owner: usize,
    pub(crate) index: usize,
    pub(crate) generation: u64,
}
impl ShaderModuleRef<'_> {
    /// Return the table-local backend slot for this generation.
    pub const fn slot(self) -> usize {
        self.index
    }
    /// Return this slot's generation for cache and ABI retirement checks.
    pub const fn generation(self) -> u64 {
        self.generation
    }
    /// Return a persistent identity for later resolution by the owning table.
    pub const fn id(self) -> ShaderModuleId {
        ShaderModuleId {
            owner: self.owner.id,
            index: self.index,
            generation: self.generation,
        }
    }
}
impl_program_ref_traits!(ShaderModuleRef);

/// Borrowed reference to an immutable bind group.
#[derive(Clone, Copy)]
pub struct BindGroupRef<'r> {
    pub(crate) owner: &'r ResourceTable,
    pub(crate) index: usize,
    pub(crate) generation: u64,
}
/// Persistent table-qualified bind group identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindGroupId {
    pub(crate) owner: usize,
    pub(crate) index: usize,
    pub(crate) generation: u64,
}
impl BindGroupRef<'_> {
    /// Return the table-local backend slot for this generation.
    pub const fn slot(self) -> usize {
        self.index
    }
    /// Return a persistent identity for later resolution by the owning table.
    pub const fn id(self) -> BindGroupId {
        BindGroupId {
            owner: self.owner.id,
            index: self.index,
            generation: self.generation,
        }
    }
}
impl fmt::Debug for BindGroupRef<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("BindGroupRef(..)")
    }
}
impl PartialEq for BindGroupRef<'_> {
    fn eq(&self, other: &Self) -> bool {
        core::ptr::eq(self.owner, other.owner)
            && self.index == other.index
            && self.generation == other.generation
    }
}
impl Eq for BindGroupRef<'_> {}

/// Borrowed reference to an immutable compute pipeline.
#[derive(Clone, Copy)]
pub struct ComputePipelineRef<'r> {
    pub(crate) owner: &'r ResourceTable,
    pub(crate) index: usize,
    pub(crate) generation: u64,
}
/// Persistent table-qualified compute pipeline identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ComputePipelineId {
    pub(crate) owner: usize,
    pub(crate) index: usize,
    pub(crate) generation: u64,
}
impl ComputePipelineRef<'_> {
    /// Return the table-local backend slot for this generation.
    pub const fn slot(self) -> usize {
        self.index
    }
    /// Return this slot's generation for cache and ABI retirement checks.
    pub const fn generation(self) -> u64 {
        self.generation
    }
    /// Return a persistent identity for later resolution by the owning table.
    pub const fn id(self) -> ComputePipelineId {
        ComputePipelineId {
            owner: self.owner.id,
            index: self.index,
            generation: self.generation,
        }
    }
}
impl_program_ref_traits!(ComputePipelineRef);

/// Borrowed reference to an immutable programmable render pipeline.
#[derive(Clone, Copy)]
pub struct ProgrammableRenderPipelineRef<'r> {
    pub(crate) owner: &'r ResourceTable,
    pub(crate) index: usize,
    pub(crate) generation: u64,
}
/// Persistent table-qualified programmable render pipeline identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProgrammableRenderPipelineId {
    pub(crate) owner: usize,
    pub(crate) index: usize,
    pub(crate) generation: u64,
}
impl ProgrammableRenderPipelineRef<'_> {
    /// Return the table-local backend slot for this generation.
    pub const fn slot(self) -> usize {
        self.index
    }
    /// Return this slot's generation for cache and ABI retirement checks.
    pub const fn generation(self) -> u64 {
        self.generation
    }
    /// Return a persistent identity for later resolution by the owning table.
    pub const fn id(self) -> ProgrammableRenderPipelineId {
        ProgrammableRenderPipelineId {
            owner: self.owner.id,
            index: self.index,
            generation: self.generation,
        }
    }
}
impl_program_ref_traits!(ProgrammableRenderPipelineRef);

#[cfg(test)]
mod shared_metadata_tests {
    use super::*;
    use crate::ir::*;
    use alloc::vec;

    #[test]
    fn shared_bindings_retain_identity_across_table_growth_and_validate_owners() {
        let table = ResourceTable::new();
        let foreign = ResourceTable::new();
        let buffer = table
            .define_buffer(BufferDesc::new(16, BufferUsage::UNIFORM).unwrap())
            .unwrap()
            .id();
        let layout = BindGroupLayoutDesc::new(vec![BindGroupLayoutEntry::new(
            0,
            ShaderStages::VERTEX,
            BindingType::UniformBuffer,
        )])
        .unwrap();
        let desc = BindGroupDesc::new(
            &table,
            layout,
            vec![BindGroupEntry::new(
                0,
                BindingResource::Buffer {
                    buffer,
                    offset: 0,
                    size: 16,
                },
            )],
        )
        .unwrap();
        let reference = table.define_bind_group(desc.clone()).unwrap();
        let shared = table.bind_group_shared(reference).unwrap();
        for _ in 0..32 {
            table.define_bind_group(desc.clone()).unwrap();
            assert!(Rc::ptr_eq(
                &shared,
                &table.bind_group_shared(reference).unwrap()
            ));
        }
        let copied = table.bind_group(reference).unwrap();
        assert_eq!(*shared, copied);
        assert_ne!(shared.entries().as_ptr(), copied.entries().as_ptr());
        assert_eq!(
            foreign.bind_group_shared(reference).unwrap_err(),
            Error::ResourceTableMismatch
        );
        assert_eq!(
            foreign.bind_group(reference).unwrap_err(),
            Error::ResourceTableMismatch
        );
    }

    #[test]
    fn shared_pipelines_preserve_copying_getter_and_survive_new_definitions() {
        let table = ResourceTable::new();
        let foreign = ResourceTable::new();
        let shader = table
            .define_shader_module(
                ShaderModuleDesc::wgsl(
                    "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
                     @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"
                        .into(),
                )
                .unwrap(),
            )
            .unwrap();
        let desc = ProgrammableRenderPipelineDesc::new(
            ShaderEntryPoint::new(shader, ShaderStage::Vertex, "vs".into()).unwrap(),
            ShaderEntryPoint::new(shader, ShaderStage::Fragment, "fs".into()).unwrap(),
            PipelineLayoutDesc::new(vec![]).unwrap(),
            TextureFormat::Rgba8Unorm,
            Some(
                VertexBufferLayout::new(
                    8,
                    vec![VertexAttribute::new(0, VertexFormat::Float32x2, 0)],
                )
                .unwrap(),
            ),
            PrimitiveTopology::TriangleList,
            BlendState::REPLACE,
            RasterState::new(CullMode::None, FrontFace::CounterClockwise),
        )
        .unwrap();
        let reference = table
            .define_programmable_render_pipeline(desc.clone())
            .unwrap();
        let shared = table
            .programmable_render_pipeline_shared(reference)
            .unwrap();
        for _ in 0..32 {
            table
                .define_programmable_render_pipeline(desc.clone())
                .unwrap();
            assert!(Rc::ptr_eq(
                &shared,
                &table
                    .programmable_render_pipeline_shared(reference)
                    .unwrap()
            ));
        }
        let copied = table.programmable_render_pipeline(reference).unwrap();
        assert_eq!(*shared, copied);
        assert_ne!(
            shared.vertex_buffer().unwrap().attributes().as_ptr(),
            copied.vertex_buffer().unwrap().attributes().as_ptr()
        );
        assert_eq!(
            foreign
                .programmable_render_pipeline_shared(reference)
                .unwrap_err(),
            Error::ResourceTableMismatch
        );
        assert_eq!(
            foreign.programmable_render_pipeline(reference).unwrap_err(),
            Error::ResourceTableMismatch
        );
    }
}
