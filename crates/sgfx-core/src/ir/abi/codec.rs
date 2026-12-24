//! Scalar/descriptor encoding for R2 and R3 snapshots. Enum numbers here are ABI numbers,
//! independent of Rust discriminants. Existing numbers must never be reordered.

use super::*;
use alloc::{string::String, vec::Vec};

pub(super) trait Codec: Sized {
    fn put(&self, w: &mut Vec<u64>);
    fn get(r: &mut Reader<'_>, table: &ResourceTable) -> Result<Self>;
}

#[derive(Clone)]
pub(super) struct Reader<'a> {
    pub words: &'a [u64],
}
impl<'a> Reader<'a> {
    #[inline(always)]
    pub fn word(&mut self) -> Result<u64> {
        let (first, rest) = self.words.split_first().ok_or(Error::InvalidDescriptor)?;
        self.words = rest;
        Ok(*first)
    }
    #[inline(always)]
    pub fn take(&mut self, count: usize) -> Result<&'a [u64]> {
        if count > self.words.len() {
            return Err(Error::InvalidDescriptor);
        }
        let (value, rest) = self.words.split_at(count);
        self.words = rest;
        Ok(value)
    }
    #[inline(always)]
    pub fn value<T: Codec>(&mut self, t: &ResourceTable) -> Result<T> {
        T::get(self, t)
    }
    #[inline(always)]
    pub fn end(&self) -> Result<()> {
        if self.words.is_empty() {
            Ok(())
        } else {
            Err(Error::InvalidDescriptor)
        }
    }
}

macro_rules! integer {
    ($($ty:ty),*) => { $(impl Codec for $ty {
        #[inline(always)]
        fn put(&self, w: &mut Vec<u64>) { w.push(*self as u64); }
        #[inline(always)]
        fn get(r: &mut Reader<'_>, _: &ResourceTable) -> Result<Self> {
            Self::try_from(r.word()?).map_err(|_| Error::InvalidValue)
        }
    })* };
}
integer!(u8, u32, u64, usize);
impl Codec for i32 {
    fn put(&self, w: &mut Vec<u64>) {
        (*self as u32).put(w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        Ok(u32::get(r, t)? as i32)
    }
}
impl Codec for bool {
    fn put(&self, w: &mut Vec<u64>) {
        w.push(u64::from(*self));
    }
    fn get(r: &mut Reader<'_>, _: &ResourceTable) -> Result<Self> {
        match r.word()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Error::InvalidValue),
        }
    }
}
impl Codec for f32 {
    fn put(&self, w: &mut Vec<u64>) {
        self.to_bits().put(w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        Ok(Self::from_bits(u32::get(r, t)?))
    }
}
impl<T: Codec> Codec for Option<T> {
    fn put(&self, w: &mut Vec<u64>) {
        self.is_some().put(w);
        if let Some(v) = self {
            v.put(w);
        }
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        if bool::get(r, t)? {
            Ok(Some(T::get(r, t)?))
        } else {
            Ok(None)
        }
    }
}
impl<T: Codec> Codec for Vec<T> {
    fn put(&self, w: &mut Vec<u64>) {
        self.len().put(w);
        for v in self {
            v.put(w);
        }
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        let count = usize::get(r, t)?;
        if count > r.words.len() {
            return Err(Error::InvalidDescriptor);
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(count)
            .map_err(|_| Error::OutOfMemory)?;
        for _ in 0..count {
            result.push(T::get(r, t)?);
        }
        Ok(result)
    }
}
pub(super) fn put_bytes(bytes: &[u8], w: &mut Vec<u64>) {
    bytes.len().put(w);
    for chunk in bytes.chunks(8) {
        let mut value = [0; 8];
        value[..chunk.len()].copy_from_slice(chunk);
        w.push(u64::from_le_bytes(value));
    }
}
pub(super) fn get_bytes(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Vec<u8>> {
    let len = usize::get(r, t)?;
    let words = r.take(len.div_ceil(8))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| Error::OutOfMemory)?;
    for value in words {
        let chunk = value.to_le_bytes();
        bytes.extend_from_slice(&chunk[..(len - bytes.len()).min(8)]);
    }
    Ok(bytes)
}
impl Codec for String {
    fn put(&self, w: &mut Vec<u64>) {
        put_bytes(self.as_bytes(), w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        String::from_utf8(get_bytes(r, t)?).map_err(|_| Error::InvalidValue)
    }
}

macro_rules! enumeration {
    ($ty:ident {$($variant:ident=$number:literal),* $(,)?}) => {
        impl Codec for $ty {
            fn put(&self,w:&mut Vec<u64>) { w.push(match self {$(Self::$variant=>$number),*}); }
            fn get(r:&mut Reader<'_>,_:&ResourceTable)->Result<Self>{match r.word()?{$($number=>Ok(Self::$variant),)* _=>Err(Error::InvalidValue)}}
        }
    };
}
enumeration!(TextureFormat {Bgra8Unorm=0,Bgra8UnormSrgb=1,Rgba8Unorm=2,Rgba8UnormSrgb=3,R8Unorm=4,Nv12=5,Depth32Float=6,Rg8Unorm=7,Rgba16Float=8,Rgba32Float=9});
enumeration!(FilterMode {Nearest=0,Linear=1});
enumeration!(AddressMode {ClampToEdge=0,Repeat=1,MirrorRepeat=2,ClampToBorder=3});
enumeration!(CompareFunction {Never=0,Less=1,Equal=2,LessEqual=3,Greater=4,NotEqual=5,GreaterEqual=6,Always=7});
enumeration!(VertexFormat {Sint32=0,Uint32=1,Float16x2=2,Float16x4=3,Sint16x4=4,Snorm10_10_10_2=5,Float32x2=6,Float32x3=7,Float32x4=8,Unorm8x4=9,Uint16x2=10,Float32=11,Snorm8x4=12,Sint16x2=13,Uint32x2=14,Uint32x3=15,Uint32x4=16,Sint32x2=17,Sint32x3=18,Sint32x4=19});
enumeration!(VertexStepMode {Vertex=0,Instance=1});
enumeration!(PrimitiveTopology {TriangleList=0,TriangleStrip=1,TriangleFan=2,LineList=3,LineStrip=4,PointList=5});
enumeration!(IndexFormat {Uint16=0,Uint32=1});
enumeration!(TextureSampleMode {Rgba=0,RgbIgnoreAlpha=1,AlphaMask=2});
enumeration!(BlendFactor {Zero=0,One=1,SourceAlpha=2,OneMinusSourceAlpha=3,DestinationAlpha=4,OneMinusDestinationAlpha=5,SourceColor=6,OneMinusSourceColor=7,DestinationColor=8,OneMinusDestinationColor=9,Constant=10,OneMinusConstant=11,ConstantAlpha=12,OneMinusConstantAlpha=13,SourceAlphaSaturated=14});
enumeration!(BlendOp {Add=0,Subtract=1,ReverseSubtract=2,Min=3,Max=4});
enumeration!(PolygonMode {Fill=0,Line=1,Point=2});
enumeration!(LogicOp {Clear=0,And=1,AndReverse=2,Copy=3,AndInverted=4,NoOp=5,Xor=6,Or=7,Nor=8,Equivalent=9,Invert=10,OrReverse=11,CopyInverted=12,OrInverted=13,Nand=14,Set=15});
enumeration!(CullMode {None=0,Front=1,Back=2});
enumeration!(FrontFace {Clockwise=0,CounterClockwise=1});
enumeration!(StorageTextureAccess {WriteOnly=0});
enumeration!(BufferAccess {CopyDestination=0,CopySource=1,Vertex=2,Index=3,Uniform=4,StorageRead=5,StorageReadWrite=6});
enumeration!(TextureAccess {CopyDestination=0,CopySource=1,Sampled=2,RenderAttachment=3,StorageWrite=4});
enumeration!(ShaderStage {Vertex=0,Fragment=1,Compute=2});
enumeration!(TextureViewDimension {D2=0,D2Array=1,Cube=2,D1=3,D1Array=4});
enumeration!(StoreOp {Store=0,DontCare=1});

macro_rules! flags {
    ($ty:ident, $($flag:ident),*) => {
        impl Codec for $ty {
            fn put(&self,w:&mut Vec<u64>){let mut bits=0u64; let mut shift=0; $(if self.contains(Self::$flag){bits|=1<<shift;} shift+=1;)* let _=shift; w.push(bits);}
            fn get(r:&mut Reader<'_>,_:&ResourceTable)->Result<Self>{let mut bits=r.word()?; let mut value=Self::empty(); $(if bits&1!=0{value=value.union(Self::$flag);} bits>>=1;)* if bits!=0{Err(Error::InvalidValue)}else{Ok(value)}}
        }
    };
}
flags!(
    TextureUsage,
    COPY_SRC,
    COPY_DST,
    SAMPLED,
    RENDER_ATTACHMENT,
    PRESENT,
    STORAGE
);
flags!(
    BufferUsage,
    COPY_SRC,
    COPY_DST,
    VERTEX,
    INDEX,
    UNIFORM,
    STORAGE
);
flags!(ShaderStages, VERTEX, FRAGMENT, COMPUTE);

// The following descriptors are exchanged on creation/change, not per draw.
macro_rules! record {
    ($ty:ident, $($get:ident),+ => $new:expr) => {
        impl Codec for $ty {
            fn put(&self,w:&mut Vec<u64>){$(self.$get().put(w);)+}
            fn get(r:&mut Reader<'_>,t:&ResourceTable)->Result<Self>{($new)(r,t)}
        }
    };
}
record!(Extent2D,width,height => |r:&mut Reader<'_>,t| Extent2D::new(r.value(t)?,r.value(t)?));
record!(PixelRect,x,y,width,height => |r:&mut Reader<'_>,t| PixelRect::new(r.value(t)?,r.value(t)?,r.value(t)?,r.value(t)?));
record!(BufferDesc,size,usage => |r:&mut Reader<'_>,t| BufferDesc::new(r.value(t)?,r.value(t)?));
record!(DepthState,format,compare,write_enabled => |r:&mut Reader<'_>,t| Ok(DepthState::new(r.value(t)?,r.value(t)?,r.value(t)?)));
record!(VertexAttribute,location,format,offset => |r:&mut Reader<'_>,t| Ok(VertexAttribute::new(r.value(t)?,r.value(t)?,r.value(t)?)));
record!(BlendComponent,source_factor,destination_factor,operation => |r:&mut Reader<'_>,t| Ok(BlendComponent::new(r.value(t)?,r.value(t)?,r.value(t)?)));
record!(BlendState,color,alpha => |r:&mut Reader<'_>,t| Ok(BlendState::new(r.value(t)?,r.value(t)?)));
record!(RasterState,cull_mode,front_face => |r:&mut Reader<'_>,t| Ok(RasterState::new(r.value(t)?,r.value(t)?)));
record!(DrawUniforms,transform,color => |r:&mut Reader<'_>,t| Ok(DrawUniforms::new(r.value(t)?,r.value(t)?)));
record!(PushConstantRange,stages,offset,size => |r:&mut Reader<'_>,t| PushConstantRange::new(r.value(t)?,r.value(t)?,r.value(t)?));
record!(BindGroupLayoutEntry,binding,visibility,ty => |r:&mut Reader<'_>,t| Ok(BindGroupLayoutEntry::new(r.value(t)?,r.value(t)?,r.value(t)?)));
record!(BindGroupEntry,binding,resource => |r:&mut Reader<'_>,t| Ok(BindGroupEntry::new(r.value(t)?,r.value(t)?)));
record!(ColorTargetState,format,blend,write_mask => |r:&mut Reader<'_>,t| ColorTargetState::new(r.value(t)?,r.value(t)?,r.value(t)?));

impl<T: Codec> Codec for &[T] {
    fn put(&self, w: &mut Vec<u64>) {
        self.len().put(w);
        for v in *self {
            v.put(w);
        }
    }
    fn get(_: &mut Reader<'_>, _: &ResourceTable) -> Result<Self> {
        Err(Error::InvalidDescriptor)
    }
}
impl Codec for ColorWriteMask {
    fn put(&self, w: &mut Vec<u64>) {
        self.bits().put(w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        Self::from_bits(r.value(t)?)
    }
}
// Pack floats in pairs. Large uniform arrays keep their original byte size.
fn put_floats<const N: usize>(v: [f32; N], w: &mut Vec<u64>) {
    for c in v.chunks(2) {
        w.push(
            u64::from(c[0].to_bits())
                | (u64::from(c.get(1).copied().unwrap_or(0.0).to_bits()) << 32),
        );
    }
}
fn get_floats<const N: usize>(r: &mut Reader<'_>) -> Result<[f32; N]> {
    let mut v = [0.0; N];
    for c in v.chunks_mut(2) {
        let w = r.word()?;
        c[0] = f32::from_bits(w as u32);
        if c.len() == 2 {
            c[1] = f32::from_bits((w >> 32) as u32);
        }
    }
    Ok(v)
}
impl Codec for Color {
    fn put(&self, w: &mut Vec<u64>) {
        put_floats(self.components(), w);
    }
    fn get(r: &mut Reader<'_>, _: &ResourceTable) -> Result<Self> {
        let [a, b, c, d] = get_floats(r)?;
        Self::rgba(a, b, c, d)
    }
}
impl Codec for Transform {
    fn put(&self, w: &mut Vec<u64>) {
        put_floats(self.columns(), w);
    }
    fn get(r: &mut Reader<'_>, _: &ResourceTable) -> Result<Self> {
        Self::from_columns(get_floats(r)?)
    }
}
impl Codec for Viewport {
    fn put(&self, w: &mut Vec<u64>) {
        put_floats(self.components(), w);
    }
    fn get(r: &mut Reader<'_>, _: &ResourceTable) -> Result<Self> {
        let [a, b, c, d, e, f] = get_floats(r)?;
        Self::new(a, b, c, d, e, f)
    }
}

impl Codec for LoadOp {
    fn put(&self, w: &mut Vec<u64>) {
        match self {
            Self::Load => w.push(0),
            Self::Clear(c) => {
                w.push(1);
                c.put(w)
            }
            Self::DontCare => w.push(2),
        }
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        match r.word()? {
            0 => Ok(Self::Load),
            1 => Ok(Self::Clear(r.value(t)?)),
            2 => Ok(Self::DontCare),
            _ => Err(Error::InvalidValue),
        }
    }
}
impl Codec for DepthLoadOp {
    fn put(&self, w: &mut Vec<u64>) {
        match self {
            Self::Load => w.push(0),
            Self::Clear(c) => {
                w.push(1);
                c.put(w)
            }
            Self::DontCare => w.push(2),
        }
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        match r.word()? {
            0 => Ok(Self::Load),
            1 => Ok(Self::Clear(r.value(t)?)),
            2 => Ok(Self::DontCare),
            _ => Err(Error::InvalidValue),
        }
    }
}
impl Codec for FragmentProgram {
    fn put(&self, w: &mut Vec<u64>) {
        match self {
            Self::Solid => w.push(0),
            Self::VertexColor => w.push(1),
            Self::Texture(m) => {
                w.push(2);
                m.put(w)
            }
            Self::TextureVertexColor(m) => {
                w.push(3);
                m.put(w)
            }
        }
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        match r.word()? {
            0 => Ok(Self::Solid),
            1 => Ok(Self::VertexColor),
            2 => Ok(Self::Texture(r.value(t)?)),
            3 => Ok(Self::TextureVertexColor(r.value(t)?)),
            _ => Err(Error::InvalidValue),
        }
    }
}

impl Codec for TextureDesc {
    fn put(&self, w: &mut Vec<u64>) {
        self.format().put(w);
        self.extent().put(w);
        self.usage().put(w);
        self.mip_level_count().put(w);
        self.array_layer_count().put(w);
        self.cube_compatible().put(w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        Self::new(r.value(t)?, r.value(t)?, r.value(t)?)?
            .with_mip_level_count(r.value(t)?)?
            .with_array_layer_count(r.value(t)?)?
            .with_cube_compatible(r.value(t)?)
    }
}
impl Codec for SamplerDesc {
    fn put(&self, w: &mut Vec<u64>) {
        self.min_filter().put(w);
        self.mag_filter().put(w);
        self.address_u().put(w);
        self.address_v().put(w);
        self.mip_filter().put(w);
        self.min_lod().put(w);
        self.max_lod().put(w);
        self.compare().put(w);
        // Samplers occupy length-delimited rows. Preserve the exact historical
        // encoding for isotropic samplers; old readers reject an extended row.
        let extended =
            self.lod_bias() != 0.0 || self.border_color() != [0; 4] || !self.seamless_cube();
        if self.anisotropy() > 1 || extended {
            self.anisotropy().put(w);
        }
        if self.lod_bias() != 0.0 {
            w.push(LOD_BIAS);
            self.lod_bias().put(w);
        }
        if self.border_color() != [0; 4] {
            w.push(BORDER_COLOR);
            for component in self.border_color() {
                component.put(w);
            }
        }
        if !self.seamless_cube() {
            w.push(CUBE_FACE_EDGES);
        }
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        let sampler = Self::new(r.value(t)?, r.value(t)?, r.value(t)?, r.value(t)?)
            .with_mip_filter(r.value(t)?, r.value(t)?, r.value(t)?)?
            .with_compare(r.value(t)?);
        if r.words.is_empty() {
            return Ok(sampler);
        }
        let mut sampler = sampler.with_anisotropy(r.value(t)?)?;
        while !r.words.is_empty() {
            sampler = match r.word()? {
                LOD_BIAS => sampler.with_lod_bias(r.value(t)?)?,
                BORDER_COLOR => {
                    sampler.with_border_color([r.value(t)?, r.value(t)?, r.value(t)?, r.value(t)?])
                }
                CUBE_FACE_EDGES => sampler.with_seamless_cube(false),
                _ => return Err(Error::InvalidValue),
            };
        }
        Ok(sampler)
    }
}
impl Codec for VertexBufferLayout {
    fn put(&self, w: &mut Vec<u64>) {
        self.stride().put(w);
        self.attributes().put(w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        Self::new(r.value(t)?, r.value(t)?)
    }
}
impl Codec for RenderPipelineDesc {
    fn put(&self, w: &mut Vec<u64>) {
        self.target_format().put(w);
        self.topology().put(w);
        self.vertex_buffer().put(w);
        self.fragment().put(w);
        self.blend().put(w);
        self.raster().put(w);
        self.depth_state().put(w);
        put_bias(self.raster(), w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        let d = Self::new(
            r.value(t)?,
            r.value(t)?,
            r.value(t)?,
            r.value(t)?,
            r.value(t)?,
            r.value(t)?,
        )?;
        let mut d = match r.value(t)? {
            Some(depth) => d.with_depth_state(depth)?,
            None => d,
        };
        let raster = d.raster();
        d = d.with_raster_state(get_bias(raster, r, t)?);
        r.end()?;
        Ok(d)
    }
}

macro_rules! identity {
    ($ty:ident,$resolve:ident) => {
        impl Codec for $ty {
            fn put(&self, w: &mut Vec<u64>) {
                self.index.put(w);
            }
            fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
                let id = Self {
                    owner: t.id,
                    index: r.value(t)?,
                };
                t.$resolve(id)?;
                Ok(id)
            }
        }
    };
}

macro_rules! program_identity {
    ($id:ident, $resolve:ident) => {
        impl Codec for $id {
            fn put(&self, w: &mut Vec<u64>) {
                self.index.put(w);
                self.generation.put(w);
            }
            fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
                let id = Self {
                    owner: t.id,
                    index: r.value(t)?,
                    generation: if t.abi.legacy_program_ids.get() {
                        0
                    } else {
                        r.value(t)?
                    },
                };
                t.$resolve(id)?;
                Ok(id)
            }
        }
    };
}

identity!(SamplerId, sampler_ref);
identity!(RenderPipelineId, render_pipeline_ref);
program_identity!(ShaderModuleId, shader_module_ref);

program_identity!(ComputePipelineId, compute_pipeline_ref);
program_identity!(
    ProgrammableRenderPipelineId,
    programmable_render_pipeline_ref
);
impl Codec for BufferId {
    fn put(&self, w: &mut Vec<u64>) {
        self.index.put(w);
        self.generation.put(w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        let id = Self {
            owner: t.id,
            index: r.value(t)?,
            generation: r.value(t)?,
        };
        // Historical immutable bind groups can retain retired identities.
        // Resolving a command operand (or validating a group for use) checks
        // the generation, rather than reviving an old slot during import.
        Ok(id)
    }
}
impl Codec for TextureId {
    fn put(&self, w: &mut Vec<u64>) {
        self.index.put(w);
        self.generation.put(w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        let id = Self {
            owner: t.id,
            index: r.value(t)?,
            generation: r.value(t)?,
        };
        // Historical immutable bind groups can retain retired identities.
        // Resolving a command operand (or validating a group for use) checks
        // the generation, rather than reviving an old slot during import.
        Ok(id)
    }
}
impl Codec for BindGroupId {
    fn put(&self, w: &mut Vec<u64>) {
        self.index.put(w);
        self.generation.put(w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        let id = Self {
            owner: t.id,
            index: r.value(t)?,
            generation: r.value(t)?,
        };
        // Historical immutable bind groups can retain retired identities.
        // Resolving a command operand (or validating a group for use) checks
        // the generation, rather than reviving an old slot during import.
        Ok(id)
    }
}

impl Codec for ShaderModuleDesc {
    fn put(&self, w: &mut Vec<u64>) {
        match self.source() {
            ShaderSource::SpirV(v) => {
                w.push(0);
                v.put(w)
            }
            ShaderSource::Wgsl(v) => {
                w.push(1);
                v.put(w)
            }
        }
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        match r.word()? {
            0 => Self::spirv(r.value(t)?),
            1 => Self::wgsl(r.value(t)?),
            _ => Err(Error::InvalidValue),
        }
    }
}
impl Codec for ShaderEntryPoint {
    fn put(&self, w: &mut Vec<u64>) {
        self.module().put(w);
        self.stage().put(w);
        put_bytes(self.entry_point().as_bytes(), w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        Self::new(t.shader_module_ref(r.value(t)?)?, r.value(t)?, r.value(t)?)
    }
}
impl Codec for BindingType {
    fn put(&self, w: &mut Vec<u64>) {
        match self {
            Self::UniformBuffer => w.push(0),
            Self::StorageBuffer { read_only } => {
                w.push(1);
                read_only.put(w)
            }
            Self::SampledTexture => w.push(2),
            Self::SampledTextureView { dimension, depth } => {
                w.push(3);
                dimension.put(w);
                depth.put(w)
            }
            Self::Sampler => w.push(4),
            Self::ComparisonSampler => w.push(5),
            Self::StorageTexture { format, access } => {
                w.push(6);
                format.put(w);
                access.put(w)
            }
        }
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        Ok(match r.word()? {
            0 => Self::UniformBuffer,
            1 => Self::StorageBuffer {
                read_only: r.value(t)?,
            },
            2 => Self::SampledTexture,
            3 => Self::SampledTextureView {
                dimension: r.value(t)?,
                depth: r.value(t)?,
            },
            4 => Self::Sampler,
            5 => Self::ComparisonSampler,
            6 => Self::StorageTexture {
                format: r.value(t)?,
                access: r.value(t)?,
            },
            _ => return Err(Error::InvalidValue),
        })
    }
}
impl Codec for BindGroupLayoutDesc {
    fn put(&self, w: &mut Vec<u64>) {
        self.entries().put(w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        Self::new(r.value(t)?)
    }
}
impl Codec for PipelineLayoutDesc {
    fn put(&self, w: &mut Vec<u64>) {
        self.bind_groups().put(w);
        self.push_constant_ranges().put(w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        Self::new(r.value(t)?)?.with_push_constant_ranges(r.value(t)?)
    }
}
impl Codec for BindingResource {
    fn put(&self, w: &mut Vec<u64>) {
        match self {
            Self::Buffer {
                buffer,
                offset,
                size,
            } => {
                w.push(0);
                buffer.put(w);
                offset.put(w);
                size.put(w)
            }
            Self::Texture(v) => {
                w.push(1);
                v.put(w)
            }
            Self::Sampler(v) => {
                w.push(2);
                v.put(w)
            }
            Self::TextureView { texture, view } => {
                w.push(3);
                texture.put(w);
                view.format().put(w);
                view.dimension().put(w);
                view.base_mip_level().put(w);
                view.mip_level_count().put(w);
                view.base_array_layer().put(w);
                view.array_layer_count().put(w)
            }
        }
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        Ok(match r.word()? {
            0 => Self::Buffer {
                buffer: r.value(t)?,
                offset: r.value(t)?,
                size: r.value(t)?,
            },
            1 => Self::Texture(r.value(t)?),
            2 => Self::Sampler(r.value(t)?),
            3 => {
                let texture = r.value(t)?;
                let view = TextureViewDesc::new(
                    t.texture(t.texture_ref(texture)?)?,
                    r.value(t)?,
                    r.value(t)?,
                    r.value(t)?,
                    r.value(t)?,
                    r.value(t)?,
                    r.value(t)?,
                )?;
                Self::TextureView { texture, view }
            }
            _ => return Err(Error::InvalidValue),
        })
    }
}
impl Codec for BindGroupDesc {
    fn put(&self, w: &mut Vec<u64>) {
        self.layout().put(w);
        self.entries().put(w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        Self::from_abi(r.value(t)?, r.value(t)?)
    }
}
impl Codec for ComputePipelineDesc {
    fn put(&self, w: &mut Vec<u64>) {
        self.shader().put(w);
        self.layout().put(w);
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        Self::new(r.value(t)?, r.value(t)?)
    }
}
impl Codec for ProgrammableRenderPipelineDesc {
    fn put(&self, w: &mut Vec<u64>) {
        self.vertex().put(w);
        self.fragment().put(w);
        self.layout().put(w);
        self.target_format().put(w);
        self.topology().put(w);
        self.blend().put(w);
        self.raster().put(w);
        self.vertex_buffers().put(w);
        self.depth_state().put(w);
        let n = self.color_targets().count();
        n.put(w);
        for target in self.color_targets() {
            target.put(w)
        }
        if self
            .vertex_buffers()
            .iter()
            .any(|layout| layout.step_mode() != VertexStepMode::Vertex)
        {
            // Preserve old per-vertex byte streams. Resource rows are framed;
            // older consumers reject the additional tail rather than misfetch.
            w.push(0x5354_4550); // STEP
            self.vertex_buffers()
                .iter()
                .map(|layout| layout.step_mode())
                .collect::<Vec<_>>()
                .put(w);
        }
        if self
            .vertex_buffers()
            .iter()
            .any(|layout| layout.instance_divisor() != 1)
        {
            w.push(0x4449_5653);
            self.vertex_buffers()
                .iter()
                .map(|layout| layout.instance_divisor())
                .collect::<Vec<_>>()
                .put(w);
        }
        put_bias(self.raster(), w);
        // Each state is a tagged tail, written only when it is not the default.
        if self.raster().depth_clamp() {
            w.push(DEPTH_CLAMP);
        }
        if self.raster().polygon_mode() != PolygonMode::Fill {
            w.push(POLYGON_MODE);
            self.raster().polygon_mode().put(w);
        }
        if self.primitive_restart() {
            w.push(RESTART);
        }
        if let Some(op) = self.logic_op() {
            w.push(LOGIC_OP);
            op.put(w);
        }
    }
    fn get(r: &mut Reader<'_>, t: &ResourceTable) -> Result<Self> {
        let mut d = Self::new(
            r.value(t)?,
            r.value(t)?,
            r.value(t)?,
            r.value(t)?,
            None,
            r.value(t)?,
            r.value(t)?,
            r.value(t)?,
        )?
        .with_vertex_buffers(r.value(t)?)?;
        if let Some(depth) = r.value(t)? {
            d = d.with_depth_state(depth)?;
        }
        d = d.with_color_targets(r.value(t)?)?;
        if r.words.first() == Some(&0x5354_4550) {
            if r.word()? != 0x5354_4550 {
                return Err(Error::InvalidDescriptor);
            }
            let modes: Vec<VertexStepMode> = r.value(t)?;
            if modes.len() != d.vertex_buffers().len() {
                return Err(Error::InvalidDescriptor);
            }
            let layouts = d
                .vertex_buffers()
                .iter()
                .cloned()
                .zip(modes)
                .map(|(layout, mode)| layout.with_step_mode(mode))
                .collect();
            d = d.with_vertex_buffers(layouts)?;
        }
        if r.words.first() == Some(&0x4449_5653) {
            if r.word()? != 0x4449_5653 {
                return Err(Error::InvalidDescriptor);
            }
            let divisors: Vec<u32> = r.value(t)?;
            if divisors.len() != d.vertex_buffers().len() {
                return Err(Error::InvalidDescriptor);
            }
            let layouts = d
                .vertex_buffers()
                .iter()
                .cloned()
                .zip(divisors)
                .map(|(layout, divisor)| layout.with_instance_divisor(divisor))
                .collect::<Result<Vec<_>>>()?;
            d = d.with_vertex_buffers(layouts)?;
        }
        let raster = d.raster();
        d = d.with_raster_state(get_bias(raster, r, t)?);
        while let Some(tag) = r.words.first().copied() {
            r.word()?;
            d = match tag {
                DEPTH_CLAMP => {
                    let raster = d.raster().with_depth_clamp(true);
                    d.with_raster_state(raster)
                }
                POLYGON_MODE => {
                    let mode = r.value(t)?;
                    let raster = d.raster().with_polygon_mode(mode);
                    d.with_raster_state(raster)
                }
                RESTART => d.with_primitive_restart(true),
                LOGIC_OP => {
                    let op = r.value(t)?;
                    d.with_logic_op(Some(op))
                }
                _ => return Err(Error::InvalidDescriptor),
            };
        }
        Ok(d)
    }
}

#[cfg(test)]
mod vertex_format_tests {
    use super::*;

    #[test]
    fn instance_modes_append_without_changing_legacy_pipeline_words() {
        let table = ResourceTable::new();
        let shader = table.define_shader_module(ShaderModuleDesc::wgsl("@vertex fn vs()->@builtin(position) vec4<f32>{return vec4<f32>(0.0);} @fragment fn fs()->@location(0) vec4<f32>{return vec4<f32>(1.0);}".into()).unwrap()).unwrap();
        let layouts = alloc::vec![
            VertexBufferLayout::new(
                8,
                alloc::vec![VertexAttribute::new(0, VertexFormat::Float32x2, 0)]
            )
            .unwrap(),
            VertexBufferLayout::new(
                4,
                alloc::vec![VertexAttribute::new(1, VertexFormat::Float32, 0)]
            )
            .unwrap(),
        ];
        let legacy = ProgrammableRenderPipelineDesc::new(
            ShaderEntryPoint::new(shader, ShaderStage::Vertex, "vs".into()).unwrap(),
            ShaderEntryPoint::new(shader, ShaderStage::Fragment, "fs".into()).unwrap(),
            PipelineLayoutDesc::new(Vec::new()).unwrap(),
            TextureFormat::Rgba8Unorm,
            None,
            PrimitiveTopology::TriangleList,
            BlendState::REPLACE,
            RasterState::new(CullMode::None, FrontFace::CounterClockwise),
        )
        .unwrap()
        .with_vertex_buffers(layouts.clone())
        .unwrap();
        let mut original = Vec::new();
        legacy.put(&mut original);
        let mut layouts = layouts;
        layouts[1] = layouts[1].clone().with_step_mode(VertexStepMode::Instance);
        let instance = legacy.clone().with_vertex_buffers(layouts).unwrap();
        let mut extended = Vec::new();
        instance.put(&mut extended);
        assert_eq!(&extended[..original.len()], original);
        assert_eq!(&extended[original.len()..], &[0x5354_4550, 2, 0, 1]);
        let decoded =
            ProgrammableRenderPipelineDesc::get(&mut Reader { words: &original }, &table).unwrap();
        assert_eq!(
            decoded.vertex_buffers()[1].step_mode(),
            VertexStepMode::Vertex
        );
        let decoded =
            ProgrammableRenderPipelineDesc::get(&mut Reader { words: &extended }, &table).unwrap();
        assert_eq!(
            decoded.vertex_buffers()[0].step_mode(),
            VertexStepMode::Vertex
        );
        assert_eq!(
            decoded.vertex_buffers()[1].step_mode(),
            VertexStepMode::Instance
        );
        let mut layouts = instance.vertex_buffers().to_vec();
        layouts[1] = layouts[1].clone().with_instance_divisor(3).unwrap();
        let divisor = instance.with_vertex_buffers(layouts).unwrap();
        let mut words = Vec::new();
        divisor.put(&mut words);
        assert_eq!(&words[..extended.len()], extended);
        let decoded =
            ProgrammableRenderPipelineDesc::get(&mut Reader { words: &words }, &table).unwrap();
        assert_eq!(decoded.vertex_buffers()[1].instance_divisor(), 3);
        assert_eq!(decoded.vertex_buffers()[0].instance_divisor(), 1);

        let mut truncated = original.clone();
        truncated.extend([0x5354_4550, 1, 1]);
        assert!(matches!(
            ProgrammableRenderPipelineDesc::get(&mut Reader { words: &truncated }, &table),
            Err(Error::InvalidDescriptor)
        ));
        let mut unknown = extended;
        *unknown.last_mut().unwrap() = 2;
        assert!(matches!(
            ProgrammableRenderPipelineDesc::get(&mut Reader { words: &unknown }, &table),
            Err(Error::InvalidValue)
        ));
    }

    #[test]
    fn scalar_float_appends_to_the_frozen_vertex_format_encoding() {
        let table = ResourceTable::new();
        for (format, tag) in [
            (VertexFormat::Sint32, 0),
            (VertexFormat::Uint32, 1),
            (VertexFormat::Float16x2, 2),
            (VertexFormat::Float16x4, 3),
            (VertexFormat::Sint16x4, 4),
            (VertexFormat::Snorm10_10_10_2, 5),
            (VertexFormat::Float32x2, 6),
            (VertexFormat::Float32x3, 7),
            (VertexFormat::Float32x4, 8),
            (VertexFormat::Unorm8x4, 9),
            (VertexFormat::Uint16x2, 10),
            (VertexFormat::Float32, 11),
            (VertexFormat::Snorm8x4, 12),
            (VertexFormat::Sint16x2, 13),
            (VertexFormat::Uint32x2, 14),
            (VertexFormat::Uint32x3, 15),
            (VertexFormat::Uint32x4, 16),
            (VertexFormat::Sint32x2, 17),
            (VertexFormat::Sint32x3, 18),
            (VertexFormat::Sint32x4, 19),
        ] {
            let mut words = Vec::new();
            format.put(&mut words);
            assert_eq!(words, [tag]);
            let mut reader = Reader { words: &words };
            assert_eq!(VertexFormat::get(&mut reader, &table), Ok(format));
            reader.end().unwrap();
        }
        assert_eq!(VertexFormat::Float32.byte_size(), 4);
        assert_eq!(
            VertexFormat::get(&mut Reader { words: &[20] }, &table),
            Err(Error::InvalidValue)
        );
    }
}

#[cfg(test)]
mod sampler_border_tests {
    use super::*;

    #[test]
    fn anisotropic_sampler_rows_extend_only_when_needed_and_reject_bad_limits() {
        let table = ResourceTable::new();
        let sampler = SamplerDesc::new(
            FilterMode::Linear,
            FilterMode::Linear,
            AddressMode::Repeat,
            AddressMode::Repeat,
        );
        let mut legacy = Vec::new();
        sampler.put(&mut legacy);
        for limit in [1, 2, 16] {
            let sampler = sampler.with_anisotropy(limit).unwrap();
            let mut words = Vec::new();
            sampler.put(&mut words);
            assert_eq!(&words[..legacy.len()], legacy);
            assert_eq!(words.len(), legacy.len() + usize::from(limit != 1));
            let mut reader = Reader { words: &words };
            assert_eq!(SamplerDesc::get(&mut reader, &table).unwrap(), sampler);
            reader.end().unwrap();
        }
        assert!(sampler.with_anisotropy(0).is_err());
        assert!(sampler.with_anisotropy(17).is_err());
    }
    #[test]
    fn transparent_border_appends_without_changing_existing_address_tags() {
        let table = ResourceTable::new();
        for (mode, tag) in [
            (AddressMode::ClampToEdge, 0),
            (AddressMode::Repeat, 1),
            (AddressMode::MirrorRepeat, 2),
            (AddressMode::ClampToBorder, 3),
        ] {
            let mut words = Vec::new();
            mode.put(&mut words);
            assert_eq!(words, [tag]);
            let mut reader = Reader { words: &words };
            assert_eq!(AddressMode::get(&mut reader, &table), Ok(mode));
            reader.end().unwrap();
        }
        assert_eq!(
            AddressMode::get(&mut Reader { words: &[4] }, &table),
            Err(Error::InvalidValue)
        );
        let descriptor = SamplerDesc::new(
            FilterMode::Linear,
            FilterMode::Linear,
            AddressMode::ClampToBorder,
            AddressMode::ClampToBorder,
        )
        .with_mip_filter(FilterMode::Nearest, 0.0, 1000.0)
        .unwrap();
        let mut words = Vec::new();
        descriptor.put(&mut words);
        let mut reader = Reader { words: &words };
        assert_eq!(SamplerDesc::get(&mut reader, &table), Ok(descriptor));
        reader.end().unwrap();
    }
}

#[cfg(test)]
mod color_blend_tests {
    use super::*;

    #[test]
    fn color_factors_append_stable_tags_and_round_trip_blend_state() {
        let table = ResourceTable::new();
        for (factor, tag) in [
            (BlendFactor::Zero, 0),
            (BlendFactor::One, 1),
            (BlendFactor::SourceAlpha, 2),
            (BlendFactor::OneMinusSourceAlpha, 3),
            (BlendFactor::DestinationAlpha, 4),
            (BlendFactor::OneMinusDestinationAlpha, 5),
            (BlendFactor::SourceColor, 6),
            (BlendFactor::OneMinusSourceColor, 7),
            (BlendFactor::DestinationColor, 8),
            (BlendFactor::OneMinusDestinationColor, 9),
            (BlendFactor::Constant, 10),
            (BlendFactor::OneMinusConstant, 11),
            (BlendFactor::ConstantAlpha, 12),
            (BlendFactor::OneMinusConstantAlpha, 13),
            (BlendFactor::SourceAlphaSaturated, 14),
        ] {
            let mut words = Vec::new();
            factor.put(&mut words);
            assert_eq!(words, [tag]);
            let mut reader = Reader { words: &words };
            assert_eq!(BlendFactor::get(&mut reader, &table), Ok(factor));
            reader.end().unwrap();
            let component = BlendComponent::new(factor, BlendFactor::One, BlendOp::ReverseSubtract);
            let blend = BlendState::new(component, component);
            words.clear();
            blend.put(&mut words);
            let mut reader = Reader { words: &words };
            assert_eq!(BlendState::get(&mut reader, &table), Ok(blend));
            reader.end().unwrap();
        }
        assert_eq!(
            BlendFactor::get(&mut Reader { words: &[15] }, &table),
            Err(Error::InvalidValue),
        );
    }
}

#[cfg(test)]
mod line_topology_tests {
    use super::*;

    #[test]
    fn line_topologies_append_stable_tags_and_preserve_primitive_counts() {
        let table = ResourceTable::new();
        for (topology, tag, counts) in [
            (
                PrimitiveTopology::TriangleList,
                0,
                [false, false, false, true, false, false, true],
            ),
            (
                PrimitiveTopology::TriangleStrip,
                1,
                [false, false, false, true, true, true, true],
            ),
            (
                PrimitiveTopology::TriangleFan,
                2,
                [false, false, false, true, true, true, true],
            ),
            (
                PrimitiveTopology::LineList,
                3,
                [false, false, true, false, true, false, true],
            ),
            (
                PrimitiveTopology::LineStrip,
                4,
                [false, false, true, true, true, true, true],
            ),
            (
                PrimitiveTopology::PointList,
                5,
                [false, true, true, true, true, true, true],
            ),
        ] {
            let mut words = Vec::new();
            topology.put(&mut words);
            assert_eq!(words, [tag]);
            let mut reader = Reader { words: &words };
            assert_eq!(PrimitiveTopology::get(&mut reader, &table), Ok(topology));
            reader.end().unwrap();
            for (count, expected) in counts.into_iter().enumerate() {
                assert_eq!(
                    topology.accepts_count(count as u32),
                    expected,
                    "{topology:?} count {count}"
                );
            }
        }
        assert_eq!(
            PrimitiveTopology::get(&mut Reader { words: &[6] }, &table),
            Err(Error::InvalidValue)
        );
    }
}

// CLMP, POLY, RSTR, LOGC
const DEPTH_CLAMP: u64 = 0x434c_4d50;
// LODB, BORD, EDGE: tagged tails of a sampler row.
const LOD_BIAS: u64 = 0x4c4f_4442;
const BORDER_COLOR: u64 = 0x424f_5244;
const CUBE_FACE_EDGES: u64 = 0x4544_4745;
const POLYGON_MODE: u64 = 0x504f_4c59;
const RESTART: u64 = 0x5253_5452;
const LOGIC_OP: u64 = 0x4c4f_4743;

const BIAS: u64 = 0x4249_4153;

fn put_bias(raster: RasterState, words: &mut Vec<u64>) {
    let bias = raster.depth_bias();
    if bias != [0.0; 2] {
        words.push(BIAS);
        bias[0].put(words);
        bias[1].put(words);
    }
}
fn get_bias(
    raster: RasterState,
    reader: &mut Reader<'_>,
    table: &ResourceTable,
) -> Result<RasterState> {
    if reader.words.first() != Some(&BIAS) {
        return Ok(raster);
    }
    reader.word()?;
    raster.with_depth_bias(reader.value(table)?, reader.value(table)?)
}

#[cfg(test)]
mod tagged_state_tests {
    use super::*;

    fn pipeline(table: &ResourceTable) -> ProgrammableRenderPipelineDesc {
        let shader = table.define_shader_module(ShaderModuleDesc::wgsl("@vertex fn vs()->@builtin(position) vec4<f32>{return vec4<f32>(0.0);} @fragment fn fs()->@location(0) vec4<f32>{return vec4<f32>(1.0);}".into()).unwrap()).unwrap();
        ProgrammableRenderPipelineDesc::new(
            ShaderEntryPoint::new(shader, ShaderStage::Vertex, "vs".into()).unwrap(),
            ShaderEntryPoint::new(shader, ShaderStage::Fragment, "fs".into()).unwrap(),
            PipelineLayoutDesc::new(Vec::new()).unwrap(),
            TextureFormat::Rgba8Unorm,
            None,
            PrimitiveTopology::TriangleStrip,
            BlendState::REPLACE,
            RasterState::new(CullMode::None, FrontFace::CounterClockwise),
        )
        .unwrap()
    }

    #[test]
    fn draw_states_append_tagged_tails_and_round_trip() {
        let table = ResourceTable::new();
        let plain = pipeline(&table);
        let mut original = Vec::new();
        plain.put(&mut original);
        let raster = plain.raster();
        let cases = [
            (plain.clone(), Vec::new()),
            (
                plain
                    .clone()
                    .with_raster_state(raster.with_depth_clamp(true)),
                alloc::vec![DEPTH_CLAMP],
            ),
            (
                plain
                    .clone()
                    .with_raster_state(raster.with_polygon_mode(PolygonMode::Line)),
                alloc::vec![POLYGON_MODE, 1],
            ),
            (
                plain.clone().with_primitive_restart(true),
                alloc::vec![RESTART],
            ),
            (
                plain.clone().with_logic_op(Some(LogicOp::Clear)),
                alloc::vec![LOGIC_OP, 0],
            ),
            (
                plain
                    .clone()
                    .with_raster_state(
                        raster
                            .with_depth_clamp(true)
                            .with_polygon_mode(PolygonMode::Point),
                    )
                    .with_primitive_restart(true)
                    .with_logic_op(Some(LogicOp::Xor)),
                alloc::vec![DEPTH_CLAMP, POLYGON_MODE, 2, RESTART, LOGIC_OP, 6],
            ),
        ];
        for (desc, tail) in cases {
            let mut words = Vec::new();
            desc.put(&mut words);
            assert_eq!(&words[..original.len()], original);
            assert_eq!(&words[original.len()..], tail);
            let mut reader = Reader { words: &words };
            let decoded = ProgrammableRenderPipelineDesc::get(&mut reader, &table).unwrap();
            reader.end().unwrap();
            assert_eq!(decoded.raster(), desc.raster());
            assert_eq!(decoded.primitive_restart(), desc.primitive_restart());
            assert_eq!(decoded.logic_op(), desc.logic_op());
        }
        for tail in [
            &[0x4e4f_4e45][..],
            &[POLYGON_MODE, 3],
            &[LOGIC_OP, 16],
            &[LOGIC_OP],
        ] {
            let mut words = original.clone();
            words.extend(tail);
            assert!(
                ProgrammableRenderPipelineDesc::get(&mut Reader { words: &words }, &table).is_err()
            );
        }
    }

    #[test]
    fn sampler_bias_border_and_cube_edges_append_tagged_tails() {
        let table = ResourceTable::new();
        let plain = SamplerDesc::new(
            FilterMode::Linear,
            FilterMode::Linear,
            AddressMode::ClampToBorder,
            AddressMode::ClampToBorder,
        );
        let mut original = Vec::new();
        plain.put(&mut original);
        let border = [1.0f32.to_bits(), 0, 0.5f32.to_bits(), 7];
        for (desc, tail) in [
            (plain, 0),
            (plain.with_lod_bias(-0.0).unwrap(), 0),
            // The anisotropy word, then each tag with its payload.
            (plain.with_lod_bias(-1.5).unwrap(), 1 + 2),
            (plain.with_border_color(border), 1 + 5),
            (plain.with_seamless_cube(false), 1 + 1),
            (
                plain
                    .with_anisotropy(4)
                    .unwrap()
                    .with_lod_bias(2.0)
                    .unwrap()
                    .with_border_color(border)
                    .with_seamless_cube(false),
                1 + 2 + 5 + 1,
            ),
        ] {
            let mut words = Vec::new();
            desc.put(&mut words);
            assert_eq!(&words[..original.len()], original);
            assert_eq!(words.len(), original.len() + tail);
            let mut reader = Reader { words: &words };
            assert_eq!(SamplerDesc::get(&mut reader, &table), Ok(desc));
            reader.end().unwrap();
        }
        assert!(plain.with_lod_bias(f32::NAN).is_err());
        assert!(plain.with_lod_bias(f32::INFINITY).is_err());
        let mut unknown = original.clone();
        unknown.extend([1, 0x4e4f_4e45]);
        assert!(SamplerDesc::get(&mut Reader { words: &unknown }, &table).is_err());
    }
}
