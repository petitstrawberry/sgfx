//! Draws that share buffers and bind groups, within and across submissions.

use super::execution::{headless_device, readback_pixels};
use super::*;
use sgfx_core::backend::CommandExecutor;
use sgfx_core::ir::TextureId;

const SIDE: u32 = 16;
/// One red and one green pixel.
const SOURCES: [[u8; 4]; 2] = [[0, 0, 255, 255], [0, 255, 0, 255]];

struct Scene {
    context: Context,
    table: Rc<ResourceTable>,
    target: TextureId,
    sources: [TextureId; 2],
    solid: RenderPipelineId,
    sampled: RenderPipelineId,
    vertices: BufferId,
    sampler: SamplerId,
}

impl Scene {
    fn new(device: &Device) -> Self {
        let table = Rc::new(ResourceTable::new());
        let texture = |side, usage| {
            let extent = Extent2D::new(side, side).unwrap();
            table
                .define_texture(TextureDesc::new(TextureFormat::Bgra8Unorm, extent, usage).unwrap())
                .unwrap()
                .id()
        };
        let target = texture(
            SIDE,
            TextureUsage::RENDER_ATTACHMENT | TextureUsage::PRESENT,
        );
        let sources = [(); 2].map(|()| texture(1, TextureUsage::SAMPLED | TextureUsage::COPY_DST));
        let pipeline = |program| {
            let attributes = vec![
                VertexAttribute::new(0, VertexFormat::Float32x4, 0),
                VertexAttribute::new(1, VertexFormat::Float32x4, 16),
                VertexAttribute::new(2, VertexFormat::Float32x2, 32),
            ];
            table
                .define_render_pipeline(
                    RenderPipelineDesc::new(
                        TextureFormat::Bgra8Unorm,
                        PrimitiveTopology::TriangleList,
                        VertexBufferLayout::new(40, attributes).unwrap(),
                        program,
                        BlendState::REPLACE,
                        RasterState::new(ir::CullMode::None, ir::FrontFace::CounterClockwise),
                    )
                    .unwrap(),
                )
                .unwrap()
                .id()
        };
        Self {
            context: device.create_context(),
            target,
            sources,
            solid: pipeline(FragmentProgram::Solid),
            sampled: pipeline(FragmentProgram::TextureVertexColor(TextureSampleMode::Rgba)),
            vertices: table
                .define_buffer(
                    BufferDesc::new(240, BufferUsage::VERTEX | BufferUsage::COPY_DST).unwrap(),
                )
                .unwrap()
                .id(),
            sampler: table
                .define_sampler(SamplerDesc::new(
                    FilterMode::Nearest,
                    FilterMode::Nearest,
                    AddressMode::ClampToEdge,
                    AddressMode::ClampToEdge,
                ))
                .unwrap()
                .id(),
            table,
        }
    }

    fn draws(
        &self,
        executor: &mut impl CommandExecutor<Error = Error>,
        load: LoadOp,
        draws: &[Draw],
    ) -> Result<()> {
        let table = self.table.as_ref();
        let mut encoder = CommandEncoder::new(table);
        // One triangle over everything; a scissor picks the pixel.
        let corners = [[-1., -1.], [3., -1.], [-1., 3.]];
        let bytes = corners
            .iter()
            .flat_map(|[x, y]| [*x, *y, 0., 1., 1., 1., 1., 1., 0., 0.])
            .flat_map(f32::to_ne_bytes)
            .collect::<Vec<_>>();
        let vertices = table.buffer_ref(self.vertices).unwrap();
        encoder.write_buffer(vertices, 0, &bytes).unwrap();
        for (color, source) in SOURCES.iter().zip(&self.sources) {
            encoder
                .write_texture(
                    table.texture_ref(*source).unwrap(),
                    TextureWrite::new(PixelRect::new(0, 0, 1, 1).unwrap(), 4, color).unwrap(),
                )
                .unwrap();
        }
        let mut pass = encoder
            .begin_render_pass(
                RenderPassDesc::new(
                    table,
                    table.texture_ref(self.target).unwrap(),
                    PixelRect::new(0, 0, SIDE, SIDE).unwrap(),
                    load,
                    StoreOp::Store,
                )
                .unwrap(),
            )
            .unwrap();
        for draw in draws {
            let pipeline = match draw.source {
                Some(_) => self.sampled,
                None => self.solid,
            };
            pass.set_pipeline(table.render_pipeline_ref(pipeline).unwrap())
                .unwrap();
            pass.set_vertex_buffer(vertices, 0).unwrap();
            if let Some(source) = draw.source {
                pass.set_texture(table.texture_ref(self.sources[source]).unwrap())
                    .unwrap();
                pass.set_sampler(table.sampler_ref(self.sampler).unwrap())
                    .unwrap();
            }
            let [r, g, b] = draw.color.map(|value| f32::from(value) / 255.);
            pass.set_uniforms(DrawUniforms::new(
                Transform::identity(),
                Color::rgba(r, g, b, 1.).unwrap(),
            ))
            .unwrap();
            let (x, y) = (draw.pixel % SIDE, draw.pixel / SIDE);
            pass.set_scissor(Some(PixelRect::new(x, y, 1, 1).unwrap()))
                .unwrap();
            pass.draw(3, 0).unwrap();
        }
        pass.end().unwrap();
        executor.execute(&encoder.finish().unwrap())
    }
}

#[derive(Clone, Copy)]
struct Draw {
    pixel: u32,
    color: [u8; 3],
    source: Option<usize>,
}

impl Draw {
    fn new(pixel: u32, round: u32) -> Self {
        let seed = pixel * 7 + round * 31;
        Self {
            pixel,
            // Runs of equal colors reuse their uniforms.
            color: [
                (seed / 3 % 256) as u8,
                (seed / 5 % 256) as u8,
                (pixel / 8) as u8,
            ],
            source: match (pixel + round) % 3 {
                0 => None,
                other => Some(other as usize - 1),
            },
        }
    }

    fn expected(self) -> [u8; 4] {
        let [r, g, b] = self.color;
        match self.source {
            None => [b, g, r, 255],
            Some(0) => [0, 0, r, 255],
            Some(_) => [0, g, 0, 255],
        }
    }
}

fn clear() -> LoadOp {
    LoadOp::Clear(Color::rgba(0., 0., 0., 1.).unwrap())
}

#[test]
fn draws_keep_their_own_uniforms_and_textures() {
    let _guard = HEADLESS_WGPU_TEST_LOCK.lock().unwrap();
    let Some(device) = headless_device() else {
        return;
    };
    let scene = Scene::new(&device);
    let queue = scene.context.create_queue();
    let mut resources = scene.context.create_resources(Rc::clone(&scene.table));
    let images = [(); 2].map(|()| {
        Arc::new(
            scene
                .context
                .create_image(SIDE, SIDE, TextureFormat::Bgra8Unorm)
                .unwrap(),
        )
    });
    // The third round needs a larger uniform buffer in the middle of a batch.
    for (round, pixels) in [3, 40, SIDE * SIDE, 5].into_iter().enumerate() {
        let image = &images[round % 2];
        resources
            .map_image(scene.target, Arc::clone(image))
            .unwrap();
        let draws = (0..pixels)
            .map(|pixel| Draw::new(pixel, round as u32))
            .collect::<Vec<_>>();
        for batched in [false, true] {
            let (first, second) = draws.split_at(draws.len() / 5);
            if batched {
                let mut batch = queue.batch(&mut resources);
                scene.draws(&mut batch, clear(), first).unwrap();
                scene.draws(&mut batch, LoadOp::Load, second).unwrap();
                batch.finish().unwrap();
            } else {
                let mut executor = queue.executor(&mut resources);
                scene.draws(&mut executor, clear(), first).unwrap();
                scene.draws(&mut executor, LoadOp::Load, second).unwrap();
            }
            let found = readback_pixels(&device, image);
            for draw in &draws {
                assert_eq!(
                    found[draw.pixel as usize],
                    draw.expected(),
                    "round {round}, pixel {}, batched {batched}",
                    draw.pixel
                );
            }
            assert!(
                found[draws.len()..]
                    .iter()
                    .all(|pixel| *pixel == [0, 0, 0, 255])
            );
        }
    }
}

#[test]
fn a_failure_in_a_batch_leaves_the_other_command_buffers() {
    let _guard = HEADLESS_WGPU_TEST_LOCK.lock().unwrap();
    let Some(device) = headless_device() else {
        return;
    };
    let scene = Scene::new(&device);
    let queue = scene.context.create_queue();
    let mut resources = scene.context.create_resources(Rc::clone(&scene.table));
    let image = Arc::new(
        scene
            .context
            .create_image(SIDE, SIDE, TextureFormat::Bgra8Unorm)
            .unwrap(),
    );
    resources
        .map_image(scene.target, Arc::clone(&image))
        .unwrap();
    let draws = (0..60).map(|pixel| Draw::new(pixel, 1)).collect::<Vec<_>>();
    let mut batch = queue.batch(&mut resources);
    scene.draws(&mut batch, clear(), &draws[..30]).unwrap();
    // This backend takes only writes of whole words.
    let mut encoder = CommandEncoder::new(scene.table.as_ref());
    encoder
        .write_buffer(scene.table.buffer_ref(scene.vertices).unwrap(), 0, &[0; 3])
        .unwrap();
    assert!(batch.execute(&encoder.finish().unwrap()).is_err());
    scene.draws(&mut batch, LoadOp::Load, &draws[30..]).unwrap();
    drop(batch);
    let found = readback_pixels(&device, &image);
    for draw in &draws {
        assert_eq!(found[draw.pixel as usize], draw.expected());
    }
}

#[test]
fn uploads_use_the_same_memory_again() {
    let _guard = HEADLESS_WGPU_TEST_LOCK.lock().unwrap();
    let Some(device) = headless_device() else {
        return;
    };
    let context = device.create_context();
    let table = Rc::new(ResourceTable::new());
    let texture = |side| {
        let extent = Extent2D::new(side, side).unwrap();
        let usage =
            TextureUsage::RENDER_ATTACHMENT | TextureUsage::PRESENT | TextureUsage::COPY_DST;
        let desc = TextureDesc::new(TextureFormat::Bgra8Unorm, extent, usage).unwrap();
        table.define_texture(desc).unwrap().id()
    };
    const SIDES: [u32; 3] = [SIDE, 100, 300];
    let targets = SIDES.map(texture);
    let images = SIDES.map(|side| {
        let format = TextureFormat::Bgra8Unorm;
        Arc::new(context.create_image(side, side, format).unwrap())
    });
    let queue = context.create_queue();
    let mut resources = context.create_resources(Rc::clone(&table));
    for (target, image) in targets.iter().zip(&images) {
        resources.map_image(*target, Arc::clone(image)).unwrap();
    }
    let upload = |resources: &mut Resources, index: usize, round: u32| {
        let side = SIDES[index];
        let bytes = (0..side * side)
            .flat_map(|pixel| (pixel * 7 + round * 1_000_003).to_le_bytes())
            .collect::<Vec<_>>();
        let mut encoder = CommandEncoder::new(table.as_ref());
        let rect = PixelRect::new(0, 0, side, side).unwrap();
        encoder
            .write_texture(
                table.texture_ref(targets[index]).unwrap(),
                TextureWrite::new(rect, side * 4, &bytes).unwrap(),
            )
            .unwrap();
        let commands = encoder.finish().unwrap();
        queue.executor(resources).execute(&commands).unwrap();
        bytes
    };
    let wait = || device.raw_device().poll(raw::Maintain::Wait);
    let mut memory = Vec::new();
    for round in 0..12 {
        // Two uploads before the device is asked whether it has finished, so
        // that the second one cannot have the memory of the first.
        for index in [0, 1] {
            let bytes = upload(&mut resources, index, round);
            if index == 1 {
                let found = readback_pixels(&device, &images[index]);
                assert_eq!(found.concat(), bytes, "round {round}");
            }
        }
        let found = readback_pixels(&device, &images[0]);
        wait();
        assert_eq!(u32::from_le_bytes(found[3]), 21 + round * 1_000_003);
        let idle = resources.staging.idle();
        if round == 0 {
            memory = idle;
            assert!(!memory.is_empty());
        } else {
            assert_eq!(idle.len(), memory.len());
            assert!(idle.iter().all(|buffer| memory.contains(buffer)));
        }
    }
    // What a large upload needed is not kept forever.
    let bytes = upload(&mut resources, 2, 1);
    assert_eq!(readback_pixels(&device, &images[2]).concat(), bytes);
    wait();
    let largest = |resources: &Resources| {
        let idle = resources.staging.idle();
        idle.iter().map(|buffer| buffer.size()).max().unwrap()
    };
    assert!(largest(&resources) >= 360_000);
    for round in 0..10 {
        upload(&mut resources, 0, round);
        wait();
    }
    assert!(largest(&resources) < 360_000);
}
