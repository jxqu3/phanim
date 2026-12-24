//! Runs the tone mapping shaders on the GPU. Skipped where there is none.

use std::path::Path;

use phanim_render::shader::{int_constant, read_shader_file};
use wgpu::util::DeviceExt;

const ENTRY: &str = "
@group(0) @binding(0) var<storage, read> colors: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> results: array<vec4f>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let color = colors[id.x].rgb;
    let tone_mapping = i32(colors[id.x].w);
    results[id.x] = vec4f(pbr_tonemap(color, tone_mapping), 0.0);
}
";

fn shader() -> String {
    let shaders = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../phanimlib/shaders");
    read_shader_file("inserts/tonemap.wgsl", &shaders).unwrap()
}

/// Tone map each color with the operator in its fourth value.
fn run(colors: &[[f32; 4]]) -> Option<Vec<[f32; 4]>> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("skipped: no GPU adapter");
        return None;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl((shader() + ENTRY).into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(colors),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = size_of_val(colors) as u64;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let output = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let readback = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(colors.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = readback.slice(..).get_mapped_range().unwrap();
    Some(bytemuck::cast_slice(&data).to_vec())
}

fn operator(name: &str) -> f32 {
    int_constant(&shader(), &format!("TONE_MAPPING_{name}")).unwrap() as f32
}

#[test]
fn curves_match_their_sources() {
    let colors = [
        [0.0, 0.0, 0.0],
        [0.18, 0.18, 0.18],
        [0.02, 0.3, 0.05],
        [0.8, 0.1, 0.05],
        [4.0, 1.0, 0.2],
        [20.0, 30.0, 50.0],
    ];
    // Computed in double precision from the code each curve was ported from.
    let expected = [
        (
            "KHRONOS",
            [
                [0.0, 0.0, 0.0],
                [0.14, 0.14, 0.14],
                [0.0025, 0.2825, 0.0325],
                [0.765496, 0.065627, 0.015637],
                [0.983256, 0.468299, 0.330977],
                [0.926955, 0.950915, 0.998835],
            ],
        ),
        (
            "AGX",
            [
                [0.0, 0.0, 0.0],
                [0.214549, 0.214502, 0.214499],
                [0.077756, 0.299818, 0.081917],
                [0.607619, 0.177156, 0.112525],
                [0.938081, 0.622843, 0.420947],
                [0.996978, 0.996879, 0.996779],
            ],
        ),
        (
            "AGX_PUNCHY",
            [
                [0.0, 0.0, 0.0],
                [0.125188, 0.125148, 0.125156],
                [0.0, 0.219165, 0.004285],
                [0.637324, 0.063493, 0.019643],
                [1.0, 0.501683, 0.217485],
                [0.995888, 0.995788, 0.995689],
            ],
        ),
        (
            "AGX_GOLDEN",
            [
                [0.0, 0.0, 0.0],
                [0.393755, 0.230802, 0.001528],
                [0.185764, 0.327936, 0.0],
                [0.924063, 0.166647, 0.0],
                [1.0, 0.52033, 0.0],
                [1.0, 0.788884, 0.005214],
            ],
        ),
    ];
    let input: Vec<[f32; 4]> = expected
        .iter()
        .flat_map(|(name, _)| colors.map(|[r, g, b]| [r, g, b, operator(name)]))
        .collect();
    let Some(results) = run(&input) else { return };
    let wanted = expected
        .iter()
        .flat_map(|(name, colors)| colors.iter().map(move |color| (name, color)));
    for ((name, wanted), result) in wanted.zip(&results) {
        for (value, wanted) in result.iter().zip(wanted) {
            assert!(
                (value - wanted).abs() < 2e-4,
                "{name}: {result:?} instead of {wanted}"
            );
        }
    }
}
