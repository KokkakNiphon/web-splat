use crate::uniform::UniformBuffer;
use splats_core::io::GenericGaussianPointCloud;
use splats_core::pointcloud::{Aabb, GaussianQuantization, PointCloud};
use wgpu::util::DeviceExt;

pub struct GpuPointCloud {
    pub point_cloud: PointCloud,
    #[allow(dead_code)]
    splat_2d_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    render_bind_group: wgpu::BindGroup,
    background_color: Option<wgpu::Color>,
    #[allow(dead_code)]
    quantization_uniform: Option<UniformBuffer<GaussianQuantization>>,
}

impl std::fmt::Debug for GpuPointCloud {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuPointCloud")
            .field("num_points", &self.point_cloud.num_points)
            .finish()
    }
}

impl GpuPointCloud {
    pub fn new(
        device: &wgpu::Device,
        pc: GenericGaussianPointCloud,
    ) -> Result<Self, anyhow::Error> {
        let point_cloud = PointCloud::new(pc)?;

        let splat_2d_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("2d gaussians buffer"),
            size: point_cloud.splat_2d_buffer_size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let render_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("point cloud rendering bind group"),
            layout: &Self::bind_group_layout_render(device),
            entries: &[wgpu::BindGroupEntry {
                binding: 2,
                resource: splat_2d_buffer.as_entire_binding(),
            }],
        });

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("3d gaussians buffer"),
            contents: point_cloud.pc_data.gaussian_buffer(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let sh_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sh coefs buffer"),
            contents: point_cloud.pc_data.sh_coefs_buffer(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let mut bind_group_entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: vertex_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sh_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: splat_2d_buffer.as_entire_binding(),
            },
        ];

        let background_color = point_cloud.background_color.map(|c| wgpu::Color {
            r: c[0] as f64,
            g: c[1] as f64,
            b: c[2] as f64,
            a: 1.,
        });

        let (bind_group, quantization_uniform) = if point_cloud.compressed() {
            let covars_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Covariances buffer"),
                contents: bytemuck::cast_slice(
                    point_cloud
                        .pc_data
                        .covars
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("Compressed point cloud missing covars"))?
                        .as_slice(),
                ),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
            let quantization = UniformBuffer::new(
                device,
                point_cloud.pc_data.quantization.ok_or_else(|| {
                    anyhow::anyhow!("Compressed point cloud missing quantization")
                })?,
                Some("quantization uniform buffer"),
            );
            bind_group_entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: covars_buffer.as_entire_binding(),
            });
            bind_group_entries.push(wgpu::BindGroupEntry {
                binding: 4,
                resource: quantization.buffer().as_entire_binding(),
            });

            (
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("point cloud bind group (compressed)"),
                    layout: &Self::bind_group_layout_compressed(device),
                    entries: &bind_group_entries,
                }),
                Some(quantization),
            )
        } else {
            (
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("point cloud bind group"),
                    layout: &Self::bind_group_layout(device),
                    entries: &bind_group_entries,
                }),
                None,
            )
        };

        Ok(Self {
            splat_2d_buffer,
            bind_group,
            render_bind_group,
            point_cloud,
            background_color,
            quantization_uniform,
        })
    }

    pub fn compressed(&self) -> bool {
        self.point_cloud.compressed
    }

    pub fn num_points(&self) -> u32 {
        self.point_cloud.num_points
    }

    pub fn sh_deg(&self) -> u32 {
        self.point_cloud.sh_deg
    }

    pub fn bbox(&self) -> &Aabb<f32> {
        &self.point_cloud.bbox
    }

    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    pub fn render_bind_group(&self) -> &wgpu::BindGroup {
        &self.render_bind_group
    }

    pub fn bind_group_layout_compressed(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("point cloud bind group layout (compressed)"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    }

    pub fn bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("point cloud float bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    }

    pub fn bind_group_layout_render(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("point cloud rendering bind group layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        })
    }

    pub fn mip_splatting(&self) -> Option<bool> {
        self.point_cloud.mip_splatting
    }

    pub fn dilation_kernel_size(&self) -> Option<f32> {
        self.point_cloud.kernel_size
    }

    pub fn center(&self) -> cgmath::Point3<f32> {
        self.point_cloud.center
    }

    pub fn background_color(&self) -> Option<wgpu::Color> {
        self.background_color
    }
}
