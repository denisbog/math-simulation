//! Vulkan backend built directly on `ash` (no Vulkano/wgpu):
//! instance, surface, device, swapchain, render pass, one triangle pipeline,
//! per-frame persistently mapped vertex buffers, and an offscreen render path
//! used by the headless screenshot mode.

use std::ffi::CStr;
use std::ptr;
use std::slice;

use ash::vk;

use crate::canvas::{Canvas, Vertex};
use crate::spv;

const VERTEX_STRIDE: u64 = std::mem::size_of::<Vertex>() as u64;

fn device_name(instance: &ash::Instance, pd: vk::PhysicalDevice) -> String {
    unsafe {
        let props = instance.get_physical_device_properties(pd);
        CStr::from_ptr(props.device_name.as_ptr())
            .to_string_lossy()
            .into_owned()
    }
}

fn find_memory_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    for i in 0..mem_props.memory_type_count {
        let mt = mem_props.memory_types[i as usize];
        if (type_bits & (1 << i)) != 0 && mt.property_flags.contains(flags) {
            return Some(i);
        }
    }
    None
}

fn env_device_filter() -> Option<String> {
    std::env::var("MATHCAR_DEVICE")
        .ok()
        .map(|s| s.to_ascii_lowercase())
}

fn device_allowed(name: &str, dev_type: vk::PhysicalDeviceType, filter: &Option<String>) -> bool {
    let Some(f) = filter else { return true };
    let is_cpu = dev_type == vk::PhysicalDeviceType::CPU;
    let n = name.to_ascii_lowercase();
    if f.contains("cpu") || f.contains("llvmpipe") || f.contains("lavapipe") || f.contains("sw") {
        is_cpu
    } else if f.contains("gpu") || f.contains("discrete") || f.contains("hardware") {
        !is_cpu
    } else {
        n.contains(f.as_str())
    }
}

fn type_score(t: vk::PhysicalDeviceType) -> i32 {
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => 4,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 1,
        _ => 0,
    }
}

unsafe fn create_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    props: vk::MemoryPropertyFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
    let buffer = unsafe {
        device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size.max(16))
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| format!("create_buffer failed: {e}"))?;
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mt = find_memory_type(mem_props, req.memory_type_bits, props)
        .ok_or_else(|| "no suitable memory type for buffer".to_string())?;
    let mem = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mt),
            None,
        )
    }
    .map_err(|e| {
        unsafe { device.destroy_buffer(buffer, None) };
        format!("allocate_memory failed: {e}")
    })?;
    unsafe { device.bind_buffer_memory(buffer, mem, 0) }
        .map_err(|e| format!("bind_buffer_memory failed: {e}"))?;
    Ok((buffer, mem))
}

fn choose_sample_count(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
    format: vk::Format,
) -> vk::SampleCountFlags {
    unsafe {
        let props = instance.get_physical_device_properties(pd);
        for sc in [vk::SampleCountFlags::TYPE_4, vk::SampleCountFlags::TYPE_2] {
            if !props.limits.framebuffer_color_sample_counts.contains(sc) {
                continue;
            }
            if let Ok(p) = instance.get_physical_device_image_format_properties(
                pd,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
                vk::ImageCreateFlags::empty(),
            ) {
                if p.sample_counts.contains(sc) {
                    return sc;
                }
            }
        }
    }
    vk::SampleCountFlags::TYPE_1
}

unsafe fn create_color_target(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    format: vk::Format,
    extent: vk::Extent2D,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), String> {
    let image = unsafe {
        device.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(samples)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )
    }
    .map_err(|e| format!("create_image: {e}"))?;
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mt = find_memory_type(
        mem_props,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .or_else(|| {
        find_memory_type(
            mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::empty(),
        )
    })
    .ok_or_else(|| "no memory type for color target".to_string())?;
    let mem = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mt),
            None,
        )
    }
    .map_err(|e| format!("allocate image memory: {e}"))?;
    unsafe { device.bind_image_memory(image, mem, 0) }
        .map_err(|e| format!("bind_image_memory: {e}"))?;
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            None,
        )
    }
    .map_err(|e| format!("image view: {e}"))?;
    Ok((image, mem, view))
}

unsafe fn create_render_pass(
    device: &ash::Device,
    format: vk::Format,
    final_layout: vk::ImageLayout,
    samples: vk::SampleCountFlags,
) -> Result<vk::RenderPass, String> {
    let msaa = samples != vk::SampleCountFlags::TYPE_1;
    let mut attachments = vec![
        vk::AttachmentDescription::default()
            .format(format)
            .samples(samples)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(if msaa {
                vk::AttachmentStoreOp::DONT_CARE
            } else {
                vk::AttachmentStoreOp::STORE
            })
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(if msaa {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            } else {
                final_layout
            }),
    ];
    if msaa {
        attachments.push(
            vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(final_layout),
        );
    }
    let color_ref = vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
    let resolve_ref = vk::AttachmentReference::default()
        .attachment(1)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
    let mut subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(slice::from_ref(&color_ref));
    if msaa {
        subpass = subpass.resolve_attachments(slice::from_ref(&resolve_ref));
    }
    let dependency = vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags::empty())
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
    let info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(slice::from_ref(&subpass))
        .dependencies(slice::from_ref(&dependency));
    unsafe { device.create_render_pass(&info, None) }
        .map_err(|e| format!("create_render_pass failed: {e}"))
}

unsafe fn create_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let vs_words = spv::vertex_spirv();
    let fs_words = spv::fragment_spirv();
    let vs_module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_words), None)
    }
    .map_err(|e| format!("vertex shader module: {e}"))?;
    let fs_module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fs_words), None)
    }
    .map_err(|e| format!("fragment shader module: {e}"))?;

    let result = (|| -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs_module)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs_module)
                .name(entry),
        ];
        let binding = vk::VertexInputBindingDescription {
            binding: 0,
            stride: VERTEX_STRIDE as u32,
            input_rate: vk::VertexInputRate::VERTEX,
        };
        let attrs = [
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 8,
            },
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(slice::from_ref(&binding))
            .vertex_attribute_descriptions(&attrs);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
            .primitive_restart_enable(false);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(false)
            .rasterizer_discard_enable(false)
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .depth_bias_enable(false)
            .line_width(1.0);
        let multisample =
            vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
        let blend_attachment = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD);
        let blend = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(false)
            .attachments(slice::from_ref(&blend_attachment));
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let layout_info = vk::PipelineLayoutCreateInfo::default();
        let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
            .map_err(|e| format!("create_pipeline_layout failed: {e}"))?;
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0);
        let pipelines =
            unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }
                .map_err(|(_, e)| format!("create_graphics_pipelines failed: {e}"))?;
        Ok((pipeline_layout, pipelines[0]))
    })();

    unsafe {
        device.destroy_shader_module(vs_module, None);
        device.destroy_shader_module(fs_module, None);
    }
    result
}

// ---------------------------------------------------------------------------
// Windowed Vulkan renderer
// ---------------------------------------------------------------------------

pub struct WindowVk {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    pub physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    command_pool: vk::CommandPool,
    render_pass: vk::RenderPass,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    swapchain_loader: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    format: vk::Format,
    pub extent: vk::Extent2D,
    views: Vec<vk::ImageView>,
    samples: vk::SampleCountFlags,
    msaa_image: vk::Image,
    msaa_mem: vk::DeviceMemory,
    msaa_view: vk::ImageView,
    framebuffers: Vec<vk::Framebuffer>,
    render_done: Vec<vk::Semaphore>,
    image_available: Vec<vk::Semaphore>,
    in_flight: Vec<vk::Fence>,
    command_buffers: Vec<vk::CommandBuffer>,
    vertex_buffers: Vec<vk::Buffer>,
    vertex_mems: Vec<vk::DeviceMemory>,
    vertex_ptrs: Vec<*mut u8>,
    vertex_caps: Vec<u64>,
    frame: usize,
    needs_recreate: bool,
}

unsafe fn create_surface(
    entry: &ash::Entry,
    instance: &ash::Instance,
    display: winit::raw_window_handle::RawDisplayHandle,
    window: winit::raw_window_handle::RawWindowHandle,
) -> Result<(vk::SurfaceKHR, ash::khr::surface::Instance), String> {
    use winit::raw_window_handle::{RawDisplayHandle as D, RawWindowHandle as W};
    match (display, window) {
        (D::Wayland(d), W::Wayland(w)) => {
            let loader = ash::khr::wayland_surface::Instance::new(entry, instance);
            let info = vk::WaylandSurfaceCreateInfoKHR::default()
                .display(d.display.as_ptr() as *mut vk::wl_display)
                .surface(w.surface.as_ptr() as *mut vk::wl_surface);
            let surface = unsafe { loader.create_wayland_surface(&info, None) }
                .map_err(|e| format!("create_wayland_surface failed: {e}"))?;
            let sl = ash::khr::surface::Instance::new(entry, instance);
            Ok((surface, sl))
        }
        (D::Xlib(d), W::Xlib(w)) => {
            let loader = ash::khr::xlib_surface::Instance::new(entry, instance);
            let info = vk::XlibSurfaceCreateInfoKHR::default()
                .dpy(d.display.map(|p| p.as_ptr()).unwrap_or(ptr::null_mut()) as *mut vk::Display)
                .window(w.window as vk::Window);
            let surface = unsafe { loader.create_xlib_surface(&info, None) }
                .map_err(|e| format!("create_xlib_surface failed: {e}"))?;
            let sl = ash::khr::surface::Instance::new(entry, instance);
            Ok((surface, sl))
        }
        (D::Xcb(d), W::Xcb(w)) => {
            let loader = ash::khr::xcb_surface::Instance::new(entry, instance);
            let info = vk::XcbSurfaceCreateInfoKHR::default()
                .connection(d.connection.map(|p| p.as_ptr()).unwrap_or(ptr::null_mut())
                    as *mut vk::xcb_connection_t)
                .window(w.window.get());
            let surface = unsafe { loader.create_xcb_surface(&info, None) }
                .map_err(|e| format!("create_xcb_surface failed: {e}"))?;
            let sl = ash::khr::surface::Instance::new(entry, instance);
            Ok((surface, sl))
        }
        _ => Err("unsupported window/display handle combination for Vulkan surface".to_string()),
    }
}

impl WindowVk {
    pub fn new(window: &winit::window::Window) -> Result<Self, String> {
        use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};

        let entry =
            unsafe { ash::Entry::load() }.map_err(|e| format!("failed to load Vulkan: {e}"))?;
        let display_handle = window
            .display_handle()
            .map_err(|e| format!("display handle: {e}"))?
            .as_raw();
        let window_handle = window
            .window_handle()
            .map_err(|e| format!("window handle: {e}"))?
            .as_raw();

        let surface_ext: &'static CStr = match display_handle {
            winit::raw_window_handle::RawDisplayHandle::Wayland(_) => c"VK_KHR_wayland_surface",
            winit::raw_window_handle::RawDisplayHandle::Xlib(_) => c"VK_KHR_xlib_surface",
            winit::raw_window_handle::RawDisplayHandle::Xcb(_) => c"VK_KHR_xcb_surface",
            _ => return Err("unsupported display handle type".to_string()),
        };

        // Check instance extension availability and build the extension list.
        let available = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|e| format!("enumerate_instance_extension_properties: {e}"))?;
        let mut exts: Vec<*const i8> = vec![];
        for need in [c"VK_KHR_surface".as_ptr(), surface_ext.as_ptr()] {
            if !available.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == unsafe { CStr::from_ptr(need) }) {
                return Err(format!(
                    "required Vulkan instance extension missing: {}",
                    unsafe { CStr::from_ptr(need) }.to_string_lossy()
                ));
            }
            exts.push(need);
        }

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"MathCar")
            .application_version(1)
            .engine_name(c"MathCar")
            .api_version(vk::make_api_version(0, 1, 0, 0));
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&app_info)
                    .enabled_extension_names(&exts),
                None,
            )
        }
        .map_err(|e| format!("create_instance failed: {e}"))?;
        let (surface, surface_loader) =
            unsafe { create_surface(&entry, &instance, display_handle, window_handle) }?;

        // Choose a physical device + queue family that can present.
        let filter = env_device_filter();
        let pdevs = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices: {e}"))?;
        let mut candidates: Vec<(i32, vk::PhysicalDevice, u32, String)> = Vec::new();
        for pd in pdevs {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let name = device_name(&instance, pd);
            if !device_allowed(&name, props.device_type, &filter) {
                continue;
            }
            // swapchain extension support
            let dev_exts = unsafe { instance.enumerate_device_extension_properties(pd) }
                .map_err(|e| format!("enumerate_device_extension_properties: {e}"))?;
            let has_swapchain = dev_exts.iter().any(
                |e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == c"VK_KHR_swapchain",
            );
            if !has_swapchain {
                continue;
            }
            let qfs = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            for (qi, qf) in qfs.iter().enumerate() {
                if !qf.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                    continue;
                }
                let present = unsafe {
                    surface_loader.get_physical_device_surface_support(pd, qi as u32, surface)
                }
                .unwrap_or(false);
                if present {
                    candidates.push((type_score(props.device_type), pd, qi as u32, name.clone()));
                    break;
                }
            }
        }
        candidates.sort_by(|a, b| b.0.cmp(&a.0));
        if candidates.is_empty() {
            return Err(
                "no Vulkan device with graphics + present support found (try MATHCAR_DEVICE=cpu)"
                    .to_string(),
            );
        }

        // Try candidates in order; a device can fail swapchain creation.
        let mut last_err = String::new();
        for (_score, pd, qf, name) in candidates {
            match Self::try_init(
                &entry,
                &instance,
                &surface_loader,
                surface,
                pd,
                qf,
                name.clone(),
                window,
            ) {
                Ok(vk) => {
                    println!("[mathcar] Vulkan device: {name} (queue family {qf})");
                    return Ok(vk);
                }
                Err(e) => {
                    eprintln!("[mathcar] device {name} failed: {e}");
                    last_err = e;
                }
            }
        }
        Err(format!("all Vulkan devices failed: {last_err}"))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_init(
        entry: &ash::Entry,
        instance: &ash::Instance,
        surface_loader: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
        physical_device: vk::PhysicalDevice,
        queue_family: u32,
        _device_name: String,
        window: &winit::window::Window,
    ) -> Result<Self, String> {
        let priority = [1.0f32];
        let dev_exts = [c"VK_KHR_swapchain".as_ptr()];
        let device = unsafe {
            instance.create_device(
                physical_device,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(slice::from_ref(
                        &vk::DeviceQueueCreateInfo::default()
                            .queue_family_index(queue_family)
                            .queue_priorities(&priority),
                    ))
                    .enabled_extension_names(&dev_exts),
                None,
            )
        }
        .map_err(|e| format!("create_device failed: {e}"))?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let swapchain_loader = ash::khr::swapchain::Device::new(instance, &device);

        // Pick a surface format preferring a UNORM format (exact sRGB values).
        let formats =
            unsafe { surface_loader.get_physical_device_surface_formats(physical_device, surface) }
                .map_err(|e| format!("get surface formats: {e}"))?;
        let chosen_format = formats
            .iter()
            .find(|f| {
                f.format == vk::Format::B8G8R8A8_UNORM
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .or_else(|| {
                formats.iter().find(|f| {
                    f.format == vk::Format::R8G8B8A8_UNORM
                        && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                })
            })
            .or_else(|| formats.first())
            .ok_or_else(|| "surface has no formats".to_string())?
            .format;

        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|e| format!("create_command_pool: {e}"))?;
        let samples = choose_sample_count(&instance, physical_device, chosen_format);
        let render_pass = unsafe {
            create_render_pass(
                &device,
                chosen_format,
                vk::ImageLayout::PRESENT_SRC_KHR,
                samples,
            )
        }?;
        let (pipeline_layout, pipeline) =
            unsafe { create_pipeline(&device, render_pass, samples) }?;

        let mut vk = Self {
            _entry: entry.clone(),
            instance: instance.clone(),
            surface_loader: surface_loader.clone(),
            surface,
            physical_device,
            device,
            queue,
            mem_props,
            command_pool,
            render_pass,
            pipeline_layout,
            pipeline,
            swapchain_loader,
            swapchain: vk::SwapchainKHR::null(),
            format: chosen_format,
            extent: vk::Extent2D {
                width: 0,
                height: 0,
            },
            views: Vec::new(),
            samples,
            msaa_image: vk::Image::null(),
            msaa_mem: vk::DeviceMemory::null(),
            msaa_view: vk::ImageView::null(),
            framebuffers: Vec::new(),
            render_done: Vec::new(),
            image_available: Vec::new(),
            in_flight: Vec::new(),
            command_buffers: Vec::new(),
            vertex_buffers: Vec::new(),
            vertex_mems: Vec::new(),
            vertex_ptrs: Vec::new(),
            vertex_caps: Vec::new(),
            frame: 0,
            needs_recreate: true,
        };

        let extent = window.inner_size();
        vk.build_swapchain(extent.width.max(1), extent.height.max(1))?;

        // Sync objects.
        let sem_info = vk::SemaphoreCreateInfo::default();
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        vk.image_available = (0..2)
            .map(|_| unsafe { vk.device.create_semaphore(&sem_info, None) })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("semaphore: {e}"))?;
        vk.in_flight = (0..2)
            .map(|_| unsafe { vk.device.create_fence(&fence_info, None) })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("fence: {e}"))?;

        // Command buffers (one per frame in flight).
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(vk.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(2);
        vk.command_buffers = unsafe { vk.device.allocate_command_buffers(&alloc) }
            .map_err(|e| format!("allocate command buffers: {e}"))?;

        // Persistent mapped vertex buffers, one per frame in flight.
        let initial_cap: u64 = 1_500_000; // vertices (~36 MB total for 2 buffers)
        for _ in 0..2 {
            let (buf, mem) = unsafe {
                create_buffer(
                    &vk.device,
                    &vk.mem_props,
                    initial_cap * VERTEX_STRIDE,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
            }?;
            let ptr = unsafe {
                vk.device
                    .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            }
            .map_err(|e| format!("map_memory: {e}"))? as *mut u8;
            vk.vertex_buffers.push(buf);
            vk.vertex_mems.push(mem);
            vk.vertex_ptrs.push(ptr);
            vk.vertex_caps.push(initial_cap);
        }
        vk.needs_recreate = false;
        Ok(vk)
    }

    fn build_swapchain(&mut self, width: u32, height: u32) -> Result<(), String> {
        let caps = unsafe {
            self.surface_loader
                .get_physical_device_surface_capabilities(self.physical_device, self.surface)
        }
        .map_err(|e| format!("surface capabilities: {e}"))?;
        let formats = unsafe {
            self.surface_loader
                .get_physical_device_surface_formats(self.physical_device, self.surface)
        }
        .map_err(|e| format!("surface formats: {e}"))?;
        let present_modes = unsafe {
            self.surface_loader
                .get_physical_device_surface_present_modes(self.physical_device, self.surface)
        }
        .map_err(|e| format!("present modes: {e}"))?;

        // Keep the same format when possible (pipeline is format-specific).
        let format = if formats.iter().any(|f| f.format == self.format) {
            self.format
        } else {
            formats
                .first()
                .map(|f| f.format)
                .ok_or_else(|| "no surface formats".to_string())?
        };
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        let image_count = {
            let mut n = caps.min_image_count + 1;
            if caps.max_image_count > 0 && n > caps.max_image_count {
                n = caps.max_image_count;
            }
            n.max(2)
        };
        // FIFO (vsync) keeps the frame loop paced at the display rate.
        let present_mode = if present_modes.contains(&vk::PresentModeKHR::FIFO) {
            vk::PresentModeKHR::FIFO
        } else {
            *present_modes.first().unwrap_or(&vk::PresentModeKHR::FIFO)
        };
        let composite_alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|a| caps.supported_composite_alpha.contains(*a))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);

        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(format)
            .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true);
        let swapchain = unsafe { self.swapchain_loader.create_swapchain(&create_info, None) }
            .map_err(|e| format!("create_swapchain: {e}"))?;
        let images = unsafe { self.swapchain_loader.get_swapchain_images(swapchain) }
            .map_err(|e| format!("get_swapchain_images: {e}"))?;

        let mut views = Vec::with_capacity(images.len());
        for img in &images {
            let view = unsafe {
                self.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(*img)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )
            }
            .map_err(|e| format!("image view: {e}"))?;
            views.push(view);
        }
        let msaa = self.samples != vk::SampleCountFlags::TYPE_1;
        if msaa {
            let (img, mem, view) = unsafe {
                create_color_target(
                    &self.device,
                    &self.mem_props,
                    format,
                    extent,
                    self.samples,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT,
                )
            }?;
            self.msaa_image = img;
            self.msaa_mem = mem;
            self.msaa_view = view;
        }
        let mut framebuffers = Vec::with_capacity(views.len());
        for view in &views {
            let atts = if msaa {
                vec![self.msaa_view, *view]
            } else {
                vec![*view]
            };
            let fb = unsafe {
                self.device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(self.render_pass)
                        .attachments(&atts)
                        .width(extent.width)
                        .height(extent.height)
                        .layers(1),
                    None,
                )
            }
            .map_err(|e| format!("framebuffer: {e}"))?;
            framebuffers.push(fb);
        }
        let render_done = (0..views.len())
            .map(|_| unsafe {
                self.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("semaphore: {e}"))?;

        self.swapchain = swapchain;
        self.format = format;
        self.extent = extent;
        self.views = views;
        self.framebuffers = framebuffers;
        self.render_done = render_done;
        Ok(())
    }

    fn recreate_swapchain(&mut self, width: u32, height: u32) -> Result<(), String> {
        unsafe { self.device.device_wait_idle() }.map_err(|e| format!("wait idle: {e}"))?;
        for fb in self.framebuffers.drain(..) {
            unsafe { self.device.destroy_framebuffer(fb, None) };
        }
        for v in self.views.drain(..) {
            unsafe { self.device.destroy_image_view(v, None) };
        }
        for s in self.render_done.drain(..) {
            unsafe { self.device.destroy_semaphore(s, None) };
        }
        if self.msaa_view != vk::ImageView::null() {
            unsafe { self.device.destroy_image_view(self.msaa_view, None) };
            self.msaa_view = vk::ImageView::null();
        }
        if self.msaa_image != vk::Image::null() {
            unsafe { self.device.destroy_image(self.msaa_image, None) };
            self.msaa_image = vk::Image::null();
        }
        if self.msaa_mem != vk::DeviceMemory::null() {
            unsafe { self.device.free_memory(self.msaa_mem, None) };
            self.msaa_mem = vk::DeviceMemory::null();
        }
        if self.swapchain != vk::SwapchainKHR::null() {
            unsafe {
                self.swapchain_loader
                    .destroy_swapchain(self.swapchain, None)
            };
            self.swapchain = vk::SwapchainKHR::null();
        }
        self.build_swapchain(width.max(1), height.max(1))?;
        self.needs_recreate = false;
        Ok(())
    }

    pub fn request_recreate(&mut self) {
        self.needs_recreate = true;
    }

    /// Rebuild the swapchain now so the canvas is rendered at the new size
    /// on the very first frame after a resize.
    pub fn prepare(&mut self, width: u32, height: u32) -> Result<(), String> {
        if self.needs_recreate {
            self.recreate_swapchain(width, height)?;
        }
        Ok(())
    }

    fn ensure_vertex_capacity(&mut self, needed: usize) -> Result<(), String> {
        let needed = needed as u64;
        if self.vertex_caps.first().copied().unwrap_or(0) >= needed {
            return Ok(());
        }
        unsafe { self.device.device_wait_idle() }.map_err(|e| format!("wait idle: {e}"))?;
        let new_cap = (needed * 2).max(needed + 4096);
        for i in 0..self.vertex_buffers.len() {
            unsafe {
                self.device.unmap_memory(self.vertex_mems[i]);
                self.device.destroy_buffer(self.vertex_buffers[i], None);
                self.device.free_memory(self.vertex_mems[i], None);
            }
            let (buf, mem) = unsafe {
                create_buffer(
                    &self.device,
                    &self.mem_props,
                    new_cap * VERTEX_STRIDE,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
            }?;
            let ptr = unsafe {
                self.device
                    .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            }
            .map_err(|e| format!("map_memory: {e}"))? as *mut u8;
            self.vertex_buffers[i] = buf;
            self.vertex_mems[i] = mem;
            self.vertex_ptrs[i] = ptr;
            self.vertex_caps[i] = new_cap;
        }
        Ok(())
    }

    /// Draw one frame. Returns Ok(true) if a frame was presented.
    pub fn draw(&mut self, canvas: &Canvas, width: u32, height: u32) -> Result<bool, String> {
        if self.needs_recreate {
            self.recreate_swapchain(width, height)?;
        }
        if self.extent.width == 0 || self.extent.height == 0 {
            return Ok(false);
        }
        let n_verts = canvas.verts.len();
        if n_verts == 0 {
            return Ok(false);
        }
        self.ensure_vertex_capacity(n_verts)?;

        let slot = self.frame;
        let fence = self.in_flight[slot];
        unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) }
            .map_err(|e| format!("wait_for_fences: {e}"))?;
        let (image_index, suboptimal) = match unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available[slot],
                vk::Fence::null(),
            )
        } {
            Ok(v) => v,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.needs_recreate = true;
                return Ok(false);
            }
            Err(e) => return Err(format!("acquire_next_image: {e}")),
        };
        if suboptimal {
            self.needs_recreate = true;
        }

        // Upload vertices to this frame's mapped buffer.
        unsafe {
            ptr::copy_nonoverlapping(
                canvas.verts.as_ptr() as *const u8,
                self.vertex_ptrs[slot],
                n_verts * std::mem::size_of::<Vertex>(),
            );
        }

        let cmd = self.command_buffers[slot];
        unsafe {
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|e| format!("reset_command_buffer: {e}"))?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { self.device.begin_command_buffer(cmd, &begin) }
            .map_err(|e| format!("begin_command_buffer: {e}"))?;
        let clear_val = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.012, 0.016, 0.024, 1.0],
            },
        };
        let clear = [clear_val, clear_val];
        let clear_slice: &[vk::ClearValue] = if self.samples != vk::SampleCountFlags::TYPE_1 {
            &clear[..]
        } else {
            &clear[..1]
        };
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(self.framebuffers[image_index as usize])
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.extent,
            })
            .clear_values(clear_slice);
        unsafe {
            self.device
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: self.extent.width as f32,
                height: self.extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            self.device.cmd_set_viewport(cmd, 0, &[viewport]);
            let scissor = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.extent,
            };
            self.device.cmd_set_scissor(cmd, 0, &[scissor]);
            self.device
                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffers[slot]], &[0]);
            self.device.cmd_draw(cmd, n_verts as u32, 1, 0, 0);
            self.device.cmd_end_render_pass(cmd);
            self.device.end_command_buffer(cmd)
        }
        .map_err(|e| format!("record command buffer: {e}"))?;

        unsafe { self.device.reset_fences(&[fence]) }.map_err(|e| format!("reset_fences: {e}"))?;
        let wait_sems = [self.image_available[slot]];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let signal_sems = [self.render_done[image_index as usize]];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(slice::from_ref(&cmd))
            .signal_semaphores(&signal_sems);
        unsafe { self.device.queue_submit(self.queue, &[submit], fence) }
            .map_err(|e| format!("queue_submit: {e}"))?;

        let swapchains = [self.swapchain];
        let image_indices = [image_index];
        let present = vk::PresentInfoKHR::default()
            .wait_semaphores(&signal_sems)
            .swapchains(&swapchains)
            .image_indices(&image_indices);
        let present_res = unsafe { self.swapchain_loader.queue_present(self.queue, &present) };
        match present_res {
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Ok(false) => {
                if matches!(present_res, Ok(true)) || present_res.is_err() {
                    self.needs_recreate = true;
                }
            }
            Err(e) => return Err(format!("queue_present: {e}")),
        }
        // Ok(true) means suboptimal -> recreate.
        // (handled above; Ok(false) is normal)

        self.frame = (self.frame + 1) % 2;
        Ok(true)
    }
}

impl Drop for WindowVk {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for fb in self.framebuffers.drain(..) {
                self.device.destroy_framebuffer(fb, None);
            }
            for v in self.views.drain(..) {
                self.device.destroy_image_view(v, None);
            }
            if self.msaa_view != vk::ImageView::null() {
                self.device.destroy_image_view(self.msaa_view, None);
            }
            if self.msaa_image != vk::Image::null() {
                self.device.destroy_image(self.msaa_image, None);
            }
            if self.msaa_mem != vk::DeviceMemory::null() {
                self.device.free_memory(self.msaa_mem, None);
            }
            for s in self.render_done.drain(..) {
                self.device.destroy_semaphore(s, None);
            }
            for s in self.image_available.drain(..) {
                self.device.destroy_semaphore(s, None);
            }
            for f in self.in_flight.drain(..) {
                self.device.destroy_fence(f, None);
            }
            for i in 0..self.vertex_buffers.len() {
                self.device.unmap_memory(self.vertex_mems[i]);
                self.device.destroy_buffer(self.vertex_buffers[i], None);
                self.device.free_memory(self.vertex_mems[i], None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_loader
                    .destroy_swapchain(self.swapchain, None);
            }
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.destroy_render_pass(self.render_pass, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

// ---------------------------------------------------------------------------
// Offscreen Vulkan renderer (headless screenshots)
// ---------------------------------------------------------------------------

pub struct OffscreenVk {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    command_pool: vk::CommandPool,
    render_pass: vk::RenderPass,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    samples: vk::SampleCountFlags,
    msaa_image: vk::Image,
    msaa_mem: vk::DeviceMemory,
    msaa_view: vk::ImageView,
    width: u32,
    height: u32,
    image: vk::Image,
    image_mem: vk::DeviceMemory,
    view: vk::ImageView,
    framebuffer: vk::Framebuffer,
    command_buffer: vk::CommandBuffer,
    vertex_buffer: vk::Buffer,
    vertex_mem: vk::DeviceMemory,
    vertex_ptr: *mut u8,
    vertex_cap: u64,
    staging_buffer: vk::Buffer,
    staging_mem: vk::DeviceMemory,
    staging_ptr: *mut u8,
}

impl OffscreenVk {
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        let entry =
            unsafe { ash::Entry::load() }.map_err(|e| format!("failed to load Vulkan: {e}"))?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"MathCar")
            .application_version(1)
            .engine_name(c"MathCar")
            .api_version(vk::make_api_version(0, 1, 0, 0));
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app_info),
                None,
            )
        }
        .map_err(|e| format!("create_instance failed: {e}"))?;

        let filter = env_device_filter();
        let pdevs = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate_physical_devices: {e}"))?;
        let mut candidates: Vec<(i32, vk::PhysicalDevice, u32, String)> = Vec::new();
        for pd in pdevs {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let name = device_name(&instance, pd);
            if !device_allowed(&name, props.device_type, &filter) {
                continue;
            }
            let qfs = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            for (qi, qf) in qfs.iter().enumerate() {
                if qf.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                    candidates.push((type_score(props.device_type), pd, qi as u32, name.clone()));
                    break;
                }
            }
        }
        candidates.sort_by(|a, b| b.0.cmp(&a.0));
        let Some((_score, pd, qf, name)) = candidates.into_iter().next() else {
            return Err("no Vulkan device with a graphics queue found".to_string());
        };
        let priority = [1.0f32];
        let device = unsafe {
            instance.create_device(
                pd,
                &vk::DeviceCreateInfo::default().queue_create_infos(slice::from_ref(
                    &vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(qf)
                        .queue_priorities(&priority),
                )),
                None,
            )
        }
        .map_err(|e| format!("create_device failed: {e}"))?;
        let queue = unsafe { device.get_device_queue(qf, 0) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qf)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|e| format!("create_command_pool: {e}"))?;

        let format = vk::Format::R8G8B8A8_UNORM;
        let samples = choose_sample_count(&instance, pd, format);
        let render_pass = unsafe {
            create_render_pass(
                &device,
                format,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                samples,
            )
        }?;
        let (pipeline_layout, pipeline) =
            unsafe { create_pipeline(&device, render_pass, samples) }?;

        // Colour attachment image.
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                    )
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }
        .map_err(|e| format!("create_image: {e}"))?;
        let req = unsafe { device.get_image_memory_requirements(image) };
        let mt = find_memory_type(
            &mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .or_else(|| {
            find_memory_type(
                &mem_props,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
            )
        })
        .ok_or_else(|| "no memory type for image".to_string())?;
        let image_mem = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mt),
                None,
            )
        }
        .map_err(|e| format!("allocate image memory: {e}"))?;
        unsafe { device.bind_image_memory(image, image_mem, 0) }
            .map_err(|e| format!("bind_image_memory: {e}"))?;
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .map_err(|e| format!("image view: {e}"))?;
        let msaa = samples != vk::SampleCountFlags::TYPE_1;
        let (msaa_image, msaa_mem, msaa_view) = if msaa {
            unsafe {
                create_color_target(
                    &device,
                    &mem_props,
                    format,
                    vk::Extent2D { width, height },
                    samples,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT,
                )
            }?
        } else {
            (
                vk::Image::null(),
                vk::DeviceMemory::null(),
                vk::ImageView::null(),
            )
        };
        let atts = if msaa {
            vec![msaa_view, view]
        } else {
            vec![view]
        };
        let framebuffer = unsafe {
            device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&atts)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )
        }
        .map_err(|e| format!("framebuffer: {e}"))?;
        let command_buffer = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| format!("allocate command buffer: {e}"))?[0];

        let vertex_cap: u64 = 1_500_000;
        let (vertex_buffer, vertex_mem) = unsafe {
            create_buffer(
                &device,
                &mem_props,
                vertex_cap * VERTEX_STRIDE,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
        }?;
        let vertex_ptr = unsafe {
            device.map_memory(vertex_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("map vertex: {e}"))? as *mut u8;

        let staging_size = (width as u64) * (height as u64) * 4;
        let (staging_buffer, staging_mem) = unsafe {
            create_buffer(
                &device,
                &mem_props,
                staging_size,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
        }?;
        let staging_ptr = unsafe {
            device.map_memory(staging_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("map staging: {e}"))? as *mut u8;

        println!(
            "[mathcar] Vulkan offscreen device: {name} {width}x{height} ({}x MSAA)",
            samples.as_raw()
        );
        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            mem_props,
            command_pool,
            render_pass,
            pipeline_layout,
            pipeline,
            samples,
            msaa_image,
            msaa_mem,
            msaa_view,
            width,
            height,
            image,
            image_mem,
            view,
            framebuffer,
            command_buffer,
            vertex_buffer,
            vertex_mem,
            vertex_ptr,
            vertex_cap,
            staging_buffer,
            staging_mem,
            staging_ptr,
        })
    }

    fn ensure_vertex_capacity(&mut self, needed: usize) -> Result<(), String> {
        let needed = needed as u64;
        if self.vertex_cap >= needed {
            return Ok(());
        }
        unsafe { self.device.device_wait_idle() }.map_err(|e| format!("wait idle: {e}"))?;
        let new_cap = (needed * 2).max(needed + 4096);
        unsafe {
            self.device.unmap_memory(self.vertex_mem);
            self.device.destroy_buffer(self.vertex_buffer, None);
            self.device.free_memory(self.vertex_mem, None);
        }
        let (buf, mem) = unsafe {
            create_buffer(
                &self.device,
                &self.mem_props,
                new_cap * VERTEX_STRIDE,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
        }?;
        let ptr = unsafe {
            self.device
                .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| format!("map vertex: {e}"))? as *mut u8;
        self.vertex_buffer = buf;
        self.vertex_mem = mem;
        self.vertex_ptr = ptr;
        self.vertex_cap = new_cap;
        Ok(())
    }

    /// Render the canvas offscreen and write it as a binary PPM (P6) file.
    pub fn render_to_ppm(&mut self, canvas: &Canvas, path: &str) -> Result<(), String> {
        let n_verts = canvas.verts.len();
        if n_verts == 0 {
            return Err("empty canvas".to_string());
        }
        self.ensure_vertex_capacity(n_verts)?;
        unsafe {
            ptr::copy_nonoverlapping(
                canvas.verts.as_ptr() as *const u8,
                self.vertex_ptr,
                n_verts * std::mem::size_of::<Vertex>(),
            );
        }
        let cmd = self.command_buffer;
        unsafe {
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|e| format!("reset cmd: {e}"))?;
        unsafe {
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }
        .map_err(|e| format!("begin cmd: {e}"))?;
        let clear_val = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.012, 0.016, 0.024, 1.0],
            },
        };
        let clear = [clear_val, clear_val];
        let clear_slice: &[vk::ClearValue] = if self.samples != vk::SampleCountFlags::TYPE_1 {
            &clear[..]
        } else {
            &clear[..1]
        };
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(self.framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: self.width,
                    height: self.height,
                },
            })
            .clear_values(clear_slice);
        unsafe {
            self.device
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            self.device.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: self.width as f32,
                    height: self.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            self.device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: self.width,
                        height: self.height,
                    },
                }],
            );
            self.device
                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
            self.device.cmd_draw(cmd, n_verts as u32, 1, 0, 0);
            self.device.cmd_end_render_pass(cmd);
            // Copy the colour image into the linear staging buffer.
            self.device.cmd_copy_image_to_buffer(
                cmd,
                self.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.staging_buffer,
                &[vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                    image_extent: vk::Extent3D {
                        width: self.width,
                        height: self.height,
                        depth: 1,
                    },
                }],
            );
            self.device.end_command_buffer(cmd)
        }
        .map_err(|e| format!("record offscreen cmd: {e}"))?;
        let submit = vk::SubmitInfo::default().command_buffers(slice::from_ref(&cmd));
        unsafe {
            self.device
                .queue_submit(self.queue, &[submit], vk::Fence::null())
        }
        .map_err(|e| format!("queue_submit: {e}"))?;
        unsafe { self.device.queue_wait_idle(self.queue) }
            .map_err(|e| format!("queue_wait_idle: {e}"))?;

        let w = self.width as usize;
        let h = self.height as usize;
        let px = unsafe { slice::from_raw_parts(self.staging_ptr, w * h * 4) };
        let mut out = Vec::with_capacity(w * h * 3 + 32);
        out.extend_from_slice(format!("P6\n{} {}\n255\n", w, h).as_bytes());
        for i in 0..w * h {
            out.push(px[i * 4]);
            out.push(px[i * 4 + 1]);
            out.push(px[i * 4 + 2]);
        }
        std::fs::write(path, &out).map_err(|e| format!("write {path}: {e}"))?;
        Ok(())
    }
}

impl Drop for OffscreenVk {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_buffer(self.staging_buffer, None);
            self.device.free_memory(self.staging_mem, None);
            self.device.destroy_image_view(self.view, None);
            self.device.destroy_image(self.image, None);
            self.device.free_memory(self.image_mem, None);
            self.device.destroy_framebuffer(self.framebuffer, None);
            if self.msaa_view != vk::ImageView::null() {
                self.device.destroy_image_view(self.msaa_view, None);
            }
            if self.msaa_image != vk::Image::null() {
                self.device.destroy_image(self.msaa_image, None);
            }
            if self.msaa_mem != vk::DeviceMemory::null() {
                self.device.free_memory(self.msaa_mem, None);
            }
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.destroy_render_pass(self.render_pass, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.unmap_memory(self.vertex_mem);
            self.device.destroy_buffer(self.vertex_buffer, None);
            self.device.free_memory(self.vertex_mem, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
