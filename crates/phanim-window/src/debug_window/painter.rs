//! Paints the debug window on a thread and a GPU device of its own.
//!
//! Handing a picture to the window system waits until the GPU is done with what it was given
//! before. On the preview's queue that is a whole frame of the scene, measured at 13 ms, and
//! the preview could not present meanwhile.

use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;

use wgpu::{
    CurrentSurfaceTexture, LoadOp, Operations, PresentMode, RenderPassColorAttachment,
    RenderPassDescriptor, StoreOp, Surface, SurfaceColorSpace, SurfaceConfiguration, TextureUsages,
};

use crate::math::select_surface_format;
use crate::overlay::OverlayRenderer;
use crate::presenter::OpenDevice;

/// The device of the debug window. It is kept while the window is closed, since some devices
/// are never closed (`device.rs` of `phanim-render`), and each opening would add one.
pub type DebugDevice = Arc<OnceLock<(wgpu::Adapter, wgpu::Device, wgpu::Queue)>>;

/// One run of the interface, ready to be drawn.
pub(super) struct Picture {
    pub primitives: Vec<egui::ClippedPrimitive>,
    pub textures_delta: egui::TexturesDelta,
    pub pixels_per_point: f32,
    pub size: (u32, u32),
}

pub(super) struct PaintThread {
    pictures: Option<Sender<Picture>>,
    /// One answer for getting ready and for each picture.
    done: Receiver<Result<(), String>>,
    busy: bool,
    thread: Option<JoinHandle<()>>,
}

impl PaintThread {
    pub fn start(
        instance: wgpu::Instance,
        surface: Surface<'static>,
        size: (u32, u32),
        open_device: OpenDevice,
        kept: DebugDevice,
    ) -> Result<Self, String> {
        let (pictures, wanted) = mpsc::channel::<Picture>();
        let (answer, done) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("phanim-debug-window".to_string())
            .spawn(move || {
                let mut painter = match Painter::new(&instance, surface, size, open_device, kept) {
                    Ok(painter) => painter,
                    Err(error) => {
                        let _ = answer.send(Err(error));
                        return;
                    }
                };
                let _ = answer.send(Ok(()));
                for picture in wanted {
                    if answer.send(painter.paint(&picture)).is_err() {
                        return;
                    }
                }
            })
            .map_err(|e| format!("failed to start the debug window's thread: {e}"))?;
        Ok(Self {
            pictures: Some(pictures),
            done,
            busy: true,
            thread: Some(thread),
        })
    }

    /// Whether the last picture is painted, so that the next one would not queue up.
    pub fn is_ready(&mut self) -> Result<bool, String> {
        if self.busy {
            match self.done.try_recv() {
                Ok(result) => {
                    result?;
                    self.busy = false;
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    return Err("the debug window's thread has stopped".to_string());
                }
            }
        }
        Ok(!self.busy)
    }

    pub fn paint(&mut self, picture: Picture) {
        if let Some(pictures) = &self.pictures {
            // If the thread has stopped, `is_ready` tells
            let _ = pictures.send(picture);
            self.busy = true;
        }
    }
}

impl Drop for PaintThread {
    fn drop(&mut self) {
        self.pictures = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct Painter {
    renderer: OverlayRenderer,
    config: SurfaceConfiguration,
    queue: wgpu::Queue,
    // Goes before the device it is configured for
    surface: Surface<'static>,
    device: wgpu::Device,
}

impl Painter {
    fn new(
        instance: &wgpu::Instance,
        surface: Surface<'static>,
        size: (u32, u32),
        open_device: OpenDevice,
        kept: DebugDevice,
    ) -> Result<Self, String> {
        let (adapter, device, queue) = match kept.get() {
            Some(opened) => opened.clone(),
            None => {
                let opened = open_device(instance, Some(&surface))?;
                kept.get_or_init(|| opened).clone()
            }
        };
        let caps = surface.get_capabilities(&adapter);
        let format = select_surface_format(&caps.formats)
            .ok_or_else(|| "the debug window's surface has no supported format".to_string())?;
        let config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: SurfaceColorSpace::Auto,
            width: size.0.max(1),
            height: size.1.max(1),
            present_mode: PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);
        Ok(Self {
            renderer: OverlayRenderer::new(&device, format),
            config,
            queue,
            surface,
            device,
        })
    }

    fn paint(&mut self, picture: &Picture) -> Result<(), String> {
        if (self.config.width, self.config.height) != picture.size {
            (self.config.width, self.config.height) = picture.size;
            self.surface.configure(&self.device, &self.config);
        }
        // Also if nothing can be shown, since later pictures build on these textures
        self.renderer.prepare(
            &self.device,
            &self.queue,
            &picture.primitives,
            &picture.textures_delta,
            picture.pixels_per_point,
            picture.size,
        );
        let mut current = self.surface.get_current_texture();
        if matches!(
            current,
            CurrentSurfaceTexture::Lost | CurrentSurfaceTexture::Outdated
        ) {
            self.surface.configure(&self.device, &self.config);
            current = self.surface.get_current_texture();
        }
        let frame = match current {
            CurrentSurfaceTexture::Success(frame) | CurrentSurfaceTexture::Suboptimal(frame) => {
                frame
            }
            // Resized again by now, or out of sight
            CurrentSurfaceTexture::Outdated
            | CurrentSurfaceTexture::Timeout
            | CurrentSurfaceTexture::Occluded => return Ok(()),
            other => {
                return Err(format!(
                    "failed to acquire the debug window's texture: {other:?}"
                ));
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("phanim debug window"),
            });
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim debug window"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(wgpu::Color::BLACK),
                        store: StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.renderer.render(&mut pass);
        }
        self.queue.submit([encoder.finish()]);
        self.queue.present(frame);
        Ok(())
    }
}
