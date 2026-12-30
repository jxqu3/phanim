from phanimlib import *

class CyberpunkStreet(ThreeDScene):
    pbr_quality = "high"
    ray_tracing = "off"

    def construct(self):
        self.random = np.random.default_rng(2077)

        self.add(SpaceSkybox())
        self.camera.set_tone_mapping("agx_punchy")
        self.camera.set_exposure(1.5)
        self.camera.set_lighting(
            ambient_intensity=0.0,
            key=Light([-14, 8, 34], color="#6f8cff", intensity=0.6, radius=1.5),
            fill=Light([3, 15, 14], color="#58d6ff", intensity=2.6, radius=1.0),
            rim=Light([-7, 47, 17], color="#ff2d86", intensity=2.6, radius=1.5),
        )
        self.add_bloom(threshold=0.8, intensity=1.0, radius=8)
        self.camera_face([2.41, -0.94, -4.12])
        local = os.path.join(os.path.dirname(__file__), "CyberpunkStreetV2.glb")
        url = "https://github.com/jxqu3/phanim/releases/download/showcase-assets/CyberpunkStreetV2.glb"
        city = GLTFModel(local if os.path.exists(local) else url, height=20).set_static() # set_static() makes the engine trust that neither the points nor color or opacity will change. This improves performance.
        self.add(PBRGroup(
            city,
            ray_tracing=self.ray_tracing,
        ))
        self.wait(5)

class RT_CyberpunkStreet(CyberpunkStreet):
    """The street of `CyberpunkStreet` with ray-traced shadows, reflections and lamps."""

    ray_tracing = "on"
