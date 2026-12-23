# Physics mobjects

`Particle`, `ThreeDParticle`, `BohrAtom` and `ThreeDAtom` build common physics
visuals:

```python
from phanimlib import *

# A 2D circle with a centered label
electron = Particle("-", color=BLUE, radius=0.26)
positron = Particle("+", color=RED, radius=0.26)

# A 3D sphere with a centered label
proton3d = ThreeDParticle("+", color=RED, radius=0.5)

# Carbon-12: 6 protons, 6 neutrons and electron counts per shell
atom = BohrAtom(protons=6, neutrons=6, orbitals=[2, 4])

# The same atom in 3D, with a ball-shaped nucleus and spherical shells
atom3d = ThreeDAtom(protons=6, neutrons=6, orbitals=[2, 4])
```

- `Particle(label="+", color=RED, radius=0.26)` draws a circle with the label
  centered on it. Set `label=None` or `""` for no label. Other options are
  `font_size`, `label_color`, `fill_opacity` and `stroke_width`. The circle is
  `particle.circle` and the label mobject is `particle.label_mobject`.
- `ThreeDParticle(label="+", color=RED, radius=0.4)` is the same in 3D with a
  `Sphere`. Options include `resolution`, `font_size` and `label_color`. The
  sphere is `particle.sphere`.
- `BohrAtom(protons=1, neutrons=0, orbitals=None)` stores `protons`, `neutrons`
  and `orbitals`. `orbitals` is a list of electron counts per shell, for
  example `[2, 8, 1]`. When it is `None`, the protons fill shells with the
  2, 8, 18, 32 pattern. The parts are `atom.nucleus`, `atom.shells` and
  `atom.electrons`. Use `proton_color`, `neutron_color`, `electron_color`,
  `shell_color`, `nucleon_radius`, `electron_radius`, `shell_radius`,
  `shell_spacing` and `shell_stroke_width` to change the look.
- `ThreeDAtom` takes the same arguments as `BohrAtom` plus a few 3D ones. The
  nucleus packs `ThreeDParticle` nucleons into a ball, electrons sit on
  spherical shells drawn as wireframes (`SurfaceMesh` of a `Sphere`), and the
  parts are again `atom3d.nucleus`, `atom3d.shells` and `atom3d.electrons`.
  `particle_resolution` sets the sphere resolution of the nucleons and
  electrons, while `shell_resolution` sets how many meridians and latitudes
  each shell wireframe draws.

Run the still showcase with:

```sh
uv run phanim example_scenes/physics.py PhysicsMobjectsShowcase
```
