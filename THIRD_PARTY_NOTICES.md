# Third-party notices

phanim is distributed under the MIT License (`LICENSE.md`), except for the parts below,
which keep their own licenses. This file covers the tone mapping shaders.

## Khronos PBR Neutral tone mapper

- File: `phanimlib/shaders/inserts/tonemap_khronos.wgsl`
- Source: https://github.com/KhronosGroup/ToneMapping (`PBR_Neutral/`)
- Copyright 2024 The Khronos Group Inc.
- License: Apache License, Version 2.0 (`LICENSES/Apache-2.0.txt`)
- Changed: ported from GLSL and JavaScript to WGSL, renamed, and the inverse limited
  below white.

## AgX looks

- File: `phanimlib/shaders/inserts/tonemap_agx.wgsl` (`agx_look`)
- Source: https://github.com/google/filament (`filament/src/ToneMapper.cpp`)
- Copyright (C) 2021 The Android Open Source Project
- License: Apache License, Version 2.0 (`LICENSES/Apache-2.0.txt`)
- Changed: ported from C++ to WGSL, renamed, negative values limited, and an inverse added.

## AgX tone mapping

- File: `phanimlib/shaders/inserts/tonemap_agx.wgsl` (everything else)
- Source: https://github.com/mrdoob/three.js
  (`src/renderers/shaders/ShaderChunk/tonemapping_pars_fragment.glsl.js`), with the contrast
  curve from https://iolite-engine.com/blog_posts/minimal_agx_implementation
- Changed: ported from GLSL to WGSL, renamed, and an inverse added.
- License: MIT License

AgX was created by Troy Sobotka (https://github.com/sobotka/AgX). The matrices come from
Eary Chow's version for Blender (https://github.com/EaryChow/AgX_LUT_Gen), as three.js
and Filament publish them.

```
MIT License

Copyright (c) 2010-2026 three.js authors
Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## ACES filmic curve

- File: `phanimlib/shaders/inserts/tonemap.wgsl` (`pbr_aces_tonemap`)
- Source: https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/
- Author: Krzysztof Narkowicz, who offers it under CC0 or the MIT License. It is used
  under CC0; this credit is a courtesy.
