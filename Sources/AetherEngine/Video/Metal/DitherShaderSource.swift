import Foundation

/// Layout matches `DitherParams` in the shader.
struct DitherShaderParams {
    /// Plane sample (0...1) to Y': `y = sample * yScale + yOffset`.
    var yScale: Float
    var yOffset: Float
    /// Plane sample (0...1) to Cb / Cr around zero.
    var cScale: Float
    var cOffset: Float
    var kr: Float
    var kb: Float
    /// `2^depth - 1`: the output's code steps.
    var steps: Float
    /// Half a matrix rank, so the threshold's mean is exactly 0.5 (plain rounding's bias).
    var biasCentre: Float
    /// Where chroma samples sit relative to luma, in chroma texels.
    var chromaOffset: SIMD2<Float>
    /// Deband threshold and grain for (Y', chroma), in the normalised units of `yScale` / `cScale`.
    /// Zero grain adds none.
    var debandThreshold: SIMD2<Float> = .zero
    var debandGrain: SIMD2<Float> = .zero
    /// 0 is no matrix: plain rounding (`VideoDitherOptions.Algorithm.none`).
    var matrixSize: UInt32
    /// Temporal dithering: 0...7, the matrix turned in quarter turns (0...3) and mirrored (4...7).
    var phase: UInt32
    /// Deband iterations; 0 skips the deband loop.
    var debandIterations: UInt32 = 0
    /// Seeds the deband hash with the pixel, so the grain changes from frame to frame.
    var frameIndex: UInt32 = 0
    /// Deband radius of the first iteration, in luma pixels of the frame processed.
    var debandRange: Float = 0
    /// Where the overlay sits on the frame, in frame pixels from the top left: (min x, min y, max x, max y).
    var overlayRect: SIMD4<Float> = .zero
    /// The part of the overlay texture its picture covers, from the texture's top-left corner.
    var overlayUVScale: SIMD2<Float> = SIMD2(1, 1)
    /// Render target size in pixels (equals `yTex` size when not scaling).
    var outputSize: SIMD2<Float> = .zero
    /// 0 is no overlay.
    var overlayEnabled: UInt32 = 0
}

/// Layout matches `TomoriMergeParams` in `tomori_dither_fragment`.
struct TomoriMergeShaderParams {
    var srcSize: SIMD2<Float>
    var outHeight: UInt32
    var outRowStrideHalfs: UInt32
    var pad4kLeft: UInt32
    var pad4kTop: UInt32
    var d2sShift: UInt32
    var _pad: UInt32 = 0
}

/// One pass: bi-planar Y'CbCr, optionally debanded (libplacebo's `pl_shader_deband`, which mpv's `--deband`
/// runs), to R'G'B' at full precision, then mpv's dither to the output's bit depth. SDR only, so the
/// conversion is the plain matrix on the coded (gamma) values, where mpv dithers too. An overlay
/// (premultiplied RGBA, `VideoDitherOverlay`) is blended over the R'G'B' picture before the dither, so
/// its soft edges are dithered with the picture.
enum DitherShaderSource {
    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct DitherParams {
        float yScale; float yOffset;
        float cScale; float cOffset;
        float kr; float kb;
        float steps; float biasCentre;
        float2 chromaOffset;
        float2 debandThreshold;
        float2 debandGrain;
        uint matrixSize;
        uint phase;
        uint debandIterations;
        uint frameIndex;
        float debandRange;
        float4 overlayRect;
        float2 overlayUVScale;
        float2 outputSize;
        uint overlayEnabled;
    };

    struct DitherVertex { float4 position [[position]]; };

    // One triangle that covers the target.
    vertex DitherVertex dither_vertex(uint id [[vertex_id]]) {
        DitherVertex out;
        out.position = float4(float((id << 1) & 2) * 2.0 - 1.0, float(id & 2) * 2.0 - 1.0, 0.0, 1.0);
        return out;
    }

    // libplacebo's PRNG: each call advances the state.
    static uint3 pcg3d(uint3 v) {
        v = v * 1664525u + 1013904223u;
        v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
        v ^= v >> 16u;
        v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
        return v;
    }

    static float3 prng(thread uint3 &state) {
        state = pcg3d(state);
        return float3(state) * (1.0 / 4294967295.0);
    }

    // 5-tap Catmull-Rom cubic resample of luma when render target size differs from luma texture size
    // (e.g. 720p->1440p upscaled to 2160p, or 4K supersampled to a Retina window).
    static float sampleLumaCubic(texture2d<float> tex, float2 uv, float2 texSize) {
        constexpr sampler linearSampler(coord::normalized, filter::linear, address::clamp_to_edge);
        float2 pos = uv * texSize;
        float2 tc1 = floor(pos - 0.5) + 0.5;
        float2 f = pos - tc1;
        float2 f2 = f * f;
        float2 f3 = f2 * f;

        float2 w0 = f2 - 0.5 * (f3 + f);
        float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
        float2 w3 = 0.5 * (f3 - f2);
        float2 w2 = 1.0 - w0 - w1 - w3;

        float2 w12 = w1 + w2;
        float2 tc0 = (tc1 - 1.0) / texSize;
        float2 tc3 = (tc1 + 2.0) / texSize;
        float2 tc12 = (tc1 + w2 / w12) / texSize;

        float s = 0.0;
        s += tex.sample(linearSampler, float2(tc12.x, tc0.y)).r  * (w12.x * w0.y);
        s += tex.sample(linearSampler, float2(tc0.x,  tc12.y)).r * (w0.x  * w12.y);
        s += tex.sample(linearSampler, float2(tc12.x, tc12.y)).r * (w12.x * w12.y);
        s += tex.sample(linearSampler, float2(tc3.x,  tc12.y)).r * (w3.x  * w12.y);
        s += tex.sample(linearSampler, float2(tc12.x, tc3.y)).r  * (w12.x * w3.y);
        float wSum = w12.x * (w0.y + w12.y + w3.y) + (w0.x + w3.x) * w12.y;
        return s / wSum;
    }

    // Normalised (Y', Cb, Cr) at a position in output pixels, clamped to the frame. Chroma sits around 0.
    static float3 readYCC(float2 position, constant DitherParams &p,
                          texture2d<float> yTex, texture2d<float> cTex, float2 lumaSize, float2 chromaSize) {
        constexpr sampler chromaSampler(coord::normalized, filter::linear, address::clamp_to_edge);
        float2 outSize = (p.outputSize.x > 0.0 && p.outputSize.y > 0.0) ? p.outputSize : lumaSize;
        float2 q = clamp(position, float2(0.0), outSize - 0.5);
        float y;
        float2 uv;
        if (all(uint2(outSize) == uint2(lumaSize))) {
            y = yTex.read(uint2(q)).r * p.yScale + p.yOffset;
            uv = q / lumaSize + p.chromaOffset / chromaSize;
        } else {
            float2 normUV = q / outSize;
            y = saturate(sampleLumaCubic(yTex, normUV, lumaSize) * p.yScale + p.yOffset);
            uv = normUV + p.chromaOffset / chromaSize;
        }
        float2 c = cTex.sample(chromaSampler, uv).rg * p.cScale + p.cOffset;
        return float3(y, c);
    }

    fragment float4 dither_fragment(DitherVertex in [[stage_in]],
                                    constant DitherParams &p [[buffer(0)]],
                                    texture2d<float> yTex [[texture(0)]],
                                    texture2d<float> cTex [[texture(1)]],
                                    texture2d<float> matrix [[texture(2)]],
                                    texture2d<float> overlay [[texture(3)]]) {
        uint2 pos = uint2(in.position.xy);
        float2 lumaSize = float2(yTex.get_width(), yTex.get_height());
        float2 chromaSize = float2(cTex.get_width(), cTex.get_height());

        float3 ycc = readYCC(in.position.xy, p, yTex, cTex, lumaSize, chromaSize);

        // Deband: a component close enough to the average of four samples at a random offset (turned in
        // quarter turns) takes that average, each iteration reaching further with a tighter threshold.
        uint3 state = uint3(pos, p.frameIndex);
        float3 threshold = float3(p.debandThreshold.x, p.debandThreshold.y, p.debandThreshold.y);
        for (uint i = 1; i <= p.debandIterations; i++) {
            float2 d = prng(state).xy * float2(float(i) * p.debandRange, 2.0 * M_PI_F);
            d = d.x * float2(cos(d.y), sin(d.y));
            float3 avg = readYCC(in.position.xy + float2( d.x,  d.y), p, yTex, cTex, lumaSize, chromaSize)
                       + readYCC(in.position.xy + float2(-d.x,  d.y), p, yTex, cTex, lumaSize, chromaSize)
                       + readYCC(in.position.xy + float2(-d.x, -d.y), p, yTex, cTex, lumaSize, chromaSize)
                       + readYCC(in.position.xy + float2( d.x, -d.y), p, yTex, cTex, lumaSize, chromaSize);
            avg *= 0.25;
            ycc = select(avg, ycc, abs(ycc - avg) > threshold / float(i));
        }
        // Grain, scaled down near black and neutral chroma (both 0 here) so those stay clean.
        if (p.debandGrain.x > 0.0 || p.debandGrain.y > 0.0) {
            float3 grain = float3(p.debandGrain.x, p.debandGrain.y, p.debandGrain.y);
            ycc += min(abs(ycc), grain) * (prng(state) - 0.5);
        }

        float y = ycc.x;
        float2 c = ycc.yz;
        float kg = 1.0 - p.kr - p.kb;
        float r = y + 2.0 * (1.0 - p.kr) * c.y;
        float b = y + 2.0 * (1.0 - p.kb) * c.x;
        float g = (y - p.kr * r - p.kb * b) / kg;
        float3 rgb = saturate(float3(r, g, b));
        // Float error must not let the pattern lift true black off zero.
        rgb = select(rgb, float3(0.0), rgb < float3(1e-5));

        // The overlay over the picture: out = src + dst * (1 - src.a). Linear: exact at 1:1 (pixel
        // centres land on texel centres), smooth when the overlay is scaled.
        if (p.overlayEnabled != 0 && all(in.position.xy >= p.overlayRect.xy) && all(in.position.xy < p.overlayRect.zw)) {
            constexpr sampler overlaySampler(coord::normalized, filter::linear, address::clamp_to_edge);
            float2 uv = (in.position.xy - p.overlayRect.xy) / (p.overlayRect.zw - p.overlayRect.xy) * p.overlayUVScale;
            float4 o = overlay.sample(overlaySampler, uv);
            rgb = saturate(o.rgb + rgb * (1.0 - o.a));
        }

        float bias = p.biasCentre;
        uint n = p.matrixSize;
        if (n > 0) {
            uint2 m = pos % n;
            if (p.phase >= 4) { m.x = n - 1 - m.x; }
            switch (p.phase & 3) {
                case 1: m = uint2(n - 1 - m.y, m.x); break;
                case 2: m = uint2(n - 1 - m.x, n - 1 - m.y); break;
                case 3: m = uint2(m.y, n - 1 - m.x); break;
                default: break;
            }
            bias += matrix.read(m).r;
        }
        rgb = floor(rgb * p.steps + bias) / p.steps;
        return float4(rgb, 1.0);
    }

    struct TomoriMergeParams {
        float2 srcSize;
        uint outHeight;
        uint outRowStrideHalfs;
        uint pad4kLeft;
        uint pad4kTop;
        uint d2sShift;
        uint _pad;
    };

    static float3 readTomoriDelta(uint2 pos2x, constant TomoriMergeParams &tm, device const half *buf) {
        uint2 p4k = pos2x + uint2(tm.pad4kLeft, tm.pad4kTop);
        uint shift = tm.d2sShift;
        uint mask = (1u << shift) - 1u;
        uint subCount = 1u << (shift * 2u);
        uint sx = p4k.x >> shift;
        uint sy = p4k.y >> shift;
        uint sub = ((p4k.y & mask) << shift) | (p4k.x & mask);
        uint planeStride = tm.outHeight * tm.outRowStrideHalfs;
        uint idx = sy * tm.outRowStrideHalfs + sx;
        return float3(
            float(buf[sub * planeStride + idx]),
            float(buf[(subCount + sub) * planeStride + idx]),
            float(buf[(2u * subCount + sub) * planeStride + idx])
        );
    }

    // Fused single 4K pass for Tomori: 4x Depth-to-Space delta + hardware bilinear 2x base_rgb
    // (exact PyTorch align_corners=False match via fragment pixel-center in.position.xy / outSize)
    // + PRNG debandGrain + 4K ASS overlay + fruit/ordered dither -> 8/10-bit RGB.
    fragment float4 tomori_dither_fragment(DitherVertex in [[stage_in]],
                                           constant DitherParams &p [[buffer(0)]],
                                           constant TomoriMergeParams &tm [[buffer(1)]],
                                           device const half *tomoriOut [[buffer(2)]],
                                           texture2d<float> yTex [[texture(0)]],
                                           texture2d<float> cTex [[texture(1)]],
                                           texture2d<float> matrix [[texture(2)]],
                                           texture2d<float> overlay [[texture(3)]]) {
        constexpr sampler linearSampler(coord::normalized, filter::linear, address::clamp_to_edge);
        uint2 pos = uint2(in.position.xy);
        float2 lumaSize = float2(yTex.get_width(), yTex.get_height());
        float2 chromaSize = float2(cTex.get_width(), cTex.get_height());
        float2 outSize = (p.outputSize.x > 0.0 && p.outputSize.y > 0.0) ? p.outputSize : (tm.srcSize * 2.0);
        float2 normUV = clamp(in.position.xy, float2(0.0), outSize - 0.5) / outSize;

        // Hardware bilinear Y'CbCr -> base_rgb (mathematically identical to bilinear 2x RGB for affine matrix).
        float y = yTex.sample(linearSampler, normUV).r * p.yScale + p.yOffset;
        float2 c = cTex.sample(linearSampler, normUV + p.chromaOffset / chromaSize).rg * p.cScale + p.cOffset;
        float kg = 1.0 - p.kr - p.kb;
        float br = y + 2.0 * (1.0 - p.kr) * c.y;
        float bb = y + 2.0 * (1.0 - p.kb) * c.x;
        float bg = (y - p.kr * br - p.kb * bb) / kg;
        float3 baseRGB = saturate(float3(br, bg, bb));

        // 4x Depth-to-Space residual delta (exact 1-tap at 2x, 4-tap bilinear when scaled to non-2x window).
        float2 size2x = tm.srcSize * 2.0;
        float3 delta;
        if (all(uint2(outSize) == uint2(size2x))) {
            delta = readTomoriDelta(min(pos, uint2(size2x) - 1u), tm, tomoriOut);
        } else {
            float2 p2 = normUV * size2x - 0.5;
            float2 p2f = floor(p2);
            float2 f = p2 - p2f;
            int2 maxIdx = int2(size2x) - 1;
            uint2 c00 = uint2(clamp(int2(p2f),              int2(0), maxIdx));
            uint2 c10 = uint2(clamp(int2(p2f) + int2(1, 0), int2(0), maxIdx));
            uint2 c01 = uint2(clamp(int2(p2f) + int2(0, 1), int2(0), maxIdx));
            uint2 c11 = uint2(clamp(int2(p2f) + int2(1, 1), int2(0), maxIdx));
            float3 d0 = mix(readTomoriDelta(c00, tm, tomoriOut), readTomoriDelta(c10, tm, tomoriOut), f.x);
            float3 d1 = mix(readTomoriDelta(c01, tm, tomoriOut), readTomoriDelta(c11, tm, tomoriOut), f.x);
            delta = mix(d0, d1, f.y);
        }

        float3 rgb = saturate(baseRGB + delta);

        // PRNG deband grain applied at 4K after ANE so ANE never sees random per-frame noise.
        if (p.debandGrain.x > 0.0) {
            uint3 state = uint3(pos, p.frameIndex);
            float gAmt = p.debandGrain.x;
            rgb = saturate(rgb + min(rgb, float3(gAmt)) * (prng(state) - 0.5));
        }
        rgb = select(rgb, float3(0.0), rgb < float3(1e-5));

        if (p.overlayEnabled != 0 && all(in.position.xy >= p.overlayRect.xy) && all(in.position.xy < p.overlayRect.zw)) {
            float2 oUV = (in.position.xy - p.overlayRect.xy) / (p.overlayRect.zw - p.overlayRect.xy) * p.overlayUVScale;
            float4 o = overlay.sample(linearSampler, oUV);
            rgb = saturate(o.rgb + rgb * (1.0 - o.a));
        }

        float bias = p.biasCentre;
        uint n = p.matrixSize;
        if (n > 0) {
            uint2 m = pos % n;
            if (p.phase >= 4) { m.x = n - 1 - m.x; }
            switch (p.phase & 3) {
                case 1: m = uint2(n - 1 - m.y, m.x); break;
                case 2: m = uint2(n - 1 - m.x, n - 1 - m.y); break;
                case 3: m = uint2(m.y, n - 1 - m.x); break;
                default: break;
            }
            bias += matrix.read(m).r;
        }
        rgb = floor(rgb * p.steps + bias) / p.steps;
        return float4(rgb, 1.0);
    }
    """
}
