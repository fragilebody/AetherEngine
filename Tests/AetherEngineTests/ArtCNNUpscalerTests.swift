import CoreML
import CoreVideo
import Foundation
import Metal
import Testing
@testable import AetherEngine

@Suite("ArtCNN upscaler")
struct ArtCNNUpscalerTests {

    @Test(arguments: VideoUpscaleOptions.Variant.allCases.filter { !$0.isTomori })
    func loadsBundledWeightsForEveryVariant(_ variant: VideoUpscaleOptions.Variant) throws {
        let weights = try ArtCNNModelBuilder.loadWeights(for: variant)
        #expect(weights.filters == variant.filters)
        #expect(weights.layers.count == 7)
        let f = variant.filters
        #expect(weights.layers[0].weights.count == f * 1 * 9 * 2)
        #expect(weights.layers[0].bias.count == f * 2)
        for i in 1...5 {
            #expect(weights.layers[i].weights.count == f * f * 9 * 2)
            #expect(weights.layers[i].bias.count == f * 2)
        }
        #expect(weights.layers[6].weights.count == 4 * f * 9 * 2)
        #expect(weights.layers[6].bias.count == 4 * 2)
    }

    @Test func stepDownMappingMatchesSiblingVariants() {
        #expect(VideoUpscaleOptions.Variant.c4f32.stepDownVariant == .c4f16)
        #expect(VideoUpscaleOptions.Variant.c4f32DS.stepDownVariant == .c4f16DS)
        #expect(VideoUpscaleOptions.Variant.c4f32DN.stepDownVariant == .c4f16DN)
        #expect(VideoUpscaleOptions.Variant.c4f16.stepDownVariant == nil)
        #expect(VideoUpscaleOptions.Variant.c4f16DS.stepDownVariant == nil)
        #expect(VideoUpscaleOptions.Variant.c4f16DN.stepDownVariant == nil)
    }

    @Test func shouldUpscalePolicy() {
        #expect(ArtCNNUpscaler.shouldUpscale(sourceWidth: 1920, sourceHeight: 1080, outputWidth: 3840, outputHeight: 2160))
        #expect(ArtCNNUpscaler.shouldUpscale(sourceWidth: 1280, sourceHeight: 720, outputWidth: 2560, outputHeight: 1440))
        #expect(!ArtCNNUpscaler.shouldUpscale(sourceWidth: 3840, sourceHeight: 2160, outputWidth: 6016, outputHeight: 3384))
        #expect(!ArtCNNUpscaler.shouldUpscale(sourceWidth: 1920, sourceHeight: 1080, outputWidth: 1920, outputHeight: 1080))
        #expect(!ArtCNNUpscaler.shouldUpscale(sourceWidth: 1920, sourceHeight: 1080, outputWidth: 1280, outputHeight: 720))
    }

    @Test func compilesAndCachesModelForNonAlignedDimensions() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("ArtCNNTest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let url1 = try ArtCNNModelBuilder.compiledModelURL(variant: .c4f16, width: 116, height: 96, cacheDirectory: tmp)
        #expect(FileManager.default.fileExists(atPath: url1.path))
        let url2 = try ArtCNNModelBuilder.compiledModelURL(variant: .c4f16, width: 116, height: 96, cacheDirectory: tmp)
        #expect(url1 == url2)
    }

    @Test func uniformGrayP010HasNoBorderDarkeningAndStripsCleanAperture() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        // Non-multiple-of-32 width (100 + 16 = 116) also exercises CVPixelBuffer row stride alignment with MLMultiArray.
        let srcW = 100, srcH = 80
        let input = try makeUniformP010(width: srcW, height: srcH, yCode10: 512, cbCode10: 512, crCode10: 512)
        // Attach a source-sized clean aperture to verify scaled output strips it.
        let cleanAp: [String: Any] = [
            kCVImageBufferCleanApertureWidthKey as String: srcW,
            kCVImageBufferCleanApertureHeightKey as String: srcH,
            kCVImageBufferCleanApertureHorizontalOffsetKey as String: 0,
            kCVImageBufferCleanApertureVerticalOffsetKey as String: 0,
        ]
        CVBufferSetAttachment(input, kCVImageBufferCleanApertureKey, cleanAp as CFDictionary, .shouldPropagate)

        let ditherer = try #require(VideoDitherer(
            options: VideoDitherOptions(algorithm: .none, depth: .bits(8)),
            deband: nil,
            upscale: VideoUpscaleOptions(variant: .c4f16),
            device: nil,
            synchronousMatrix: true,
            synchronousUpscaler: true
        ))

        let output = try #require(ditherer.dither(input, outputSize: (srcW * 2, srcH * 2)))
        #expect(ditherer.lastUpscaleActive)
        #expect(CVPixelBufferGetWidth(output) == srcW * 2)
        #expect(CVPixelBufferGetHeight(output) == srcH * 2)
        #expect(CVBufferCopyAttachment(output, kCVImageBufferCleanApertureKey, nil) == nil)

        // Check uniform gray: y = (512 - 64) / 876 ~= 0.5114 -> ~130 in 8-bit.
        // Corner, edge, and center pixels must all agree closely (zero border darkening!).
        CVPixelBufferLockBaseAddress(output, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(output, .readOnly) }
        let base = try #require(CVPixelBufferGetBaseAddress(output)).assumingMemoryBound(to: UInt8.self)
        let stride = CVPixelBufferGetBytesPerRow(output)
        func lumaBGRA(_ x: Int, _ y: Int) -> Int {
            let p = base + y * stride + x * 4
            return Int(p[1]) // neutral gray: B == G == R
        }
        let center = lumaBGRA(srcW, srcH)
        let topLeft = lumaBGRA(0, 0)
        let topRight = lumaBGRA(srcW * 2 - 1, 0)
        let bottomLeft = lumaBGRA(0, srcH * 2 - 1)
        let bottomRight = lumaBGRA(srcW * 2 - 1, srcH * 2 - 1)
        #expect(abs(center - 130) <= 3)
        #expect(abs(topLeft - center) <= 2)
        #expect(abs(topRight - center) <= 2)
        #expect(abs(bottomLeft - center) <= 2)
        #expect(abs(bottomRight - center) <= 2)

        // Second call on the exact same CVPixelBuffer must hit the IOSurfaceID recompose cache (0 ANE time).
        let cached = try #require(ditherer.dither(input, outputSize: (srcW * 2, srcH * 2)))
        #expect(CVPixelBufferGetWidth(cached) == srcW * 2)
        #expect(ditherer.lastUpscaleActive)
        #expect(ditherer.lastANESeconds == 0)
    }

    /// Numerical parity: runs a structured diagonal edge + gradient luma image through ArtCNNUpscaler (ANE + Metal)
    /// and compares every pixel of the 2x output against an independent CPU FP32 reference convolution of the exact
    /// ArtCNN_C4F16 weights (verifying weight layout, skip connection, ReLU placement, and DCR subpixel ordering).
    @Test func structuredImageMatchesReferenceConvolutionParity() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return }
        let W = 32, H = 24
        var srcLuma = [Float](repeating: 0, count: W * H)
        for y in 0..<H {
            for x in 0..<W {
                let v = 0.15 + 0.5 * Float(x) / Float(W) + ((x + y) > 26 ? Float(0.3) : 0)
                srcLuma[y * W + x] = min(max(v, 0), 1)
            }
        }

        // Upload as r32Float luma texture (yScale = 1, yOffset = 0).
        let srcDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: W, height: H, mipmapped: false)
        srcDesc.usage = [.shaderRead]
        let srcTex = try #require(device.makeTexture(descriptor: srcDesc))
        srcLuma.withUnsafeBytes { raw in
            srcTex.replace(region: MTLRegionMake2D(0, 0, W, H), mipmapLevel: 0,
                           withBytes: raw.baseAddress!, bytesPerRow: W * 4)
        }

        let upscaler = try #require(ArtCNNUpscaler(
            options: VideoUpscaleOptions(variant: .c4f16),
            device: device, queue: queue, synchronousBuild: true
        ))
        let out = try #require(upscaler.upscale(luma: srcTex, surfaceID: nil, width: W, height: H, yScale: 1, yOffset: 0))
        #expect(out.width == W * 2 && out.height == H * 2)

        // Blit private r16Float output to shared buffer to inspect every pixel.
        let readDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: W * 2, height: H * 2, mipmapped: false)
        readDesc.storageMode = .shared
        let readTex = try #require(device.makeTexture(descriptor: readDesc))
        let cb = try #require(queue.makeCommandBuffer())
        let blit = try #require(cb.makeBlitCommandEncoder())
        blit.copy(from: out.texture, to: readTex)
        blit.endEncoding()
        cb.commit(); cb.waitUntilCompleted()

        var got16 = [Float16](repeating: 0, count: W * 2 * H * 2)
        got16.withUnsafeMutableBytes { raw in
            readTex.getBytes(raw.baseAddress!, bytesPerRow: W * 2 * 2,
                             from: MTLRegionMake2D(0, 0, W * 2, H * 2), mipmapLevel: 0)
        }
        let got = got16.map { Float($0) }

        // Independent CPU FP32 reference forward pass over the exact same weights & edge-replicated input.
        let weights = try ArtCNNModelBuilder.loadWeights(for: .c4f16)
        let pad = ArtCNNUpscaler.edgePad
        let pW = W + pad * 2, pH = H + pad * 2
        var xPad = [Float](repeating: 0, count: pW * pH)
        for y in 0..<pH {
            let sy = min(max(y - pad, 0), H - 1)
            for x in 0..<pW {
                let sx = min(max(x - pad, 0), W - 1)
                xPad[y * pW + x] = srcLuma[sy * W + sx]
            }
        }
        func floats(_ data: Data) -> [Float] {
            data.withUnsafeBytes { raw in
                raw.bindMemory(to: Float16.self).map { Float($0) }
            }
        }
        func conv(_ input: [Float], ci: Int, co: Int, layer: Int, relu: Bool) -> [Float] {
            let w = floats(weights.layers[layer].weights)
            let b = floats(weights.layers[layer].bias)
            var out = [Float](repeating: 0, count: co * pH * pW)
            for o in 0..<co {
                let bVal = b[o]
                for y in 0..<pH {
                    for x in 0..<pW {
                        var sum = bVal
                        for i in 0..<ci {
                            let wBase = (o * ci + i) * 9
                            let iBase = i * pH * pW
                            for ky in -1...1 {
                                let iy = y + ky
                                guard iy >= 0 && iy < pH else { continue }
                                for kx in -1...1 {
                                    let ix = x + kx
                                    guard ix >= 0 && ix < pW else { continue }
                                    sum += w[wBase + (ky + 1) * 3 + (kx + 1)] * input[iBase + iy * pW + ix]
                                }
                            }
                        }
                        out[(o * pH + y) * pW + x] = relu ? max(sum, 0) : sum
                    }
                }
            }
            return out
        }
        let f = weights.filters
        let c0 = conv(xPad, ci: 1, co: f, layer: 0, relu: false)
        var cur = c0
        for i in 1...4 { cur = conv(cur, ci: f, co: f, layer: i, relu: true) }
        let c5 = conv(cur, ci: f, co: f, layer: 5, relu: false)
        let skip = zip(c5, c0).map(+)
        let c6 = conv(skip, ci: f, co: 4, layer: 6, relu: false)

        var maxDiff: Float = 0
        var sumSq: Double = 0
        for y in 0..<(H * 2) {
            for x in 0..<(W * 2) {
                let sub = (y & 1) * 2 + (x & 1)
                let sx = (x >> 1) + pad
                let sy = (y >> 1) + pad
                let ref = min(max(c6[(sub * pH + sy) * pW + sx], 0), 1)
                let diff = abs(got[y * (W * 2) + x] - ref)
                maxDiff = max(maxDiff, diff)
                sumSq += Double(diff * diff)
            }
        }
        let rmse = (sumSq / Double(W * 2 * H * 2)).squareRoot()
        let psnr = rmse > 0 ? 20 * log10(1.0 / rmse) : 100
        #expect(maxDiff < 0.01, "max pixel diff \(maxDiff) exceeded FP16 tolerance")
        #expect(psnr > 50, "PSNR \(psnr) dB below 50 dB parity threshold")
    }

    @Test func nonTwoXOutputSizeResamplesCleanlyAndC4F32Runs() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let input = try makeUniformP010(width: 128, height: 72, yCode10: 512, cbCode10: 512, crCode10: 512)
        let ditherer = try #require(VideoDitherer(
            options: VideoDitherOptions(algorithm: .ordered, depth: .bits(10)),
            deband: nil,
            upscale: VideoUpscaleOptions(variant: .c4f32),
            device: nil,
            synchronousMatrix: true,
            synchronousUpscaler: true
        ))
        // 128x72 -> ArtCNN 2x (256x144) -> Catmull-Rom resample to 320x180
        let output = try #require(ditherer.dither(input, outputSize: (320, 180)))
        #expect(ditherer.lastUpscaleActive)
        #expect(CVPixelBufferGetWidth(output) == 320)
        #expect(CVPixelBufferGetHeight(output) == 180)
        #expect(CVPixelBufferGetPixelFormatType(output) == kCVPixelFormatType_ARGB2101010LEPacked)
    }

    @Test func hdrFrameIsUntouched() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let input = try makeUniformP010(width: 128, height: 72, yCode10: 512, cbCode10: 512, crCode10: 512)
        CVBufferSetAttachment(input, kCVImageBufferTransferFunctionKey,
                              kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, .shouldPropagate)
        let ditherer = try #require(VideoDitherer(
            options: VideoDitherOptions(algorithm: .none, depth: .bits(10)),
            deband: nil,
            upscale: VideoUpscaleOptions(variant: .c4f16),
            device: nil,
            synchronousMatrix: true,
            synchronousUpscaler: true
        ))
        #expect(ditherer.dither(input, outputSize: (256, 144)) == nil)
    }

    @Test func budgetWatchdogStepsDownThenBypasses() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return }
        let upscaler = try #require(ArtCNNUpscaler(options: VideoUpscaleOptions(variant: .c4f32DS),
                                                   device: device, queue: queue, synchronousBuild: false))
        let interval60fps = 1.0 / 60.0
        for _ in 0..<ArtCNNUpscaler.budgetWindow {
            upscaler.recordFrameDurationForTesting(0.025, frameInterval: interval60fps, width: 1920, height: 1080)
        }
        #expect(upscaler.status == .steppedDown(from: .c4f32DS, to: .c4f16DS))

        for _ in 0..<ArtCNNUpscaler.budgetWindow {
            upscaler.recordFrameDurationForTesting(0.025, frameInterval: interval60fps, width: 1920, height: 1080)
        }
        if case .bypassed = upscaler.status {
            // Expected.
        } else {
            Issue.record("Expected bypassed status after F16 overrun, got \(upscaler.status)")
        }
    }

    private func makeUniformP010(width: Int, height: Int, yCode10: UInt16, cbCode10: UInt16, crCode10: UInt16) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height,
            kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, attrs as CFDictionary, &pb
        )
        #expect(status == kCVReturnSuccess)
        let buffer = try #require(pb)
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

        let yBase = try #require(CVPixelBufferGetBaseAddressOfPlane(buffer, 0)).assumingMemoryBound(to: UInt16.self)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0) / 2
        let yVal = yCode10 << 6
        for row in 0..<height {
            for col in 0..<width { yBase[row * yStride + col] = yVal }
        }

        let cBase = try #require(CVPixelBufferGetBaseAddressOfPlane(buffer, 1)).assumingMemoryBound(to: UInt16.self)
        let cStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1) / 2
        let cbVal = cbCode10 << 6, crVal = crCode10 << 6
        for row in 0..<(height / 2) {
            for col in 0..<(width / 2) {
                cBase[row * cStride + col * 2] = cbVal
                cBase[row * cStride + col * 2 + 1] = crVal
            }
        }
        CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
        return buffer
    }
}
