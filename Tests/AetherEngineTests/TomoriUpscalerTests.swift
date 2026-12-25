import CoreML
import CoreVideo
import Foundation
import Metal
import Testing
@testable import AetherEngine

@Suite("Tomori upscaler")
struct TomoriUpscalerTests {

    private static var qualityWeightsURL: URL? {
        for env in ["AETHER_TOMORI_QUALITY_WEIGHTS", "AETHER_TOMORI_WEIGHTS"] {
            if let path = ProcessInfo.processInfo.environment[env],
               FileManager.default.fileExists(atPath: path) {
                return URL(fileURLWithPath: path)
            }
        }
        return nil
    }

    private static var fastWeightsURL: URL? {
        guard let path = ProcessInfo.processInfo.environment["AETHER_TOMORI_FAST_WEIGHTS"],
              FileManager.default.fileExists(atPath: path) else { return nil }
        return URL(fileURLWithPath: path)
    }

    private static func matchingVariant(for weightsURL: URL) -> VideoUpscaleOptions.Variant? {
        [.tomoriQuality, .tomoriFast, .tomoriUltra].first {
            TomoriModelBuilder.isBundled($0, weightsURL: weightsURL)
        }
    }

    @Test func loadsTomoriWeights() throws {
        var checked = 0
        for (urlOpt, expectedVariant) in [(Self.qualityWeightsURL, VideoUpscaleOptions.Variant?.none),
                                          (Self.fastWeightsURL, .some(.tomoriFast))] {
            guard let weightsURL = urlOpt else { continue }
            let variant = try #require(expectedVariant ?? Self.matchingVariant(for: weightsURL))
            #expect(TomoriModelBuilder.isBundled(variant, weightsURL: weightsURL))
            let (c1, c2, c3) = try #require(variant.tomoriChannels)
            let w = try TomoriModelBuilder.loadWeights(for: variant, weightsURL: weightsURL)
            #expect((w.c1, w.c2, w.c3) == (c1, c2, c3))
            #expect(w.version == 1 || w.version == 2)
            #expect(w.layers.count == (w.version == 2 ? 17 : 15))
            #expect(w.layers[0].cin == 12 && w.layers[0].cout == c1 && w.layers[0].kernelSize == 3 && !w.layers[0].isDeconv)
            #expect(w.layers[9].cin == c3 && w.layers[9].cout == c2 && w.layers[9].kernelSize == 2 && w.layers[9].isDeconv)
            #expect(w.layers[11].cin == c2 && w.layers[11].cout == c1 && w.layers[11].kernelSize == 2 && w.layers[11].isDeconv)
            if w.version == 2 {
                #expect(w.c0 > 0)
                #expect(w.layers[14].cin == c1 && w.layers[14].cout == w.c0 && w.layers[14].kernelSize == 2 && w.layers[14].isDeconv)
                #expect(w.layers[15].cin == w.c0 && w.layers[15].cout == w.c0 && w.layers[15].kernelSize == 3 && !w.layers[15].isDeconv)
                #expect(w.layers[16].cin == w.c0 && w.layers[16].cout == 12 && w.layers[16].kernelSize == 3 && !w.layers[16].isDeconv)
            } else {
                #expect(w.layers[14].cin == c1 && w.layers[14].cout == 48 && w.layers[14].kernelSize == 3 && !w.layers[14].isDeconv)
            }
            checked += 1
        }
        _ = checked
    }

    @Test func padLayoutEnforcesStride8PhaseAnd64ByteAlignment() {
        let hd = TomoriUpscaler.PadLayout.forSource(width: 1920, height: 1080)
        #expect(hd.s2dWidth == 992)
        #expect(hd.s2dHeight == 548)
        #expect(hd.padLeft == 32 && hd.padRight == 32)
        #expect(hd.padTop == 8 && hd.padBottom == 8)

        for (w, h) in [(1920, 1080), (1920, 804), (1440, 1080), (1280, 720), (100, 80), (64, 64)] {
            let l = TomoriUpscaler.PadLayout.forSource(width: w, height: h)
            #expect(l.padLeft >= 8 && l.padRight >= 8 && l.padTop >= 8 && l.padBottom >= 8)
            #expect(l.padLeft % 8 == 0 && l.padTop % 8 == 0)
            #expect(l.s2dWidth % 32 == 0)
            #expect(l.s2dHeight % 4 == 0)
            #expect(l.srcWidth + l.padLeft + l.padRight == l.s2dWidth * 2)
            #expect(l.srcHeight + l.padTop + l.padBottom == l.s2dHeight * 2)
        }
    }

    @Test func compilesAndCachesCoreMLModel() throws {
        guard let weightsURL = Self.qualityWeightsURL,
              let variant = Self.matchingVariant(for: weightsURL) else { return }
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("TomoriTest-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let layout = TomoriUpscaler.PadLayout.forSource(width: 64, height: 64)
        let url1 = try TomoriModelBuilder.compiledModelURL(
            variant: variant, weightsURL: weightsURL, width: layout.s2dWidth, height: layout.s2dHeight, cacheDirectory: tmp
        )
        #expect(FileManager.default.fileExists(atPath: url1.path))
        let url2 = try TomoriModelBuilder.compiledModelURL(
            variant: variant, weightsURL: weightsURL, width: layout.s2dWidth, height: layout.s2dHeight, cacheDirectory: tmp
        )
        #expect(url1 == url2)
    }

    @Test func endToEndTenBitUpscaleExact2xAndScaledRetinaTarget() throws {
        guard let weightsURL = Self.qualityWeightsURL,
              let variant = Self.matchingVariant(for: weightsURL),
              MTLCreateSystemDefaultDevice() != nil else { return }
        let srcW = 100, srcH = 80
        let input = try makeUniformP010(width: srcW, height: srcH, yCode10: 512, cbCode10: 512, crCode10: 512)
        let cleanAp: [String: Any] = [
            kCVImageBufferCleanApertureWidthKey as String: srcW,
            kCVImageBufferCleanApertureHeightKey as String: srcH,
            kCVImageBufferCleanApertureHorizontalOffsetKey as String: 0,
            kCVImageBufferCleanApertureVerticalOffsetKey as String: 0,
        ]
        CVBufferSetAttachment(input, kCVImageBufferCleanApertureKey, cleanAp as CFDictionary, .shouldPropagate)

        let ditherer = try #require(VideoDitherer(
            options: VideoDitherOptions(algorithm: .none, depth: .bits(10)),
            deband: nil,
            upscale: VideoUpscaleOptions(variant: variant, weightsURL: weightsURL, fallbackWeightsURL: Self.fastWeightsURL),
            device: nil,
            synchronousMatrix: true,
            synchronousUpscaler: true
        ))

        // 1. Exact 2x target (200x160)
        let out2x = try #require(ditherer.dither(input, outputSize: (srcW * 2, srcH * 2)))
        #expect(ditherer.lastUpscaleActive)
        #expect(CVPixelBufferGetWidth(out2x) == srcW * 2)
        #expect(CVPixelBufferGetHeight(out2x) == srcH * 2)
        #expect(CVBufferCopyAttachment(out2x, kCVImageBufferCleanApertureKey, nil) == nil)

        // Uniform mid-gray should remain neutral gray with no edge darkening or colour cast.
        let center = readRGB10(out2x, x: srcW, y: srcH)
        let corner = readRGB10(out2x, x: 0, y: 0)
        #expect(abs(center.r - center.g) < 0.02 && abs(center.r - center.b) < 0.02)
        #expect(abs(center.r - corner.r) < 0.03)
        #expect(center.r > 0.40 && center.r < 0.60)

        // 2. Cache hit on same IOSurface (e.g. 60fps ASS redraw) skips ANE completely.
        let cached = try #require(ditherer.dither(input, outputSize: (srcW * 2, srcH * 2)))
        #expect(ditherer.lastUpscaleActive)
        #expect(ditherer.lastANESeconds == 0)
        let cachedCenter = readRGB10(cached, x: srcW, y: srcH)
        #expect(abs(cachedCenter.r - center.r) < 0.002)

        // 3. Arbitrary non-2x Retina target (160x128) exercises 4-tap delta bilinear resample without cropping.
        let outScaled = try #require(ditherer.dither(input, outputSize: (160, 128)))
        #expect(ditherer.lastUpscaleActive)
        #expect(CVPixelBufferGetWidth(outScaled) == 160)
        #expect(CVPixelBufferGetHeight(outScaled) == 128)
        let scaledCorner = readRGB10(outScaled, x: 159, y: 127)
        #expect(abs(scaledCorner.r - center.r) < 0.03)
    }

    @Test func endToEndWithDebandSplit() throws {
        let candidateURL = Self.fastWeightsURL ?? Self.qualityWeightsURL
        guard let weightsURL = candidateURL,
              let variant = Self.matchingVariant(for: weightsURL),
              MTLCreateSystemDefaultDevice() != nil else { return }
        let input = try makeUniformP010(width: 96, height: 64, yCode10: 420, cbCode10: 512, crCode10: 512)
        let ditherer = try #require(VideoDitherer(
            options: VideoDitherOptions(algorithm: .fruit, depth: .bits(10)),
            deband: VideoDebandOptions(),
            upscale: VideoUpscaleOptions(variant: variant, weightsURL: weightsURL),
            device: nil,
            synchronousMatrix: true,
            synchronousUpscaler: true
        ))
        let out = try #require(ditherer.dither(input, outputSize: (192, 128)))
        #expect(ditherer.lastUpscaleActive)
        let px = readRGB10(out, x: 96, y: 64)
        #expect(px.r > 0.30 && px.r < 0.55)
    }

    @Test func watchdogStepsDownToArtCNNFastWhenOverBudget() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return }
        // 1. Without fallbackWeightsURL, Tomori Quality steps straight down to ArtCNN c4f16.
        let noFallback = try #require(TomoriUpscaler(
            options: VideoUpscaleOptions(variant: .tomoriQuality),
            device: device, queue: queue, synchronousBuild: true
        ))
        for _ in 0..<TomoriUpscaler.budgetWindow {
            noFallback.recordFrameDuration(0.032, frameInterval: 1.0 / 60.0, width: 1920, height: 1080)
        }
        #expect(noFallback.status == .steppedDown(from: .tomoriQuality, to: .c4f16))
        #expect(noFallback.fallbackArtCNNVariant == .c4f16)

        // 2. With external fallbackWeightsURL pointing to Tomori Fast, Quality steps down to Tomori Fast first,
        //    and then to ArtCNN c4f16 if Tomori Fast also overruns.
        if let qualityURL = Self.qualityWeightsURL,
           let fastURL = Self.fastWeightsURL,
           TomoriModelBuilder.isBundled(.tomoriQuality, weightsURL: qualityURL),
           TomoriModelBuilder.isBundled(.tomoriFast, weightsURL: fastURL) {
            let cascaded = try #require(TomoriUpscaler(
                options: VideoUpscaleOptions(variant: .tomoriQuality, weightsURL: qualityURL, fallbackWeightsURL: fastURL),
                device: device, queue: queue, synchronousBuild: true
            ))
            for _ in 0..<TomoriUpscaler.budgetWindow {
                cascaded.recordFrameDuration(0.039, frameInterval: 1.0 / 24.0, width: 96, height: 64)
            }
            #expect(cascaded.status == .steppedDown(from: .tomoriQuality, to: .tomoriFast))
            #expect(cascaded.fallbackArtCNNVariant == nil)

            for _ in 0..<TomoriUpscaler.budgetWindow {
                cascaded.recordFrameDuration(0.032, frameInterval: 1.0 / 60.0, width: 96, height: 64)
            }
            #expect(cascaded.status == .steppedDown(from: .tomoriQuality, to: .c4f16))
            #expect(cascaded.fallbackArtCNNVariant == .c4f16)
        }
    }

    @Test func pixelParityMatchesPyTorchFP16Reference() throws {
        guard let weightsURL = Self.qualityWeightsURL,
              let variant = Self.matchingVariant(for: weightsURL),
              let refPath = ProcessInfo.processInfo.environment["AETHER_TOMORI_PARITY_REF"],
              FileManager.default.fileExists(atPath: refPath),
              MTLCreateSystemDefaultDevice() != nil else { return }
        let refURL = URL(fileURLWithPath: refPath)

        let raw = try Data(contentsOf: refURL)
        let w = 64, h = 64
        let inCount = 3 * h * w
        let outCount = 3 * (h * 2) * (w * 2)
        #expect(raw.count == (inCount + outCount) * MemoryLayout<Float>.stride)

        let floats: [Float] = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let inRGB = Array(floats[0..<inCount])
        let refRGB = Array(floats[inCount..<(inCount + outCount)])

        // Encode exact 4:4:4 10-bit BT.709 Full-Range Y'CbCr so chroma subsampling doesn't mask parity.
        let pb = try make444FullRangeP010(width: w, height: h, planarRGB: inRGB)
        let ditherer = try #require(VideoDitherer(
            options: VideoDitherOptions(algorithm: .none, depth: .bits(10)),
            deband: nil,
            upscale: VideoUpscaleOptions(variant: variant, weightsURL: weightsURL),
            device: nil,
            synchronousMatrix: true,
            synchronousUpscaler: true
        ))
        let outPB = try #require(ditherer.dither(pb, outputSize: (w * 2, h * 2)))
        #expect(ditherer.lastUpscaleActive)

        CVPixelBufferLockBaseAddress(outPB, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(outPB, .readOnly) }
        let ptr = CVPixelBufferGetBaseAddress(outPB)!.assumingMemoryBound(to: UInt32.self)
        let stride = CVPixelBufferGetBytesPerRow(outPB) / 4

        let outW = w * 2, outH = h * 2
        var sumSq = 0.0
        var sumSqCenter = 0.0
        var countCenter = 0
        var maxDiff = 0.0
        var maxPos = (0, 0, 0.0, 0.0)
        var count = 0
        for y in 2..<(outH - 2) {
            for x in 2..<(outW - 2) {
                let word = ptr[y * stride + x]
                let b = Double(word & 0x3FF) / 1023.0
                let g = Double((word >> 10) & 0x3FF) / 1023.0
                let r = Double((word >> 20) & 0x3FF) / 1023.0
                let rRef = Double(refRGB[0 * outH * outW + y * outW + x])
                let gRef = Double(refRGB[1 * outH * outW + y * outW + x])
                let bRef = Double(refRGB[2 * outH * outW + y * outW + x])
                for (val, ref) in [(r, rRef), (g, gRef), (b, bRef)] {
                    let d = abs(val - ref)
                    sumSq += d * d
                    if d > maxDiff { maxDiff = d; maxPos = (x, y, val, ref) }
                    count += 1
                    if x >= 24 && x < outW - 24 && y >= 24 && y < outH - 24 {
                        sumSqCenter += d * d
                        countCenter += 1
                    }
                }
            }
        }
        let mse = sumSq / Double(count)
        let psnr = mse < 1e-12 ? 99.0 : 10.0 * log10(1.0 / mse)
        let mseC = sumSqCenter / Double(countCenter)
        let psnrC = mseC < 1e-12 ? 99.0 : 10.0 * log10(1.0 / mseC)
        // 10-bit RGB quantization + 10-bit Y'CbCr roundtrip + FP16 ANE vs CPU PyTorch -> expect PSNR > 52 dB!
        #expect(psnr > 50.0, "CoreML ANE vs PyTorch FP16 parity PSNR=\(psnr) dB, centerPSNR=\(psnrC) dB, maxDiff=\(maxDiff) at (\(maxPos.0),\(maxPos.1)) got=\(maxPos.2) ref=\(maxPos.3)")
        #expect(maxDiff < 0.02, "maxDiff=\(maxDiff) (psnr=\(psnr) dB)")
    }

    // MARK: - Helpers

    private func make444FullRangeP010(width: Int, height: Int, planarRGB: [Float]) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height, kCVPixelFormatType_444YpCbCr10BiPlanarFullRange, attrs as CFDictionary, &pb
        )
        let buffer = try #require(status == kCVReturnSuccess ? pb : nil)
        CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let yPtr = CVPixelBufferGetBaseAddressOfPlane(buffer, 0)!.assumingMemoryBound(to: UInt16.self)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0) / 2
        let cPtr = CVPixelBufferGetBaseAddressOfPlane(buffer, 1)!.assumingMemoryBound(to: UInt16.self)
        let cStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1) / 2
        let kr: Float = 0.2126, kg: Float = 0.7152, kb: Float = 0.0722
        let plane = width * height
        for y in 0..<height {
            for x in 0..<width {
                let idx = y * width + x
                let r = planarRGB[idx]
                let g = planarRGB[plane + idx]
                let b = planarRGB[2 * plane + idx]
                let yv = kr * r + kg * g + kb * b
                let cb = (b - yv) / (2.0 * (1.0 - kb))
                let cr = (r - yv) / (2.0 * (1.0 - kr))
                let yCode = UInt16(min(1023, max(0, Int((yv * 1023.0).rounded()))))
                let cbCode = UInt16(min(1023, max(0, Int((cb * 1023.0 + 512.0).rounded()))))
                let crCode = UInt16(min(1023, max(0, Int((cr * 1023.0 + 512.0).rounded()))))
                yPtr[y * yStride + x] = yCode << 6
                cPtr[y * cStride + x * 2] = cbCode << 6
                cPtr[y * cStride + x * 2 + 1] = crCode << 6
            }
        }
        return buffer
    }

    private func makeUniformP010(width: Int, height: Int, yCode10: UInt16, cbCode10: UInt16, crCode10: UInt16) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, attrs as CFDictionary, &pb
        )
        let buffer = try #require(status == kCVReturnSuccess ? pb : nil)
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let yPtr = CVPixelBufferGetBaseAddressOfPlane(buffer, 0)!.assumingMemoryBound(to: UInt16.self)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0) / 2
        let yVal = yCode10 << 6
        for y in 0..<height {
            for x in 0..<width { yPtr[y * yStride + x] = yVal }
        }
        let cPtr = CVPixelBufferGetBaseAddressOfPlane(buffer, 1)!.assumingMemoryBound(to: UInt16.self)
        let cStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1) / 2
        let cbVal = cbCode10 << 6
        let crVal = crCode10 << 6
        for y in 0..<(height / 2) {
            for x in 0..<(width / 2) {
                cPtr[y * cStride + x * 2] = cbVal
                cPtr[y * cStride + x * 2 + 1] = crVal
            }
        }
        return buffer
    }

    private func readRGB10(_ buffer: CVPixelBuffer, x: Int, y: Int) -> (r: Float, g: Float, b: Float) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let ptr = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt32.self)
        let stride = CVPixelBufferGetBytesPerRow(buffer) / 4
        let word = ptr[y * stride + x]
        let b = Float(word & 0x3FF) / 1023.0
        let g = Float((word >> 10) & 0x3FF) / 1023.0
        let r = Float((word >> 20) & 0x3FF) / 1023.0
        return (r, g, b)
    }
}
