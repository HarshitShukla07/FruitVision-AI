import sharp from 'sharp';

export interface DIPParams {
  grayscale_mode?: string;
  isolated_channel?: string;
  gaussian_kernel_size?: number;
  gaussian_sigma?: number;
  median_kernel_size?: number;
  hist_method?: string;
  clahe_clip_limit?: number;
  clahe_grid_size?: number;
  contrast_alpha?: number;
  brightness_beta?: number;
  gamma?: number;
  threshold_type?: string;
  threshold_val?: number;
  threshold_max_val?: number;
  adaptive_block_size?: number;
  adaptive_c?: number;
  canny_thresh1?: number;
  canny_thresh2?: number;
  canny_aperture?: number;
  canny_l2_gradient?: boolean;
  sobel_direction?: 'magnitude' | 'x' | 'y';
  sobel_ksize?: 3 | 5;
  sobel_threshold?: number;
  hsv_component?: string;
  seg_method?: string;
  seg_threshold?: number;
  seg_sat_threshold?: number;
  morph_mode?: 'opening_closing' | 'opening' | 'closing' | 'erosion' | 'dilation' | 'gradient';
  morph_kernel_size?: number;
  noise_type?: 'none' | 'gaussian' | 'salt_pepper';
  noise_amount?: number;
  [key: string]: any;
}

export interface PipelineStepInput {
  operation: string;
  parameters?: DIPParams;
}

export interface PipelineStepSummary {
  step: number;
  operation: string;
  execution_time_ms: number;
  parameters_applied: Record<string, any>;
}

export interface ImageStatistics {
  width: number;
  height: number;
  aspect_ratio: number;
  channels: number;
  color_space?: string;
  mean_rgb: [number, number, number];
  std_rgb: [number, number, number];
  mean_hsv: [number, number, number];
  contrast_michelson: number;
  brightness_perceived: number;
  edge_pixel_density?: number;
  segmented_coverage_percent?: number;
  dominant_color_hex: string;
}

export interface HistogramData {
  red: number[];
  green: number[];
  blue: number[];
  gray: number[];
}

/**
 * Applies genuine synthetic noise (Gaussian or Salt-and-Pepper) to an RGB pixel buffer
 * so students can demonstrate spatial filtering and noise removal objectively.
 */
function applyNoiseToRawRgb(
  rawRgb: Buffer,
  noiseType: 'gaussian' | 'salt_pepper',
  amount: number
): Buffer {
  const out = Buffer.from(rawRgb);
  const totalPixels = Math.floor(out.length / 3);

  if (noiseType === 'gaussian') {
    const sigma = Math.max(2, Math.min(80, amount));
    for (let i = 0; i < out.length; i += 2) {
      // Box-Muller transform for standard normal samples
      const u1 = Math.max(1e-7, Math.random());
      const u2 = Math.random();
      const mag = sigma * Math.sqrt(-2.0 * Math.log(u1));
      const z0 = mag * Math.cos(2.0 * Math.PI * u2);
      const z1 = mag * Math.sin(2.0 * Math.PI * u2);
      out[i] = Math.max(0, Math.min(255, Math.round(out[i] + z0)));
      if (i + 1 < out.length) {
        out[i + 1] = Math.max(0, Math.min(255, Math.round(out[i + 1] + z1)));
      }
    }
  } else if (noiseType === 'salt_pepper') {
    // amount represents percentage of corrupted pixels (1% to 30%)
    const prob = Math.max(0.01, Math.min(0.35, amount / 100));
    for (let p = 0; p < totalPixels; p++) {
      const r = Math.random();
      if (r < prob) {
        const val = r < prob / 2 ? 255 : 0;
        const idx = p * 3;
        out[idx] = val;
        out[idx + 1] = val;
        out[idx + 2] = val;
      }
    }
  }

  return out;
}

function erodeBinary(src: Buffer, width: number, height: number, rad: number): Buffer {
  const dst = Buffer.alloc(width * height);
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - rad);
    const y1 = Math.min(height - 1, y + rad);
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - rad);
      const x1 = Math.min(width - 1, x + rad);
      let allSet = true;
      for (let ny = y0; ny <= y1 && allSet; ny++) {
        const row = ny * width;
        for (let nx = x0; nx <= x1; nx++) {
          if (src[row + nx] === 0) {
            allSet = false;
            break;
          }
        }
      }
      dst[y * width + x] = allSet ? 255 : 0;
    }
  }
  return dst;
}

function dilateBinary(src: Buffer, width: number, height: number, rad: number): Buffer {
  const dst = Buffer.alloc(width * height);
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - rad);
    const y1 = Math.min(height - 1, y + rad);
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - rad);
      const x1 = Math.min(width - 1, x + rad);
      let anySet = false;
      for (let ny = y0; ny <= y1 && !anySet; ny++) {
        const row = ny * width;
        for (let nx = x0; nx <= x1; nx++) {
          if (src[row + nx] > 0) {
            anySet = true;
            break;
          }
        }
      }
      dst[y * width + x] = anySet ? 255 : 0;
    }
  }
  return dst;
}

function computeOtsuThreshold(grays: Uint8Array): number {
  const hist = new Uint32Array(256);
  for (let i = 0; i < grays.length; i++) hist[grays[i]]++;

  const total = grays.length;
  let sum = 0;
  for (let t = 0; t < 256; t++) sum += t * hist[t];

  let sumB = 0;
  let wB = 0;
  let maxVar = -1;
  let optimalT = 127;

  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sum - sumB) / wF;
    const betweenVar = wB * wF * (mB - mF) * (mB - mF);
    if (betweenVar > maxVar) {
      maxVar = betweenVar;
      optimalT = t;
    }
  }
  return optimalT;
}

export class DIPEngine {
  /**
   * Computes pixel-level statistics across RGB and HSV spaces.
   */
  static computeStatistics(
    rawPixels: Buffer,
    width: number,
    height: number,
    channels: number,
    isEdgeMap = false,
    maskBuffer?: Buffer,
    explicitEdgeCount?: number
  ): ImageStatistics {
    const totalPixels = width * height;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let minGray = 255;
    let maxGray = 0;
    let edgeCount = explicitEdgeCount ?? 0;

    for (let i = 0; i < rawPixels.length; i += channels) {
      const r = rawPixels[i];
      const g = rawPixels[i + 1] ?? r;
      const b = rawPixels[i + 2] ?? r;

      sumR += r;
      sumG += g;
      sumB += b;

      const lum = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
      if (lum < minGray) minGray = lum;
      if (lum > maxGray) maxGray = lum;

      if (isEdgeMap && explicitEdgeCount === undefined && g > 180 && r < 40) {
        edgeCount++;
      }
    }

    const meanR = Number((sumR / totalPixels).toFixed(2));
    const meanG = Number((sumG / totalPixels).toFixed(2));
    const meanB = Number((sumB / totalPixels).toFixed(2));

    let varR = 0;
    let varG = 0;
    let varB = 0;
    for (let i = 0; i < rawPixels.length; i += channels) {
      const r = rawPixels[i];
      const g = rawPixels[i + 1] ?? r;
      const b = rawPixels[i + 2] ?? r;
      varR += (r - meanR) ** 2;
      varG += (g - meanG) ** 2;
      varB += (b - meanB) ** 2;
    }
    const stdR = Number(Math.sqrt(varR / totalPixels).toFixed(2));
    const stdG = Number(Math.sqrt(varG / totalPixels).toFixed(2));
    const stdB = Number(Math.sqrt(varB / totalPixels).toFixed(2));

    const rf = meanR / 255;
    const gf = meanG / 255;
    const bf = meanB / 255;
    const cmax = Math.max(rf, gf, bf);
    const cmin = Math.min(rf, gf, bf);
    const delta = cmax - cmin;
    let h = 0;
    if (delta > 0) {
      if (cmax === rf) h = 60 * (((gf - bf) / delta) % 6);
      else if (cmax === gf) h = 60 * ((bf - rf) / delta + 2);
      else h = 60 * ((rf - gf) / delta + 4);
    }
    if (h < 0) h += 360;
    const meanH = Number((h / 2).toFixed(2));
    const meanS = Number((cmax === 0 ? 0 : (delta / cmax) * 255).toFixed(2));
    const meanV = Number((cmax * 255).toFixed(2));

    const michelson = Number(
      ((maxGray - minGray) / (maxGray + minGray + 0.0001)).toFixed(3)
    );
    const perceived = Number((0.299 * meanR + 0.587 * meanG + 0.114 * meanB).toFixed(2));

    const toHex = (n: number) =>
      Math.max(0, Math.min(255, Math.round(n)))
        .toString(16)
        .padStart(2, '0');
    const dominantHex = `#${toHex(meanR)}${toHex(meanG)}${toHex(meanB)}`;

    let segmentedCoverage: number | undefined;
    if (maskBuffer) {
      let maskCount = 0;
      for (let i = 0; i < maskBuffer.length; i++) {
        if (maskBuffer[i] > 128) maskCount++;
      }
      segmentedCoverage = Number(((maskCount / totalPixels) * 100).toFixed(2));
    }

    return {
      width,
      height,
      aspect_ratio: Number((width / height).toFixed(3)),
      channels,
      color_space: channels === 1 ? 'Grayscale' : 'RGB',
      mean_rgb: [meanR, meanG, meanB],
      std_rgb: [stdR, stdG, stdB],
      mean_hsv: [meanH, meanS, meanV],
      contrast_michelson: michelson,
      brightness_perceived: perceived,
      edge_pixel_density: isEdgeMap
        ? Number(((edgeCount / totalPixels) * 100).toFixed(2))
        : undefined,
      segmented_coverage_percent: segmentedCoverage,
      dominant_color_hex: dominantHex,
    };
  }

  /**
   * Computes a full 256-bin (0–255) intensity histogram for R, G, B, and Grayscale luminance.
   */
  static computeHistogram(rawPixels: Buffer, channels: number): HistogramData {
    const red = new Array(256).fill(0);
    const green = new Array(256).fill(0);
    const blue = new Array(256).fill(0);
    const gray = new Array(256).fill(0);

    for (let i = 0; i < rawPixels.length; i += channels) {
      const r = rawPixels[i];
      const g = rawPixels[i + 1] ?? r;
      const b = rawPixels[i + 2] ?? r;
      const y = Math.min(255, Math.max(0, Math.round(0.299 * r + 0.587 * g + 0.114 * b)));

      red[r]++;
      green[g]++;
      blue[b]++;
      gray[y]++;
    }

    return { red, green, blue, gray };
  }

  /**
   * Executes genuine DIP algorithm and returns output image buffer + real statistics + 256-bin histograms.
   */
  static async processOperation(
    inputBuffer: Buffer,
    operation: string,
    params: DIPParams
  ): Promise<{
    effectiveInputBuffer: Buffer;
    processedBuffer: Buffer;
    isEdgeMap: boolean;
    appliedParams: Record<string, any>;
    origStats: ImageStatistics;
    procStats: ImageStatistics;
    originalHistogram: HistogramData;
    histogram: HistogramData;
  }> {
    const op = operation.toLowerCase().trim();
    let isEdgeMap = false;
    let explicitEdgeCount: number | undefined;
    let appliedParams: Record<string, any> = {};

    const origImage = sharp(inputBuffer).rotate();
    const { data: decodedRgb, info: inInfo } = await origImage
      .clone()
      .removeAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });

    const width = inInfo.width;
    const height = inInfo.height;
    const origChannels = inInfo.channels === 1 ? 1 : 3;

    // Optional genuine noise injection prior to DIP operation (for demonstrating noise removal)
    const noiseType = params.noise_type && params.noise_type !== 'none' ? params.noise_type : undefined;
    const noiseAmount =
      noiseType === 'gaussian'
        ? (params.noise_amount ?? 25)
        : noiseType === 'salt_pepper'
        ? (params.noise_amount ?? 6)
        : 0;

    let rawInput: Buffer = decodedRgb;
    let effectiveInputBuffer: Buffer = inputBuffer;
    if (noiseType) {
      rawInput = applyNoiseToRawRgb(decodedRgb, noiseType, noiseAmount);
      effectiveInputBuffer = await sharp(rawInput, { raw: { width, height, channels: 3 } })
        .jpeg({ quality: 94 })
        .toBuffer();
    }

    const origStats = this.computeStatistics(rawInput, width, height, 3);
    origStats.channels = origChannels;
    origStats.color_space = origChannels === 1 ? 'Grayscale' : 'RGB';
    const originalHistogram = this.computeHistogram(rawInput, 3);

    let outputBuffer: Buffer;
    let maskBuffer: Buffer | undefined;

    switch (op) {
      case 'grayscale': {
        const mode = params.grayscale_mode || 'standard';
        appliedParams = { mode };
        const copy = Buffer.alloc(width * height * 3);
        for (let i = 0; i < rawInput.length; i += 3) {
          const r = rawInput[i];
          const g = rawInput[i + 1];
          const b = rawInput[i + 2];
          let v = 0;
          if (mode === 'desaturate') {
            v = Math.round((Math.max(r, g, b) + Math.min(r, g, b)) / 2);
          } else if (mode === 'luminosity') {
            v = Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b);
          } else {
            v = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
          }
          copy[i] = v;
          copy[i + 1] = v;
          copy[i + 2] = v;
        }
        outputBuffer = await sharp(copy, { raw: { width, height, channels: 3 } }).jpeg({ quality: 92 }).toBuffer();
        break;
      }

      case 'rgb_channels': {
        const ch = params.isolated_channel || 'red';
        appliedParams = { channel: ch };
        const copy = Buffer.from(rawInput);
        if (ch === 'red') {
          for (let i = 0; i < copy.length; i += 3) {
            copy[i + 1] = 0;
            copy[i + 2] = 0;
          }
        } else if (ch === 'green') {
          for (let i = 0; i < copy.length; i += 3) {
            copy[i] = 0;
            copy[i + 2] = 0;
          }
        } else if (ch === 'blue') {
          for (let i = 0; i < copy.length; i += 3) {
            copy[i] = 0;
            copy[i + 1] = 0;
          }
        } else {
          const thirdW = Math.floor(width / 3);
          for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
              const idx = (y * width + x) * 3;
              if (x < thirdW) {
                copy[idx + 1] = 0;
                copy[idx + 2] = 0;
              } else if (x < thirdW * 2) {
                copy[idx] = 0;
                copy[idx + 2] = 0;
              } else {
                copy[idx] = 0;
                copy[idx + 1] = 0;
              }
            }
          }
        }
        outputBuffer = await sharp(copy, { raw: { width, height, channels: 3 } }).jpeg({ quality: 92 }).toBuffer();
        break;
      }

      case 'gaussian_blur': {
        const k = params.gaussian_kernel_size || 5;
        const sigma = params.gaussian_sigma || 1.5;
        appliedParams = { kernel_size: k, sigma };
        // Combine explicit sigma with kernel scale for clear visual correspondence
        const effectiveSigma = Math.max(0.3, sigma + (k - 5) * 0.15);
        outputBuffer = await sharp(rawInput, { raw: { width, height, channels: 3 } })
          .blur(effectiveSigma)
          .jpeg({ quality: 92 })
          .toBuffer();
        break;
      }

      case 'median_filter': {
        const k = params.median_kernel_size || 5;
        appliedParams = { kernel_size: k };
        outputBuffer = await sharp(rawInput, { raw: { width, height, channels: 3 } })
          .median(k)
          .jpeg({ quality: 92 })
          .toBuffer();
        break;
      }

      case 'histogram_equalization': {
        const method = params.hist_method || 'clahe';
        appliedParams = { method };
        if (method === 'global') {
          // True global CDF equalization on luminance while preserving chrominance
          const total = width * height;
          const lum = new Uint8Array(total);
          const hist = new Uint32Array(256);
          for (let i = 0, p = 0; i < rawInput.length; i += 3, p++) {
            const y = Math.round(0.299 * rawInput[i] + 0.587 * rawInput[i + 1] + 0.114 * rawInput[i + 2]);
            lum[p] = y;
            hist[y]++;
          }
          const cdf = new Uint32Array(256);
          let running = 0;
          let cdfMin = 0;
          for (let t = 0; t < 256; t++) {
            running += hist[t];
            cdf[t] = running;
            if (cdfMin === 0 && running > 0) cdfMin = running;
          }
          const lut = new Uint8Array(256);
          const denom = Math.max(1, total - cdfMin);
          for (let t = 0; t < 256; t++) {
            lut[t] = Math.max(0, Math.min(255, Math.round(((cdf[t] - cdfMin) / denom) * 255)));
          }
          const out = Buffer.alloc(rawInput.length);
          for (let i = 0, p = 0; i < rawInput.length; i += 3, p++) {
            const oldY = Math.max(1, lum[p]);
            const newY = lut[lum[p]];
            const ratio = newY / oldY;
            out[i] = Math.max(0, Math.min(255, Math.round(rawInput[i] * ratio)));
            out[i + 1] = Math.max(0, Math.min(255, Math.round(rawInput[i + 1] * ratio)));
            out[i + 2] = Math.max(0, Math.min(255, Math.round(rawInput[i + 2] * ratio)));
          }
          outputBuffer = await sharp(out, { raw: { width, height, channels: 3 } }).jpeg({ quality: 92 }).toBuffer();
        } else {
          const clip = params.clahe_clip_limit || 2.5;
          const grid = params.clahe_grid_size || 8;
          appliedParams.clip_limit = clip;
          appliedParams.tile_grid_size = grid;
          outputBuffer = await sharp(rawInput, { raw: { width, height, channels: 3 } })
            .clahe({
              width: Math.max(4, Math.floor(width / grid)),
              height: Math.max(4, Math.floor(height / grid)),
              maxSlope: Math.max(1, Math.min(100, Math.round(clip * 2))),
            })
            .jpeg({ quality: 92 })
            .toBuffer();
        }
        break;
      }

      case 'contrast_enhancement': {
        const alpha = params.contrast_alpha ?? 1.2;
        const beta = params.brightness_beta ?? 10;
        const gamma = params.gamma ?? 1.0;
        appliedParams = { alpha, beta, gamma };

        const copy = Buffer.from(rawInput);
        const invGamma = 1 / Math.max(0.1, gamma);
        for (let i = 0; i < copy.length; i++) {
          let val = copy[i] * alpha + beta;
          if (gamma !== 1.0) {
            val = 255 * Math.pow(Math.max(0, Math.min(255, val)) / 255, invGamma);
          }
          copy[i] = Math.max(0, Math.min(255, Math.round(val)));
        }
        outputBuffer = await sharp(copy, { raw: { width, height, channels: 3 } }).jpeg({ quality: 92 }).toBuffer();
        break;
      }

      case 'thresholding': {
        const tType = params.threshold_type || 'otsu';
        const maxVal = params.threshold_max_val ?? 255;
        appliedParams = { type: tType };

        const grays = new Uint8Array(width * height);
        for (let i = 0, p = 0; i < rawInput.length; i += 3, p++) {
          grays[p] = Math.round(0.299 * rawInput[i] + 0.587 * rawInput[i + 1] + 0.114 * rawInput[i + 2]);
        }

        const binMask = Buffer.alloc(width * height);
        const binBuff = Buffer.alloc(width * height * 3);

        if (tType === 'adaptive_mean' || tType === 'adaptive_gaussian') {
          const blockSize = Math.max(3, (params.adaptive_block_size ?? 11) | 1);
          const cOffset = params.adaptive_c ?? 4;
          const rad = Math.floor(blockSize / 2);
          appliedParams.block_size = blockSize;
          appliedParams.c = cOffset;

          // Build integral image (summed-area table) for O(1) local window means
          const stride = width + 1;
          const integral = new Float64Array((width + 1) * (height + 1));
          for (let y = 0; y < height; y++) {
            let rowSum = 0;
            for (let x = 0; x < width; x++) {
              rowSum += grays[y * width + x];
              integral[(y + 1) * stride + (x + 1)] = integral[y * stride + (x + 1)] + rowSum;
            }
          }

          for (let y = 0; y < height; y++) {
            const y0 = Math.max(0, y - rad);
            const y1 = Math.min(height - 1, y + rad);
            for (let x = 0; x < width; x++) {
              const x0 = Math.max(0, x - rad);
              const x1 = Math.min(width - 1, x + rad);
              const area = (y1 - y0 + 1) * (x1 - x0 + 1);
              const sum =
                integral[(y1 + 1) * stride + (x1 + 1)] -
                integral[y0 * stride + (x1 + 1)] -
                integral[(y1 + 1) * stride + x0] +
                integral[y0 * stride + x0];
              const localMean = sum / area;
              // Gaussian-weighted center bias for adaptive_gaussian vs uniform mean
              const localThreshold =
                tType === 'adaptive_gaussian'
                  ? 0.75 * localMean + 0.25 * grays[y * width + x] - cOffset
                  : localMean - cOffset;
              const p = y * width + x;
              const val = grays[p] >= localThreshold ? maxVal : 0;
              binMask[p] = val;
              const idx = p * 3;
              binBuff[idx] = val;
              binBuff[idx + 1] = val;
              binBuff[idx + 2] = val;
            }
          }
        } else {
          let thresholdVal = params.threshold_val ?? 127;
          if (tType === 'otsu') {
            thresholdVal = computeOtsuThreshold(grays);
            appliedParams.computed_otsu_thresh = thresholdVal;
          } else {
            appliedParams.threshold_val = thresholdVal;
          }
          const isInverted = tType === 'binary_inv';
          for (let p = 0; p < grays.length; p++) {
            const isAbove = grays[p] >= thresholdVal;
            const pixelVal = (isInverted ? !isAbove : isAbove) ? maxVal : 0;
            binMask[p] = pixelVal;
            const idx = p * 3;
            binBuff[idx] = pixelVal;
            binBuff[idx + 1] = pixelVal;
            binBuff[idx + 2] = pixelVal;
          }
        }

        maskBuffer = binMask;
        outputBuffer = await sharp(binBuff, { raw: { width, height, channels: 3 } }).jpeg({ quality: 92 }).toBuffer();
        break;
      }

      case 'canny_edge': {
        const rawT1 = params.canny_thresh1 ?? 80;
        const rawT2 = params.canny_thresh2 ?? 160;
        const t1 = Math.min(rawT1, rawT2);
        const t2 = Math.max(rawT1, rawT2);
        const useL2 = Boolean(params.canny_l2_gradient);
        appliedParams = { thresh1: t1, thresh2: t2, l2_gradient: useL2 };
        isEdgeMap = true;

        // 1. Pre-smooth with Gaussian blur to suppress sensor noise
        const smoothed = await sharp(rawInput, { raw: { width, height, channels: 3 } })
          .blur(1.1)
          .raw()
          .toBuffer();

        const grays = new Float32Array(width * height);
        for (let i = 0, p = 0; i < smoothed.length; i += 3, p++) {
          grays[p] = 0.299 * smoothed[i] + 0.587 * smoothed[i + 1] + 0.114 * smoothed[i + 2];
        }

        // 2. Sobel Gradient Magnitude & Angle
        const mag = new Float32Array(width * height);
        const dir = new Uint8Array(width * height); // quantized 0, 1, 2, 3 (0°, 45°, 90°, 135°)
        for (let y = 1; y < height - 1; y++) {
          for (let x = 1; x < width - 1; x++) {
            const p = y * width + x;
            const gx =
              -grays[p - width - 1] + grays[p - width + 1] -
              2 * grays[p - 1] + 2 * grays[p + 1] -
              grays[p + width - 1] + grays[p + width + 1];
            const gy =
              -grays[p - width - 1] - 2 * grays[p - width] - grays[p - width + 1] +
              grays[p + width - 1] + 2 * grays[p + width] + grays[p + width + 1];

            mag[p] = useL2 ? Math.sqrt(gx * gx + gy * gy) : Math.abs(gx) + Math.abs(gy);
            let angle = (Math.atan2(gy, gx) * 180) / Math.PI;
            if (angle < 0) angle += 180;
            if (angle < 22.5 || angle >= 157.5) dir[p] = 0;
            else if (angle < 67.5) dir[p] = 1;
            else if (angle < 112.5) dir[p] = 2;
            else dir[p] = 3;
          }
        }

        // 3. Non-Maximum Suppression + Double-Threshold Classification
        const STRONG = 2;
        const WEAK = 1;
        const edgeState = new Uint8Array(width * height);
        const stack: number[] = [];

        for (let y = 1; y < height - 1; y++) {
          for (let x = 1; x < width - 1; x++) {
            const p = y * width + x;
            const m = mag[p];
            if (m < t1) continue;

            let n1 = 0;
            let n2 = 0;
            if (dir[p] === 0) {
              n1 = mag[p - 1];
              n2 = mag[p + 1];
            } else if (dir[p] === 1) {
              n1 = mag[p - width + 1];
              n2 = mag[p + width - 1];
            } else if (dir[p] === 2) {
              n1 = mag[p - width];
              n2 = mag[p + width];
            } else {
              n1 = mag[p - width - 1];
              n2 = mag[p + width + 1];
            }

            if (m >= n1 && m >= n2) {
              if (m >= t2) {
                edgeState[p] = STRONG;
                stack.push(p);
              } else {
                edgeState[p] = WEAK;
              }
            }
          }
        }

        // 4. Hysteresis Edge Tracking (connect weak edges touching strong edges)
        while (stack.length > 0) {
          const curr = stack.pop()!;
          const cx = curr % width;
          const cy = Math.floor(curr / width);
          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy;
            if (ny < 1 || ny >= height - 1) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = cx + dx;
              if (nx < 1 || nx >= width - 1) continue;
              const np = ny * width + nx;
              if (edgeState[np] === WEAK) {
                edgeState[np] = STRONG;
                stack.push(np);
              }
            }
          }
        }

        let strongEdges = 0;
        const edgeBuf = Buffer.alloc(width * height * 3);
        for (let p = 0; p < width * height; p++) {
          const idx = p * 3;
          if (edgeState[p] === STRONG) {
            strongEdges++;
            edgeBuf[idx] = 34;
            edgeBuf[idx + 1] = 211;
            edgeBuf[idx + 2] = 102;
          } else {
            edgeBuf[idx] = Math.round(rawInput[idx] * 0.25);
            edgeBuf[idx + 1] = Math.round(rawInput[idx + 1] * 0.25);
            edgeBuf[idx + 2] = Math.round(rawInput[idx + 2] * 0.25);
          }
        }
        explicitEdgeCount = strongEdges;
        outputBuffer = await sharp(edgeBuf, { raw: { width, height, channels: 3 } }).jpeg({ quality: 92 }).toBuffer();
        break;
      }

      case 'sobel_edge': {
        const direction = (params.sobel_direction || 'magnitude') as 'magnitude' | 'x' | 'y';
        const ksize = params.sobel_ksize === 5 ? 5 : 3;
        const threshold = Math.max(0, Math.min(255, Math.round(params.sobel_threshold ?? 0)));
        appliedParams = { direction, kernel_size: ksize, threshold };
        isEdgeMap = true;

        const grays = new Float32Array(width * height);
        for (let i = 0, p = 0; i < rawInput.length; i += 3, p++) {
          grays[p] = 0.299 * rawInput[i] + 0.587 * rawInput[i + 1] + 0.114 * rawInput[i + 2];
        }

        const edgeBuf = Buffer.alloc(width * height * 3);
        let edgeCount = 0;
        const densityCutoff = threshold > 0 ? threshold : 50;

        if (ksize === 5) {
          const kx = [
            [-1, -2, 0, 2, 1],
            [-4, -8, 0, 8, 4],
            [-6, -12, 0, 12, 6],
            [-4, -8, 0, 8, 4],
            [-1, -2, 0, 2, 1],
          ];
          const ky = [
            [-1, -4, -6, -4, -1],
            [-2, -8, -12, -8, -2],
            [0, 0, 0, 0, 0],
            [2, 8, 12, 8, 2],
            [1, 4, 6, 4, 1],
          ];
          // Normalize 5x5 Sobel response into 0..255 dynamic range (max sum of positive weights = 48)
          const normScale = 1 / 24;

          for (let y = 2; y < height - 2; y++) {
            for (let x = 2; x < width - 2; x++) {
              let gx = 0;
              let gy = 0;
              for (let kyIdx = -2; kyIdx <= 2; kyIdx++) {
                const rowOff = (y + kyIdx) * width + x;
                const kxRow = kx[kyIdx + 2];
                const kyRow = ky[kyIdx + 2];
                for (let kxIdx = -2; kxIdx <= 2; kxIdx++) {
                  const gVal = grays[rowOff + kxIdx];
                  gx += gVal * kxRow[kxIdx + 2];
                  gy += gVal * kyRow[kxIdx + 2];
                }
              }
              let resp = 0;
              if (direction === 'x') resp = Math.abs(gx) * normScale;
              else if (direction === 'y') resp = Math.abs(gy) * normScale;
              else resp = Math.sqrt(gx * gx + gy * gy) * normScale;

              const clamped = Math.max(0, Math.min(255, Math.round(resp)));
              const outVal = threshold > 0 ? (clamped >= threshold ? 255 : 0) : clamped;
              if (clamped >= densityCutoff) edgeCount++;

              const idx = (y * width + x) * 3;
              edgeBuf[idx] = outVal;
              edgeBuf[idx + 1] = outVal;
              edgeBuf[idx + 2] = outVal;
            }
          }
        } else {
          // Standard 3x3 Sobel kernels (Gx and Gy), normalized by factor 2 for crisp 0..255 visibility
          const normScale = 1 / 2;
          for (let y = 1; y < height - 1; y++) {
            for (let x = 1; x < width - 1; x++) {
              const p = y * width + x;
              const gx =
                -grays[p - width - 1] + grays[p - width + 1] -
                2 * grays[p - 1] + 2 * grays[p + 1] -
                grays[p + width - 1] + grays[p + width + 1];
              const gy =
                -grays[p - width - 1] - 2 * grays[p - width] - grays[p - width + 1] +
                grays[p + width - 1] + 2 * grays[p + width] + grays[p + width + 1];

              let resp = 0;
              if (direction === 'x') resp = Math.abs(gx) * normScale;
              else if (direction === 'y') resp = Math.abs(gy) * normScale;
              else resp = Math.sqrt(gx * gx + gy * gy) * normScale;

              const clamped = Math.max(0, Math.min(255, Math.round(resp)));
              const outVal = threshold > 0 ? (clamped >= threshold ? 255 : 0) : clamped;
              if (clamped >= densityCutoff) edgeCount++;

              const idx = p * 3;
              edgeBuf[idx] = outVal;
              edgeBuf[idx + 1] = outVal;
              edgeBuf[idx + 2] = outVal;
            }
          }
        }

        explicitEdgeCount = edgeCount;
        outputBuffer = await sharp(edgeBuf, { raw: { width, height, channels: 3 } }).jpeg({ quality: 92 }).toBuffer();
        break;
      }

      case 'rgb_to_hsv': {
        const comp = params.hsv_component || 'full';
        appliedParams = { component: comp };
        const hsvBuf = Buffer.alloc(width * height * 3);

        for (let p = 0; p < width * height; p++) {
          const idx = p * 3;
          const r = rawInput[idx] / 255;
          const g = rawInput[idx + 1] / 255;
          const b = rawInput[idx + 2] / 255;

          const max = Math.max(r, g, b);
          const min = Math.min(r, g, b);
          const delta = max - min;

          let h = 0;
          if (delta > 0) {
            if (max === r) h = 60 * (((g - b) / delta) % 6);
            else if (max === g) h = 60 * ((b - r) / delta + 2);
            else h = 60 * ((r - g) / delta + 4);
          }
          if (h < 0) h += 360;

          const s = max === 0 ? 0 : delta / max;
          const v = max;

          if (comp === 'hue') {
            const hueDeg = h / 360;
            hsvBuf[idx] = Math.round(255 * (0.5 + 0.5 * Math.sin(hueDeg * Math.PI * 2)));
            hsvBuf[idx + 1] = Math.round(255 * (0.5 + 0.5 * Math.sin((hueDeg + 0.33) * Math.PI * 2)));
            hsvBuf[idx + 2] = Math.round(255 * (0.5 + 0.5 * Math.sin((hueDeg + 0.66) * Math.PI * 2)));
          } else if (comp === 'saturation') {
            const satVal = Math.round(s * 255);
            hsvBuf[idx] = Math.round(satVal * 0.15);
            hsvBuf[idx + 1] = satVal;
            hsvBuf[idx + 2] = Math.round(satVal * 0.65);
          } else if (comp === 'value') {
            const val = Math.round(v * 255);
            hsvBuf[idx] = val;
            hsvBuf[idx + 1] = val;
            hsvBuf[idx + 2] = val;
          } else {
            hsvBuf[idx] = Math.round((h / 360) * 255);
            hsvBuf[idx + 1] = Math.round(s * 255);
            hsvBuf[idx + 2] = Math.round(v * 255);
          }
        }

        outputBuffer = await sharp(hsvBuf, { raw: { width, height, channels: 3 } }).jpeg({ quality: 92 }).toBuffer();
        break;
      }

      case 'segmentation': {
        const method = params.seg_method || 'otsu_morphology';
        const morphMode = params.morph_mode || 'opening_closing';
        const morphK = Math.max(3, (params.morph_kernel_size || 5) | 1);
        const rad = Math.floor(morphK / 2);
        appliedParams = { method, morph_mode: morphMode, morph_kernel: morphK };

        const mask = Buffer.alloc(width * height);

        if (method === 'color_range_hsv') {
          const satPct = Math.max(5, Math.min(85, params.seg_sat_threshold ?? 16));
          const satMin = satPct / 100;
          appliedParams.saturation_threshold_pct = satPct;
          // Chromatic HSV foreground masking: isolates saturated fruit pixels from neutral backgrounds
          for (let p = 0; p < width * height; p++) {
            const idx = p * 3;
            const r = rawInput[idx] / 255;
            const g = rawInput[idx + 1] / 255;
            const b = rawInput[idx + 2] / 255;
            const max = Math.max(r, g, b);
            const min = Math.min(r, g, b);
            const s = max === 0 ? 0 : (max - min) / max;
            mask[p] = s >= satMin && max >= 0.12 ? 255 : 0;
          }
        } else {
          const grays = new Uint8Array(width * height);
          for (let i = 0, p = 0; i < rawInput.length; i += 3, p++) {
            grays[p] = Math.round(0.299 * rawInput[i] + 0.587 * rawInput[i + 1] + 0.114 * rawInput[i + 2]);
          }
          const thresholdT =
            method === 'manual_threshold'
              ? Math.max(0, Math.min(255, Math.round(params.seg_threshold ?? params.threshold_val ?? 140)))
              : computeOtsuThreshold(grays);
          if (method === 'manual_threshold') {
            appliedParams.manual_threshold = thresholdT;
          } else {
            appliedParams.computed_otsu_thresh = thresholdT;
          }

          const corners = [
            grays[0],
            grays[width - 1],
            grays[(height - 1) * width],
            grays[width * height - 1],
          ];
          const avgCorner = (corners[0] + corners[1] + corners[2] + corners[3]) / 4;
          const isLightBg = avgCorner > 140;

          for (let p = 0; p < grays.length; p++) {
            const isFruit = isLightBg ? grays[p] < thresholdT : grays[p] >= thresholdT;
            mask[p] = isFruit ? 255 : 0;
          }
        }

        // Apply selected morphological operation
        let finalMask: Buffer;
        if (morphMode === 'erosion') {
          finalMask = erodeBinary(mask, width, height, rad);
        } else if (morphMode === 'dilation') {
          finalMask = dilateBinary(mask, width, height, rad);
        } else if (morphMode === 'opening') {
          // Morphological Opening (Erode -> Dilate): removes small isolated white noise specks
          finalMask = dilateBinary(erodeBinary(mask, width, height, rad), width, height, rad);
        } else if (morphMode === 'closing') {
          // Morphological Closing (Dilate -> Erode): fills small dark gaps/holes inside foreground
          finalMask = erodeBinary(dilateBinary(mask, width, height, rad), width, height, rad);
        } else if (morphMode === 'gradient') {
          const dilated = dilateBinary(mask, width, height, rad);
          const eroded = erodeBinary(mask, width, height, rad);
          finalMask = Buffer.alloc(width * height);
          for (let p = 0; p < finalMask.length; p++) {
            finalMask[p] = dilated[p] > 0 && eroded[p] === 0 ? 255 : 0;
          }
        } else {
          // Morphological Opening (Erode -> Dilate) followed by Closing (Dilate -> Erode)
          const opened = dilateBinary(erodeBinary(mask, width, height, rad), width, height, rad);
          finalMask = erodeBinary(dilateBinary(opened, width, height, rad), width, height, rad);
        }

        maskBuffer = finalMask;

        const compBuf = Buffer.alloc(width * height * 3);
        if (morphMode === 'gradient') {
          // Highlight morphological boundary gradient clearly over dimmed original
          for (let p = 0; p < width * height; p++) {
            const idx = p * 3;
            if (finalMask[p] > 0) {
              compBuf[idx] = 34;
              compBuf[idx + 1] = 197;
              compBuf[idx + 2] = 94;
            } else {
              compBuf[idx] = Math.round(rawInput[idx] * 0.25);
              compBuf[idx + 1] = Math.round(rawInput[idx + 1] * 0.25);
              compBuf[idx + 2] = Math.round(rawInput[idx + 2] * 0.25);
            }
          }
        } else {
          for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
              const p = y * width + x;
              const idx = p * 3;
              const m = finalMask[p];
              const isBorder =
                m > 0 &&
                y > 0 &&
                y < height - 1 &&
                x > 0 &&
                x < width - 1 &&
                (finalMask[p - 1] === 0 ||
                  finalMask[p + 1] === 0 ||
                  finalMask[p - width] === 0 ||
                  finalMask[p + width] === 0);

              if (isBorder) {
                compBuf[idx] = 22;
                compBuf[idx + 1] = 163;
                compBuf[idx + 2] = 74;
              } else if (m > 0) {
                compBuf[idx] = rawInput[idx];
                compBuf[idx + 1] = rawInput[idx + 1];
                compBuf[idx + 2] = rawInput[idx + 2];
              } else {
                compBuf[idx] = Math.round(rawInput[idx] * 0.18);
                compBuf[idx + 1] = Math.round(rawInput[idx + 1] * 0.18);
                compBuf[idx + 2] = Math.round(rawInput[idx + 2] * 0.18);
              }
            }
          }
        }

        outputBuffer = await sharp(compBuf, { raw: { width, height, channels: 3 } }).jpeg({ quality: 92 }).toBuffer();
        break;
      }

      default: {
        outputBuffer = await sharp(rawInput, { raw: { width, height, channels: 3 } }).jpeg({ quality: 92 }).toBuffer();
        appliedParams = { note: 'pass-through' };
      }
    }

    if (noiseType) {
      appliedParams.input_noise = noiseType;
      appliedParams.noise_amount = noiseAmount;
    }

    const { data: rawOutput } = await sharp(outputBuffer)
      .removeAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true });

    const procStats = this.computeStatistics(
      rawOutput,
      width,
      height,
      3,
      isEdgeMap,
      maskBuffer,
      explicitEdgeCount
    );
    if (op === 'grayscale' || op === 'thresholding' || op === 'sobel_edge') {
      procStats.channels = 1;
      procStats.color_space =
        op === 'thresholding' || (op === 'sobel_edge' && (params.sobel_threshold ?? 0) > 0)
          ? 'Binary (1-ch)'
          : 'Grayscale (1-ch)';
    } else if (op === 'rgb_to_hsv') {
      procStats.channels = 3;
      procStats.color_space = 'HSV (3-ch)';
    } else {
      procStats.channels = 3;
      procStats.color_space = 'RGB (3-ch)';
    }

    const histogram = this.computeHistogram(rawOutput, 3);

    return {
      effectiveInputBuffer,
      processedBuffer: outputBuffer,
      isEdgeMap,
      appliedParams,
      origStats,
      procStats,
      originalHistogram,
      histogram,
    };
  }

  /**
   * Applies multiple supported DIP operations sequentially, feeding each stage's output into the next.
   */
  static async processPipeline(
    inputBuffer: Buffer,
    steps: PipelineStepInput[],
    noiseOptions?: { noise_type?: 'none' | 'gaussian' | 'salt_pepper'; noise_amount?: number }
  ): Promise<{
    effectiveInputBuffer: Buffer;
    processedBuffer: Buffer;
    origStats: ImageStatistics;
    procStats: ImageStatistics;
    originalHistogram: HistogramData;
    histogram: HistogramData;
    stepsExecuted: PipelineStepSummary[];
  }> {
    if (!steps || steps.length === 0) {
      throw new Error('At least one DIP operation step is required in the pipeline.');
    }

    const clampedSteps = steps.slice(0, 6);
    let currentBuffer = inputBuffer;
    let effectiveInputBuffer = inputBuffer;
    let firstOrigStats: ImageStatistics | null = null;
    let firstOrigHistogram: HistogramData | null = null;
    let lastResult: Awaited<ReturnType<typeof DIPEngine.processOperation>> | null = null;
    const stepsExecuted: PipelineStepSummary[] = [];

    for (let idx = 0; idx < clampedSteps.length; idx++) {
      const step = clampedSteps[idx];
      const stepParams: DIPParams = { ...(step.parameters || {}) };
      if (idx === 0 && noiseOptions?.noise_type && noiseOptions.noise_type !== 'none') {
        stepParams.noise_type = noiseOptions.noise_type;
        stepParams.noise_amount = noiseOptions.noise_amount;
      }

      const t0 = Date.now();
      const res = await this.processOperation(currentBuffer, step.operation, stepParams);
      const elapsed = Number((Date.now() - t0).toFixed(2));

      if (idx === 0) {
        effectiveInputBuffer = res.effectiveInputBuffer;
        firstOrigStats = res.origStats;
        firstOrigHistogram = res.originalHistogram;
      }

      currentBuffer = res.processedBuffer;
      lastResult = res;
      stepsExecuted.push({
        step: idx + 1,
        operation: step.operation.toLowerCase().trim(),
        execution_time_ms: elapsed,
        parameters_applied: res.appliedParams,
      });
    }

    return {
      effectiveInputBuffer,
      processedBuffer: lastResult!.processedBuffer,
      origStats: firstOrigStats!,
      procStats: lastResult!.procStats,
      originalHistogram: firstOrigHistogram!,
      histogram: lastResult!.histogram,
      stepsExecuted,
    };
  }
}
