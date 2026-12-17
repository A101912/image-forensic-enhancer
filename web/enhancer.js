(() => {
  "use strict";

  // browser port of the forensic image enhancement pipeline

  // round up to next power of 2 for radix-2 FFT
  function nextPow2(n) {
    let p = 1;
    while (p < n) p <<= 1;
    return p;
  }

  // in-place 1D radix-2 Cooley-Tukey FFT (forward or inverse)
  function fft1d(re, im, invert) {
    const n = re.length;
    // bit-reversal permutation
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    // butterfly stages
    const sign = invert ? 1 : -1;
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (2 * Math.PI / len) * sign;
      const wLenRe = Math.cos(ang);
      const wLenIm = Math.sin(ang);
      const half = len >> 1;
      for (let i = 0; i < n; i += len) {
        let wRe = 1, wIm = 0;
        for (let j = 0; j < half; j++) {
          const uRe = re[i + j], uIm = im[i + j];
          const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
          const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
          re[i + j] = uRe + vRe;
          im[i + j] = uIm + vIm;
          re[i + j + half] = uRe - vRe;
          im[i + j + half] = uIm - vIm;
          const nwRe = wRe * wLenRe - wIm * wLenIm;
          wIm = wRe * wLenIm + wIm * wLenRe;
          wRe = nwRe;
        }
      }
    }
    if (invert) {
      const inv = 1 / n;
      for (let i = 0; i < n; i++) { re[i] *= inv; im[i] *= inv; }
    }
  }

  // 2D FFT by running 1D FFT across every row and then every column
  function fft2d(re, im, W, H, invert) {
    const rowRe = new Float32Array(W);
    const rowIm = new Float32Array(W);
    for (let y = 0; y < H; y++) {
      const off = y * W;
      rowRe.set(re.subarray(off, off + W));
      rowIm.set(im.subarray(off, off + W));
      fft1d(rowRe, rowIm, invert);
      re.set(rowRe, off);
      im.set(rowIm, off);
    }
    const colRe = new Float32Array(H);
    const colIm = new Float32Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        colRe[y] = re[y * W + x];
        colIm[y] = im[y * W + x];
      }
      fft1d(colRe, colIm, invert);
      for (let y = 0; y < H; y++) {
        re[y * W + x] = colRe[y];
        im[y * W + x] = colIm[y];
      }
    }
  }

  // straight-line motion blur PSF using Bresenham line drawing
  function motionPsf(length, angleDeg) {
    const len = Math.max(1, Math.round(length));
    const size = (len % 2 === 1) ? len : len + 1;
    const k = new Float32Array(size * size);
    const c = size >> 1;
    const rad = angleDeg * Math.PI / 180;
    const dx = Math.cos(rad) * (len - 1) / 2;
    const dy = -Math.sin(rad) * (len - 1) / 2;
    let x0 = Math.round(c - dx), y0 = Math.round(c - dy);
    const x1 = Math.round(c + dx), y1 = Math.round(c + dy);
    const adx = Math.abs(x1 - x0), ady = Math.abs(y1 - y0);
    const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
    let err = adx - ady;
    while (true) {
      if (x0 >= 0 && x0 < size && y0 >= 0 && y0 < size) k[y0 * size + x0] = 1;
      if (x0 === x1 && y0 === y1) break;
      const e2 = 2 * err;
      if (e2 > -ady) { err -= ady; x0 += sx; }
      if (e2 < adx) { err += adx; y0 += sy; }
    }
    let sum = 0;
    for (let i = 0; i < k.length; i++) sum += k[i];
    if (sum > 0) for (let i = 0; i < k.length; i++) k[i] /= sum;
    return { data: k, size };
  }

  // 2D Gaussian blur PSF for general softness
  function gaussianPsf(sigma) {
    const s = Math.max(0.3, sigma);
    const size = (Math.floor(6 * s + 1) | 1);
    const half = size >> 1;
    const k = new Float32Array(size * size);
    const inv2s2 = 1 / (2 * s * s);
    let sum = 0;
    for (let y = 0; y < size; y++) {
      const dy = y - half;
      for (let x = 0; x < size; x++) {
        const dx = x - half;
        const v = Math.exp(-(dx * dx + dy * dy) * inv2s2);
        k[y * size + x] = v;
        sum += v;
      }
    }
    for (let i = 0; i < k.length; i++) k[i] /= sum;
    return { data: k, size };
  }

  // filled circular disk PSF for out-of-focus blur
  function diskPsf(radius) {
    const r = Math.max(1.0, radius);
    const size = Math.floor(2 * Math.ceil(r) + 1);
    const c = size >> 1;
    const rr = Math.round(r);
    const r2 = rr * rr;
    const k = new Float32Array(size * size);
    let sum = 0;
    for (let y = 0; y < size; y++) {
      const dy = y - c;
      for (let x = 0; x < size; x++) {
        const dx = x - c;
        if (dx * dx + dy * dy <= r2) {
          k[y * size + x] = 1;
          sum += 1;
        }
      }
    }
    if (sum > 0) for (let i = 0; i < k.length; i++) k[i] /= sum;
    return { data: k, size };
  }

  // build the selected PSF scaled by the current upscale factor
  function makePsf(p) {
    const s = p.blur_size * p.upscale;
    if (p.blur_type === "Motion") return motionPsf(s, p.angle);
    if (p.blur_type === "Gaussian") return gaussianPsf(Math.max(s / 3.0, 0.3));
    return diskPsf(Math.max(s / 2.0, 1.0));
  }

  // mirror out-of-bounds indices for reflection padding
  function reflectIndex(i, n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
      if (i < 0) i = -i;
      if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
  }

  // deconvolve a single luminance channel in [0, 1] using Wiener or Richardson-Lucy
  function deconvolveChannel(ch, w, h, psfObj, method, iters, balance) {
    const psfSize = psfObj.size;
    const psf = psfObj.data;
    const pad = Math.min(psfSize, Math.max(w, h) - 1);
    const pw = w + 2 * pad;
    const ph = h + 2 * pad;
    const fw = nextPow2(Math.max(pw, psfSize));
    const fh = nextPow2(Math.max(ph, psfSize));
    const N = fw * fh;

    // reflection-pad the channel into the power-of-2 FFT grid to cut down edge ringing
    const gRe = new Float32Array(N);
    const gIm = new Float32Array(N);
    for (let y = 0; y < fh; y++) {
      const py = Math.min(y, ph - 1);
      const sy = reflectIndex(py - pad, h);
      for (let x = 0; x < fw; x++) {
        const px = Math.min(x, pw - 1);
        const sx = reflectIndex(px - pad, w);
        gRe[y * fw + x] = ch[sy * w + sx];
      }
    }

    // center-shift the PSF to (0, 0) and transform it to frequency space
    const hRe = new Float32Array(N);
    const hIm = new Float32Array(N);
    const half = psfSize >> 1;
    for (let ky = 0; ky < psfSize; ky++) {
      const ty = (ky - half + fh) % fh;
      for (let kx = 0; kx < psfSize; kx++) {
        const tx = (kx - half + fw) % fw;
        hRe[ty * fw + tx] += psf[ky * psfSize + kx];
      }
    }
    fft2d(hRe, hIm, fw, fh, false);

    let outFull;
    if (method === "Wiener") {
      // Laplacian regularization kernel (matches skimage.restoration.wiener)
      const regRe = new Float32Array(N);
      const regIm = new Float32Array(N);
      regRe[0] = 4;
      regRe[1] = -1;
      regRe[fw - 1] = -1;
      regRe[fw] = -1;
      regRe[(fh - 1) * fw] = -1;
      fft2d(regRe, regIm, fw, fh, false);

      // Wiener filter: conj(H) * G / (|H|^2 + balance * |L|^2)
      fft2d(gRe, gIm, fw, fh, false);
      const fRe = new Float32Array(N);
      const fIm = new Float32Array(N);
      for (let i = 0; i < N; i++) {
        const hr = hRe[i], hi = hIm[i];
        const lr = regRe[i], li = regIm[i];
        const denom = (hr * hr + hi * hi) + balance * (lr * lr + li * li) + 1e-12;
        const gr = gRe[i], gi = gIm[i];
        fRe[i] = (hr * gr + hi * gi) / denom;
        fIm[i] = (hr * gi - hi * gr) / denom;
      }
      fft2d(fRe, fIm, fw, fh, true);
      outFull = fRe;
    } else {
      // iterative Richardson-Lucy deconvolution
      const est = new Float32Array(N);
      est.fill(0.5);
      const tmpRe = new Float32Array(N);
      const tmpIm = new Float32Array(N);

      for (let it = 0; it < iters; it++) {
        // convolve current estimate with the PSF
        tmpRe.set(est);
        tmpIm.fill(0);
        fft2d(tmpRe, tmpIm, fw, fh, false);
        for (let i = 0; i < N; i++) {
          const ar = tmpRe[i], ai = tmpIm[i];
          const br = hRe[i], bi = hIm[i];
          tmpRe[i] = ar * br - ai * bi;
          tmpIm[i] = ar * bi + ai * br;
        }
        fft2d(tmpRe, tmpIm, fw, fh, true);

        // divide observed image by blurred estimate
        for (let i = 0; i < N; i++) {
          const denom = tmpRe[i] > 1e-6 ? tmpRe[i] : 1e-6;
          tmpRe[i] = gRe[i] / denom;
          tmpIm[i] = 0;
        }
        // correlate ratio with flipped PSF (conjugate in frequency space)
        fft2d(tmpRe, tmpIm, fw, fh, false);
        for (let i = 0; i < N; i++) {
          const ar = tmpRe[i], ai = tmpIm[i];
          const br = hRe[i], bi = -hIm[i];
          tmpRe[i] = ar * br - ai * bi;
          tmpIm[i] = ar * bi + ai * br;
        }
        fft2d(tmpRe, tmpIm, fw, fh, true);

        // multiplicative update
        for (let i = 0; i < N; i++) {
          const v = est[i] * tmpRe[i];
          est[i] = v > 0 ? v : 0;
        }
      }
      outFull = est;
    }

    // crop out the padding and clamp back to [0, 1]
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const sy = y + pad;
      for (let x = 0; x < w; x++) {
        const v = outFull[sy * fw + (x + pad)];
        out[y * w + x] = v < 0 ? 0 : (v > 1 ? 1 : v);
      }
    }
    return out;
  }

  // deblur only the Y (brightness) channel in YCrCb to avoid colour fringes and run faster
  function deblurRgba(imgData, psfObj, method, iters, balance) {
    const { width: w, height: h, data } = imgData;
    const n = w * h;
    const Y = new Float32Array(n);
    const Cr = new Float32Array(n);
    const Cb = new Float32Array(n);

    // RGB -> YCrCb
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const r = data[p], g = data[p + 1], b = data[p + 2];
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      Y[i] = y / 255;
      Cr[i] = (r - y) * 0.713 + 128;
      Cb[i] = (b - y) * 0.564 + 128;
    }

    const Y2 = deconvolveChannel(Y, w, h, psfObj, method, iters, balance);
    // YCrCb -> RGB
    const out = new Uint8ClampedArray(data.length);
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      const y = Y2[i] * 255;
      const cr = Cr[i] - 128;
      const cb = Cb[i] - 128;
      out[p] = y + 1.403 * cr;
      out[p + 1] = y - 0.714 * cr - 0.344 * cb;
      out[p + 2] = y + 1.773 * cb;
      out[p + 3] = 255;
    }
    return new ImageData(out, w, h);
  }

  // bilateral filter to cut sensor noise while keeping sharp edges intact
  function denoiseRgba(imgData, strength) {
    if (strength <= 0) return imgData;
    const { width: w, height: h, data } = imgData;
    const out = new Uint8ClampedArray(data.length);
    const rad = strength > 8 ? 3 : 2;
    const sigmaS = rad * 0.9;
    const sigmaR = strength * 5.2;
    const inv2sS = 1 / (2 * sigmaS * sigmaS);
    const inv2sR = 1 / (2 * sigmaR * sigmaR);

    // precompute spatial Gaussian weights
    const spatial = [];
    for (let dy = -rad; dy <= rad; dy++) {
      for (let dx = -rad; dx <= rad; dx++) {
        spatial.push([dx, dy, Math.exp(-(dx * dx + dy * dy) * inv2sS)]);
      }
    }

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const ci = (y * w + x) * 4;
        const cr = data[ci], cg = data[ci + 1], cb = data[ci + 2];
        let sr = 0, sg = 0, sb = 0, wsum = 0;
        for (let k = 0; k < spatial.length; k++) {
          const nx = Math.max(0, Math.min(w - 1, x + spatial[k][0]));
          const ny = Math.max(0, Math.min(h - 1, y + spatial[k][1]));
          const ni = (ny * w + nx) * 4;
          const dr = data[ni] - cr;
          const dg = data[ni + 1] - cg;
          const db = data[ni + 2] - cb;
          const dist2 = dr * dr + dg * dg + db * db;
          const weight = spatial[k][2] * Math.exp(-dist2 * inv2sR);
          sr += data[ni] * weight;
          sg += data[ni + 1] * weight;
          sb += data[ni + 2] * weight;
          wsum += weight;
        }
        out[ci] = sr / wsum;
        out[ci + 1] = sg / wsum;
        out[ci + 2] = sb / wsum;
        out[ci + 3] = 255;
      }
    }
    return new ImageData(out, w, h);
  }

  // gamma (auto or manual), contrast stretch, and brightness offset using a 256-entry LUT
  function toneAdjustRgba(imgData, p) {
    const { width: w, height: h, data } = imgData;
    const out = new Uint8ClampedArray(data.length);
    let expo;
    if (p.auto_gamma) {
      // push average brightness toward mid-grey
      let sum = 0;
      const n = w * h;
      for (let i = 0; i < data.length; i += 4) {
        sum += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      }
      const mean = Math.max(0.02, Math.min(0.98, (sum / n) / 255));
      expo = Math.max(0.25, Math.min(3.0, Math.log(0.5) / Math.log(mean)));
    } else {
      expo = 1.0 / p.gamma;
    }

    const lut = new Uint8ClampedArray(256);
    const bOff = p.brightness / 200.0;
    for (let v = 0; v < 256; v++) {
      let f = Math.pow(v / 255, expo);
      f = (f - 0.5) * p.contrast + 0.5 + bOff;
      lut[v] = Math.round(Math.max(0, Math.min(1, f)) * 255);
    }

    for (let i = 0; i < data.length; i += 4) {
      out[i] = lut[data[i]];
      out[i + 1] = lut[data[i + 1]];
      out[i + 2] = lut[data[i + 2]];
      out[i + 3] = 255;
    }
    return new ImageData(out, w, h);
  }

  // 8x8 tile CLAHE on luminance to boost local contrast in dark regions
  function claheRgba(imgData, clipLimit) {
    if (clipLimit <= 0) return imgData;
    const { width: w, height: h, data } = imgData;
    const tilesX = 8, tilesY = 8;
    const tileW = w / tilesX, tileH = h / tilesY;
    const n = w * h;
    const lum = new Uint8Array(n);
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      lum[i] = Math.round(0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]);
    }

    // build clipped histogram and CDF for each tile
    const cdfs = new Array(tilesY);
    for (let ty = 0; ty < tilesY; ty++) {
      cdfs[ty] = new Array(tilesX);
      const y0 = Math.floor(ty * tileH);
      const y1 = Math.min(h, Math.max(y0 + 1, Math.floor((ty + 1) * tileH)));
      for (let tx = 0; tx < tilesX; tx++) {
        const x0 = Math.floor(tx * tileW);
        const x1 = Math.min(w, Math.max(x0 + 1, Math.floor((tx + 1) * tileW)));
        const hist = new Float32Array(256);
        let count = 0;
        for (let y = y0; y < y1; y++) {
          const row = y * w;
          for (let x = x0; x < x1; x++) {
            hist[lum[row + x]] += 1;
            count++;
          }
        }
        const limit = Math.max(1, (clipLimit * count) / 256);
        let excess = 0;
        for (let b = 0; b < 256; b++) {
          if (hist[b] > limit) {
            excess += hist[b] - limit;
            hist[b] = limit;
          }
        }
        const redist = excess / 256;
        const cdf = new Float32Array(256);
        let acc = 0;
        for (let b = 0; b < 256; b++) {
          acc += hist[b] + redist;
          cdf[b] = (acc / Math.max(1, count)) * 255;
        }
        cdfs[ty][tx] = cdf;
      }
    }

    // bilinearly blend neighboring tile CDFs to avoid visible tile seams
    const out = new Uint8ClampedArray(data.length);
    for (let y = 0; y < h; y++) {
      const gy = (y + 0.5) / tileH - 0.5;
      const ty0 = Math.max(0, Math.min(tilesY - 1, Math.floor(gy)));
      const ty1 = Math.min(tilesY - 1, ty0 + 1);
      const fy = Math.max(0, Math.min(1, gy - ty0));
      for (let x = 0; x < w; x++) {
        const gx = (x + 0.5) / tileW - 0.5;
        const tx0 = Math.max(0, Math.min(tilesX - 1, Math.floor(gx)));
        const tx1 = Math.min(tilesX - 1, tx0 + 1);
        const fx = Math.max(0, Math.min(1, gx - tx0));
        const idx = y * w + x;
        const v = lum[idx];
        const top = cdfs[ty0][tx0][v] * (1 - fx) + cdfs[ty0][tx1][v] * fx;
        const bot = cdfs[ty1][tx0][v] * (1 - fx) + cdfs[ty1][tx1][v] * fx;
        const newY = top * (1 - fy) + bot * fy;
        const p = idx * 4;
        const oldY = Math.max(1, 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]);
        const delta = newY - oldY;
        out[p] = data[p] + delta;
        out[p + 1] = data[p + 1] + delta;
        out[p + 2] = data[p + 2] + delta;
        out[p + 3] = 255;
      }
    }
    return new ImageData(out, w, h);
  }

  // unsharp mask using a separable 1D Gaussian blur
  function unsharpRgba(imgData, amount, radius) {
    if (amount <= 0) return imgData;
    const { width: w, height: h, data } = imgData;
    const sigma = Math.max(0.5, radius);
    const rad = Math.max(1, Math.ceil(sigma * 3));
    const kernel = new Float32Array(rad * 2 + 1);
    let ksum = 0;
    for (let i = -rad; i <= rad; i++) {
      const v = Math.exp(-(i * i) / (2 * sigma * sigma));
      kernel[i + rad] = v;
      ksum += v;
    }
    for (let i = 0; i < kernel.length; i++) kernel[i] /= ksum;

    // horizontal blur pass
    const tmp = new Float32Array(w * h * 3);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r = 0, g = 0, b = 0;
        for (let k = -rad; k <= rad; k++) {
          const nx = Math.max(0, Math.min(w - 1, x + k));
          const pi = (y * w + nx) * 4;
          const kw = kernel[k + rad];
          r += data[pi] * kw; g += data[pi + 1] * kw; b += data[pi + 2] * kw;
        }
        const ti = (y * w + x) * 3;
        tmp[ti] = r; tmp[ti + 1] = g; tmp[ti + 2] = b;
      }
    }

    // vertical blur pass + add weighted high-frequency difference back
    const out = new Uint8ClampedArray(data.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r = 0, g = 0, b = 0;
        for (let k = -rad; k <= rad; k++) {
          const ny = Math.max(0, Math.min(h - 1, y + k));
          const ti = (ny * w + x) * 3;
          const kw = kernel[k + rad];
          r += tmp[ti] * kw; g += tmp[ti + 1] * kw; b += tmp[ti + 2] * kw;
        }
        const pi = (y * w + x) * 4;
        out[pi] = data[pi] * (1 + amount) - r * amount;
        out[pi + 1] = data[pi + 1] * (1 + amount) - g * amount;
        out[pi + 2] = data[pi + 2] * (1 + amount) - b * amount;
        out[pi + 3] = 255;
      }
    }
    return new ImageData(out, w, h);
  }

  // variance of the 3x3 Laplacian as a rough sharpness metric
  function computeSharpness(imgData) {
    const { width: w, height: h, data } = imgData;
    if (w < 3 || h < 3) return 0;
    const gray = new Float32Array(w * h);
    for (let i = 0, p = 0; i < w * h; i++, p += 4) {
      gray[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    }
    let sum = 0, sumSq = 0, count = 0;
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 1; x < w - 1; x++) {
        const lap = gray[row - w + x] + gray[row + w + x] + gray[row + x - 1] + gray[row + x + 1] - 4 * gray[row + x];
        sum += lap;
        sumSq += lap * lap;
        count++;
      }
    }
    const mean = sum / count;
    return Math.max(0, (sumSq / count) - mean * mean);
  }

  // normalized luminance histogram for the HUD chart
  function computeLumaHist(imgData, bins = 48) {
    const { data } = imgData;
    const hist = new Float32Array(bins);
    const scale = bins / 256;
    for (let i = 0; i < data.length; i += 4) {
      const y = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      const b = Math.min(bins - 1, Math.floor(y * scale));
      hist[b] += 1;
    }
    let max = 1;
    for (let i = 0; i < bins; i++) if (hist[i] > max) max = hist[i];
    for (let i = 0; i < bins; i++) hist[i] /= max;
    return hist;
  }

  // crop to selected ROI and upscale (capped at maxDim so the browser stays responsive)
  function cropAndUpscale(sourceCanvas, p, maxDim = 960) {
    const sw = sourceCanvas.width, sh = sourceCanvas.height;
    const x0 = Math.floor(sw * p.xr[0] / 100);
    const x1 = Math.max(x0 + 2, Math.floor(sw * p.xr[1] / 100));
    const y0 = Math.floor(sh * p.yr[0] / 100);
    const y1 = Math.max(y0 + 2, Math.floor(sh * p.yr[1] / 100));
    const cw = x1 - x0, ch = y1 - y0;

    let tw = Math.round(cw * p.upscale);
    let th = Math.round(ch * p.upscale);
    let capped = false;
    if (Math.max(tw, th) > maxDim) {
      const scale = maxDim / Math.max(tw, th);
      tw = Math.max(2, Math.round(tw * scale));
      th = Math.max(2, Math.round(th * scale));
      capped = true;
    }

    const off = document.createElement("canvas");
    off.width = tw;
    off.height = th;
    const ctx = off.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(sourceCanvas, x0, y0, cw, ch, 0, 0, tw, th);
    return { imgData: ctx.getImageData(0, 0, tw, th), capped, effScale: tw / cw };
  }

  // main enhancement pipeline: crop/upscale -> denoise -> tone -> deblur -> CLAHE -> sharpen
  function runPipeline(sourceCanvas, p) {
    const { imgData: baseData, capped, effScale } = cropAndUpscale(sourceCanvas, p, 960);
    let out = new ImageData(new Uint8ClampedArray(baseData.data), baseData.width, baseData.height);
    // denoise before deblurring so deconvolution doesn't amplify grain
    if (p.denoise > 0) out = denoiseRgba(out, p.denoise);
    out = toneAdjustRgba(out, p);
    if (p.deblur !== "None") {
      const effP = { ...p, upscale: effScale };
      out = deblurRgba(out, makePsf(effP), p.deblur, p.iters, p.balance);
    }
    if (p.clahe > 0) out = claheRgba(out, p.clahe);
    if (p.sharpen > 0) out = unsharpRgba(out, p.sharpen, p.radius);
    return { baseData, enhData: out, capped };
  }

  // synthetic demo image generator

  // spatial 2D convolution used to apply motion blur to the demo plate
  function convolveRgba(imgData, psfObj) {
    const { width: w, height: h, data } = imgData;
    const { data: k, size } = psfObj;
    const half = size >> 1;
    const out = new Uint8ClampedArray(data.length);
    const taps = [];
    for (let ky = 0; ky < size; ky++) {
      for (let kx = 0; kx < size; kx++) {
        const wv = k[ky * size + kx];
        if (wv > 0) taps.push([kx - half, ky - half, wv]);
      }
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r = 0, g = 0, b = 0;
        for (let t = 0; t < taps.length; t++) {
          const nx = reflectIndex(x + taps[t][0], w);
          const ny = reflectIndex(y + taps[t][1], h);
          const pi = (ny * w + nx) * 4;
          const wv = taps[t][2];
          r += data[pi] * wv; g += data[pi + 1] * wv; b += data[pi + 2] * wv;
        }
        const oi = (y * w + x) * 4;
        out[oi] = r; out[oi + 1] = g; out[oi + 2] = b; out[oi + 3] = 255;
      }
    }
    return new ImageData(out, w, h);
  }

  // draw a synthetic dark, motion-blurred license plate so the app works right on load
  function generateDemoCanvas() {
    const w = 520, h = 320;
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d");

    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "#1c2026");
    grad.addColorStop(1, "#2f353e");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    ctx.fillStyle = "#363c44";
    ctx.fillRect(42, 58, 436, 206);
    ctx.strokeStyle = "#4d5662";
    ctx.lineWidth = 2;
    ctx.strokeRect(42, 58, 436, 206);

    ctx.fillStyle = "#a62428";
    ctx.fillRect(58, 80, 78, 42);
    ctx.fillRect(384, 80, 78, 42);

    ctx.fillStyle = "#191d22";
    ctx.fillRect(148, 126, 224, 96);
    ctx.fillStyle = "#e5e9ed";
    ctx.fillRect(158, 134, 204, 80);
    ctx.strokeStyle = "#2b4d8c";
    ctx.lineWidth = 2;
    ctx.strokeRect(162, 138, 196, 72);

    ctx.fillStyle = "#2b4d8c";
    ctx.font = "600 11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("FORENSIC LAB", 260, 153);

    ctx.fillStyle = "#181c22";
    ctx.font = "700 38px monospace";
    ctx.fillText("7K9-B42", 260, 196);

    // blur with an 11px 12-deg motion PSF, then darken and add mild sensor noise
    const clean = ctx.getImageData(0, 0, w, h);
    const psf = motionPsf(11, 12);
    const blurred = convolveRgba(clean, psf);
    const d = blurred.data;
    let seed = 1337;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return (seed / 4294967296) - 0.5;
    };
    for (let i = 0; i < d.length; i += 4) {
      for (let ch = 0; ch < 3; ch++) {
        const dark = Math.pow(d[i + ch] / 255, 2.1) * 205;
        d[i + ch] = Math.max(0, Math.min(255, dark + rand() * 8));
      }
    }
    ctx.putImageData(blurred, 0, 0);
    return c;
  }

  // presets and UI state

  const DEFAULTS = {
    xr: [0, 100], yr: [0, 100], upscale: 2, denoise: 3.0,
    auto_gamma: true, gamma: 1.0, brightness: 0, contrast: 1.0,
    clahe: 2.0, deblur: "Richardson-Lucy", blur_type: "Motion",
    blur_size: 9.0, angle: 0, iters: 15, balance: 0.05,
    sharpen: 0.5, radius: 1.5,
  };

  // one-click starting parameter sets for common blur/lighting cases
  const PRESETS = {
    motion_plate: {
      upscale: 2, denoise: 2.5, auto_gamma: true, gamma: 1.0, brightness: 0, contrast: 1.05,
      deblur: "Richardson-Lucy", blur_type: "Motion", blur_size: 11.0, angle: 12, iters: 18, balance: 0.05,
      clahe: 2.0, sharpen: 0.5, radius: 1.5,
    },
    night_cctv: {
      upscale: 2, denoise: 7.5, auto_gamma: true, gamma: 1.0, brightness: 8, contrast: 1.25,
      deblur: "Wiener", blur_type: "Gaussian", blur_size: 6.0, angle: 0, iters: 12, balance: 0.06,
      clahe: 4.0, sharpen: 0.4, radius: 1.4,
    },
    defocus: {
      upscale: 2, denoise: 2.0, auto_gamma: true, gamma: 1.0, brightness: 0, contrast: 1.1,
      deblur: "Richardson-Lucy", blur_type: "Disk (defocus)", blur_size: 10.0, angle: 0, iters: 20, balance: 0.05,
      clahe: 2.0, sharpen: 0.6, radius: 1.6,
    },
    crisp_text: {
      upscale: 3, denoise: 1.5, auto_gamma: true, gamma: 1.0, brightness: 0, contrast: 1.2,
      deblur: "Richardson-Lucy", blur_type: "Gaussian", blur_size: 5.0, angle: 0, iters: 14, balance: 0.05,
      clahe: 3.0, sharpen: 0.9, radius: 1.2,
    },
  };

  const DEMO_PRESET = {
    ...DEFAULTS,
    ...PRESETS.motion_plate,
    xr: [26, 74],
    yr: [36, 72],
  };

  // runtime UI state
  const state = {
    sourceCanvas: null,
    filename: "demo_motion_plate.png",
    upscale: 2,
    activeView: "tripanel",
    activePreset: "motion_plate",
    loupeOn: false,
    dragCrop: null,
    dragCompass: false,
    toastTimer: null,
    dragDepth: 0,
  };

  // grab DOM references once at startup
  const $ = (id) => document.getElementById(id);
  const els = {
    globalDrop: $("global-drop-overlay"),
    controlsPanel: $("controls-panel"),
    presetGrid: $("preset-grid"),
    btnToggleControls: $("btn-toggle-controls"),
    btnLoupe: $("btn-loupe"),
    btnDemo: $("btn-demo"),
    btnDownload: $("btn-download"),
    btnEnhance: $("btn-enhance"),
    btnReset: $("btn-reset"),
    btnResetCrop: $("btn-reset-crop"),
    btnRunSweep: $("btn-run-sweep"),
    fileInput: $("file-input"),
    busyOverlay: $("busy-overlay"),
    busyText: $("busy-text"),
    toast: $("toast"),
    metaFile: $("meta-file"),
    metaDims: $("meta-dims"),
    metaBaseSharp: $("meta-base-sharp"),
    metaEnhSharp: $("meta-enh-sharp"),
    metaGainPill: $("meta-gain-pill"),
    metaTime: $("meta-time"),
    origDims: $("orig-dims"),
    panelBaseSharp: $("panel-base-sharp"),
    panelEnhSharp: $("panel-enh-sharp"),
    origCanvas: $("original-canvas"),
    baseCanvas: $("baseline-canvas"),
    enhCanvas: $("enhanced-canvas"),
    psfCanvas: $("psf-canvas"),
    compassCanvas: $("compass-canvas"),
    compassCell: $("compass-cell"),
    compassDeg: $("compass-deg"),
    histCanvas: $("hist-canvas"),
    loupeLens: $("loupe-lens"),
    loupeCanvas: $("loupe-canvas"),
    cmpBaseline: $("cmp-baseline"),
    cmpEnhanced: $("cmp-enhanced"),
    cmpClip: $("cmp-clip"),
    cmpDivider: $("cmp-divider"),
    cmpStage: $("compare-stage"),
    comparePct: $("compare-pct"),
    // stage indicator LEDs
    ledCrop: $("led-crop"),
    ledTone: $("led-tone"),
    ledDeblur: $("led-deblur"),
    ledFinish: $("led-finish"),
    deblurBadge: $("deblur-badge"),
    // slider and button controls
    xrMin: $("xr-min"), xrMax: $("xr-max"),
    yrMin: $("yr-min"), yrMax: $("yr-max"),
    upscaleGroup: $("upscale-group"),
    deblurMethodGroup: $("deblur-method-group"),
    blurTypeGroup: $("blur-type-group"),
    denoise: $("denoise"), autoGamma: $("auto-gamma"), gamma: $("gamma"),
    brightness: $("brightness"), contrast: $("contrast"),
    deblur: $("deblur"), deblurFields: $("deblur-fields"),
    blurType: $("blur-type"), blurSize: $("blur-size"),
    angle: $("angle"), angleWrap: $("angle-wrap"),
    iters: $("iters"), itersWrap: $("iters-wrap"),
    balance: $("balance"), balanceWrap: $("balance-wrap"),
    clahe: $("clahe"), sharpen: $("sharpen"), radius: $("radius"),
    valXr: $("val-xr"), valYr: $("val-yr"), valUpscale: $("val-upscale"),
    valDenoise: $("val-denoise"), valGamma: $("val-gamma"),
    valBrightness: $("val-brightness"), valContrast: $("val-contrast"),
    valBlurSize: $("val-blur-size"), valAngle: $("val-angle"),
    valIters: $("val-iters"), valBalance: $("val-balance"),
    valClahe: $("val-clahe"), valSharpen: $("val-sharpen"), valRadius: $("val-radius"),
    sweepLengths: $("sweep-lengths"), sweepAngles: $("sweep-angles"),
    sweepIters: $("sweep-iters"), sweepGrid: $("sweep-grid"),
    views: {
      tripanel: $("view-tripanel"),
      compare: $("view-compare"),
      sweep: $("view-sweep"),
      guide: $("view-guide"),
    },
  };

  // brief notification toast in the bottom corner
  function showToast(msg) {
    els.toast.textContent = msg;
    els.toast.classList.remove("hidden");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => els.toast.classList.add("hidden"), 3400);
  }

  // toggle loading overlay and disable run buttons while processing
  function setBusy(on, label = "Processing 2D FFT…") {
    els.busyText.textContent = label;
    els.busyOverlay.classList.toggle("hidden", !on);
    els.btnEnhance.disabled = on || !state.sourceCanvas;
    els.btnRunSweep.disabled = on || !state.sourceCanvas;
  }

  // update the orange track fill percentage on each range slider
  function updateSliderFills() {
    document.querySelectorAll(".slider").forEach((el) => {
      const min = Number(el.min), max = Number(el.max), val = Number(el.value);
      const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
      el.style.setProperty("--fill", `${pct.toFixed(1)}%`);
    });
  }

  // highlight whichever preset button is currently active
  function markPresetChip(name) {
    state.activePreset = name;
    els.presetGrid.querySelectorAll(".preset-chip").forEach((c) => {
      c.classList.toggle("active", c.dataset.preset === name);
    });
  }

  // read all current slider and toggle values into a single params object
  function getParams() {
    let x0 = Number(els.xrMin.value), x1 = Number(els.xrMax.value);
    let y0 = Number(els.yrMin.value), y1 = Number(els.yrMax.value);
    if (x0 >= x1) x1 = Math.min(100, x0 + 2);
    if (y0 >= y1) y1 = Math.min(100, y0 + 2);
    return {
      xr: [x0, x1], yr: [y0, y1], upscale: state.upscale,
      denoise: Number(els.denoise.value),
      auto_gamma: els.autoGamma.checked,
      gamma: Number(els.gamma.value),
      brightness: Number(els.brightness.value),
      contrast: Number(els.contrast.value),
      clahe: Number(els.clahe.value),
      deblur: els.deblur.value,
      blur_type: els.blurType.value,
      blur_size: Number(els.blurSize.value),
      angle: Number(els.angle.value),
      iters: Number(els.iters.value),
      balance: Number(els.balance.value),
      sharpen: Number(els.sharpen.value),
      radius: Number(els.radius.value),
    };
  }

  // load a parameter preset into the UI controls (optionally keeping the user's crop)
  function applyParams(p, keepCrop = false) {
    if (!keepCrop && p.xr && p.yr) {
      els.xrMin.value = p.xr[0]; els.xrMax.value = p.xr[1];
      els.yrMin.value = p.yr[0]; els.yrMax.value = p.yr[1];
    }
    state.upscale = p.upscale;
    els.upscaleGroup.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.upscale) === state.upscale);
    });
    els.denoise.value = p.denoise;
    els.autoGamma.checked = Boolean(p.auto_gamma);
    els.gamma.value = p.gamma;
    els.brightness.value = p.brightness;
    els.contrast.value = p.contrast;
    els.clahe.value = p.clahe;
    els.deblur.value = p.deblur;
    els.blurType.value = p.blur_type;
    els.blurSize.value = p.blur_size;
    els.angle.value = p.angle;
    els.iters.value = p.iters;
    els.balance.value = p.balance;
    els.sharpen.value = p.sharpen;
    els.radius.value = p.radius;

    els.deblurMethodGroup.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.deblur === p.deblur);
    });
    els.blurTypeGroup.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.psf === p.blur_type);
    });
    syncControlUI();
  }

  // map normalized PSF intensity [0, 1] to an inferno-style heatmap colour
  function infernoColor(t) {
    const v = Math.max(0, Math.min(1, t));
    const r = Math.min(255, Math.round(v < 0.5 ? v * 2 * 220 : 220 + (v - 0.5) * 2 * 35));
    const g = Math.min(255, Math.round(v < 0.3 ? 12 : (v - 0.3) / 0.7 * 235));
    const b = Math.min(255, Math.round(v < 0.4 ? 22 + v * 120 : v < 0.8 ? 70 - (v - 0.4) * 140 : (v - 0.8) * 5 * 220));
    return [r, g, b];
  }

  // render the current PSF kernel in the sidebar preview box
  function drawPsfPreview() {
    const c = els.psfCanvas;
    const ctx = c.getContext("2d");
    const w = c.width, h = c.height;
    ctx.fillStyle = "#07080a";
    ctx.fillRect(0, 0, w, h);

    const p = {
      blur_type: els.blurType.value,
      blur_size: Math.min(22, Number(els.blurSize.value)),
      angle: Number(els.angle.value),
      upscale: 1,
    };
    const psfObj = makePsf(p);
    const { data: k, size } = psfObj;
    let maxVal = 0;
    for (let i = 0; i < k.length; i++) if (k[i] > maxVal) maxVal = k[i];

    const off = document.createElement("canvas");
    off.width = size;
    off.height = size;
    const octx = off.getContext("2d");
    const img = octx.createImageData(size, size);
    for (let i = 0; i < k.length; i++) {
      const norm = maxVal > 0 ? Math.pow(k[i] / maxVal, 0.75) : 0;
      const [r, g, b] = norm > 0.01 ? infernoColor(norm) : [7, 8, 10];
      const pi = i * 4;
      img.data[pi] = r; img.data[pi + 1] = g; img.data[pi + 2] = b; img.data[pi + 3] = 255;
    }
    octx.putImageData(img, 0, 0);

    // center crosshairs
    ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h);
    ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
    ctx.stroke();

    const pad = 12;
    const drawSize = w - pad * 2;
    ctx.imageSmoothingEnabled = p.blur_type !== "Motion";
    ctx.drawImage(off, pad, pad, drawSize, drawSize);
  }

  // draw the interactive motion-angle compass dial
  function drawCompass() {
    const c = els.compassCanvas;
    const ctx = c.getContext("2d");
    const w = c.width, h = c.height;
    const cx = w / 2, cy = h / 2, R = w * 0.41;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#07080a";
    ctx.fillRect(0, 0, w, h);

    // outer ring
    ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.stroke();

    // tick marks every 15 degrees
    for (let deg = 0; deg < 360; deg += 15) {
      const rad = deg * Math.PI / 180;
      const major = deg % 45 === 0;
      const r0 = R - (major ? 6 : 3);
      ctx.strokeStyle = major ? "rgba(255, 255, 255, 0.34)" : "rgba(255, 255, 255, 0.12)";
      ctx.lineWidth = major ? 1.25 : 1;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(rad) * r0, cy - Math.sin(rad) * r0);
      ctx.lineTo(cx + Math.cos(rad) * R, cy - Math.sin(rad) * R);
      ctx.stroke();
    }

    // current motion blur angle vector
    const angleDeg = Number(els.angle.value);
    const rad = angleDeg * Math.PI / 180;
    const len = R - 8;
    const dx = Math.cos(rad) * len;
    const dy = -Math.sin(rad) * len;

    ctx.strokeStyle = "rgba(255, 90, 31, 0.25)";
    ctx.lineWidth = 6;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(cx - dx, cy - dy);
    ctx.lineTo(cx + dx, cy + dy);
    ctx.stroke();

    ctx.strokeStyle = "#ff6830";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(cx - dx, cy - dy);
    ctx.lineTo(cx + dx, cy + dy);
    ctx.stroke();

    ctx.fillStyle = "#ff7846";
    ctx.beginPath();
    ctx.arc(cx + dx, cy + dy, 3.8, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#f2f0eb";
    ctx.beginPath();
    ctx.arc(cx, cy, 2.5, 0, Math.PI * 2);
    ctx.fill();

    els.compassDeg.textContent = `${angleDeg}°`;
  }

  // plot baseline (grey) vs enhanced (mint) luminance histograms in the HUD
  function drawHistogram(baseData, enhData) {
    const c = els.histCanvas;
    const ctx = c.getContext("2d");
    const w = c.width, h = c.height;
    ctx.clearRect(0, 0, w, h);

    const bins = 48;
    const bHist = computeLumaHist(baseData, bins);
    const eHist = computeLumaHist(enhData, bins);
    const step = w / (bins - 1);

    // baseline curve
    ctx.beginPath();
    ctx.moveTo(0, h);
    for (let i = 0; i < bins; i++) {
      ctx.lineTo(i * step, h - bHist[i] * (h - 4));
    }
    ctx.lineTo(w, h);
    ctx.closePath();
    ctx.fillStyle = "rgba(152, 160, 174, 0.22)";
    ctx.fill();

    // enhanced curve
    ctx.beginPath();
    ctx.moveTo(0, h);
    for (let i = 0; i < bins; i++) {
      ctx.lineTo(i * step, h - eHist[i] * (h - 4));
    }
    ctx.lineTo(w, h);
    ctx.closePath();
    ctx.fillStyle = "rgba(45, 212, 168, 0.2)";
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i < bins; i++) {
      const x = i * step, y = h - eHist[i] * (h - 4);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = "#2dd4a8";
    ctx.lineWidth = 1.4;
    ctx.stroke();
  }

  // draw the original image with a darkened mask and crop box around the selected ROI
  function drawOriginalOverlay() {
    if (!state.sourceCanvas) return;
    const src = state.sourceCanvas;
    const w = src.width, h = src.height;
    const c = els.origCanvas;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(src, 0, 0);

    const x0 = Math.round((Number(els.xrMin.value) / 100) * w);
    const x1 = Math.round((Number(els.xrMax.value) / 100) * w);
    const y0 = Math.round((Number(els.yrMin.value) / 100) * h);
    const y1 = Math.round((Number(els.yrMax.value) / 100) * h);
    const rw = Math.max(2, x1 - x0);
    const rh = Math.max(2, y1 - y0);

    // dim everything outside the crop region
    ctx.fillStyle = "rgba(6, 7, 9, 0.54)";
    ctx.fillRect(0, 0, w, y0);
    ctx.fillRect(0, y1, w, h - y1);
    ctx.fillRect(0, y0, x0, rh);
    ctx.fillRect(x1, y0, w - x1, rh);

    // dashed crop border
    const scale = Math.max(1, Math.max(w, h) / 480);
    ctx.strokeStyle = "rgba(255, 90, 31, 0.55)";
    ctx.lineWidth = Math.max(1, scale);
    ctx.setLineDash([4 * scale, 4 * scale]);
    ctx.strokeRect(x0, y0, rw, rh);
    ctx.setLineDash([]);

    // corner brackets
    const cl = Math.min(18 * scale, rw * 0.25, rh * 0.25);
    ctx.strokeStyle = "#ff6830";
    ctx.lineWidth = Math.max(2.2, 2.5 * scale);
    ctx.lineCap = "square";
    ctx.beginPath();
    ctx.moveTo(x0, y0 + cl); ctx.lineTo(x0, y0); ctx.lineTo(x0 + cl, y0);
    ctx.moveTo(x1 - cl, y0); ctx.lineTo(x1, y0); ctx.lineTo(x1, y0 + cl);
    ctx.moveTo(x0, y1 - cl); ctx.lineTo(x0, y1); ctx.lineTo(x0 + cl, y1);
    ctx.moveTo(x1 - cl, y1); ctx.lineTo(x1, y1); ctx.lineTo(x1, y1 - cl);
    ctx.stroke();

    // pixel size label next to the crop box
    const label = `${rw}×${rh} px`;
    const fontSize = Math.max(11, Math.round(11 * scale));
    ctx.font = `600 ${fontSize}px "JetBrains Mono", monospace`;
    const tw = ctx.measureText(label).width;
    const padX = 6 * scale, padY = 3 * scale;
    const boxW = tw + padX * 2, boxH = fontSize + padY * 2;
    const bx = Math.min(w - boxW - 4, Math.max(4, x0));
    const by = y0 > boxH + 6 ? y0 - boxH - 4 : y0 + 6;
    ctx.fillStyle = "rgba(10, 11, 13, 0.84)";
    ctx.fillRect(bx, by, boxW, boxH);
    ctx.strokeStyle = "rgba(255, 90, 31, 0.7)";
    ctx.lineWidth = Math.max(1, scale * 0.8);
    ctx.strokeRect(bx, by, boxW, boxH);
    ctx.fillStyle = "#f2f0eb";
    ctx.textBaseline = "middle";
    ctx.fillText(label, bx + padX, by + boxH / 2 + 0.5);
  }

  // refresh all readout labels, visibility toggles, LEDs, and previews after any control change
  function syncControlUI() {
    let x0 = Number(els.xrMin.value), x1 = Number(els.xrMax.value);
    if (x0 >= x1) { x1 = Math.min(100, x0 + 2); els.xrMax.value = x1; }
    let y0 = Number(els.yrMin.value), y1 = Number(els.yrMax.value);
    if (y0 >= y1) { y1 = Math.min(100, y0 + 2); els.yrMax.value = y1; }

    els.valXr.textContent = `${x0}% – ${x1}%`;
    els.valYr.textContent = `${y0}% – ${y1}%`;
    els.valUpscale.textContent = `${state.upscale}×`;
    els.valDenoise.textContent = Number(els.denoise.value).toFixed(1);
    els.gamma.disabled = els.autoGamma.checked;
    els.valGamma.textContent = els.autoGamma.checked ? "AUTO" : Number(els.gamma.value).toFixed(2);
    els.valBrightness.textContent = Number(els.brightness.value) > 0 ? `+${els.brightness.value}` : `${els.brightness.value}`;
    els.valContrast.textContent = Number(els.contrast.value).toFixed(2);
    els.valBlurSize.textContent = `${Number(els.blurSize.value).toFixed(1)} px`;
    els.valAngle.textContent = `${els.angle.value}°`;
    els.valIters.textContent = `${els.iters.value}`;
    els.valBalance.textContent = Number(els.balance.value).toFixed(3);
    els.valClahe.textContent = Number(els.clahe.value).toFixed(1);
    els.valSharpen.textContent = Number(els.sharpen.value).toFixed(1);
    els.valRadius.textContent = `${Number(els.radius.value).toFixed(1)} px`;

    // only show controls relevant to the selected deblur method and PSF type
    const m = els.deblur.value;
    const isMotion = els.blurType.value === "Motion";
    els.deblurFields.classList.toggle("hidden", m === "None");
    els.itersWrap.classList.toggle("hidden", m !== "Richardson-Lucy");
    els.balanceWrap.classList.toggle("hidden", m !== "Wiener");
    els.angleWrap.classList.toggle("hidden", !isMotion);
    els.compassCell.classList.toggle("dimmed", !isMotion);
    els.deblurBadge.textContent = m === "None" ? "BYPASS" : "2D FFT";

    // update active status LEDs for each stage
    els.ledCrop.classList.toggle("active", x0 > 0 || x1 < 100 || y0 > 0 || y1 < 100 || state.upscale > 1);
    els.ledTone.classList.toggle("active", Number(els.denoise.value) > 0 || els.autoGamma.checked || Number(els.gamma.value) !== 1 || Number(els.brightness.value) !== 0 || Number(els.contrast.value) !== 1);
    els.ledDeblur.classList.toggle("active", m !== "None");
    els.ledFinish.classList.toggle("active", Number(els.clahe.value) > 0 || Number(els.sharpen.value) > 0);

    updateSliderFills();
    drawPsfPreview();
    drawCompass();
    drawOriginalOverlay();
  }

  // switch between the 4 workspace tabs
  function setView(viewName) {
    state.activeView = viewName;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    Object.entries(els.views).forEach(([k, el]) => {
      el.classList.toggle("hidden", k !== viewName);
    });
    if (viewName !== "tripanel") els.loupeLens.classList.add("hidden");
  }

  // run the enhancement pipeline and update canvases, split view, sharpness stats, and histogram
  function executeEnhance() {
    if (!state.sourceCanvas) return;
    setBusy(true, "Processing 2D FFT pipeline…");
    // defer slightly so the loading spinner renders before blocking the main thread
    requestAnimationFrame(() => setTimeout(() => {
      try {
        const t0 = performance.now();
        const p = getParams();
        const { baseData, enhData, capped } = runPipeline(state.sourceCanvas, p);
        const elapsed = performance.now() - t0;

        els.baseCanvas.width = baseData.width;
        els.baseCanvas.height = baseData.height;
        els.baseCanvas.getContext("2d").putImageData(baseData, 0, 0);

        els.enhCanvas.width = enhData.width;
        els.enhCanvas.height = enhData.height;
        els.enhCanvas.getContext("2d").putImageData(enhData, 0, 0);

        // keep split-compare images in sync
        els.cmpBaseline.src = els.baseCanvas.toDataURL("image/png");
        els.cmpEnhanced.src = els.enhCanvas.toDataURL("image/png");

        const bSharp = computeSharpness(baseData);
        const eSharp = computeSharpness(enhData);
        const ratio = bSharp > 0 ? (eSharp / bSharp) : 1;

        els.metaDims.textContent = `${enhData.width} × ${enhData.height} px`;
        els.metaBaseSharp.textContent = bSharp.toFixed(0);
        els.metaEnhSharp.textContent = eSharp.toFixed(0);
        els.metaGainPill.textContent = `${ratio.toFixed(2)}×`;
        els.metaTime.textContent = `${elapsed.toFixed(0)} ms`;
        els.panelBaseSharp.textContent = `LAP ${bSharp.toFixed(0)}`;
        els.panelEnhSharp.textContent = `LAP ${eSharp.toFixed(0)}`;
        els.btnDownload.disabled = false;

        drawHistogram(baseData, enhData);

        if (capped) {
          showToast("Preview capped to 960px max edge for smooth speed. Drag a tighter ROI for full-detail zoom.");
        }
      } catch (err) {
        showToast("Enhancement error: " + err.message);
      } finally {
        setBusy(false);
      }
    }, 18));
  }

  // run a grid of motion blur angles and lengths so the user can pick the sharpest candidate
  function executeSweep() {
    if (!state.sourceCanvas) return;
    const parseNums = (str, fb) => {
      const arr = str.split(",").map((s) => Number(s.trim())).filter((n) => Number.isFinite(n));
      return arr.length ? arr.slice(0, 5) : fb;
    };
    const lengths = parseNums(els.sweepLengths.value, [7, 11, 18]);
    const angles = parseNums(els.sweepAngles.value, [0, 12, 45, 90]);
    const iters = Math.max(1, Math.min(40, Number(els.sweepIters.value) || 12));

    setBusy(true, `Sweeping ${lengths.length * angles.length} PSF candidates…`);
    requestAnimationFrame(() => setTimeout(() => {
      try {
        const t0 = performance.now();
        const p = getParams();
        // cap resolution to 420px and denoise to 5 so the sweep finishes quickly
        const sweepP = { ...p, denoise: Math.min(p.denoise, 5) };
        const { imgData: cropped, effScale } = cropAndUpscale(state.sourceCanvas, sweepP, 420);
        const denoised = sweepP.denoise > 0 ? denoiseRgba(cropped, sweepP.denoise) : cropped;
        const base = toneAdjustRgba(denoised, sweepP);

        const items = [];
        let bestSharp = -1;
        angles.forEach((angle) => {
          lengths.forEach((len) => {
            const psf = motionPsf(len * effScale, angle);
            const res = deblurRgba(base, psf, "Richardson-Lucy", iters, 0.05);
            const sharp = computeSharpness(res);
            if (sharp > bestSharp) bestSharp = sharp;
            const tileCanvas = document.createElement("canvas");
            tileCanvas.width = res.width;
            tileCanvas.height = res.height;
            tileCanvas.getContext("2d").putImageData(res, 0, 0);
            items.push({ angle, len, sharp, url: tileCanvas.toDataURL("image/png") });
          });
        });

        els.sweepGrid.innerHTML = "";
        els.sweepGrid.style.gridTemplateColumns = `repeat(${Math.min(lengths.length, 5)}, minmax(185px, 1fr))`;

        // render each sweep result as a clickable tile that applies its angle and length
        items.forEach((item) => {
          const isBest = item.sharp === bestSharp;
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = isBest ? "sweep-tile best-tile" : "sweep-tile";
          btn.innerHTML = `
            <img src="${item.url}" alt="angle ${item.angle} length ${item.len}" />
            <div class="sweep-tile-meta">
              <span>${item.angle}° &middot; ${item.len}px</span>
              <span class="mint">${isBest ? "★ " : ""}${item.sharp.toFixed(0)}</span>
            </div>
          `;
          btn.addEventListener("click", () => {
            els.deblur.value = "Richardson-Lucy";
            els.blurType.value = "Motion";
            els.blurSize.value = item.len;
            els.angle.value = item.angle;
            els.iters.value = iters;
            els.deblurMethodGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.deblur === "Richardson-Lucy"));
            els.blurTypeGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.psf === "Motion"));
            markPresetChip(null);
            syncControlUI();
            setView("tripanel");
            executeEnhance();
            showToast(`Locked vector ${item.angle}°, length ${item.len} px`);
          });
          els.sweepGrid.appendChild(btn);
        });
        showToast(`Matrix completed in ${(performance.now() - t0).toFixed(0)} ms. Click any candidate to apply.`);
      } catch (err) {
        showToast("Sweep error: " + err.message);
      } finally {
        setBusy(false);
      }
    }, 18));
  }

  // set a new source image canvas, reset or apply preset params, and run enhancement
  function loadSourceCanvas(canvas, filename, preset = null, presetName = null) {
    state.sourceCanvas = canvas;
    state.filename = filename;
    els.metaFile.textContent = filename;
    els.origDims.textContent = `${canvas.width} × ${canvas.height}`;
    if (preset) {
      applyParams(preset, false);
      markPresetChip(presetName);
    } else {
      els.xrMin.value = 0; els.xrMax.value = 100;
      els.yrMin.value = 0; els.yrMax.value = 100;
      syncControlUI();
    }
    setView("tripanel");
    executeEnhance();
  }

  // decode a user-uploaded file into an offscreen canvas locally in the browser
  function loadFile(file) {
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = img.naturalWidth;
      c.height = img.naturalHeight;
      c.getContext("2d").drawImage(img, 0, 0);
      URL.revokeObjectURL(url);
      loadSourceCanvas(c, file.name);
      showToast(`Loaded ${file.name} (${c.width}×${c.height} px)`);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      showToast("Could not decode that file as an image.");
    };
    img.src = url;
  }

  // drag on the compass dial to set motion angle (0 to 180 degrees)
  function updateCompassFromPointer(e) {
    const r = els.compassCanvas.getBoundingClientRect();
    const cx = r.left + r.width / 2;
    const cy = r.top + r.height / 2;
    const dx = e.clientX - cx;
    const dy = -(e.clientY - cy); // flip Y so up is positive
    let deg = Math.round(Math.atan2(dy, dx) * 180 / Math.PI);
    deg = ((deg % 180) + 180) % 180;
    els.angle.value = deg;
    markPresetChip(null);
    syncControlUI();
  }

  els.compassCanvas.addEventListener("pointerdown", (e) => {
    state.dragCompass = true;
    els.compassCanvas.setPointerCapture(e.pointerId);
    updateCompassFromPointer(e);
  });
  els.compassCanvas.addEventListener("pointermove", (e) => {
    if (state.dragCompass) updateCompassFromPointer(e);
  });
  els.compassCanvas.addEventListener("pointerup", () => {
    if (!state.dragCompass) return;
    state.dragCompass = false;
    executeEnhance();
  });

  // drag directly on the original image to set the crop ROI box
  function ptrToPct(e) {
    const r = els.origCanvas.getBoundingClientRect();
    return {
      x: Math.round(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * 100),
      y: Math.round(Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)) * 100),
    };
  }

  els.origCanvas.addEventListener("pointerdown", (e) => {
    if (!state.sourceCanvas) return;
    els.origCanvas.setPointerCapture(e.pointerId);
    state.dragCrop = ptrToPct(e);
  });
  els.origCanvas.addEventListener("pointermove", (e) => {
    if (!state.dragCrop) return;
    const pt = ptrToPct(e);
    const x0 = Math.min(state.dragCrop.x, pt.x), x1 = Math.max(state.dragCrop.x, pt.x);
    const y0 = Math.min(state.dragCrop.y, pt.y), y1 = Math.max(state.dragCrop.y, pt.y);
    if (x1 - x0 >= 3 && y1 - y0 >= 3) {
      els.xrMin.value = x0; els.xrMax.value = x1;
      els.yrMin.value = y0; els.yrMax.value = y1;
      syncControlUI();
    }
  });
  els.origCanvas.addEventListener("pointerup", () => {
    if (!state.dragCrop) return;
    state.dragCrop = null;
    executeEnhance();
  });

  // 2.5x hover magnifier over the baseline and enhanced canvases
  function renderLoupe(targetCanvas, e) {
    if (!state.loupeOn || !targetCanvas.width) {
      els.loupeLens.classList.add("hidden");
      return;
    }
    const rect = targetCanvas.getBoundingClientRect();
    if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) {
      els.loupeLens.classList.add("hidden");
      return;
    }
    const nx = (e.clientX - rect.left) / rect.width;
    const ny = (e.clientY - rect.top) / rect.height;
    const sx = nx * targetCanvas.width;
    const sy = ny * targetCanvas.height;

    const lensW = els.loupeCanvas.width;
    const zoom = 2.5;
    const sampleW = lensW / zoom;
    const lctx = els.loupeCanvas.getContext("2d");
    lctx.fillStyle = "#060708";
    lctx.fillRect(0, 0, lensW, lensW);
    lctx.imageSmoothingEnabled = false;
    lctx.drawImage(
      targetCanvas,
      sx - sampleW / 2, sy - sampleW / 2, sampleW, sampleW,
      0, 0, lensW, lensW
    );

    // center crosshair inside the loupe
    lctx.strokeStyle = "rgba(255, 90, 31, 0.55)";
    lctx.lineWidth = 1;
    lctx.beginPath();
    lctx.moveTo(lensW / 2 - 12, lensW / 2); lctx.lineTo(lensW / 2 + 12, lensW / 2);
    lctx.moveTo(lensW / 2, lensW / 2 - 12); lctx.lineTo(lensW / 2, lensW / 2 + 12);
    lctx.stroke();

    els.loupeLens.style.left = `${e.clientX}px`;
    els.loupeLens.style.top = `${e.clientY}px`;
    els.loupeLens.classList.remove("hidden");
  }

  [els.baseCanvas, els.enhCanvas].forEach((canvas) => {
    canvas.addEventListener("pointermove", (e) => renderLoupe(canvas, e));
    canvas.addEventListener("pointerleave", () => els.loupeLens.classList.add("hidden"));
  });

  els.btnLoupe.addEventListener("click", () => {
    state.loupeOn = !state.loupeOn;
    els.btnLoupe.classList.toggle("active", state.loupeOn);
    document.body.classList.toggle("loupe-active", state.loupeOn);
    if (!state.loupeOn) els.loupeLens.classList.add("hidden");
    showToast(state.loupeOn ? "2.5× Loupe active — hover Baseline or Enhanced to inspect pixels." : "Inspection loupe off.");
  });

  // split-screen before/after divider drag
  let draggingCmp = false;
  function updateCompare(clientX) {
    const r = els.cmpStage.getBoundingClientRect();
    const pct = Math.max(0, Math.min(100, ((clientX - r.left) / r.width) * 100));
    els.cmpClip.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    els.cmpDivider.style.left = `${pct}%`;
    els.comparePct.textContent = `${Math.round(pct)}%`;
  }
  els.cmpStage.addEventListener("pointerdown", (e) => {
    draggingCmp = true;
    els.cmpStage.setPointerCapture(e.pointerId);
    updateCompare(e.clientX);
  });
  els.cmpStage.addEventListener("pointermove", (e) => { if (draggingCmp) updateCompare(e.clientX); });
  els.cmpStage.addEventListener("pointerup", () => { draggingCmp = false; });

  // segmented button groups (upscale, deblur method, PSF type)
  els.upscaleGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.upscale = Number(btn.dataset.upscale);
    els.upscaleGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    markPresetChip(null);
    syncControlUI();
  });

  els.deblurMethodGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    els.deblur.value = btn.dataset.deblur;
    els.deblurMethodGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    markPresetChip(null);
    syncControlUI();
  });

  els.blurTypeGroup.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    els.blurType.value = btn.dataset.psf;
    els.blurTypeGroup.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    markPresetChip(null);
    syncControlUI();
  });

  // one-click preset buttons
  els.presetGrid.addEventListener("click", (e) => {
    const chip = e.target.closest(".preset-chip");
    if (!chip) return;
    const key = chip.dataset.preset;
    if (!PRESETS[key]) return;
    applyParams(PRESETS[key], true);
    markPresetChip(key);
    executeEnhance();
    showToast(`Applied ${chip.textContent} optical preset.`);
  });

  // double-click any slider to reset it to its default value
  document.querySelectorAll(".slider").forEach((sl) => {
    sl.addEventListener("dblclick", () => {
      if (sl.dataset.default !== undefined && !sl.disabled) {
        sl.value = sl.dataset.default;
        markPresetChip(null);
        syncControlUI();
      }
    });
  });

  // sync UI readouts whenever any slider or checkbox changes
  [
    els.xrMin, els.xrMax, els.yrMin, els.yrMax,
    els.denoise, els.autoGamma, els.gamma, els.brightness, els.contrast,
    els.blurSize, els.angle, els.iters, els.balance,
    els.clahe, els.sharpen, els.radius,
  ].forEach((input) => {
    input.addEventListener("input", () => { markPresetChip(null); syncControlUI(); });
    input.addEventListener("change", syncControlUI);
  });

  // tab switching and mobile controls drawer
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => setView(btn.dataset.view));
  });
  els.btnToggleControls.addEventListener("click", () => {
    els.controlsPanel.classList.toggle("mobile-open");
  });

  // file picker and full-window drag-and-drop upload
  els.fileInput.addEventListener("change", (e) => {
    if (e.target.files?.[0]) loadFile(e.target.files[0]);
    e.target.value = "";
  });

  window.addEventListener("dragenter", (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
    state.dragDepth++;
    els.globalDrop.classList.remove("hidden");
  });
  window.addEventListener("dragover", (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
  });
  window.addEventListener("dragleave", () => {
    state.dragDepth = Math.max(0, state.dragDepth - 1);
    if (state.dragDepth === 0) els.globalDrop.classList.add("hidden");
  });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    state.dragDepth = 0;
    els.globalDrop.classList.add("hidden");
    if (e.dataTransfer?.files?.[0]) loadFile(e.dataTransfer.files[0]);
  });

  // toolbar actions (demo, enhance, sweep, export, reset, shortcut)
  els.btnDemo.addEventListener("click", () => {
    loadSourceCanvas(generateDemoCanvas(), "demo_motion_plate.png", DEMO_PRESET, "motion_plate");
    showToast("Loaded synthetic motion-blurred demo plate.");
  });
  els.btnEnhance.addEventListener("click", executeEnhance);
  els.btnRunSweep.addEventListener("click", executeSweep);

  els.btnDownload.addEventListener("click", () => {
    if (!els.enhCanvas.width) return;
    const a = document.createElement("a");
    const stem = state.filename.replace(/\.[^.]+$/, "");
    a.download = `${stem}_optik_enhanced.png`;
    a.href = els.enhCanvas.toDataURL("image/png");
    a.click();
  });

  els.btnReset.addEventListener("click", () => {
    applyParams(DEFAULTS, false);
    markPresetChip(null);
    executeEnhance();
  });

  els.btnResetCrop.addEventListener("click", () => {
    els.xrMin.value = 0; els.xrMax.value = 100;
    els.yrMin.value = 0; els.yrMax.value = 100;
    syncControlUI();
    executeEnhance();
  });

  window.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && state.sourceCanvas) {
      e.preventDefault();
      executeEnhance();
    }
  });

  // start with the synthetic demo plate so the workspace isn't empty on load
  loadSourceCanvas(generateDemoCanvas(), "demo_motion_plate.png", DEMO_PRESET, "motion_plate");
})();
