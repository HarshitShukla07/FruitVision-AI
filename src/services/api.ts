import {
  DIPOperationParams,
  DIPProcessResponse,
  DIPOperationMeta,
  HistoryListResponse,
  AnalyticsSummaryResponse,
  ModelStatusResponse,
  ModelPredictionResult,
  FruitLibraryItem
} from '../types/fruitvision';
import sampleAppleImg from '../assets/images/sample_apple_studio_1796623654506.jpg';
import sampleOrangeImg from '../assets/images/sample_orange_studio_1796623656857.jpg';
import sampleMangoImg from '../assets/images/sample_mango_studio_1796623655679.jpg';
import sampleLowContrastPearImg from '../assets/images/sample_low_contrast_pear_1796625692133.jpg';
import sampleNoisyBananaImg from '../assets/images/sample_noisy_banana_1796625692977.jpg';
import samplePomegranateImg from '../assets/images/sample_pomegranate_morphology_1796630284795.jpg';
import sampleSpottedPearImg from '../assets/images/sample_spotted_pear_surface_1796630285436.jpg';

const ENV_API_BASE =
  typeof import.meta !== 'undefined' && (import.meta as any).env?.VITE_API_BASE_URL
    ? String((import.meta as any).env.VITE_API_BASE_URL).replace(/\/+$/, '')
    : '';

export const DEFAULT_API_BASE = ENV_API_BASE || '/api/v1';

function extractErrorMessage(errBody: any, fallback: string): string {
  if (!errBody) return fallback;
  if (typeof errBody === 'string') return errBody;
  if (typeof errBody.detail === 'string' && errBody.detail.trim()) return errBody.detail;
  if (errBody.detail && typeof errBody.detail === 'object') {
    if (typeof errBody.detail.message === 'string' && errBody.detail.message.trim()) {
      return errBody.detail.message;
    }
    if (typeof errBody.detail.error === 'string' && errBody.detail.error.trim()) {
      return errBody.detail.error;
    }
  }
  if (typeof errBody.message === 'string' && errBody.message.trim()) return errBody.message;
  return fallback;
}

function normalizeApiBase(raw: string | null | undefined): string {
  const trimmed = (raw || '').trim().replace(/\/+$/, '');
  if (!trimmed || trimmed === '/') return DEFAULT_API_BASE;
  if (typeof window !== 'undefined' && trimmed === window.location.origin) {
    return DEFAULT_API_BASE;
  }
  return trimmed;
}

export function getApiBaseUrl(): string {
  if (typeof window !== 'undefined') {
    const saved = localStorage.getItem('fruitvision_api_base');
    if (saved) {
      const normalized = normalizeApiBase(saved);
      if (normalized !== saved) {
        localStorage.setItem('fruitvision_api_base', normalized);
      }
      return normalized;
    }
  }
  return DEFAULT_API_BASE;
}

export function setApiBaseUrl(url: string): void {
  if (typeof window !== 'undefined') {
    localStorage.setItem('fruitvision_api_base', normalizeApiBase(url));
  }
}

export function resolveApiAssetUrl(url: string | undefined | null): string {
  if (!url) return '';
  if (/^https?:\/\//i.test(url) || url.startsWith('data:') || url.startsWith('blob:')) {
    return url;
  }
  const base = getApiBaseUrl();
  if (/^https?:\/\//i.test(base) && url.startsWith('/')) {
    try {
      const origin = new URL(base).origin;
      return `${origin}${url}`;
    } catch {
      return url;
    }
  }
  return url;
}

function normalizeProcessResponse(data: DIPProcessResponse): DIPProcessResponse {
  return {
    ...data,
    original_url: resolveApiAssetUrl(data.original_url),
    processed_url: resolveApiAssetUrl(data.processed_url),
    download_url: resolveApiAssetUrl(data.download_url),
  };
}


async function fetchWithApiFallback(
  endpoint: string,
  buildInit: () => RequestInit,
  retryOnTransient = false
): Promise<Response> {
  const base = getApiBaseUrl();
  let res = await fetch(`${base}${endpoint}`, buildInit());

  // If a stale/custom localStorage API base returned 404, fall back to same-origin /api/v1
  if (res.status === 404 && base !== '/api/v1') {
    const fallbackRes = await fetch(`/api/v1${endpoint}`, buildInit());
    if (fallbackRes.ok) {
      if (typeof window !== 'undefined') {
        localStorage.setItem('fruitvision_api_base', '/api/v1');
      }
      return fallbackRes;
    }
    res = fallbackRes;
  }

  // Handle brief dev-server restart races cleanly
  if (retryOnTransient && (res.status === 404 || res.status === 502 || res.status === 503 || res.status === 504)) {
    await new Promise((resolve) => setTimeout(resolve, 600));
    res = await fetch(`${getApiBaseUrl()}${endpoint}`, buildInit());
  }

  return res;
}

export async function checkHealth() {
  const base = getApiBaseUrl();
  const res = await fetch(`${base}/health`);
  if (!res.ok) throw new Error(`Health check failed: HTTP ${res.status}`);
  return res.json();
}

export async function getModelStatus(): Promise<ModelStatusResponse> {
  const base = getApiBaseUrl();
  const res = await fetch(`${base}/model/status`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Model status check failed: HTTP ${res.status}`);
  return res.json();
}

export async function reloadLocalModel(): Promise<ModelStatusResponse> {
  const base = getApiBaseUrl();
  const res = await fetch(`${base}/model/reload`, { method: 'POST' });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(extractErrorMessage(errBody, `Model reload failed (HTTP ${res.status})`));
  }
  return res.json();
}

export function notifyModelUpdated(): void {
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent('fruitvision-model-updated'));
  }
}

const UPLOAD_CHUNK_BYTES = 4 * 1024 * 1024; // 4 MB chunks stay well under Cloud Run's 32 MB proxy limit

export async function uploadTrainedModel(
  modelFile: File,
  classFile?: File | null,
  weightFiles: File[] = [],
  normalization?: '0_1' | '-1_1' | '0_255' | 'resnet50_caffe',
  onProgress?: (percent: number, stage: string) => void
): Promise<ModelStatusResponse> {
  const base = getApiBaseUrl();

  // Compute total chunks across model file + any weight shards
  const modelTotalChunks = Math.max(1, Math.ceil(modelFile.size / UPLOAD_CHUNK_BYTES));
  const weightChunkCounts = weightFiles.map((wf) => Math.max(1, Math.ceil(wf.size / UPLOAD_CHUNK_BYTES)));
  const grandTotalChunks = modelTotalChunks + weightChunkCounts.reduce((a, b) => a + b, 0);

  // Small single-request fast path (<= 4 MB total)
  const totalBytes = modelFile.size + (classFile?.size || 0) + weightFiles.reduce((a, f) => a + f.size, 0);
  if (totalBytes <= UPLOAD_CHUNK_BYTES) {
    onProgress?.(25, 'Uploading model file...');
    const formData = new FormData();
    formData.append('model_file', modelFile, modelFile.name);
    if (classFile) {
      formData.append('class_file', classFile, classFile.name);
    }
    for (const wf of weightFiles) {
      formData.append('weight_files', wf, wf.name);
    }
    if (normalization) {
      formData.append('normalization', normalization);
    }

    onProgress?.(60, 'Converting & verifying model weights...');
    const res = await fetch(`${base}/model/upload`, {
      method: 'POST',
      body: formData,
    });

    if (!res.ok) {
      const errBody = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
      throw new Error(errBody.detail || `Upload failed (HTTP ${res.status})`);
    }
    onProgress?.(100, 'Model ready!');
    return res.json();
  }

  // Chunked upload path for large .keras / .h5 / TF.js models (prevents HTTP 413)
  onProgress?.(2, 'Initializing chunked upload...');
  const initForm = new FormData();
  initForm.append('model_filename', modelFile.name);
  initForm.append('total_chunks', String(modelTotalChunks));
  if (normalization) initForm.append('normalization', normalization);
  if (classFile) initForm.append('class_file', classFile, classFile.name);

  const initRes = await fetch(`${base}/model/upload-chunk/init`, {
    method: 'POST',
    body: initForm,
  });
  if (!initRes.ok) {
    const errBody = await initRes.json().catch(() => ({ detail: `HTTP ${initRes.status}` }));
    throw new Error(errBody.detail || `Failed to initialize upload (HTTP ${initRes.status})`);
  }
  const { upload_id: uploadId } = await initRes.json();

  let uploadedCount = 0;

  // Upload model file in 4 MB slices
  for (let i = 0; i < modelTotalChunks; i++) {
    const start = i * UPLOAD_CHUNK_BYTES;
    const end = Math.min(modelFile.size, start + UPLOAD_CHUNK_BYTES);
    const slice = modelFile.slice(start, end);

    const chunkForm = new FormData();
    chunkForm.append('chunk', slice, `chunk_${i}.bin`);
    chunkForm.append('chunk_index', String(i));
    chunkForm.append('target', 'model');

    const pctBefore = Math.round((uploadedCount / grandTotalChunks) * 82) + 3;
    onProgress?.(pctBefore, `Uploading ${modelFile.name} (part ${i + 1} of ${modelTotalChunks})...`);

    const cRes = await fetch(`${base}/model/upload-chunk/${uploadId}`, {
      method: 'POST',
      body: chunkForm,
    });
    if (!cRes.ok) {
      const errBody = await cRes.json().catch(() => ({ detail: `HTTP ${cRes.status}` }));
      throw new Error(errBody.detail || `Chunk ${i + 1} upload failed (HTTP ${cRes.status})`);
    }
    uploadedCount++;
  }

  // Upload optional .bin weight shard files in 4 MB slices
  for (let wIdx = 0; wIdx < weightFiles.length; wIdx++) {
    const wf = weightFiles[wIdx];
    const wTotal = weightChunkCounts[wIdx];
    for (let i = 0; i < wTotal; i++) {
      const start = i * UPLOAD_CHUNK_BYTES;
      const end = Math.min(wf.size, start + UPLOAD_CHUNK_BYTES);
      const slice = wf.slice(start, end);

      const chunkForm = new FormData();
      chunkForm.append('chunk', slice, `w_${i}.bin`);
      chunkForm.append('chunk_index', String(i));
      chunkForm.append('total_chunks', String(wTotal));
      chunkForm.append('target', 'weight');
      chunkForm.append('filename', wf.name);

      const pct = Math.round((uploadedCount / grandTotalChunks) * 82) + 3;
      onProgress?.(pct, `Uploading ${wf.name} (part ${i + 1} of ${wTotal})...`);

      const cRes = await fetch(`${base}/model/upload-chunk/${uploadId}`, {
        method: 'POST',
        body: chunkForm,
      });
      if (!cRes.ok) {
        const errBody = await cRes.json().catch(() => ({ detail: `HTTP ${cRes.status}` }));
        throw new Error(errBody.detail || `Weight chunk upload failed (HTTP ${cRes.status})`);
      }
      uploadedCount++;
    }
  }

  // Finalize & convert model on server
  onProgress?.(90, 'Extracting .keras architecture & HDF5 weights (may take a few seconds)...');
  const completeRes = await fetch(`${base}/model/upload-chunk/${uploadId}/complete`, {
    method: 'POST',
  });
  if (!completeRes.ok) {
    const errBody = await completeRes.json().catch(() => ({ detail: `HTTP ${completeRes.status}` }));
    throw new Error(errBody.detail || `Model conversion failed (HTTP ${completeRes.status})`);
  }

  onProgress?.(100, 'Model activated!');
  return completeRes.json();
}

export async function uploadModelShards(weightFiles: File[]): Promise<ModelStatusResponse> {
  const base = getApiBaseUrl();
  const formData = new FormData();
  for (const wf of weightFiles) {
    formData.append('weight_files', wf, wf.name);
  }

  const res = await fetch(`${base}/model/upload-shards`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(errBody.detail || 'Failed to upload weight shard files');
  }

  return res.json();
}

export async function updateModelConfig(config: {
  normalization?: '0_1' | '-1_1' | '0_255' | 'resnet50_caffe';
  input_resolution?: [number, number, number];
}): Promise<ModelStatusResponse> {
  const base = getApiBaseUrl();
  const res = await fetch(`${base}/model/config`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(config),
  });

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(extractErrorMessage(errBody, 'Failed to update model configuration'));
  }

  return res.json();
}

export async function deleteTrainedModel(): Promise<ModelStatusResponse> {
  const base = getApiBaseUrl();
  const res = await fetch(`${base}/model`, { method: 'DELETE' });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(extractErrorMessage(errBody, 'Failed to remove trained model'));
  }
  return res.json();
}

export async function uploadClassLabels(classFile: File): Promise<ModelStatusResponse> {
  const base = getApiBaseUrl();
  const formData = new FormData();
  formData.append('class_file', classFile, classFile.name);

  const res = await fetch(`${base}/model/classes`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(extractErrorMessage(errBody, 'Failed to update class labels'));
  }

  return res.json();
}

export async function predictWithServerModel(
  file: File | Blob,
  filename = 'fruit.jpg'
): Promise<ModelPredictionResult> {
  const base = getApiBaseUrl();
  const formData = new FormData();
  formData.append('file', file, filename);

  const res = await fetch(`${base}/model/predict`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(extractErrorMessage(errBody, 'Model prediction failed'));
  }

  return res.json();
}

export async function getDIPOperations(): Promise<{ operations: DIPOperationMeta[] }> {
  const base = getApiBaseUrl();
  const res = await fetch(`${base}/dip/operations`);
  if (!res.ok) throw new Error(`Failed to load DIP operations: HTTP ${res.status}`);
  return res.json();
}

export async function processDIPImage(
  file: File | Blob,
  filename: string,
  operation: string,
  parameters: DIPOperationParams = {},
  fruitName = 'Unknown Fruit',
  notes = ''
): Promise<DIPProcessResponse> {
  const buildInit = (): RequestInit => {
    const formData = new FormData();
    formData.append('file', file, filename);
    formData.append('operation', operation);
    formData.append('parameters_json', JSON.stringify(parameters));
    formData.append('fruit_name', fruitName);
    formData.append('notes', notes);
    return { method: 'POST', body: formData };
  };

  const res = await fetchWithApiFallback('/dip/process', buildInit, true);

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(extractErrorMessage(errBody, 'Image processing failed'));
  }

  const data: DIPProcessResponse = await res.json();
  return normalizeProcessResponse(data);
}

export async function processDIPPipeline(
  file: File | Blob,
  filename: string,
  steps: Array<{ operation: string; parameters?: DIPOperationParams }>,
  options?: {
    fruitName?: string;
    notes?: string;
    noise_type?: 'none' | 'gaussian' | 'salt_pepper';
    noise_amount?: number;
  }
): Promise<DIPProcessResponse> {
  const buildInit = (): RequestInit => {
    const formData = new FormData();
    formData.append('file', file, filename);
    formData.append('steps_json', JSON.stringify(steps));
    formData.append('fruit_name', options?.fruitName || 'Unknown Fruit');
    formData.append('notes', options?.notes || '');
    if (options?.noise_type && options.noise_type !== 'none') {
      formData.append('noise_type', options.noise_type);
      if (options.noise_amount !== undefined) {
        formData.append('noise_amount', String(options.noise_amount));
      }
    }
    return { method: 'POST', body: formData };
  };

  const res = await fetchWithApiFallback('/dip/pipeline', buildInit, true);

  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
    throw new Error(extractErrorMessage(errBody, 'Pipeline processing failed'));
  }

  const data: DIPProcessResponse = await res.json();
  return normalizeProcessResponse(data);
}

export async function getHistory(params?: {
  q?: string;
  operation?: string;
  fruit?: string;
  page?: number;
  pageSize?: number;
}): Promise<HistoryListResponse> {
  const base = getApiBaseUrl();
  const searchParams = new URLSearchParams();
  if (params?.q) searchParams.set('q', params.q);
  if (params?.operation && params.operation !== 'all') searchParams.set('operation', params.operation);
  if (params?.fruit && params.fruit !== 'all') searchParams.set('fruit', params.fruit);
  if (params?.page) searchParams.set('page', String(params.page));
  if (params?.pageSize) searchParams.set('page_size', String(params.pageSize));

  const res = await fetch(`${base}/history?${searchParams.toString()}`);
  if (!res.ok) throw new Error(`Failed to fetch history: HTTP ${res.status}`);
  const data: HistoryListResponse = await res.json();
  return {
    ...data,
    records: (data.records || []).map((r) => ({
      ...r,
      original_url: resolveApiAssetUrl(r.original_url),
      processed_url: resolveApiAssetUrl(r.processed_url),
      download_url: r.download_url ? resolveApiAssetUrl(r.download_url) : undefined,
    })),
  };
}

export async function getRecordDetails(recordId: string) {
  const base = getApiBaseUrl();
  const res = await fetch(`${base}/history/${recordId}`);
  if (!res.ok) throw new Error(`Record not found: HTTP ${res.status}`);
  const data = await res.json();
  return {
    ...data,
    original_url: resolveApiAssetUrl(data.original_url),
    processed_url: resolveApiAssetUrl(data.processed_url),
    download_url: data.download_url ? resolveApiAssetUrl(data.download_url) : undefined,
  };
}

export async function deleteRecord(recordId: string) {
  const base = getApiBaseUrl();
  const res = await fetch(`${base}/history/${recordId}`, { method: 'DELETE' });
  if (!res.ok) throw new Error(`Failed to delete record: HTTP ${res.status}`);
  return res.json();
}

export async function clearAllHistory() {
  const base = getApiBaseUrl();
  const res = await fetch(`${base}/history/actions/clear`, { method: 'DELETE' });
  if (!res.ok) throw new Error(`Failed to clear history: HTTP ${res.status}`);
  return res.json();
}

export async function getAnalyticsSummary(): Promise<AnalyticsSummaryResponse> {
  const base = getApiBaseUrl();
  const res = await fetch(`${base}/analytics/summary`);
  if (!res.ok) throw new Error(`Failed to load analytics: HTTP ${res.status}`);
  return res.json();
}

// Curated fruit sample collection mapped to specific DIP demonstrations
export const FRUIT_LIBRARY: FruitLibraryItem[] = [
  {
    id: 'apple_edge',
    commonName: 'Red Apple',
    scientificName: 'Malus domestica',
    category: 'Edge Detection',
    sampleImageUrl: sampleAppleImg,
    typicalSkinColor: 'Clear outer boundary and stem for Canny and Sobel edge detection.',
    keyCharacteristics: 'Sharp circular outline with distinct stem and leaf edges.',
    recommendedOperations: ['canny_edge', 'sobel_edge', 'grayscale']
  },
  {
    id: 'orange_segmentation',
    commonName: 'Valencia Orange',
    scientificName: 'Citrus sinensis',
    category: 'Segmentation',
    sampleImageUrl: sampleOrangeImg,
    typicalSkinColor: 'Strong foreground separation against a plain background.',
    keyCharacteristics: 'Ideal for Otsu thresholding and binary mask extraction.',
    recommendedOperations: ['thresholding', 'segmentation', 'rgb_to_hsv']
  },
  {
    id: 'mango_colour',
    commonName: 'Alphonso Mango',
    scientificName: 'Mangifera indica',
    category: 'Colour Processing',
    sampleImageUrl: sampleMangoImg,
    typicalSkinColor: 'Visible yellow, orange, and red colour variations on the peel.',
    keyCharacteristics: 'Demonstrates RGB channel separation, HSV conversion, and grayscale luminance.',
    recommendedOperations: ['rgb_to_hsv', 'rgb_channels', 'grayscale']
  },
  {
    id: 'pear_low_contrast',
    commonName: 'Green Pear (Low Contrast)',
    scientificName: 'Pyrus communis',
    category: 'Contrast Enhancement',
    sampleImageUrl: sampleLowContrastPearImg,
    typicalSkinColor: 'Flat, low-contrast lighting to demonstrate CLAHE and contrast scaling.',
    keyCharacteristics: 'Narrow intensity histogram suited for contrast and gamma enhancement.',
    recommendedOperations: ['contrast_enhancement', 'histogram_equalization']
  },
  {
    id: 'banana_noisy',
    commonName: 'Yellow Banana (Noisy)',
    scientificName: 'Musa acuminata',
    category: 'Spatial Filtering',
    sampleImageUrl: sampleNoisyBananaImg,
    typicalSkinColor: 'Visible sensor noise to demonstrate Gaussian and median denoising.',
    keyCharacteristics: 'High-ISO grain across peel and background for spatial filter comparison.',
    recommendedOperations: ['gaussian_blur', 'median_filter']
  },
  {
    id: 'pomegranate_morphology',
    commonName: 'Halved Pomegranate',
    scientificName: 'Punica granatum',
    category: 'Morphological Processing',
    sampleImageUrl: samplePomegranateImg,
    typicalSkinColor: 'Distinct internal seed chambers and fine gaps for morphological closing and opening.',
    keyCharacteristics: 'Small cavities and textured regions suited for erosion, dilation, opening, and closing.',
    recommendedOperations: ['segmentation', 'thresholding', 'sobel_edge']
  },
  {
    id: 'spotted_pear_surface',
    commonName: 'Speckled Pear',
    scientificName: 'Pyrus communis',
    category: 'Surface Analysis',
    sampleImageUrl: sampleSpottedPearImg,
    typicalSkinColor: 'Natural brown peel speckles and fine skin texture variations.',
    keyCharacteristics: 'Clear surface texture suited for Sobel gradient mapping and local contrast analysis.',
    recommendedOperations: ['sobel_edge', 'histogram_equalization', 'contrast_enhancement']
  }
];

export async function fetchSampleImageAsBlob(url: string, fruitId = 'apple'): Promise<Blob> {
  try {
    const res = await fetch(url, { mode: 'cors' });
    if (res.ok) {
      return await res.blob();
    }
  } catch (err) {
    console.warn(`[FruitVision] External fetch for ${url} failed, generating botanical fallback canvas:`, err);
  }

  // Pure client-side synthetic fruit specimen fallback
  if (typeof document !== 'undefined') {
    const canvas = document.createElement('canvas');
    canvas.width = 400;
    canvas.height = 400;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      // Dark neutral photo studio background
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, 400, 400);

      // Determine colors based on fruit
      let baseColor = '#e11d48'; // red
      let secondaryColor = '#f59e0b'; // amber
      if (fruitId.includes('banana') || fruitId.includes('lemon')) {
        baseColor = '#facc15';
        secondaryColor = '#ca8a04';
      } else if (fruitId.includes('orange')) {
        baseColor = '#ea580c';
        secondaryColor = '#f97316';
      } else if (fruitId.includes('mango')) {
        baseColor = '#eab308';
        secondaryColor = '#ef4444';
      } else if (fruitId.includes('avocado')) {
        baseColor = '#15803d';
        secondaryColor = '#14532d';
      } else if (fruitId.includes('grape')) {
        baseColor = '#7e22ce';
        secondaryColor = '#4c1d95';
      }

      // Fruit body gradient
      const grad = ctx.createRadialGradient(180, 180, 20, 200, 200, 140);
      grad.addColorStop(0, '#ffffff');
      grad.addColorStop(0.3, secondaryColor);
      grad.addColorStop(0.8, baseColor);
      grad.addColorStop(1, '#020617');

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(200, 210, 120, 0, Math.PI * 2);
      ctx.fill();

      // Stem & Leaf
      ctx.fillStyle = '#78350f';
      ctx.fillRect(195, 75, 10, 30);
      ctx.fillStyle = '#16a34a';
      ctx.beginPath();
      ctx.ellipse(225, 90, 25, 12, Math.PI / 4, 0, Math.PI * 2);
      ctx.fill();

      return new Promise<Blob>((resolve) => {
        canvas.toBlob((blob) => {
          resolve(blob || new Blob([], { type: 'image/jpeg' }));
        }, 'image/jpeg', 0.95);
      });
    }
  }

  throw new Error('Could not produce sample fruit image');
}
