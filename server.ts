import express, { Request, Response } from 'express';
import { createServer as createViteServer } from 'vite';
import multer from 'multer';
import fs from 'fs';
import os from 'os';
import path from 'path';
import crypto from 'crypto';
import { fileURLToPath } from 'url';
import sharp from 'sharp';
import { DIPEngine } from './src/server/dipEngine.ts';
import { ModelManager, NormalizationMode } from './src/server/modelManager.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = process.env.PORT ? parseInt(process.env.PORT, 10) : 3000;

// Storage directories
const UPLOADS_DIR = path.resolve(__dirname, 'backend', 'uploads');
const PROCESSED_DIR = path.resolve(__dirname, 'backend', 'processed');
const RECORDS_FILE = path.resolve(__dirname, 'backend', 'fruitvision_records.json');

fs.mkdirSync(UPLOADS_DIR, { recursive: true });
fs.mkdirSync(PROCESSED_DIR, { recursive: true });

const modelManager = new ModelManager(__dirname);

// Analysis records repository in backend directory
interface AnalysisRecord {
  id: string;
  original_filename: string;
  fruit_name: string;
  fruit_variety: string;
  operation_type: string;
  parameters: Record<string, any>;
  original_file_path: string;
  processed_file_path: string;
  original_url: string;
  processed_url: string;
  download_url?: string;
  image_width: number;
  image_height: number;
  file_size_kb: number;
  execution_time_ms: number;
  mean_r: number;
  mean_g: number;
  mean_b: number;
  mean_luminance: number;
  contrast_score: number;
  segmented_area_ratio?: number;
  edge_pixel_density?: number;
  histogram_data: any;
  notes: string;
  status: string;
  created_at: string;
}

function loadRecords(): AnalysisRecord[] {
  try {
    if (fs.existsSync(RECORDS_FILE)) {
      const content = fs.readFileSync(RECORDS_FILE, 'utf-8');
      return JSON.parse(content);
    }
  } catch (err) {
    console.warn('[FruitVision] Could not load records file:', err);
  }
  return [];
}

function saveRecords(records: AnalysisRecord[]): void {
  try {
    fs.writeFileSync(RECORDS_FILE, JSON.stringify(records, null, 2), 'utf-8');
  } catch (err) {
    console.error('[FruitVision] Failed to write records:', err);
  }
}

// Multer in-memory storage for image uploads
const upload = multer({
  limits: { fileSize: 15 * 1024 * 1024 }, // 15 MB
  fileFilter: (req, file, cb) => {
    const allowed = ['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff'];
    const ext = path.extname(file.originalname).toLowerCase();
    if (allowed.includes(ext) || file.mimetype.startsWith('image/')) {
      cb(null, true);
    } else {
      cb(new Error(`Unsupported image format: ${ext}`));
    }
  },
});

// Multer in-memory storage for trained ML model files (.keras, .h5, model.json, class file, .bin shards)
const modelUpload = multer({
  limits: { fileSize: 250 * 1024 * 1024, files: 30 }, // Up to 250 MB for .keras / .h5 models
});

async function startServer() {
  const app = express();

  app.use(express.json());
  app.use(express.urlencoded({ extended: true }));

  // Helper router to mount same handlers under both /api/v1 and /api
  const apiRouter = express.Router();

  // 1. Health Endpoint
  apiRouter.get('/health', (req: Request, res: Response) => {
    res.json({
      status: 'healthy',
      service: 'FruitVision Backend',
      engine: 'Node.js + Sharp (libvips) & Pixel-Buffer DIP Engine',
      node_version: process.version,
      libvips_version: sharp.versions?.vips || 'installed',
      opencv_python_active: false,
      reference_python_backend: 'FastAPI + OpenCV >=4.9 (located in /backend)',
      version: '1.0.0',
      uptime_seconds: Math.round(process.uptime()),
    });
  });

  // 2. Model Status, Upload, Config, File Serving & Predict Endpoints
  apiRouter.get('/model/status', (req: Request, res: Response) => {
    res.json(modelManager.getStatus());
  });

  apiRouter.post('/model/reload', (req: Request, res: Response) => {
    modelManager.disposeCachedTfModel();
    res.json(modelManager.getStatus());
  });

  apiRouter.post(
    '/model/upload',
    modelUpload.fields([
      { name: 'model_file', maxCount: 1 },
      { name: 'class_file', maxCount: 1 },
      { name: 'weight_files', maxCount: 25 },
    ]),
    async (req: Request, res: Response) => {
      try {
        const files = req.files as Record<string, Express.Multer.File[]> | undefined;
        const modelFile = files?.model_file?.[0];
        const classFile = files?.class_file?.[0];
        const weightFiles = files?.weight_files || [];

        if (!modelFile) {
          return res.status(400).json({ detail: 'Model file (.keras, .h5, or .json) is required.' });
        }
        if (!classFile && !modelManager.loadStoredClasses()) {
          return res.status(400).json({ detail: 'Class labels file (class_file) is required.' });
        }

        const normRaw = req.body?.normalization as string | undefined;
        const normalizationOverride: NormalizationMode | undefined =
          normRaw && ['0_1', '-1_1', '0_255', 'resnet50_caffe'].includes(normRaw) ? (normRaw as NormalizationMode) : undefined;

        const status = await modelManager.saveUploadedModel({
          modelBuffer: modelFile.buffer,
          modelFilename: modelFile.originalname,
          classBuffer: classFile?.buffer,
          classFilename: classFile?.originalname,
          weightFiles: weightFiles.map((f) => ({ originalname: f.originalname, buffer: f.buffer })),
          normalizationOverride,
        });

        return res.json(status);
      } catch (err: any) {
        console.error('[FruitVision Model Upload Error]:', err);
        return res.status(400).json({ detail: err.message || 'Failed to upload model files.' });
      }
    }
  );

  // Chunked upload session store (avoids HTTP 413 on Cloud Run's 32 MB single-request limit)
  interface ChunkUploadSession {
    dir: string;
    modelFilename: string;
    totalChunks: number;
    normalization?: NormalizationMode;
    classFilename?: string;
    classPath?: string;
    weightFiles: Map<string, { totalChunks: number }>;
    createdAt: number;
  }
  const chunkSessions = new Map<string, ChunkUploadSession>();

  const cleanupStaleChunkSessions = () => {
    const cutoff = Date.now() - 30 * 60 * 1000;
    for (const [id, sess] of chunkSessions.entries()) {
      if (sess.createdAt < cutoff) {
        chunkSessions.delete(id);
        try {
          fs.rmSync(sess.dir, { recursive: true, force: true });
        } catch {
          // Ignore cleanup errors
        }
      }
    }
  };

  apiRouter.post(
    '/model/upload-chunk/init',
    modelUpload.single('class_file'),
    (req: Request, res: Response) => {
      try {
        cleanupStaleChunkSessions();
        const modelFilename = String(req.body?.model_filename || '').trim();
        const totalChunks = Number(req.body?.total_chunks || 0);
        if (!modelFilename || !Number.isInteger(totalChunks) || totalChunks < 1 || totalChunks > 200) {
          return res.status(400).json({ detail: 'Invalid chunk upload initialization parameters.' });
        }

        const classFile = req.file;
        if (!classFile && !modelManager.loadStoredClasses()) {
          return res.status(400).json({ detail: 'Class labels file (class_file) is required.' });
        }

        const normRaw = req.body?.normalization as string | undefined;
        const normalization: NormalizationMode | undefined =
          normRaw && ['0_1', '-1_1', '0_255', 'resnet50_caffe'].includes(normRaw) ? (normRaw as NormalizationMode) : undefined;

        const uploadId = crypto.randomUUID();
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), `fv-upload-${uploadId.slice(0, 8)}-`));

        let classPath: string | undefined;
        if (classFile) {
          classPath = path.join(dir, 'class_file');
          fs.writeFileSync(classPath, classFile.buffer);
        }

        chunkSessions.set(uploadId, {
          dir,
          modelFilename,
          totalChunks,
          normalization,
          classFilename: classFile?.originalname,
          classPath,
          weightFiles: new Map(),
          createdAt: Date.now(),
        });

        return res.json({ upload_id: uploadId });
      } catch (err: any) {
        return res.status(400).json({ detail: err.message || 'Failed to initialize chunked upload.' });
      }
    }
  );

  apiRouter.post(
    '/model/upload-chunk/:uploadId',
    modelUpload.single('chunk'),
    (req: Request, res: Response) => {
      try {
        const sess = chunkSessions.get(req.params.uploadId);
        if (!sess) {
          return res.status(404).json({ detail: 'Upload session expired or not found. Please retry.' });
        }
        const chunkFile = req.file;
        const chunkIndex = Number(req.body?.chunk_index);
        const target = String(req.body?.target || 'model');

        if (!chunkFile || !Number.isInteger(chunkIndex) || chunkIndex < 0) {
          return res.status(400).json({ detail: 'Missing chunk binary or invalid chunk_index.' });
        }

        if (target === 'weight') {
          const safeName = path.basename(String(req.body?.filename || 'weights.bin'));
          const totalWChunks = Math.max(1, Number(req.body?.total_chunks || 1));
          sess.weightFiles.set(safeName, { totalChunks: totalWChunks });
          const wPath = path.join(sess.dir, `w_${safeName}_${String(chunkIndex).padStart(5, '0')}`);
          fs.writeFileSync(wPath, chunkFile.buffer);
        } else {
          const cPath = path.join(sess.dir, `m_${String(chunkIndex).padStart(5, '0')}`);
          fs.writeFileSync(cPath, chunkFile.buffer);
        }

        return res.json({ ok: true, chunk_index: chunkIndex });
      } catch (err: any) {
        return res.status(400).json({ detail: err.message || 'Failed to save upload chunk.' });
      }
    }
  );

  apiRouter.post('/model/upload-chunk/:uploadId/complete', async (req: Request, res: Response) => {
    const uploadId = req.params.uploadId;
    const sess = chunkSessions.get(uploadId);
    if (!sess) {
      return res.status(404).json({ detail: 'Upload session expired or not found. Please retry.' });
    }

    try {
      // Assemble model file chunks in exact order
      const modelParts: Buffer[] = [];
      for (let i = 0; i < sess.totalChunks; i++) {
        const cPath = path.join(sess.dir, `m_${String(i).padStart(5, '0')}`);
        if (!fs.existsSync(cPath)) {
          return res.status(400).json({ detail: `Missing uploaded chunk ${i + 1} of ${sess.totalChunks}.` });
        }
        modelParts.push(fs.readFileSync(cPath));
      }
      const modelBuffer = Buffer.concat(modelParts);

      // Assemble optional class file
      const classBuffer = sess.classPath && fs.existsSync(sess.classPath)
        ? fs.readFileSync(sess.classPath)
        : undefined;

      // Assemble optional .bin weight files
      const weightFiles: Array<{ originalname: string; buffer: Buffer }> = [];
      for (const [wName, wInfo] of sess.weightFiles.entries()) {
        const wParts: Buffer[] = [];
        for (let i = 0; i < wInfo.totalChunks; i++) {
          const wp = path.join(sess.dir, `w_${wName}_${String(i).padStart(5, '0')}`);
          if (fs.existsSync(wp)) wParts.push(fs.readFileSync(wp));
        }
        if (wParts.length > 0) {
          weightFiles.push({ originalname: wName, buffer: Buffer.concat(wParts) });
        }
      }

      const status = await modelManager.saveUploadedModel({
        modelBuffer,
        modelFilename: sess.modelFilename,
        classBuffer,
        classFilename: sess.classFilename,
        weightFiles,
        normalizationOverride: sess.normalization,
      });

      return res.json(status);
    } catch (err: any) {
      console.error('[FruitVision Chunked Model Upload Error]:', err);
      return res.status(400).json({ detail: err.message || 'Failed to finalize model upload.' });
    } finally {
      chunkSessions.delete(uploadId);
      try {
        fs.rmSync(sess.dir, { recursive: true, force: true });
      } catch {
        // Ignore temp cleanup errors
      }
    }
  });

  apiRouter.post(
    '/model/upload-shards',
    modelUpload.array('weight_files', 25),
    (req: Request, res: Response) => {
      try {
        const weightFiles = (req.files as Express.Multer.File[]) || [];
        if (weightFiles.length === 0) {
          return res.status(400).json({ detail: 'Please select at least one .bin weight shard file.' });
        }
        const status = modelManager.addWeightShards(
          weightFiles.map((f) => ({ originalname: f.originalname, buffer: f.buffer }))
        );
        return res.json(status);
      } catch (err: any) {
        return res.status(400).json({ detail: err.message || 'Failed to upload weight shards.' });
      }
    }
  );

  apiRouter.patch('/model/config', (req: Request, res: Response) => {
    try {
      const { normalization, input_resolution } = req.body || {};
      const status = modelManager.updateConfig({ normalization, input_resolution });
      return res.json(status);
    } catch (err: any) {
      return res.status(400).json({ detail: err.message || 'Failed to update model config.' });
    }
  });

  apiRouter.post(
    '/model/classes',
    modelUpload.single('class_file'),
    (req: Request, res: Response) => {
      try {
        const classFile = req.file;
        if (!classFile) {
          return res.status(400).json({ detail: 'Class labels file (.json, .txt, or .csv) is required.' });
        }
        const status = modelManager.updateClassLabels(classFile.buffer, classFile.originalname);
        return res.json(status);
      } catch (err: any) {
        return res.status(400).json({ detail: err.message || 'Failed to update class labels.' });
      }
    }
  );

  apiRouter.delete('/model', (req: Request, res: Response) => {
    const clearAll = req.query.clear_classes === 'true';
    modelManager.clearModelFiles(!clearAll);
    return res.json(modelManager.getStatus());
  });

  apiRouter.get('/model/files/*', (req: Request, res: Response) => {
    const requestedPath = req.params[0] || '';
    const resolved = modelManager.resolveModelFilePath(requestedPath);
    if (!resolved) {
      return res.status(404).json({ detail: `Model file not found: ${requestedPath}` });
    }
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
    res.setHeader('Access-Control-Allow-Origin', '*');
    if (resolved.endsWith('.json')) {
      res.setHeader('Content-Type', 'application/json');
    } else if (resolved.endsWith('.bin')) {
      res.setHeader('Content-Type', 'application/octet-stream');
    }
    return res.sendFile(resolved);
  });

  apiRouter.post('/model/predict', upload.single('file'), async (req: Request, res: Response) => {
    const status = modelManager.getStatus();
    if (!status.is_trained) {
      return res.status(503).json({
        error: 'MODEL_NOT_LOADED',
        message:
          status.missing_weight_files && status.missing_weight_files.length > 0
            ? `Model is missing required weight shard(s): ${status.missing_weight_files.join(', ')}`
            : 'Model not loaded',
        is_trained: false,
        status: status.status,
      });
    }

    if (!req.file) {
      return res.status(400).json({ detail: 'No fruit image file uploaded for prediction.' });
    }

    try {
      const prediction = await modelManager.predictModel(req.file.buffer);
      return res.json(prediction);
    } catch (err: any) {
      console.error('[FruitVision Model Predict Error]:', err);
      return res.status(400).json({ detail: err.message || 'Prediction failed.' });
    }
  });

  // 3. Supported DIP Operations
  apiRouter.get('/dip/operations', (req: Request, res: Response) => {
    res.json({
      operations: [
        {
          id: 'grayscale',
          name: 'Grayscale Conversion',
          description: 'Transforms RGB chromatic image into 8-bit luminance representation.',
          category: 'Color Space',
          params: [
            { name: 'grayscale_mode', type: 'select', options: ['standard', 'luminosity', 'desaturate'], default: 'standard' },
          ],
        },
        {
          id: 'rgb_channels',
          name: 'RGB Channel Decomposition',
          description: 'Isolates discrete Red, Green, or Blue spectral bands to study fruit skin ripeness.',
          category: 'Color Space',
          params: [
            { name: 'isolated_channel', type: 'select', options: ['red', 'green', 'blue', 'all_split'], default: 'red' },
          ],
        },
        {
          id: 'gaussian_blur',
          name: 'Gaussian Spatial Smoothing',
          description: '2D Gaussian convolution kernel to suppress high-frequency sensor noise.',
          category: 'Spatial Filtering',
          params: [
            { name: 'gaussian_kernel_size', type: 'slider', min: 3, max: 31, step: 2, default: 5 },
            { name: 'gaussian_sigma', type: 'slider', min: 0.1, max: 10.0, step: 0.1, default: 1.5 },
          ],
        },
        {
          id: 'median_filter',
          name: 'Median Non-Linear Filtering',
          description: 'Eliminates impulsive salt-and-pepper artifacts and blemish noise.',
          category: 'Spatial Filtering',
          params: [
            { name: 'median_kernel_size', type: 'slider', min: 3, max: 25, step: 2, default: 5 },
          ],
        },
        {
          id: 'histogram_equalization',
          name: 'Histogram Equalization & CLAHE',
          description: 'Flattens cumulative distribution function across luminance to enhance low-contrast textures.',
          category: 'Enhancement',
          params: [
            { name: 'hist_method', type: 'select', options: ['clahe', 'global'], default: 'clahe' },
            { name: 'clahe_clip_limit', type: 'slider', min: 1.0, max: 8.0, step: 0.5, default: 2.5 },
            { name: 'clahe_grid_size', type: 'slider', min: 4, max: 16, step: 2, default: 8 },
          ],
        },
        {
          id: 'contrast_enhancement',
          name: 'Linear Contrast & Gamma Correction',
          description: 'Adjusts dynamic range via affine mapping (alpha * I + beta) and power-law gamma curves.',
          category: 'Enhancement',
          params: [
            { name: 'contrast_alpha', type: 'slider', min: 0.5, max: 2.5, step: 0.1, default: 1.2 },
            { name: 'brightness_beta', type: 'slider', min: -80, max: 80, step: 5, default: 10 },
            { name: 'gamma', type: 'slider', min: 0.2, max: 2.5, step: 0.1, default: 1.0 },
          ],
        },
        {
          id: 'thresholding',
          name: 'Binarization & Thresholding',
          description: "Segments fruit from background via Otsu's intra-class variance minimization.",
          category: 'Segmentation',
          params: [
            { name: 'threshold_type', type: 'select', options: ['otsu', 'binary', 'binary_inv', 'adaptive_gaussian'], default: 'otsu' },
            { name: 'threshold_val', type: 'slider', min: 0, max: 255, step: 1, default: 127 },
            { name: 'threshold_max_val', type: 'slider', min: 128, max: 255, step: 1, default: 255 },
          ],
        },
        {
          id: 'canny_edge',
          name: 'Canny Edge Detection',
          description: 'Multi-stage edge detector computing directional gradients and hysteresis.',
          category: 'Feature Extraction',
          params: [
            { name: 'canny_thresh1', type: 'slider', min: 10, max: 200, step: 5, default: 80 },
            { name: 'canny_thresh2', type: 'slider', min: 20, max: 250, step: 5, default: 160 },
          ],
        },
        {
          id: 'sobel_edge',
          name: 'Sobel Edge Detection',
          description: 'First-order spatial gradient operator computing horizontal (Gx), vertical (Gy), or combined edge magnitude.',
          category: 'Feature Extraction',
          params: [
            { name: 'sobel_direction', type: 'select', options: ['magnitude', 'x', 'y'], default: 'magnitude' },
            { name: 'sobel_threshold', type: 'slider', min: 0, max: 200, step: 5, default: 0 },
            { name: 'sobel_ksize', type: 'select', options: [3, 5], default: 3 },
          ],
        },
        {
          id: 'rgb_to_hsv',
          name: 'HSV Cylindrical Transformation',
          description: 'Projects RGB into Hue, Saturation, and Value components.',
          category: 'Color Space',
          params: [
            { name: 'hsv_component', type: 'select', options: ['full', 'hue', 'saturation', 'value'], default: 'full' },
          ],
        },
        {
          id: 'segmentation',
          name: 'Fruit Morphological Segmentation',
          description: 'Extracts fruit silhouette using thresholding and morphological erosion, dilation, opening, closing, or gradient.',
          category: 'Segmentation',
          params: [
            { name: 'seg_method', type: 'select', options: ['otsu_morphology', 'manual_threshold', 'color_range_hsv'], default: 'otsu_morphology' },
            { name: 'morph_mode', type: 'select', options: ['opening_closing', 'opening', 'closing', 'erosion', 'dilation', 'gradient'], default: 'opening_closing' },
            { name: 'morph_kernel_size', type: 'slider', min: 3, max: 15, step: 2, default: 5 },
          ],
        },
      ],
    });
  });

  // 4. DIP Process Endpoint
  apiRouter.post('/dip/process', upload.single('file'), async (req: Request, res: Response) => {
    try {
      if (!req.file) {
        return res.status(400).json({ detail: 'No image file uploaded' });
      }

      const operation = (req.body.operation || 'grayscale').toLowerCase();
      let params = {};
      try {
        if (req.body.parameters_json) {
          params = JSON.parse(req.body.parameters_json);
        }
      } catch {
        params = {};
      }

      const fruitName = req.body.fruit_name || 'Unknown Fruit';
      const fruitVariety = req.body.fruit_variety || '';
      const notes = req.body.notes || '';

      const t0 = Date.now();

      // Execute DIP Operation
      const dipResult = await DIPEngine.processOperation(req.file.buffer, operation, params);
      const executionTimeMs = Number((Date.now() - t0).toFixed(2));

      // Save files to disk
      const recordId = crypto.randomUUID();
      const ext = path.extname(req.file.originalname) || '.jpg';
      const origFilename = `${recordId}_orig${ext}`;
      const procFilename = `${recordId}_proc_${operation}.jpg`;

      const origPath = path.join(UPLOADS_DIR, origFilename);
      const procPath = path.join(PROCESSED_DIR, procFilename);

      fs.writeFileSync(origPath, dipResult.effectiveInputBuffer);
      fs.writeFileSync(procPath, dipResult.processedBuffer);

      const origUrl = `/api/v1/dip/files/uploads/${origFilename}`;
      const procUrl = `/api/v1/dip/files/processed/${procFilename}`;
      const downloadUrl = `/api/v1/dip/download/${procFilename}`;

      const newRecord: AnalysisRecord = {
        id: recordId,
        original_filename: req.file.originalname,
        fruit_name: fruitName,
        fruit_variety: fruitVariety,
        operation_type: operation,
        parameters: dipResult.appliedParams,
        original_file_path: origPath,
        processed_file_path: procPath,
        original_url: origUrl,
        processed_url: procUrl,
        download_url: downloadUrl,
        image_width: dipResult.procStats.width,
        image_height: dipResult.procStats.height,
        file_size_kb: Number((req.file.size / 1024).toFixed(1)),
        execution_time_ms: executionTimeMs,
        mean_r: dipResult.procStats.mean_rgb[0],
        mean_g: dipResult.procStats.mean_rgb[1],
        mean_b: dipResult.procStats.mean_rgb[2],
        mean_luminance: dipResult.procStats.brightness_perceived,
        contrast_score: dipResult.procStats.contrast_michelson,
        segmented_area_ratio: dipResult.procStats.segmented_coverage_percent,
        edge_pixel_density: dipResult.procStats.edge_pixel_density,
        histogram_data: dipResult.histogram,
        notes,
        status: 'completed',
        created_at: new Date().toISOString(),
      };

      const records = loadRecords();
      records.unshift(newRecord);
      saveRecords(records);

      return res.json({
        record_id: recordId,
        operation,
        original_url: origUrl,
        processed_url: procUrl,
        download_url: downloadUrl,
        execution_time_ms: executionTimeMs,
        original_stats: dipResult.origStats,
        processed_stats: dipResult.procStats,
        parameters_applied: dipResult.appliedParams,
        original_histogram: dipResult.originalHistogram,
        histogram: dipResult.histogram,
        fruit_name: fruitName,
        notes,
        timestamp: newRecord.created_at,
      });
    } catch (err: any) {
      console.error('[FruitVision DIP Error]:', err);
      return res.status(500).json({ detail: err.message || 'Image processing failed' });
    }
  });

  // 4b. Sequential DIP Pipeline Endpoint
  apiRouter.post('/dip/pipeline', upload.single('file'), async (req: Request, res: Response) => {
    try {
      if (!req.file) {
        return res.status(400).json({ detail: 'No image file uploaded' });
      }

      let steps: Array<{ operation: string; parameters?: Record<string, any> }> = [];
      try {
        steps = JSON.parse(req.body.steps_json || '[]');
      } catch {
        return res.status(400).json({ detail: 'Invalid steps_json payload' });
      }

      if (!Array.isArray(steps) || steps.length === 0) {
        return res.status(400).json({ detail: 'Pipeline requires at least one DIP operation step.' });
      }

      const noiseType = (req.body.noise_type as 'none' | 'gaussian' | 'salt_pepper') || 'none';
      const noiseAmount = req.body.noise_amount ? Number(req.body.noise_amount) : undefined;
      const fruitName = req.body.fruit_name || 'Unknown Fruit';
      const notes = req.body.notes || '';

      const t0 = Date.now();
      const pipeResult = await DIPEngine.processPipeline(req.file.buffer, steps, {
        noise_type: noiseType,
        noise_amount: noiseAmount,
      });
      const executionTimeMs = Number((Date.now() - t0).toFixed(2));

      const recordId = crypto.randomUUID();
      const ext = path.extname(req.file.originalname) || '.jpg';
      const origFilename = `${recordId}_orig${ext}`;
      const procFilename = `${recordId}_proc_pipeline.jpg`;

      const origPath = path.join(UPLOADS_DIR, origFilename);
      const procPath = path.join(PROCESSED_DIR, procFilename);

      fs.writeFileSync(origPath, pipeResult.effectiveInputBuffer);
      fs.writeFileSync(procPath, pipeResult.processedBuffer);

      const origUrl = `/api/v1/dip/files/uploads/${origFilename}`;
      const procUrl = `/api/v1/dip/files/processed/${procFilename}`;
      const downloadUrl = `/api/v1/dip/download/${procFilename}`;

      const lastOp = pipeResult.stepsExecuted[pipeResult.stepsExecuted.length - 1]?.operation || 'pipeline';
      const pipelineSummaryLabel = pipeResult.stepsExecuted.map((s) => s.operation).join(' -> ');

      const newRecord: AnalysisRecord = {
        id: recordId,
        original_filename: req.file.originalname,
        fruit_name: fruitName,
        fruit_variety: '',
        operation_type: lastOp,
        parameters: {
          pipeline: pipelineSummaryLabel,
          steps: pipeResult.stepsExecuted,
          ...(noiseType !== 'none' ? { input_noise: noiseType, noise_amount: noiseAmount } : {}),
        },
        original_file_path: origPath,
        processed_file_path: procPath,
        original_url: origUrl,
        processed_url: procUrl,
        download_url: downloadUrl,
        image_width: pipeResult.procStats.width,
        image_height: pipeResult.procStats.height,
        file_size_kb: Number((req.file.size / 1024).toFixed(1)),
        execution_time_ms: executionTimeMs,
        mean_r: pipeResult.procStats.mean_rgb[0],
        mean_g: pipeResult.procStats.mean_rgb[1],
        mean_b: pipeResult.procStats.mean_rgb[2],
        mean_luminance: pipeResult.procStats.brightness_perceived,
        contrast_score: pipeResult.procStats.contrast_michelson,
        segmented_area_ratio: pipeResult.procStats.segmented_coverage_percent,
        edge_pixel_density: pipeResult.procStats.edge_pixel_density,
        histogram_data: pipeResult.histogram,
        notes: notes || `Pipeline: ${pipelineSummaryLabel}`,
        status: 'completed',
        created_at: new Date().toISOString(),
      };

      const records = loadRecords();
      records.unshift(newRecord);
      saveRecords(records);

      return res.json({
        record_id: recordId,
        operation: 'pipeline',
        original_url: origUrl,
        processed_url: procUrl,
        download_url: downloadUrl,
        execution_time_ms: executionTimeMs,
        original_stats: pipeResult.origStats,
        processed_stats: pipeResult.procStats,
        parameters_applied: { pipeline: pipelineSummaryLabel },
        original_histogram: pipeResult.originalHistogram,
        histogram: pipeResult.histogram,
        steps_executed: pipeResult.stepsExecuted,
        fruit_name: fruitName,
        notes: newRecord.notes,
        timestamp: newRecord.created_at,
      });
    } catch (err: any) {
      console.error('[FruitVision Pipeline Error]:', err);
      return res.status(500).json({ detail: err.message || 'Pipeline processing failed' });
    }
  });

  // 5. File Serving and Direct Downloads
  apiRouter.get('/dip/files/:category/:filename', (req: Request, res: Response) => {
    const { category, filename } = req.params;
    const safeName = path.basename(filename);
    const baseDir = category === 'uploads' ? UPLOADS_DIR : PROCESSED_DIR;
    const filePath = path.join(baseDir, safeName);

    if (!fs.existsSync(filePath)) {
      return res.status(404).json({ detail: 'Image not found' });
    }
    return res.sendFile(filePath);
  });

  apiRouter.get('/dip/download/:filename', (req: Request, res: Response) => {
    const safeName = path.basename(req.params.filename);
    const filePath = path.join(PROCESSED_DIR, safeName);

    if (!fs.existsSync(filePath)) {
      return res.status(404).json({ detail: 'File not found' });
    }
    return res.download(filePath, `fruitvision_${safeName}`);
  });

  // 6. History Endpoints
  apiRouter.get('/history', (req: Request, res: Response) => {
    const q = (req.query.q as string)?.toLowerCase();
    const op = req.query.operation as string;
    const fruit = (req.query.fruit as string)?.toLowerCase();
    const page = parseInt(req.query.page as string, 10) || 1;
    const pageSize = parseInt(req.query.page_size as string, 10) || 10;

    let records = loadRecords();

    if (q) {
      records = records.filter(
        (r) =>
          r.fruit_name.toLowerCase().includes(q) ||
          r.operation_type.toLowerCase().includes(q) ||
          r.original_filename.toLowerCase().includes(q)
      );
    }

    if (op && op !== 'all') {
      records = records.filter((r) => r.operation_type === op);
    }

    if (fruit && fruit !== 'all') {
      records = records.filter((r) => r.fruit_name.toLowerCase().includes(fruit));
    }

    const total = records.length;
    const start = (page - 1) * pageSize;
    const pageRecords = records.slice(start, start + pageSize);

    return res.json({
      total_count: total,
      page,
      page_size: pageSize,
      records: pageRecords,
    });
  });

  apiRouter.get('/history/:id', (req: Request, res: Response) => {
    const records = loadRecords();
    const record = records.find((r) => r.id === req.params.id);
    if (!record) {
      return res.status(404).json({ detail: 'Record not found' });
    }
    const fallbackDownload = record.processed_file_path
      ? `/api/v1/dip/download/${path.basename(record.processed_file_path)}`
      : record.processed_url;
    return res.json({
      ...record,
      download_url: record.download_url || fallbackDownload,
    });
  });

  apiRouter.delete('/history/:id', (req: Request, res: Response) => {
    let records = loadRecords();
    records = records.filter((r) => r.id !== req.params.id);
    saveRecords(records);
    return res.json({ message: 'Record deleted successfully', id: req.params.id });
  });

  apiRouter.delete('/history/actions/clear', (req: Request, res: Response) => {
    saveRecords([]);
    return res.json({ message: 'History cleared successfully' });
  });

  // 7. Analytics Summary Endpoint
  apiRouter.get('/analytics/summary', (req: Request, res: Response) => {
    const records = loadRecords();
    const total = records.length;

    if (total === 0) {
      return res.json({
        total_analyses: 0,
        unique_fruits_processed: 0,
        avg_execution_time_ms: 0.0,
        most_used_operation: 'None yet',
        operation_breakdown: [],
        fruit_distribution: [],
        daily_trend: [],
        color_channel_averages: { mean_r: 0, mean_g: 0, mean_b: 0, mean_luminance: 0 },
        segmentation_coverage_avg: 0,
      });
    }

    // Average execution time
    const avgExec = records.reduce((acc, r) => acc + (r.execution_time_ms || 0), 0) / total;

    // Operation counts
    const opMap: Record<string, number> = {};
    records.forEach((r) => {
      opMap[r.operation_type] = (opMap[r.operation_type] || 0) + 1;
    });
    const opBreakdown = Object.entries(opMap)
      .map(([name, count]) => ({ name, count }))
      .sort((a, b) => b.count - a.count);

    // Fruit counts
    const fruitMap: Record<string, number> = {};
    records.forEach((r) => {
      const fn = r.fruit_name || 'Unknown';
      fruitMap[fn] = (fruitMap[fn] || 0) + 1;
    });
    const fruitDistribution = Object.entries(fruitMap)
      .map(([name, count]) => ({ name, count }))
      .sort((a, b) => b.count - a.count);

    // Color channel averages
    const avgR = records.reduce((acc, r) => acc + (r.mean_r || 0), 0) / total;
    const avgG = records.reduce((acc, r) => acc + (r.mean_g || 0), 0) / total;
    const avgB = records.reduce((acc, r) => acc + (r.mean_b || 0), 0) / total;
    const avgLum = records.reduce((acc, r) => acc + (r.mean_luminance || 0), 0) / total;

    // Segmentation coverage average
    const segRecords = records.filter((r) => r.segmented_area_ratio !== undefined && r.segmented_area_ratio !== null);
    const avgSeg = segRecords.length > 0
      ? segRecords.reduce((acc, r) => acc + (r.segmented_area_ratio || 0), 0) / segRecords.length
      : 0;

    // Daily trend
    const recent = records.slice(0, 15).reverse();
    const dailyTrend = recent.map((r) => {
      const d = r.created_at ? new Date(r.created_at) : new Date();
      return {
        timestamp: d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
        date: d.toLocaleDateString([], { month: 'short', day: 'numeric' }),
        execution_ms: r.execution_time_ms,
        operation: r.operation_type,
      };
    });

    return res.json({
      total_analyses: total,
      unique_fruits_processed: Object.keys(fruitMap).length,
      avg_execution_time_ms: Number(avgExec.toFixed(2)),
      most_used_operation: opBreakdown[0]?.name || 'None',
      operation_breakdown: opBreakdown,
      fruit_distribution: fruitDistribution,
      daily_trend: dailyTrend,
      color_channel_averages: {
        mean_r: Number(avgR.toFixed(1)),
        mean_g: Number(avgG.toFixed(1)),
        mean_b: Number(avgB.toFixed(1)),
        mean_luminance: Number(avgLum.toFixed(1)),
      },
      segmentation_coverage_avg: Number(avgSeg.toFixed(2)),
    });
  });

  // Mount API router under /api/v1, /v1, and /api for full path resilience
  app.use('/api/v1', apiRouter);
  app.use('/v1', apiRouter);
  app.use('/api', apiRouter);
  // Safety alias for unprefixed /dip/* requests (does not overlap with SPA /dip-lab route)
  app.use('/dip', (req: Request, res: Response, next) => {
    req.url = `/dip${req.url}`;
    apiRouter(req, res, next);
  });

  // Vite development middlewares
  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(path.resolve(__dirname, 'dist')));
    app.get('*', (req: Request, res: Response) => {
      res.sendFile(path.resolve(__dirname, 'dist', 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[FruitVision AI] Full-Stack DIP Server running at http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('[FruitVision AI] Server bootstrap failed:', err);
  process.exit(1);
});
