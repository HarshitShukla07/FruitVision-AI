import fs from 'fs';
import path from 'path';
import sharp from 'sharp';
import * as tf from '@tensorflow/tfjs';
import { convertKerasModelToTfjs, isKerasBinaryBuffer } from './kerasConverter.ts';
import { registerKeras3CustomLayers } from '../shared/keras3CustomLayers.ts';

export type NormalizationMode = '0_1' | '-1_1' | '0_255' | 'resnet50_caffe';
export type ModelFormatType =
  | 'tfjs-layers'
  | 'tfjs-graph'
  | 'custom-json-linear'
  | 'custom-json-mlp'
  | 'custom-json-centroids'
  | 'custom-json-knn'
  | 'unknown';

export interface StoredModelMetadata {
  is_trained: boolean;
  model_format: ModelFormatType;
  architecture: string;
  model_filename: string;
  class_filename: string;
  classes: string[];
  input_resolution: [number, number, number];
  channels_first?: boolean;
  normalization: NormalizationMode;
  required_weight_files: string[];
  stored_weight_files: string[];
  uploaded_at: string;
  validation_accuracy?: number | null;
  validation_loss?: number | null;
  custom_feature_mode?: string;
}

export interface ParsedClassResult {
  classes: string[];
  validation_accuracy?: number | null;
  validation_loss?: number | null;
}

const DEFAULT_TARGET_CLASSES = [
  'Apple (Honeycrisp / Gala)',
  'Banana (Cavendish)',
  'Orange (Valencia / Navel)',
  'Mango (Alphonso / Kent)',
  'Strawberry (Garden)',
  'Grape (Red Globe / Concord)',
  'Avocado (Hass)',
  'Watermelon (Crimson Sweet)',
];

/**
 * Parses virtually any class label file format:
 * - JSON array: ["Apple", "Banana"]
 * - JSON object with array: { "labels": [...] } / { "classes": [...] } / { "class_names": [...] } / Teachable Machine metadata.json
 * - JSON index->label map: { "0": "Apple", "1": "Banana" }
 * - JSON label->index map (Keras class_indices): { "Apple": 0, "Banana": 1 }
 * - JSON array of objects: [{ "id": 0, "name": "Apple" }]
 * - Plain text / CSV / labels.txt: one label per line (with optional "0 Apple" prefix)
 */
export function parseClassFile(buffer: Buffer, filename: string): ParsedClassResult {
  const rawText = buffer.toString('utf-8').trim();
  if (!rawText) {
    throw new Error('Class file is empty.');
  }

  const ext = path.extname(filename).toLowerCase();

  // Attempt JSON parsing first (either .json or valid JSON content)
  if (ext === '.json' || rawText.startsWith('[') || rawText.startsWith('{')) {
    try {
      const parsed = JSON.parse(rawText);
      let validation_accuracy: number | null = null;
      let validation_loss: number | null = null;

      if (Array.isArray(parsed)) {
        const classes = parsed
          .map((item) => {
            if (typeof item === 'string') return item.trim();
            if (typeof item === 'number') return String(item);
            if (item && typeof item === 'object') {
              return String(item.name || item.label || item.class || item.title || '').trim();
            }
            return '';
          })
          .filter(Boolean);
        if (classes.length === 0) throw new Error('JSON array contains no class names.');
        return { classes };
      }

      if (parsed && typeof parsed === 'object') {
        if (typeof parsed.validation_accuracy === 'number') validation_accuracy = parsed.validation_accuracy;
        if (typeof parsed.accuracy === 'number') validation_accuracy = parsed.accuracy;
        if (typeof parsed.validation_loss === 'number') validation_loss = parsed.validation_loss;
        if (typeof parsed.loss === 'number') validation_loss = parsed.loss;

        // Check known array keys (Teachable Machine uses "labels", Keras helpers use "classes" / "class_names")
        const arrayKeys = ['labels', 'classes', 'class_names', 'classNames', 'categories', 'names', 'target_classes'];
        for (const key of arrayKeys) {
          if (Array.isArray(parsed[key]) && parsed[key].length > 0) {
            const classes = parsed[key].map((c: any) => String(c).trim()).filter(Boolean);
            if (classes.length > 0) {
              return { classes, validation_accuracy, validation_loss };
            }
          }
        }

        // Check nested map keys like { "class_indices": { "apple": 0, "banana": 1 } } or { "idx_to_class": { "0": "apple" } }
        const mapKeys = ['class_indices', 'classIndices', 'idx_to_class', 'id2label', 'label2id', 'mapping'];
        let mapObj: Record<string, any> = parsed;
        for (const key of mapKeys) {
          if (parsed[key] && typeof parsed[key] === 'object' && !Array.isArray(parsed[key])) {
            mapObj = parsed[key];
            break;
          }
        }

        const entries = Object.entries(mapObj).filter(
          ([k]) => !['validation_accuracy', 'validation_loss', 'accuracy', 'loss', 'version', 'timeStamp', 'tfjsVersion', 'tmVersion', 'packageVersion', 'packageName', 'modelName', 'imageSize'].includes(k)
        );

        if (entries.length > 0) {
          // Case 1: { "0": "Apple", "1": "Banana" }
          const allKeysNumeric = entries.every(([k]) => /^\d+$/.test(k));
          if (allKeysNumeric) {
            const sorted = entries
              .sort((a, b) => Number(a[0]) - Number(b[0]))
              .map(([, v]) => String(v).trim())
              .filter(Boolean);
            if (sorted.length > 0) return { classes: sorted, validation_accuracy, validation_loss };
          }

          // Case 2: { "Apple": 0, "Banana": 1 } (Keras flow_from_directory class_indices)
          const allValsNumeric = entries.every(([, v]) => typeof v === 'number' || (typeof v === 'string' && /^\d+$/.test(v)));
          if (allValsNumeric) {
            const sorted = entries
              .sort((a, b) => Number(a[1]) - Number(b[1]))
              .map(([k]) => String(k).trim())
              .filter(Boolean);
            if (sorted.length > 0) return { classes: sorted, validation_accuracy, validation_loss };
          }

          // Fallback: string values
          const stringVals = entries.map(([, v]) => (typeof v === 'string' ? v.trim() : '')).filter(Boolean);
          if (stringVals.length > 0) return { classes: stringVals, validation_accuracy, validation_loss };
        }
      }
    } catch (err: any) {
      if (ext === '.json') {
        throw new Error(`Invalid JSON in class file "${filename}": ${err.message}`);
      }
    }
  }

  // Plain text / CSV / Python list / labels.txt fallback
  const lines = rawText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('#'));

  if (lines.length === 0) {
    throw new Error('No class labels found in class file.');
  }

  // Handle single-line comma-separated labels: "Apple, Banana, Orange"
  if (lines.length === 1 && lines[0].includes(',')) {
    const split = lines[0]
      .split(',')
      .map((s) => s.replace(/^['"]|['"]$/g, '').trim())
      .filter(Boolean);
    if (split.length > 1) return { classes: split };
  }

  // Detect Teachable Machine / indexed text format: "0 Apple", "0: Apple", "0,Apple"
  const indexedMatches = lines.map((line) => line.match(/^(\d+)\s*[,:\-\t ]\s*(.+)$/));
  if (indexedMatches.every((m) => m !== null)) {
    const sorted = indexedMatches
      .map((m) => ({ idx: Number(m![1]), label: m![2].replace(/^['"]|['"]$/g, '').trim() }))
      .sort((a, b) => a.idx - b.idx)
      .map((x) => x.label);
    return { classes: sorted };
  }

  const classes = lines.map((l) => l.replace(/^['"]|['"]$/g, '').trim()).filter(Boolean);
  return { classes };
}

/**
 * Inspects a model JSON object and extracts its format, input shape, architecture name, and required weight shards.
 */
export function inspectModelJson(parsed: any): {
  format: ModelFormatType;
  architecture: string;
  inputResolution: [number, number, number];
  channelsFirst: boolean;
  requiredWeightFiles: string[];
  inlineWeightBuffer?: Buffer;
  rewrittenTfjsJson?: any;
  suggestedNormalization: NormalizationMode;
  kerasArchitectureOnly?: boolean;
} {
  if (!parsed || typeof parsed !== 'object') {
    throw new Error('Model JSON file must contain a JSON object.');
  }

  // 1. Check inline TF.js JSON (modelTopology + weightSpecs + base64 weightData)
  if (parsed.modelTopology && Array.isArray(parsed.weightSpecs) && typeof parsed.weightData === 'string') {
    const inlineWeightBuffer = Buffer.from(parsed.weightData, 'base64');
    const rewrittenTfjsJson = {
      format: parsed.format || 'layers-model',
      generatedBy: parsed.generatedBy || 'FruitVision-Inline-Unpacker',
      convertedBy: parsed.convertedBy || null,
      modelTopology: parsed.modelTopology,
      weightsManifest: [
        {
          paths: ['weights.bin'],
          weights: parsed.weightSpecs,
        },
      ],
    };
    const tfInfo = extractTfjsDetails(rewrittenTfjsJson);
    return {
      ...tfInfo,
      requiredWeightFiles: ['weights.bin'],
      inlineWeightBuffer,
      rewrittenTfjsJson,
    };
  }

  // 2. Standard TensorFlow.js LayersModel or GraphModel
  if (
    parsed.format === 'layers-model' ||
    parsed.format === 'graph-model' ||
    (parsed.modelTopology && Array.isArray(parsed.weightsManifest))
  ) {
    return extractTfjsDetails(parsed);
  }

  // 3. Self-contained JSON MLP: { weights: [...], biases: [...] } or { layers: [{ weights, biases }] }
  if (
    (Array.isArray(parsed.weights) && Array.isArray(parsed.biases)) ||
    (Array.isArray(parsed.layers) && parsed.layers.length > 0 && parsed.layers[0]?.weights)
  ) {
    const inputSize = Array.isArray(parsed.input_resolution)
      ? ([parsed.input_resolution[0], parsed.input_resolution[1], parsed.input_resolution[2] || 3] as [number, number, number])
      : ([32, 32, 3] as [number, number, number]);
    return {
      format: 'custom-json-mlp',
      architecture: parsed.architecture || 'Custom JSON Neural Network (MLP)',
      inputResolution: inputSize,
      channelsFirst: false,
      requiredWeightFiles: [],
      suggestedNormalization: '0_1',
    };
  }

  // 4. Self-contained JSON Linear / Logistic / Softmax classifier: { coef / coef_, intercept / intercept_ }
  if (Array.isArray(parsed.coef) || Array.isArray(parsed.coef_)) {
    const inputSize = Array.isArray(parsed.input_resolution)
      ? ([parsed.input_resolution[0], parsed.input_resolution[1], parsed.input_resolution[2] || 3] as [number, number, number])
      : ([32, 32, 3] as [number, number, number]);
    return {
      format: 'custom-json-linear',
      architecture: parsed.architecture || 'Custom JSON Linear / Softmax Classifier',
      inputResolution: inputSize,
      channelsFirst: false,
      requiredWeightFiles: [],
      suggestedNormalization: '0_1',
    };
  }

  // 5. Self-contained JSON Centroids / Prototypes / Feature Profiles classifier
  if (parsed.centroids || parsed.prototypes || parsed.class_means || parsed.feature_means || parsed.profiles) {
    return {
      format: 'custom-json-centroids',
      architecture: parsed.architecture || 'Custom JSON Feature Centroid Classifier',
      inputResolution: [224, 224, 3],
      channelsFirst: false,
      requiredWeightFiles: [],
      suggestedNormalization: '0_1',
    };
  }

  // 6. Self-contained JSON KNN classifier
  if ((Array.isArray(parsed.X_train) || Array.isArray(parsed.samples)) && (Array.isArray(parsed.y_train) || Array.isArray(parsed.labels))) {
    return {
      format: 'custom-json-knn',
      architecture: parsed.architecture || 'Custom JSON K-Nearest Neighbors (KNN)',
      inputResolution: [224, 224, 3],
      channelsFirst: false,
      requiredWeightFiles: [],
      suggestedNormalization: '0_1',
    };
  }

  // 7. Detect Keras architecture-only JSON (from model.to_json() without weights)
  if (parsed.class_name && parsed.config && (parsed.keras_version || parsed.backend || Array.isArray(parsed.config?.layers))) {
    return {
      format: 'unknown',
      architecture: `Keras ${parsed.class_name} (Architecture Only - No Weights)`,
      inputResolution: [224, 224, 3],
      channelsFirst: false,
      requiredWeightFiles: [],
      suggestedNormalization: '0_1',
      kerasArchitectureOnly: true,
    };
  }

  throw new Error(
    'Unrecognized model JSON format. Supported formats: TensorFlow.js model.json (LayersModel / GraphModel / Teachable Machine) or self-contained JSON classifier weights.'
  );
}

function extractTfjsDetails(parsed: any): {
  format: ModelFormatType;
  architecture: string;
  inputResolution: [number, number, number];
  channelsFirst: boolean;
  requiredWeightFiles: string[];
  suggestedNormalization: NormalizationMode;
} {
  const isGraph = parsed.format === 'graph-model' || (!parsed.format && Array.isArray(parsed.modelTopology?.node));
  const format: ModelFormatType = isGraph ? 'tfjs-graph' : 'tfjs-layers';

  const requiredWeightFiles: string[] = [];
  if (Array.isArray(parsed.weightsManifest)) {
    for (const group of parsed.weightsManifest) {
      if (Array.isArray(group.paths)) {
        for (const p of group.paths) {
          if (typeof p === 'string' && p.trim()) {
            requiredWeightFiles.push(p.trim());
          }
        }
      }
    }
  }

  let inputResolution: [number, number, number] = [224, 224, 3];
  let channelsFirst = false;
  let hasBuiltInRescaling = false;
  let architecture = isGraph ? 'TensorFlow.js GraphModel' : 'TensorFlow.js LayersModel';

  try {
    const modelConfig = parsed.modelTopology?.model_config || parsed.modelTopology;
    const layers = modelConfig?.config?.layers;

    if (Array.isArray(layers) && layers.length > 0) {
      const layerNames = layers.map((l: any) => String(l.config?.name || l.class_name || '').toLowerCase());
      if (layerNames.some((n: string) => n.includes('mobilenet'))) {
        architecture = 'MobileNetV2 (TensorFlow.js)';
      } else if (layerNames.some((n: string) => n.includes('efficientnet'))) {
        architecture = 'EfficientNet (TensorFlow.js)';
      } else if (layerNames.some((n: string) => n.includes('resnet'))) {
        architecture = 'ResNet (TensorFlow.js)';
      } else if (layerNames.some((n: string) => n.includes('vgg'))) {
        architecture = 'VGG CNN (TensorFlow.js)';
      } else if (modelConfig?.class_name) {
        architecture = `Keras ${modelConfig.class_name} (TensorFlow.js)`;
      }

      if (layers.some((l: any) => String(l.class_name || '').toLowerCase() === 'rescaling')) {
        hasBuiltInRescaling = true;
      }

      // Inspect first few layers for batch_input_shape / batchInputShape
      for (const layer of layers.slice(0, 3)) {
        const shape =
          layer?.config?.batch_input_shape ||
          layer?.config?.batchInputShape ||
          layer?.config?.input_shape;
        if (Array.isArray(shape)) {
          const dims = shape.filter((d: any) => typeof d === 'number' && d > 0);
          if (dims.length === 3) {
            if (dims[0] === 1 || dims[0] === 3) {
              // NCHW format: [C, H, W]
              channelsFirst = true;
              inputResolution = [dims[1], dims[2], dims[0]];
            } else {
              // NHWC format: [H, W, C]
              inputResolution = [dims[0], dims[1], dims[2]];
            }
            break;
          }
        }
      }
    } else if (isGraph && parsed.signature?.inputs) {
      const firstInput: any = Object.values(parsed.signature.inputs)[0];
      const dims = firstInput?.tensorShape?.dim?.map((d: any) => Number(d.size)).filter((n: number) => n > 0);
      if (Array.isArray(dims) && dims.length === 3) {
        if (dims[0] === 1 || dims[0] === 3) {
          channelsFirst = true;
          inputResolution = [dims[1], dims[2], dims[0]];
        } else {
          inputResolution = [dims[0], dims[1], dims[2]];
        }
      }
    }
  } catch {
    // Keep default [224, 224, 3]
  }

  // Determine best default normalization
  let suggestedNormalization: NormalizationMode = '0_1';
  if (hasBuiltInRescaling || architecture.toLowerCase().includes('resnet')) {
    // Embedded Rescaling / ResNet50 preprocess_input expects raw RGB float32 [0, 255]
    suggestedNormalization = '0_255';
  } else if (
    architecture.toLowerCase().includes('mobilenet') ||
    String(parsed.generatedBy || '').toLowerCase().includes('teachable')
  ) {
    suggestedNormalization = '-1_1';
  }

  return {
    format,
    architecture,
    inputResolution,
    channelsFirst,
    requiredWeightFiles,
    suggestedNormalization,
  };
}

interface CachedServerTfModel {
  version: string;
  kind: 'layers' | 'graph';
  model: tf.LayersModel | tf.GraphModel;
}

function toProbabilities(raw: number[]): number[] {
  if (raw.length === 0) return [];
  if (raw.length === 1) {
    const val = raw[0];
    const p1 = val >= 0 && val <= 1 ? val : 1 / (1 + Math.exp(-val));
    return [1 - p1, p1];
  }
  const allNonNegative = raw.every((v) => Number.isFinite(v) && v >= -1e-4 && v <= 1.0001);
  const sum = raw.reduce((acc, v) => acc + v, 0);
  if (allNonNegative && Math.abs(sum - 1) < 0.05) {
    const safeSum = sum > 0 ? sum : 1;
    return raw.map((v) => Math.max(0, v) / safeSum);
  }
  const maxVal = Math.max(...raw);
  const exps = raw.map((v) => Math.exp(v - maxVal));
  const expSum = exps.reduce((acc, v) => acc + v, 0) || 1;
  return exps.map((v) => v / expSum);
}

export class ModelManager {
  private modelsDir: string;
  private metaPath: string;
  private modelJsonPath: string;
  private cachedTfModel: CachedServerTfModel | null = null;
  private tfModelLoadingPromise: Promise<CachedServerTfModel> | null = null;

  constructor(baseDir: string) {
    this.modelsDir = path.resolve(baseDir, 'backend', 'ml_models');
    this.metaPath = path.join(this.modelsDir, 'model_meta.json');
    this.modelJsonPath = path.join(this.modelsDir, 'model.json');
    fs.mkdirSync(this.modelsDir, { recursive: true });
  }

  disposeCachedTfModel(): void {
    if (this.cachedTfModel) {
      try {
        this.cachedTfModel.model.dispose();
      } catch {
        // Ignore disposal errors
      }
      this.cachedTfModel = null;
    }
    this.tfModelLoadingPromise = null;
  }

  getModelsDir(): string {
    return this.modelsDir;
  }

  loadMetadata(): StoredModelMetadata | null {
    try {
      if (fs.existsSync(this.metaPath)) {
        return JSON.parse(fs.readFileSync(this.metaPath, 'utf-8'));
      }
    } catch (err) {
      console.warn('[ModelManager] Failed to read model_meta.json:', err);
    }
    return null;
  }

  saveMetadata(meta: StoredModelMetadata): void {
    fs.mkdirSync(this.modelsDir, { recursive: true });
    fs.writeFileSync(this.metaPath, JSON.stringify(meta, null, 2), 'utf-8');
  }

  getStoredWeightFiles(): string[] {
    if (!fs.existsSync(this.modelsDir)) return [];
    const results: string[] = [];
    const walk = (dir: string, prefix = '') => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
        if (entry.isDirectory()) {
          walk(path.join(dir, entry.name), rel);
        } else if (entry.name.endsWith('.bin') || entry.name.endsWith('.weights')) {
          results.push(rel);
        }
      }
    };
    walk(this.modelsDir);
    return results;
  }

  findMissingShards(required: string[]): string[] {
    const stored = this.getStoredWeightFiles();
    const storedBasenames = new Set(stored.map((f) => path.basename(f)));
    const storedExact = new Set(stored);
    return required.filter((req) => !storedExact.has(req) && !storedBasenames.has(path.basename(req)));
  }

  loadStoredClasses(): string[] | null {
    // Prefer verified Fruit-262 class_names.json, falling back to class_labels.json
    const candidateFiles = ['class_names.json', 'class_labels.json'];
    for (const filename of candidateFiles) {
      const classPath = path.join(this.modelsDir, filename);
      try {
        if (fs.existsSync(classPath)) {
          const raw = fs.readFileSync(classPath);
          const parsed = parseClassFile(raw, filename);
          if (parsed.classes.length > 0) return parsed.classes;
        }
      } catch (err) {
        console.warn(`[ModelManager] Failed to read stored ${filename}:`, err);
      }
    }
    return null;
  }

  getStatus() {
    const meta = this.loadMetadata();
    const modelExists = fs.existsSync(this.modelJsonPath);
    const localKerasPath = path.join(this.modelsDir, 'fruit_classification_model.keras');
    const localKerasExists = fs.existsSync(localKerasPath);
    const classNamesExists = fs.existsSync(path.join(this.modelsDir, 'class_names.json'));
    const storedClasses = this.loadStoredClasses();

    if (!meta || !modelExists) {
      const hasClasses = Boolean(storedClasses && storedClasses.length > 0);
      const classes = hasClasses && storedClasses ? storedClasses : DEFAULT_TARGET_CLASSES;
      const uniqueCount = new Set(classes).size;
      const mismatch = hasClasses && (classes.length !== 262 || uniqueCount !== classes.length);
      return {
        is_trained: false,
        classes_loaded: hasClasses,
        status: 'Model not loaded',
        model_format: null,
        model_url: null,
        architecture: 'ResNet50 (Fruit-262 v7, 100 × 100 × 3 RGB)',
        input_resolution: [100, 100, 3],
        channels_first: false,
        normalization: '0_255' as NormalizationMode,
        detected_preprocessing: 'Embedded ResNet50 preprocess_input inside Keras model — raw RGB float32 [0, 255]',
        output_activation: 'Dense(262) linear logits → Softmax (applied once)',
        num_classes: classes.length,
        model_output_classes: 262,
        class_count_mismatch: mismatch,
        validation_message: mismatch
          ? `Class label validation failed: found ${classes.length} labels (${uniqueCount} unique), expected 262 unique labels.`
          : null,
        target_classes: classes,
        weights_path: './backend/ml_models/fruit_classification_model.keras',
        labels_path: classNamesExists
          ? './backend/ml_models/class_names.json'
          : './backend/ml_models/class_labels.json',
        weights_found: localKerasExists,
        required_weight_files: [],
        stored_weight_files: [],
        missing_weight_files: [],
        validation_accuracy: null,
        validation_loss: null,
        last_checkpoint_timestamp: null,
        instructions: localKerasExists
          ? 'Local Keras model found at backend/ml_models/fruit_classification_model.keras. Start the Python/FastAPI TensorFlow 2.19 backend to run native Keras inference, or upload the model below for Node.js/TF.js conversion.'
          : hasClasses
            ? `Model not loaded. ${classes.length} verified Fruit-262 class labels are loaded. Place backend/ml_models/fruit_classification_model.keras (for Python/FastAPI TensorFlow 2.19 inference) or upload a trained model below.`
            : 'Model not loaded. Place backend/ml_models/fruit_classification_model.keras and class_names.json locally, or upload a trained model and class labels file below.',
      };
    }

    const storedWeights = this.getStoredWeightFiles();
    const missingShards = this.findMissingShards(meta.required_weight_files || []);
    const ready = meta.classes.length > 0 && missingShards.length === 0;

    return {
      is_trained: ready,
      classes_loaded: meta.classes.length > 0,
      status: ready
        ? 'Trained and Ready'
        : `Missing Weight Shards (${missingShards.length} required)`,
      model_format: meta.model_format,
      model_url: ready ? `/api/v1/model/files/model.json?v=${encodeURIComponent(meta.uploaded_at)}` : null,
      architecture: meta.architecture,
      input_resolution: meta.input_resolution,
      channels_first: Boolean(meta.channels_first),
      normalization: meta.normalization,
      detected_preprocessing: null,
      output_activation: 'linear/softmax (auto-normalized)',
      num_classes: meta.classes.length,
      model_output_classes: null,
      class_count_mismatch: false,
      validation_message: null,
      target_classes: meta.classes,
      weights_path: `./backend/ml_models/${meta.model_filename}`,
      labels_path: `./backend/ml_models/${meta.class_filename || 'class_labels.json'}`,
      weights_found: ready,
      required_weight_files: meta.required_weight_files || [],
      stored_weight_files: storedWeights,
      missing_weight_files: missingShards,
      validation_accuracy: meta.validation_accuracy ?? null,
      validation_loss: meta.validation_loss ?? null,
      last_checkpoint_timestamp: meta.uploaded_at,
      instructions: ready
        ? 'Model is loaded and ready for live fruit classification in Fruit Image Analysis and Model Info.'
        : `Please upload the missing weight shard file(s) referenced by model.json: ${missingShards.join(', ')}`,
    };
  }

  async saveUploadedModel(options: {
    modelBuffer: Buffer;
    modelFilename: string;
    classBuffer?: Buffer;
    classFilename?: string;
    weightFiles?: Array<{ originalname: string; buffer: Buffer }>;
    normalizationOverride?: NormalizationMode;
  }) {
    // Parse class labels first (either newly uploaded or already stored on disk)
    let parsedClasses: ParsedClassResult;
    if (options.classBuffer && options.classFilename) {
      parsedClasses = parseClassFile(options.classBuffer, options.classFilename);
    } else {
      const existing = this.loadStoredClasses();
      if (!existing || existing.length === 0) {
        throw new Error('Class labels file (class_file) is required because no class labels are currently loaded.');
      }
      parsedClasses = { classes: existing };
    }

    if (parsedClasses.classes.length === 0) {
      throw new Error('Could not extract any class names from the uploaded class file.');
    }

    // Handle Keras 3 (.keras) and Keras 2 (.h5) binary model uploads directly!
    if (isKerasBinaryBuffer(options.modelBuffer, options.modelFilename)) {
      const converted = await convertKerasModelToTfjs(options.modelBuffer, options.modelFilename);

      // Clear old artifacts only after conversion succeeds so existing class labels are safe on error
      this.clearModelFiles();
      fs.mkdirSync(this.modelsDir, { recursive: true });

      fs.writeFileSync(this.modelJsonPath, JSON.stringify(converted.modelJson), 'utf-8');
      fs.writeFileSync(
        path.join(this.modelsDir, 'class_labels.json'),
        JSON.stringify({ classes: parsedClasses.classes }, null, 2),
        'utf-8'
      );

      for (const shard of converted.weightShards) {
        fs.writeFileSync(path.join(this.modelsDir, shard.filename), shard.buffer);
      }

      const now = new Date().toISOString();
      const meta: StoredModelMetadata = {
        is_trained: true,
        model_format: 'tfjs-layers',
        architecture: converted.architecture,
        model_filename: 'model.json',
        class_filename: options.classFilename || 'class_labels.json',
        classes: parsedClasses.classes,
        input_resolution: converted.inputResolution,
        channels_first: converted.channelsFirst,
        normalization: options.normalizationOverride || converted.suggestedNormalization,
        required_weight_files: converted.weightShards.map((s) => s.filename),
        stored_weight_files: converted.weightShards.map((s) => s.filename),
        uploaded_at: now,
        validation_accuracy: parsedClasses.validation_accuracy ?? null,
        validation_loss: parsedClasses.validation_loss ?? null,
      };

      this.saveMetadata(meta);
      return this.getStatus();
    }

    let parsedModel: any;
    try {
      parsedModel = JSON.parse(options.modelBuffer.toString('utf-8'));
    } catch (err: any) {
      throw new Error(`Invalid JSON in model file "${options.modelFilename}": ${err.message}`);
    }

    const inspection = inspectModelJson(parsedModel);

    if (inspection.kerasArchitectureOnly) {
      throw new Error(
        'This JSON file contains only a Keras model architecture (from model.to_json()) without trained weights. Please upload your full ".keras" or ".h5" model file directly, or convert it with tensorflowjs_converter.'
      );
    }

    // Clear old model artifacts before writing new model
    this.clearModelFiles();
    fs.mkdirSync(this.modelsDir, { recursive: true });

    // Write model.json (or unpacked TF.js model.json)
    if (inspection.rewrittenTfjsJson && inspection.inlineWeightBuffer) {
      fs.writeFileSync(this.modelJsonPath, JSON.stringify(inspection.rewrittenTfjsJson), 'utf-8');
      fs.writeFileSync(path.join(this.modelsDir, 'weights.bin'), inspection.inlineWeightBuffer);
    } else {
      fs.writeFileSync(this.modelJsonPath, options.modelBuffer);
    }

    // Write normalized class_labels.json
    fs.writeFileSync(
      path.join(this.modelsDir, 'class_labels.json'),
      JSON.stringify({ classes: parsedClasses.classes }, null, 2),
      'utf-8'
    );

    // Write any uploaded .bin weight shard files
    if (options.weightFiles && options.weightFiles.length > 0) {
      for (const wf of options.weightFiles) {
        const safeName = path.basename(wf.originalname);
        fs.writeFileSync(path.join(this.modelsDir, safeName), wf.buffer);
      }
    }

    const storedWeights = this.getStoredWeightFiles();
    const missingShards = this.findMissingShards(inspection.requiredWeightFiles);
    const now = new Date().toISOString();

    const meta: StoredModelMetadata = {
      is_trained: missingShards.length === 0,
      model_format: inspection.format,
      architecture: inspection.architecture,
      model_filename: 'model.json',
      class_filename: options.classFilename || 'class_labels.json',
      classes: parsedClasses.classes,
      input_resolution: inspection.inputResolution,
      channels_first: inspection.channelsFirst,
      normalization: options.normalizationOverride || inspection.suggestedNormalization,
      required_weight_files: inspection.requiredWeightFiles,
      stored_weight_files: storedWeights,
      uploaded_at: now,
      validation_accuracy: parsedClasses.validation_accuracy ?? null,
      validation_loss: parsedClasses.validation_loss ?? null,
    };

    this.saveMetadata(meta);
    return this.getStatus();
  }

  addWeightShards(weightFiles: Array<{ originalname: string; buffer: Buffer }>) {
    const meta = this.loadMetadata();
    if (!meta) {
      throw new Error('Please upload model.json and the class file first.');
    }
    this.disposeCachedTfModel();
    fs.mkdirSync(this.modelsDir, { recursive: true });
    for (const wf of weightFiles) {
      const safeName = path.basename(wf.originalname);
      fs.writeFileSync(path.join(this.modelsDir, safeName), wf.buffer);
    }
    meta.stored_weight_files = this.getStoredWeightFiles();
    const missing = this.findMissingShards(meta.required_weight_files || []);
    meta.is_trained = missing.length === 0;
    meta.uploaded_at = new Date().toISOString();
    this.saveMetadata(meta);
    return this.getStatus();
  }

  updateConfig(updates: { normalization?: NormalizationMode; input_resolution?: [number, number, number] }) {
    const meta = this.loadMetadata();
    if (!meta) {
      throw new Error('No model is currently deployed.');
    }
    if (updates.normalization && ['0_1', '-1_1', '0_255', 'resnet50_caffe'].includes(updates.normalization)) {
      meta.normalization = updates.normalization;
    }
    if (
      Array.isArray(updates.input_resolution) &&
      updates.input_resolution.length === 3 &&
      updates.input_resolution.every((n) => typeof n === 'number' && n > 0)
    ) {
      meta.input_resolution = updates.input_resolution;
    }
    meta.uploaded_at = new Date().toISOString();
    this.saveMetadata(meta);
    return this.getStatus();
  }

  updateClassLabels(classBuffer: Buffer, classFilename: string) {
    const parsedClasses = parseClassFile(classBuffer, classFilename);
    if (parsedClasses.classes.length === 0) {
      throw new Error('Could not extract any class names from the uploaded class file.');
    }

    fs.mkdirSync(this.modelsDir, { recursive: true });
    fs.writeFileSync(
      path.join(this.modelsDir, 'class_labels.json'),
      JSON.stringify({ classes: parsedClasses.classes }, null, 2),
      'utf-8'
    );

    const meta = this.loadMetadata();
    if (meta) {
      meta.classes = parsedClasses.classes;
      meta.class_filename = classFilename;
      if (parsedClasses.validation_accuracy !== undefined && parsedClasses.validation_accuracy !== null) {
        meta.validation_accuracy = parsedClasses.validation_accuracy;
      }
      if (parsedClasses.validation_loss !== undefined && parsedClasses.validation_loss !== null) {
        meta.validation_loss = parsedClasses.validation_loss;
      }
      meta.uploaded_at = new Date().toISOString();
      this.saveMetadata(meta);
    }

    return this.getStatus();
  }

  clearModelFiles(preserveClasses = false): void {
    this.disposeCachedTfModel();
    if (!fs.existsSync(this.modelsDir)) return;
    const protectedLocalFiles = new Set(['class_names.json', 'fruit_classification_model.keras']);
    for (const entry of fs.readdirSync(this.modelsDir)) {
      if (protectedLocalFiles.has(entry)) continue;
      if (preserveClasses && entry === 'class_labels.json') continue;
      const full = path.join(this.modelsDir, entry);
      fs.rmSync(full, { recursive: true, force: true });
    }
  }

  resolveModelFilePath(requestedPath: string): string | null {
    const cleanRel = requestedPath.replace(/^\/+/, '').replace(/\.\./g, '');
    const resolvedRoot = path.resolve(this.modelsDir);
    const exact = path.resolve(resolvedRoot, cleanRel);
    if (exact.startsWith(resolvedRoot + path.sep) && fs.existsSync(exact) && fs.statSync(exact).isFile()) {
      return exact;
    }
    // Fallback by basename in case weightsManifest contains a relative subfolder like "shards/group1-shard1of1.bin"
    const byBase = path.resolve(resolvedRoot, path.basename(cleanRel));
    if (byBase.startsWith(resolvedRoot + path.sep) && fs.existsSync(byBase) && fs.statSync(byBase).isFile()) {
      return byBase;
    }
    return null;
  }

  private async loadServerTfModel(meta: StoredModelMetadata): Promise<CachedServerTfModel> {
    const modelVersion = meta.uploaded_at || 'v1';
    if (this.cachedTfModel && this.cachedTfModel.version === modelVersion) {
      return this.cachedTfModel;
    }
    if (this.tfModelLoadingPromise) {
      return this.tfModelLoadingPromise;
    }

    this.tfModelLoadingPromise = (async () => {
      await tf.ready();
      registerKeras3CustomLayers();
      this.disposeCachedTfModel();

      const modelJson = JSON.parse(fs.readFileSync(this.modelJsonPath, 'utf-8'));
      const manifestGroups: Array<{ paths: string[]; weights: tf.io.WeightsManifestEntry[] }> =
        Array.isArray(modelJson.weightsManifest) ? modelJson.weightsManifest : [];

      const weightSpecs: tf.io.WeightsManifestEntry[] = [];
      const shardBuffers: Buffer[] = [];

      for (const group of manifestGroups) {
        if (Array.isArray(group.weights)) {
          weightSpecs.push(...group.weights);
        }
        if (Array.isArray(group.paths)) {
          for (const relPath of group.paths) {
            const resolved = this.resolveModelFilePath(relPath);
            if (!resolved) {
              throw new Error(`Missing required weight shard file: ${relPath}`);
            }
            shardBuffers.push(fs.readFileSync(resolved));
          }
        }
      }

      const combined = shardBuffers.length > 0 ? Buffer.concat(shardBuffers) : Buffer.alloc(0);
      const weightData = combined.buffer.slice(
        combined.byteOffset,
        combined.byteOffset + combined.byteLength
      );

      const artifacts: tf.io.ModelArtifacts = {
        modelTopology: modelJson.modelTopology,
        format: modelJson.format,
        generatedBy: modelJson.generatedBy,
        convertedBy: modelJson.convertedBy,
        userDefinedMetadata: modelJson.userDefinedMetadata,
        signature: modelJson.signature,
        weightSpecs,
        weightData,
      };

      const ioHandler = tf.io.fromMemory(artifacts);
      const preferGraph = meta.model_format === 'tfjs-graph';

      let loaded: CachedServerTfModel;
      if (preferGraph) {
        try {
          const model = await tf.loadGraphModel(ioHandler);
          loaded = { version: modelVersion, kind: 'graph', model };
        } catch (graphErr) {
          try {
            const model = await tf.loadLayersModel(tf.io.fromMemory(artifacts));
            loaded = { version: modelVersion, kind: 'layers', model };
          } catch {
            throw graphErr;
          }
        }
      } else {
        try {
          const model = await tf.loadLayersModel(ioHandler);
          loaded = { version: modelVersion, kind: 'layers', model };
        } catch (layersErr) {
          try {
            const model = await tf.loadGraphModel(tf.io.fromMemory(artifacts));
            loaded = { version: modelVersion, kind: 'graph', model };
          } catch {
            throw layersErr;
          }
        }
      }

      this.cachedTfModel = loaded;
      return loaded;
    })().finally(() => {
      this.tfModelLoadingPromise = null;
    });

    return this.tfModelLoadingPromise;
  }

  /**
   * Executes real inference for both TensorFlow.js models (LayersModel / GraphModel,
   * including converted .keras / .h5 models) and custom self-contained JSON models.
   */
  async predictModel(imageBuffer: Buffer) {
    const meta = this.loadMetadata();
    if (!meta || !fs.existsSync(this.modelJsonPath)) {
      throw new Error('Model not trained yet.');
    }

    if (meta.model_format === 'tfjs-layers' || meta.model_format === 'tfjs-graph') {
      return this.predictTfjsModel(imageBuffer, meta);
    }

    return this.predictCustomJsonModel(imageBuffer);
  }

  private async predictTfjsModel(imageBuffer: Buffer, meta: StoredModelMetadata) {
    const t0 = Date.now();
    const loaded = await this.loadServerTfModel(meta);

    let [height, width, channels] = meta.input_resolution;
    let channelsFirst = Boolean(meta.channels_first);

    try {
      const inputs = loaded.model.inputs;
      if (Array.isArray(inputs) && inputs.length > 0 && Array.isArray(inputs[0].shape)) {
        const shape = inputs[0].shape;
        if (shape.length === 4) {
          const d1 = shape[1];
          const d2 = shape[2];
          const d3 = shape[3];
          if (
            typeof d1 === 'number' && d1 > 0 &&
            typeof d2 === 'number' && d2 > 0 &&
            typeof d3 === 'number' && d3 > 0
          ) {
            if ((d1 === 1 || d1 === 3) && d2 > 3 && d3 > 3) {
              channelsFirst = true;
              channels = d1;
              height = d2;
              width = d3;
            } else {
              channelsFirst = false;
              height = d1;
              width = d2;
              channels = d3;
            }
          }
        }
      }
    } catch {
      // Fall back to metadata resolution
    }

    let img = sharp(imageBuffer)
      .rotate()
      .resize(width, height, { fit: 'fill', kernel: 'linear' })
      .removeAlpha();
    if (channels === 1) {
      img = img.grayscale();
    } else {
      img = img.toColorspace('srgb');
    }
    const { data: rawPixels } = await img.raw().toBuffer({ resolveWithObject: true });

    const normalization = meta.normalization || '0_1';
    const floatPixels = new Float32Array(rawPixels.length);
    if (normalization === '0_1') {
      for (let i = 0; i < rawPixels.length; i++) floatPixels[i] = rawPixels[i] / 255.0;
    } else if (normalization === '-1_1') {
      for (let i = 0; i < rawPixels.length; i++) floatPixels[i] = rawPixels[i] / 127.5 - 1.0;
    } else if (normalization === 'resnet50_caffe' && channels === 3) {
      // Keras ResNet50 preprocess_input (Caffe mode): RGB -> BGR and subtract ImageNet channel means
      for (let i = 0; i < rawPixels.length; i += 3) {
        const r = rawPixels[i];
        const g = rawPixels[i + 1];
        const b = rawPixels[i + 2];
        floatPixels[i] = b - 103.939;
        floatPixels[i + 1] = g - 116.779;
        floatPixels[i + 2] = r - 123.68;
      }
    } else {
      for (let i = 0; i < rawPixels.length; i++) floatPixels[i] = rawPixels[i];
    }

    const inputTensor = tf.tidy(() => {
      let t: tf.Tensor = tf.tensor3d(floatPixels, [height, width, channels], 'float32');
      if (channelsFirst) {
        t = t.transpose([2, 0, 1]);
      }
      return t.expandDims(0);
    });

    let outputRaw: tf.Tensor | tf.Tensor[] | tf.NamedTensorMap;
    try {
      if (loaded.kind === 'graph') {
        const graphModel = loaded.model as tf.GraphModel;
        outputRaw = await graphModel.executeAsync(inputTensor);
      } else {
        const layersModel = loaded.model as tf.LayersModel;
        outputRaw = layersModel.predict(inputTensor);
      }
    } finally {
      inputTensor.dispose();
    }

    let primaryTensor: tf.Tensor;
    const tensorsToDispose: tf.Tensor[] = [];
    if (Array.isArray(outputRaw)) {
      primaryTensor = outputRaw[0];
      tensorsToDispose.push(...outputRaw);
    } else if (outputRaw instanceof tf.Tensor) {
      primaryTensor = outputRaw;
      tensorsToDispose.push(outputRaw);
    } else {
      const vals = Object.values(outputRaw) as tf.Tensor[];
      primaryTensor = vals[0];
      tensorsToDispose.push(...vals);
    }

    let rawScores: number[];
    try {
      const typed = await primaryTensor.data();
      rawScores = Array.from(typed, (v) => Number(v));
    } finally {
      for (const t of tensorsToDispose) {
        try {
          t.dispose();
        } catch {
          // Ignore disposal errors
        }
      }
    }

    const expectedOutputs = rawScores.length === 1 && meta.classes.length === 2 ? 2 : rawScores.length;
    if (meta.classes.length !== expectedOutputs) {
      throw new Error(
        `Class label count mismatch: the model outputs ${rawScores.length} classes, but ${meta.classes.length} class labels are configured. Labels are never truncated or reordered—please upload the exact matching class label file.`
      );
    }

    const probabilities = toProbabilities(rawScores);
    const scored = probabilities
      .map((conf, idx) => ({
        index: idx,
        label: meta.classes[idx],
        confidence: Number(conf.toFixed(6)),
      }))
      .sort((a, b) => b.confidence - a.confidence);

    return {
      predicted_class: scored[0]?.label || 'Unknown',
      confidence: scored[0]?.confidence || 0,
      top_predictions: scored.slice(0, 5),
      inference_time_ms: Number((Date.now() - t0).toFixed(1)),
      input_shape_used: channelsFirst ? [channels, height, width] : [height, width, channels],
      normalization_used: normalization,
      model_format: meta.model_format,
      output_activation: 'softmax',
    };
  }

  /**
   * Executes real mathematical inference for self-contained custom JSON models
   * (linear/logistic, MLP, centroids, or KNN) on the server using sharp pixel extraction.
   */
  async predictCustomJsonModel(imageBuffer: Buffer) {
    const meta = this.loadMetadata();
    if (!meta || !fs.existsSync(this.modelJsonPath)) {
      throw new Error('Model not trained yet.');
    }

    const t0 = Date.now();
    const modelData = JSON.parse(fs.readFileSync(this.modelJsonPath, 'utf-8'));
    const [h, w, c] = meta.input_resolution;

    // Extract resized pixel features
    let img = sharp(imageBuffer).resize(w, h, { fit: 'fill' }).removeAlpha();
    if (c === 1) img = img.grayscale();
    const { data: rawPixels } = await img.raw().toBuffer({ resolveWithObject: true });

    const normalizePixel = (v: number) => {
      if (meta.normalization === '-1_1') return v / 127.5 - 1.0;
      if (meta.normalization === '0_255') return v;
      return v / 255.0;
    };

    const flatPixels = new Float64Array(rawPixels.length);
    for (let i = 0; i < rawPixels.length; i++) {
      flatPixels[i] = normalizePixel(rawPixels[i]);
    }

    // Also compute compact color/histogram summary vector (mean RGB + std RGB + 16-bin RGB hist = 54 features)
    // in case a custom JSON model was trained on extracted color features rather than raw pixels
    const buildColorFeatures = (targetDim: number): number[] => {
      const n = flatPixels.length / 3;
      let sumR = 0, sumG = 0, sumB = 0;
      for (let i = 0; i < flatPixels.length; i += 3) {
        sumR += flatPixels[i];
        sumG += flatPixels[i + 1];
        sumB += flatPixels[i + 2];
      }
      const meanR = sumR / n, meanG = sumG / n, meanB = sumB / n;
      if (targetDim === 3) return [meanR, meanG, meanB];

      let varR = 0, varG = 0, varB = 0;
      for (let i = 0; i < flatPixels.length; i += 3) {
        varR += (flatPixels[i] - meanR) ** 2;
        varG += (flatPixels[i + 1] - meanG) ** 2;
        varB += (flatPixels[i + 2] - meanB) ** 2;
      }
      const stdR = Math.sqrt(varR / n), stdG = Math.sqrt(varG / n), stdB = Math.sqrt(varB / n);
      if (targetDim === 6) return [meanR, meanG, meanB, stdR, stdG, stdB];

      // Raw resized vector matched to targetDim
      if (flatPixels.length === targetDim) return Array.from(flatPixels);

      // Compute evenly binned histogram matching targetDim
      const binsPerChannel = Math.max(1, Math.floor(targetDim / 3));
      const hist = new Array(targetDim).fill(0);
      for (let i = 0; i < rawPixels.length; i += 3) {
        const br = Math.min(binsPerChannel - 1, Math.floor((rawPixels[i] / 256) * binsPerChannel));
        const bg = Math.min(binsPerChannel - 1, Math.floor((rawPixels[i + 1] / 256) * binsPerChannel));
        const bb = Math.min(binsPerChannel - 1, Math.floor((rawPixels[i + 2] / 256) * binsPerChannel));
        hist[br]++;
        if (binsPerChannel + bg < targetDim) hist[binsPerChannel + bg]++;
        if (2 * binsPerChannel + bb < targetDim) hist[2 * binsPerChannel + bb]++;
      }
      return hist.map((v) => v / n);
    };

    const softmax = (logits: number[]): number[] => {
      const maxVal = Math.max(...logits);
      const exps = logits.map((x) => Math.exp(x - maxVal));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      return exps.map((e) => e / sum);
    };

    let probabilities: number[] = [];

    if (meta.model_format === 'custom-json-linear') {
      const coef: number[][] = modelData.coef || modelData.coef_;
      const intercept: number[] = modelData.intercept || modelData.intercept_ || new Array(coef.length).fill(0);
      const featureDim = coef[0]?.length || 0;
      const x = buildColorFeatures(featureDim);
      const logits = coef.map((row, cIdx) => {
        let s = intercept[cIdx] || 0;
        for (let j = 0; j < Math.min(row.length, x.length); j++) s += row[j] * x[j];
        return s;
      });
      probabilities = softmax(logits);
    } else if (meta.model_format === 'custom-json-mlp') {
      const layers: Array<{ weights: number[][]; biases: number[]; activation?: string }> =
        Array.isArray(modelData.layers)
          ? modelData.layers
          : modelData.weights.map((wMat: number[][], i: number) => ({
              weights: wMat,
              biases: modelData.biases[i] || [],
              activation: i < modelData.weights.length - 1 ? 'relu' : 'softmax',
            }));

      const firstDim = layers[0].weights.length;
      let vec = buildColorFeatures(firstDim);
      for (let l = 0; l < layers.length; l++) {
        const { weights: wMat, biases, activation } = layers[l];
        const outDim = wMat[0].length;
        const next = new Array(outDim).fill(0);
        for (let j = 0; j < outDim; j++) {
          let sum = biases[j] || 0;
          for (let i = 0; i < Math.min(wMat.length, vec.length); i++) {
            sum += vec[i] * wMat[i][j];
          }
          next[j] = activation === 'relu' ? Math.max(0, sum) : sum;
        }
        vec = next;
      }
      probabilities = softmax(vec);
    } else if (meta.model_format === 'custom-json-centroids') {
      const rawCentroids =
        modelData.centroids || modelData.prototypes || modelData.class_means || modelData.feature_means || modelData.profiles;
      const centroidList: number[][] = Array.isArray(rawCentroids)
        ? rawCentroids
        : meta.classes.map((cls) => rawCentroids[cls] || []);
      const dim = centroidList.find((v) => v.length > 0)?.length || 3;
      const x = buildColorFeatures(dim);
      const negDists = centroidList.map((cent) => {
        if (!cent || cent.length === 0) return -1e6;
        let sq = 0;
        for (let i = 0; i < Math.min(cent.length, x.length); i++) {
          sq += (x[i] - cent[i]) ** 2;
        }
        return -Math.sqrt(sq);
      });
      probabilities = softmax(negDists);
    } else if (meta.model_format === 'custom-json-knn') {
      const X: number[][] = modelData.X_train || modelData.samples;
      const y: any[] = modelData.y_train || modelData.labels;
      const k = Math.min(modelData.k || 5, X.length);
      const dim = X[0]?.length || 3;
      const x = buildColorFeatures(dim);
      const dists = X.map((row, idx) => {
        let sq = 0;
        for (let i = 0; i < Math.min(row.length, x.length); i++) sq += (x[i] - row[i]) ** 2;
        return { dist: Math.sqrt(sq), label: y[idx] };
      }).sort((a, b) => a.dist - b.dist);

      const votes = new Array(meta.classes.length).fill(0);
      for (const n of dists.slice(0, k)) {
        const cIdx = typeof n.label === 'number' ? n.label : meta.classes.indexOf(String(n.label));
        if (cIdx >= 0 && cIdx < votes.length) votes[cIdx] += 1 / (n.dist + 1e-6);
      }
      const totalVotes = votes.reduce((a, b) => a + b, 0) || 1;
      probabilities = votes.map((v) => v / totalVotes);
    } else {
      throw new Error(
        'TensorFlow.js models execute directly in the browser via @tensorflow/tfjs for hardware acceleration.'
      );
    }

    const scored = probabilities
      .map((conf, idx) => ({
        index: idx,
        label: meta.classes[idx] || `Class ${idx}`,
        confidence: Number(conf.toFixed(6)),
      }))
      .sort((a, b) => b.confidence - a.confidence);

    return {
      predicted_class: scored[0]?.label || 'Unknown',
      confidence: scored[0]?.confidence || 0,
      top_predictions: scored.slice(0, 5),
      inference_time_ms: Number((Date.now() - t0).toFixed(2)),
      input_shape_used: meta.input_resolution,
      normalization_used: meta.normalization,
      model_format: meta.model_format,
    };
  }
}
