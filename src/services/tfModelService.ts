import * as tf from '@tensorflow/tfjs';
import { ModelPredictionResult, ModelStatusResponse } from '../types/fruitvision';
import { fetchSampleImageAsBlob, predictWithServerModel } from './api';
import { registerKeras3CustomLayers } from '../shared/keras3CustomLayers';

type LoadedModelEntry = {
  url: string;
  kind: 'layers' | 'graph';
  model: tf.LayersModel | tf.GraphModel;
};

let cachedModel: LoadedModelEntry | null = null;
let loadingPromise: Promise<LoadedModelEntry> | null = null;

/**
 * Releases any cached TensorFlow.js model from GPU/CPU memory.
 * Call after uploading a new model, updating weight shards, or removing a model.
 */
export function clearCachedModel(): void {
  if (cachedModel) {
    try {
      cachedModel.model.dispose();
    } catch {
      // Ignore disposal errors
    }
    cachedModel = null;
  }
  loadingPromise = null;
}

async function loadImageElement(source: File | Blob | string): Promise<{
  img: HTMLImageElement;
  cleanup: () => void;
}> {
  let srcUrl: string;
  let needsRevoke = false;

  if (typeof source === 'string') {
    srcUrl = source;
  } else {
    srcUrl = URL.createObjectURL(source);
    needsRevoke = true;
  }

  return new Promise((resolve, reject) => {
    const img = new Image();
    if (typeof source === 'string' && !source.startsWith('blob:') && !source.startsWith('data:')) {
      img.crossOrigin = 'anonymous';
    }
    img.onload = () => {
      resolve({
        img,
        cleanup: () => {
          if (needsRevoke) URL.revokeObjectURL(srcUrl);
        },
      });
    };
    img.onerror = () => {
      if (needsRevoke) URL.revokeObjectURL(srcUrl);
      reject(new Error('Could not decode image for model inference. Please upload the image directly from your device.'));
    };
    img.src = srcUrl;
  });
}

async function loadTfModel(status: ModelStatusResponse): Promise<LoadedModelEntry> {
  if (!status.model_url) {
    throw new Error('Model file URL is unavailable. Please re-upload your model.');
  }

  if (cachedModel && cachedModel.url === status.model_url) {
    return cachedModel;
  }

  if (loadingPromise) {
    return loadingPromise;
  }

  const targetUrl =
    typeof window !== 'undefined' && !/^https?:\/\//i.test(status.model_url)
      ? new URL(status.model_url, window.location.origin).href
      : status.model_url;
  const preferGraph = status.model_format === 'tfjs-graph';
  const loadOptions: tf.io.LoadOptions = {
    requestInit: { credentials: 'same-origin' },
    fetchFunc: (input, init) => window.fetch(input, { ...init, credentials: 'same-origin' }),
  };

  loadingPromise = (async () => {
    await tf.ready();
    registerKeras3CustomLayers();
    clearCachedModel();

    let loaded: LoadedModelEntry;
    if (preferGraph) {
      try {
        const model = await tf.loadGraphModel(targetUrl, loadOptions);
        loaded = { url: status.model_url!, kind: 'graph', model };
      } catch (graphErr) {
        try {
          const model = await tf.loadLayersModel(targetUrl, loadOptions);
          loaded = { url: status.model_url!, kind: 'layers', model };
        } catch {
          throw graphErr;
        }
      }
    } else {
      try {
        const model = await tf.loadLayersModel(targetUrl, loadOptions);
        loaded = { url: status.model_url!, kind: 'layers', model };
      } catch (layersErr) {
        try {
          const model = await tf.loadGraphModel(targetUrl, loadOptions);
          loaded = { url: status.model_url!, kind: 'graph', model };
        } catch {
          throw layersErr;
        }
      }
    }

    cachedModel = loaded;
    return loaded;
  })().finally(() => {
    loadingPromise = null;
  });

  return loadingPromise;
}

function resolveInputSpec(
  entry: LoadedModelEntry,
  status: ModelStatusResponse
): { height: number; width: number; channels: number; channelsFirst: boolean } {
  let height = status.input_resolution?.[0] || 224;
  let width = status.input_resolution?.[1] || 224;
  let channels = status.input_resolution?.[2] || 3;
  let channelsFirst = Boolean(status.channels_first);

  try {
    const inputs = entry.model.inputs;
    if (Array.isArray(inputs) && inputs.length > 0 && Array.isArray(inputs[0].shape)) {
      const shape = inputs[0].shape;
      if (shape.length === 4) {
        const d1 = shape[1];
        const d2 = shape[2];
        const d3 = shape[3];
        if (typeof d1 === 'number' && d1 > 0 && typeof d2 === 'number' && d2 > 0 && typeof d3 === 'number' && d3 > 0) {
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

  return { height, width, channels, channelsFirst };
}

function toProbabilities(raw: number[]): number[] {
  if (raw.length === 0) return [];

  // Single-output binary sigmoid model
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

  // Raw logits -> numerically stable softmax
  const maxVal = Math.max(...raw);
  const exps = raw.map((v) => Math.exp(v - maxVal));
  const expSum = exps.reduce((acc, v) => acc + v, 0) || 1;
  return exps.map((v) => v / expSum);
}

/**
 * Runs genuine inference using the user's uploaded trained model.
 * - TensorFlow.js models execute in-browser via @tensorflow/tfjs.
 * - Custom self-contained JSON classifiers execute via POST /api/v1/model/predict.
 */
export async function predictFruitImage(
  source: File | Blob | string,
  status: ModelStatusResponse,
  filename = 'fruit.jpg'
): Promise<ModelPredictionResult> {
  if (!status.is_trained) {
    if (status.class_count_mismatch && status.validation_message) {
      throw new Error(status.validation_message);
    }
    if (status.missing_weight_files && status.missing_weight_files.length > 0) {
      throw new Error(
        `Model is missing required weight shard file(s): ${status.missing_weight_files.join(', ')}. Upload them in Model Info.`
      );
    }
    throw new Error('Model not loaded');
  }

  // Execute inference on the backend server directly where model.json and all weight shards
  // already reside on local disk. This avoids transferring 100 MB+ of shards over HTTP to the
  // browser and prevents iframe/proxy fetch failures during prediction.
  let blobToSend: File | Blob;
  if (typeof source === 'string') {
    blobToSend = await fetchSampleImageAsBlob(source, filename);
  } else {
    blobToSend = source;
  }

  return predictWithServerModel(blobToSend, filename);
}

/**
 * Optional browser-side TensorFlow.js inference helper (retained for direct local evaluation).
 */
export async function predictFruitImageInBrowser(
  source: File | Blob | string,
  status: ModelStatusResponse
): Promise<ModelPredictionResult> {
  const t0 = performance.now();
  const loaded = await loadTfModel(status);
  const { height, width, channels, channelsFirst } = resolveInputSpec(loaded, status);
  const normalization = status.normalization || '0_1';

  const { img, cleanup } = await loadImageElement(source);

  try {
    const inputTensor = tf.tidy(() => {
      let tensor = tf.browser.fromPixels(img, channels === 1 ? 1 : 3).toFloat();
      tensor = tf.image.resizeBilinear(tensor as tf.Tensor3D, [height, width]);

      if (normalization === '0_1') {
        tensor = tensor.div(255.0);
      } else if (normalization === '-1_1') {
        tensor = tensor.div(127.5).sub(1.0);
      } else if (normalization === 'resnet50_caffe' && channels === 3) {
        // RGB -> BGR and subtract ImageNet channel means
        const bgr = tf.reverse(tensor, -1);
        const mean = tf.tensor1d([103.939, 116.779, 123.68]);
        tensor = bgr.sub(mean);
      }
      // '0_255' leaves float32 values in [0, 255] for models with internal Rescaling layers

      if (channelsFirst) {
        tensor = tensor.transpose([2, 0, 1]);
      }

      return tensor.expandDims(0);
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

    const classes = status.target_classes || [];
    const expectedOutputs = rawScores.length === 1 && classes.length === 2 ? 2 : rawScores.length;
    if (classes.length !== expectedOutputs) {
      throw new Error(
        `Class label count mismatch: model outputs ${rawScores.length} classes, but ${classes.length} class labels are configured.`
      );
    }

    const probabilities = toProbabilities(rawScores);

    const scored = probabilities
      .map((conf, idx) => ({
        index: idx,
        label: classes[idx],
        confidence: Number(conf.toFixed(6)),
      }))
      .sort((a, b) => b.confidence - a.confidence);

    const elapsedMs = Number((performance.now() - t0).toFixed(1));

    return {
      predicted_class: scored[0]?.label || 'Unknown',
      confidence: scored[0]?.confidence || 0,
      top_predictions: scored.slice(0, 5),
      inference_time_ms: elapsedMs,
      input_shape_used: channelsFirst ? [channels, height, width] : [height, width, channels],
      normalization_used: normalization,
      model_format: status.model_format || (loaded.kind === 'graph' ? 'tfjs-graph' : 'tfjs-layers'),
    };
  } finally {
    cleanup();
  }
}
