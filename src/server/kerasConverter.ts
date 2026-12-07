import fs from 'fs';
import os from 'os';
import path from 'path';
import JSZip from 'jszip';
import * as tf from '@tensorflow/tfjs';
import type { NormalizationMode } from './modelManager.ts';
import { normalizeKeySpec, registerKeras3CustomLayers } from '../shared/keras3CustomLayers.ts';

export interface ConvertedKerasModel {
  modelJson: any;
  weightShards: Array<{ filename: string; buffer: Buffer }>;
  architecture: string;
  inputResolution: [number, number, number];
  channelsFirst: boolean;
  suggestedNormalization: NormalizationMode;
  kerasVersion: string;
  matchedWeightCount: number;
  strippedLayers: string[];
}

interface H5DatasetEntry {
  fullPath: string;
  shape: number[];
  getFloat32: () => Float32Array;
}

const AUGMENTATION_LAYER_CLASSES = new Set([
  'RandomFlip',
  'RandomRotation',
  'RandomZoom',
  'RandomContrast',
  'RandomTranslation',
  'RandomBrightness',
  'RandomCrop',
  'RandomHeight',
  'RandomWidth',
  'GaussianNoise',
  'GaussianDropout',
  'AlphaDropout',
  'SpatialDropout2D',
  'SpatialDropout1D',
  'SpatialDropout3D',
]);

const ACTIVATION_ALIAS_MAP: Record<string, string> = {
  silu: 'swish',
  hard_silu: 'swish',
  hard_swish: 'swish',
  hard_sigmoid: 'hardSigmoid',
  relu6: 'relu',
  leaky_relu: 'relu',
};

const BINARY_OP_CLASS_MAP: Record<string, string> = {
  Add: 'add',
  BiasAdd: 'add',
  Subtract: 'subtract',
  Multiply: 'multiply',
  TrueDivide: 'true_divide',
  FloorDivide: 'floor_divide',
  Maximum: 'maximum',
  Minimum: 'minimum',
  Power: 'power',
};

const UNARY_OP_CLASS_MAP: Record<string, string> = {
  Cast: 'cast',
  Identity: 'identity',
  StopGradient: 'identity',
  Abs: 'abs',
  Absolute: 'abs',
  Neg: 'neg',
  Negative: 'neg',
  Exp: 'exp',
  Log: 'log',
  Sqrt: 'sqrt',
  Rsqrt: 'rsqrt',
  Square: 'square',
  Reciprocal: 'reciprocal',
  Clip: 'clip',
  Relu: 'relu',
  Relu6: 'relu6',
  Sigmoid: 'sigmoid',
  Tanh: 'tanh',
  Silu: 'silu',
  Swish: 'swish',
  Gelu: 'gelu',
  HardSigmoid: 'hard_sigmoid',
  HardSilu: 'hard_silu',
  HardSwish: 'hard_swish',
};

const REDUCE_OP_CLASS_MAP: Record<string, string> = {
  Mean: 'mean',
  ReduceMean: 'mean',
  Sum: 'sum',
  ReduceSum: 'sum',
  Max: 'max',
  ReduceMax: 'max',
  Min: 'min',
  ReduceMin: 'min',
};

function isZipBuffer(buf: Buffer): boolean {
  return buf.length >= 4 && buf[0] === 0x50 && buf[1] === 0x4b && buf[2] === 0x03 && buf[3] === 0x04;
}

function isHdf5Buffer(buf: Buffer): boolean {
  return (
    buf.length >= 8 &&
    buf[0] === 0x89 &&
    buf[1] === 0x48 &&
    buf[2] === 0x44 &&
    buf[3] === 0x46 &&
    buf[4] === 0x0d &&
    buf[5] === 0x0a &&
    buf[6] === 0x1a &&
    buf[7] === 0x0a
  );
}

export function isKerasBinaryBuffer(buf: Buffer, filename: string): boolean {
  const ext = path.extname(filename).toLowerCase();
  if (ext === '.keras' || ext === '.h5' || ext === '.hdf5') return true;
  return isZipBuffer(buf) || isHdf5Buffer(buf);
}

function simplifyDtype(dtype: any): string {
  if (!dtype) return 'float32';
  if (typeof dtype === 'string') {
    if (dtype === 'float16' || dtype === 'bfloat16' || dtype === 'mixed_float16') return 'float32';
    return dtype;
  }
  if (typeof dtype === 'object') {
    const name = dtype.config?.name || dtype.name || 'float32';
    if (name === 'float16' || name === 'bfloat16' || name === 'mixed_float16') return 'float32';
    return String(name);
  }
  return 'float32';
}

function normalizeActivation(act: any): string {
  if (!act) return 'linear';
  let name = '';
  if (typeof act === 'string') {
    name = act;
  } else if (typeof act === 'object') {
    if (typeof act.config === 'string') name = act.config;
    else if (typeof act.config?.name === 'string') name = act.config.name;
    else if (typeof act.class_name === 'string') name = act.class_name.toLowerCase();
  }
  const lower = name.trim().toLowerCase();
  return ACTIVATION_ALIAS_MAP[lower] || name || 'linear';
}

function cleanSerializerObj(obj: any): any {
  if (!obj || typeof obj !== 'object') return obj;
  if (Array.isArray(obj)) return obj.map(cleanSerializerObj);

  if (obj.class_name === 'DTypePolicy' || obj.class_name === 'Policy') {
    return simplifyDtype(obj);
  }

  if (obj.class_name && obj.config !== undefined) {
    const className = obj.class_name;
    if (className === 'L2' || className === 'L1' || className === 'L1L2') {
      const cfg = obj.config || {};
      return {
        class_name: 'L1L2',
        config: {
          l1: Number(cfg.l1 ?? 0),
          l2: Number(cfg.l2 ?? 0),
        },
      };
    }

    const cleanedCfg: Record<string, any> = {};
    if (obj.config && typeof obj.config === 'object') {
      for (const [k, v] of Object.entries(obj.config)) {
        if (k === 'module' || k === 'registered_name' || k === 'dtype') continue;
        cleanedCfg[k] = cleanSerializerObj(v);
      }
    }
    return { class_name: className, config: cleanedCfg };
  }

  const out: Record<string, any> = {};
  for (const [k, v] of Object.entries(obj)) {
    if (k === 'module' || k === 'registered_name') continue;
    out[k] = cleanSerializerObj(v);
  }
  return out;
}

function flattenNumbers(val: any): number[] {
  if (typeof val === 'number') return [val];
  if (!Array.isArray(val)) return [];
  const result: number[] = [];
  const walk = (x: any) => {
    if (typeof x === 'number') result.push(x);
    else if (Array.isArray(x)) x.forEach(walk);
  };
  walk(val);
  return result;
}

function getNestedShape(val: any): number[] {
  if (!Array.isArray(val)) return [];
  const shape: number[] = [];
  let cur = val;
  while (Array.isArray(cur)) {
    shape.push(cur.length);
    cur = cur[0];
  }
  return shape;
}

/**
 * Decodes Keras 3 serialized numeric constant (plain number, array, __numpy__, __tensor__, or base64 numpy).
 */
function extractNumericConstant(arg: any): { value: number | number[]; shape: number[] | null } | null {
  if (typeof arg === 'number') {
    return { value: arg, shape: null };
  }
  if (Array.isArray(arg)) {
    const flat = flattenNumbers(arg);
    if (flat.length > 0) {
      return { value: flat, shape: getNestedShape(arg) };
    }
    return null;
  }
  if (arg && typeof arg === 'object') {
    if (arg.class_name === '__numpy__' || arg.class_name === '__tensor__') {
      const cfg = arg.config || {};
      if (typeof cfg.value === 'number') {
        return { value: cfg.value, shape: null };
      }
      if (Array.isArray(cfg.value)) {
        const flat = flattenNumbers(cfg.value);
        const shape = Array.isArray(cfg.shape) ? cfg.shape.map(Number) : getNestedShape(cfg.value);
        return { value: flat, shape };
      }
      if (typeof cfg.value === 'string') {
        // Base64-encoded numpy/tensor bytes
        try {
          const buf = Buffer.from(cfg.value, 'base64');
          const dtype = String(cfg.dtype || 'float32');
          let vals: number[] = [];
          if (dtype === 'float64') {
            const arr = new Float64Array(buf.buffer, buf.byteOffset, Math.floor(buf.byteLength / 8));
            vals = Array.from(arr);
          } else if (dtype === 'int32') {
            const arr = new Int32Array(buf.buffer, buf.byteOffset, Math.floor(buf.byteLength / 4));
            vals = Array.from(arr);
          } else {
            const arr = new Float32Array(buf.buffer, buf.byteOffset, Math.floor(buf.byteLength / 4));
            vals = Array.from(arr);
          }
          const shape = Array.isArray(cfg.shape) ? cfg.shape.map(Number) : [vals.length];
          return { value: vals.length === 1 && shape.length === 0 ? vals[0] : vals, shape };
        } catch {
          return null;
        }
      }
    }
  }
  return null;
}

function isKerasTensorObj(item: any): boolean {
  return Boolean(
    item &&
      typeof item === 'object' &&
      item.class_name === '__keras_tensor__' &&
      Array.isArray(item.config?.keras_history)
  );
}

function extractKerasTensorHistory(item: any): [string, number, number][] {
  if (!item) return [];
  if (Array.isArray(item)) {
    if (
      item.length >= 3 &&
      typeof item[0] === 'string' &&
      typeof item[1] === 'number' &&
      typeof item[2] === 'number'
    ) {
      return [[item[0], item[1], item[2]]];
    }
    const acc: [string, number, number][] = [];
    for (const child of item) {
      acc.push(...extractKerasTensorHistory(child));
    }
    return acc;
  }
  if (isKerasTensorObj(item)) {
    const h = item.config.keras_history;
    if (h.length >= 3) {
      return [[String(h[0]), Number(h[1]), Number(h[2])]];
    }
  }
  return [];
}

function getFirstInboundCall(node: any): { args: any[]; kwargs: Record<string, any> } {
  const inbound = node?.inbound_nodes;
  if (!Array.isArray(inbound) || inbound.length === 0) return { args: [], kwargs: {} };
  const first = inbound[0];
  if (first && typeof first === 'object' && !Array.isArray(first)) {
    return {
      args: Array.isArray(first.args) ? first.args : [],
      kwargs: first.kwargs && typeof first.kwargs === 'object' ? first.kwargs : {},
    };
  }
  // Legacy Keras 2 TFOpLambda / SlicingOpLambda stores kwargs in inbound_nodes[0][0][3]
  if (Array.isArray(first) && Array.isArray(first[0]) && typeof first[0][3] === 'object') {
    return { args: [first[0]], kwargs: first[0][3] || {} };
  }
  return { args: [], kwargs: {} };
}

function convertInboundNodes(
  inboundNodes: any,
  bypassMap: Map<string, [string, number, number]>,
  nestedSubmodelNames: Set<string> = new Set()
): any[] {
  if (!Array.isArray(inboundNodes) || inboundNodes.length === 0) return [];

  const resolveRef = (ref: [string, number, number]): [string, number, number] => {
    let cur = ref;
    const seen = new Set<string>();
    while (bypassMap.has(cur[0]) && !seen.has(cur[0])) {
      seen.add(cur[0]);
      cur = bypassMap.get(cur[0])!;
    }
    return cur;
  };

  const result: any[] = [];
  for (const node of inboundNodes) {
    if (Array.isArray(node)) {
      // Keras 2 array format already accounts for Container's internal inboundNodes[0]
      const refs = extractKerasTensorHistory(node).map((r) => {
        const resolved = resolveRef(r);
        return [resolved[0], resolved[1], resolved[2], {}];
      });
      if (refs.length > 0) result.push(refs);
    } else if (node && typeof node === 'object') {
      // Keras 3 object format { args, kwargs }:
      // TF.js reserves inboundNodes[0] on nested Model/Sequential containers for their internal definition,
      // so the first outer call to a nested submodel is nodeIndex 1 (not 0 as in Keras 3).
      const argsRefs = Array.isArray(node.args) ? extractKerasTensorHistory(node.args) : [];
      const kwargsRefs =
        node.kwargs && typeof node.kwargs === 'object'
          ? extractKerasTensorHistory(Object.values(node.kwargs))
          : [];
      const refs = [...argsRefs, ...kwargsRefs].map((r) => {
        const resolved = resolveRef(r);
        const adjustedNodeIdx = nestedSubmodelNames.has(resolved[0])
          ? resolved[1] + 1
          : resolved[1];
        return [resolved[0], adjustedNodeIdx, resolved[2], {}];
      });
      if (refs.length > 0) result.push(refs);
    }
  }
  return result;
}

function isPureAugmentationSequential(layer: any): boolean {
  if (layer?.class_name !== 'Sequential' || !Array.isArray(layer.config?.layers)) return false;
  const inner = layer.config.layers.filter((l: any) => l?.class_name !== 'InputLayer');
  return inner.length > 0 && inner.every((l: any) => AUGMENTATION_LAYER_CLASSES.has(l.class_name));
}

interface Keras3SnakePathInfo {
  snakePath: string[];
  snakeClass: string;
  classOrderIdx: number;
}

interface ConversionContext {
  allDatasets: Map<string, H5DatasetEntry>;
  usedH5Paths: Set<string>;
  strippedLayers: string[];
  detectedInputResolution: [number, number, number] | null;
  channelsFirst: boolean;
  hasInternalPreprocessing: boolean;
  architectureParts: string[];
  k3SnakePathMap: Map<string, Keras3SnakePathInfo>;
}

/**
 * Matches Keras 3 `keras.src.utils.naming.to_snake_case(cls.__name__)` used by
 * Keras 3.3+ `saving_lib.py` to name layer groups in `model.weights.h5`
 * (e.g., Conv2D -> conv2d, BatchNormalization -> batch_normalization, Functional -> functional).
 */
function toKerasSnakeCase(name: string): string {
  return name
    .replace(/\W+/g, '')
    .replace(/(.)([A-Z][a-z]+)/g, '$1_$2')
    .replace(/([a-z])([A-Z])/g, '$1_$2')
    .toLowerCase();
}

function convertLayerOrModel(
  node: any,
  ctx: ConversionContext,
  isRoot = false,
  parentNamePath: string[] = [],
  parentSnakePath: string[] = []
): any {
  const origClassName: string = node.class_name;
  const origConfig: Record<string, any> = node.config || {};
  const layerName: string = node.name || origConfig.name || origClassName.toLowerCase();

  // Nested or root Functional / Model
  if (origClassName === 'Functional' || origClassName === 'Model') {
    if (!isRoot && layerName) ctx.architectureParts.push(layerName);

    const rawLayers: any[] = Array.isArray(origConfig.layers) ? origConfig.layers : [];
    const bypassMap = new Map<string, [string, number, number]>();

    // Detect if this Functional graph uses Keras 3 inbound_nodes object syntax
    const usesKeras3Nodes = rawLayers.some(
      (l) =>
        Array.isArray(l.inbound_nodes) &&
        l.inbound_nodes.some((n: any) => n && typeof n === 'object' && !Array.isArray(n))
    );

    // Track non-bypassed nested Model/Functional/Sequential submodels so Keras 3 nodeIndex (0 -> 1) is adjusted
    const nestedSubmodelNames = new Set<string>();
    for (const l of rawLayers) {
      const lName = l.name || l.config?.name;
      const lClass = l.class_name;
      if (
        lName &&
        (lClass === 'Functional' || lClass === 'Model' || (lClass === 'Sequential' && !isPureAugmentationSequential(l)))
      ) {
        nestedSubmodelNames.add(lName);
      }
    }

    // First pass: detect layers to bypass (augmentation, Resizing, CenterCrop)
    for (const l of rawLayers) {
      const lName = l.name || l.config?.name;
      const lClass = l.class_name;
      const shouldBypass =
        AUGMENTATION_LAYER_CLASSES.has(lClass) ||
        isPureAugmentationSequential(l) ||
        lClass === 'Resizing' ||
        lClass === 'CenterCrop';

      if (shouldBypass && lName) {
        if (lClass === 'Resizing' && l.config?.height && l.config?.width) {
          ctx.detectedInputResolution = [Number(l.config.height), Number(l.config.width), 3];
        }
        const refs = convertInboundNodes(l.inbound_nodes, bypassMap);
        if (refs.length > 0 && refs[0].length > 0) {
          const first = refs[0][0];
          bypassMap.set(lName, [first[0], first[1], first[2]]);
          ctx.strippedLayers.push(`${lName} (${lClass})`);
        }
      }
    }

    const convertedLayers: any[] = [];
    const snakeCounts = new Map<string, number>();
    for (const l of rawLayers) {
      const lClass = String(l.class_name || '');
      const lName = l.name || l.config?.name || lClass.toLowerCase();
      const snakeBase = toKerasSnakeCase(lClass);
      const count = snakeCounts.get(snakeBase) || 0;
      snakeCounts.set(snakeBase, count + 1);
      const snakeGroupName = count === 0 ? snakeBase : `${snakeBase}_${count}`;
      const childNamePath = [...parentNamePath, lName];
      const childSnakePath = [...parentSnakePath, snakeGroupName];

      ctx.k3SnakePathMap.set(childNamePath.join('/'), {
        snakePath: childSnakePath,
        snakeClass: snakeBase,
        classOrderIdx: count,
      });

      if (lName && bypassMap.has(lName)) continue;
      const converted = convertLayerOrModel(l, ctx, false, childNamePath, childSnakePath);
      if (converted) {
        converted.inbound_nodes = convertInboundNodes(l.inbound_nodes, bypassMap, nestedSubmodelNames);
        convertedLayers.push(converted);
      }
    }

    const extractEndpointTuples = (eps: any): [string, number, number][] => {
      if (!eps) return [];
      if (Array.isArray(eps)) {
        if (eps.length >= 3 && typeof eps[0] === 'string' && typeof eps[1] === 'number' && typeof eps[2] === 'number') {
          return [[eps[0], eps[1], eps[2]]];
        }
        const acc: [string, number, number][] = [];
        for (const item of eps) acc.push(...extractEndpointTuples(item));
        return acc;
      }
      if (typeof eps === 'object') {
        const acc: [string, number, number][] = [];
        for (const val of Object.values(eps)) acc.push(...extractEndpointTuples(val));
        return acc;
      }
      return [];
    };

    const normalizeEndpoints = (eps: any, isOutputs: boolean): any[] => {
      const tuples = extractEndpointTuples(eps);
      return tuples.map(([origName, origNIdx, origTIdx]) => {
        let name = origName;
        let nIdx = origNIdx;
        let tIdx = origTIdx;
        const seen = new Set<string>();
        while (bypassMap.has(name) && !seen.has(name)) {
          seen.add(name);
          [name, nIdx, tIdx] = bypassMap.get(name)!;
        }
        if (isOutputs && usesKeras3Nodes && nestedSubmodelNames.has(name)) {
          nIdx = nIdx + 1;
        }
        return [name, nIdx, tIdx];
      });
    };

    let inputLayers = normalizeEndpoints(origConfig.input_layers, false);
    if (inputLayers.length === 0) {
      inputLayers = convertedLayers
        .filter((l) => l.class_name === 'InputLayer')
        .map((l) => [l.name || l.config?.name, 0, 0]);
    }
    const outputLayers = normalizeEndpoints(origConfig.output_layers, true);

    const result: any = {
      class_name: 'Model',
      config: {
        name: origConfig.name || layerName,
        layers: convertedLayers,
        input_layers: inputLayers,
        output_layers: outputLayers,
      },
    };
    if (!isRoot) result.name = layerName;
    return result;
  }

  // Sequential model (root or nested)
  if (origClassName === 'Sequential') {
    const rawLayers: any[] = Array.isArray(origConfig.layers) ? origConfig.layers : [];
    const convertedLayers: any[] = [];

    const buildShape = origConfig.build_input_shape || node.build_config?.input_shape;
    if (Array.isArray(buildShape) && buildShape.length === 4) {
      const dims = buildShape.slice(1).map(Number);
      if (dims.every((n) => n > 0)) {
        if ((dims[0] === 1 || dims[0] === 3) && dims[1] > 3 && dims[2] > 3) {
          ctx.channelsFirst = true;
          ctx.detectedInputResolution = [dims[1], dims[2], dims[0]];
        } else {
          ctx.detectedInputResolution = [dims[0], dims[1], dims[2]];
        }
      }
    }

    let hasInputLayer = false;
    const snakeCounts = new Map<string, number>();
    for (const l of rawLayers) {
      const lClass = String(l.class_name || '');
      const lName = l.name || l.config?.name || lClass.toLowerCase();
      const snakeBase = toKerasSnakeCase(lClass);
      const count = snakeCounts.get(snakeBase) || 0;
      snakeCounts.set(snakeBase, count + 1);
      const snakeGroupName = count === 0 ? snakeBase : `${snakeBase}_${count}`;
      const childNamePath = [...parentNamePath, lName];
      const childSnakePath = [...parentSnakePath, snakeGroupName];

      ctx.k3SnakePathMap.set(childNamePath.join('/'), {
        snakePath: childSnakePath,
        snakeClass: snakeBase,
        classOrderIdx: count,
      });

      if (AUGMENTATION_LAYER_CLASSES.has(lClass) || isPureAugmentationSequential(l)) {
        ctx.strippedLayers.push(`${lName} (${lClass})`);
        continue;
      }
      if (lClass === 'Resizing') {
        if (l.config?.height && l.config?.width) {
          ctx.detectedInputResolution = [Number(l.config.height), Number(l.config.width), 3];
        }
        ctx.strippedLayers.push(`${lName} (Resizing)`);
        continue;
      }
      if (lClass === 'InputLayer') hasInputLayer = true;

      const converted = convertLayerOrModel(l, ctx, false, childNamePath, childSnakePath);
      if (converted) convertedLayers.push(converted);
    }

    if (!hasInputLayer && convertedLayers.length > 0 && Array.isArray(buildShape)) {
      convertedLayers[0].config = convertedLayers[0].config || {};
      if (!convertedLayers[0].config.batch_input_shape) {
        convertedLayers[0].config.batch_input_shape = buildShape;
      }
    }

    const result: any = {
      class_name: 'Sequential',
      config: {
        name: origConfig.name || layerName,
        layers: convertedLayers,
      },
    };
    if (!isRoot) result.name = layerName;
    return result;
  }

  // InputLayer
  if (origClassName === 'InputLayer') {
    const rawShape =
      origConfig.batch_input_shape ||
      origConfig.batch_shape ||
      (Array.isArray(origConfig.shape) ? [null, ...origConfig.shape] : null) ||
      (Array.isArray(origConfig.input_shape) ? [null, ...origConfig.input_shape] : null);

    if (Array.isArray(rawShape) && rawShape.length === 4) {
      const dims = rawShape.slice(1).map(Number);
      if (dims.every((n) => n > 0)) {
        if ((dims[0] === 1 || dims[0] === 3) && dims[1] > 3 && dims[2] > 3) {
          ctx.channelsFirst = true;
          ctx.detectedInputResolution = [dims[1], dims[2], dims[0]];
        } else {
          ctx.detectedInputResolution = [dims[0], dims[1], dims[2]];
        }
      }
    }

    return {
      class_name: 'InputLayer',
      name: layerName,
      config: {
        batch_input_shape: rawShape || [null, 224, 224, 3],
        dtype: simplifyDtype(origConfig.dtype),
        sparse: false,
        name: layerName,
      },
    };
  }

  // Keras 3 GetItem (e.g. x[..., ::-1] RGB->BGR in ResNet50 / VGG16, or slicing x[:, :, :, :c])
  // Also handles Keras 2 SlicingOpLambda (__operators__.getitem)
  if (origClassName === 'GetItem' || origClassName === 'SlicingOpLambda') {
    const { args, kwargs } = getFirstInboundCall(node);
    const rawKey = args.length >= 2 ? args[1] : kwargs.slice_spec ?? kwargs.key ?? origConfig.key ?? [];
    const keySpec = normalizeKeySpec(rawKey);
    const reversesChannels = keySpec.some((k) => k.kind === 'slice' && k.step === -1);
    if (reversesChannels) ctx.hasInternalPreprocessing = true;

    return {
      class_name: 'GetItem',
      name: layerName,
      config: {
        name: layerName,
        trainable: false,
        dtype: 'float32',
        keySpec,
      },
    };
  }

  // Keras 2 TFOpLambda (e.g., tf.nn.bias_add, tf.math.truediv, tf.math.subtract, tf.cast)
  if (origClassName === 'TFOpLambda') {
    const fnName = String(origConfig.function || '').toLowerCase();
    const { args, kwargs } = getFirstInboundCall(node);
    const constArg =
      extractNumericConstant(kwargs.y) ||
      extractNumericConstant(kwargs.bias) ||
      extractNumericConstant(args[1]);

    if (fnName.includes('bias_add') || fnName.includes('add')) {
      ctx.hasInternalPreprocessing = true;
      return {
        class_name: 'K3ElementwiseOp',
        name: layerName,
        config: {
          name: layerName,
          trainable: false,
          dtype: 'float32',
          op: 'add',
          constValue: constArg?.value ?? null,
          constShape: constArg?.shape ?? null,
          constFirst: false,
        },
      };
    }
    if (fnName.includes('subtract') || fnName.includes('sub')) {
      ctx.hasInternalPreprocessing = true;
      return {
        class_name: 'K3ElementwiseOp',
        name: layerName,
        config: {
          name: layerName,
          trainable: false,
          dtype: 'float32',
          op: 'subtract',
          constValue: constArg?.value ?? null,
          constShape: constArg?.shape ?? null,
          constFirst: false,
        },
      };
    }
    if (fnName.includes('truediv') || fnName.includes('divide')) {
      ctx.hasInternalPreprocessing = true;
      return {
        class_name: 'K3ElementwiseOp',
        name: layerName,
        config: {
          name: layerName,
          trainable: false,
          dtype: 'float32',
          op: 'true_divide',
          constValue: constArg?.value ?? null,
          constShape: constArg?.shape ?? null,
          constFirst: false,
        },
      };
    }
    if (fnName.includes('multiply') || fnName.includes('mul')) {
      return {
        class_name: 'K3ElementwiseOp',
        name: layerName,
        config: {
          name: layerName,
          trainable: false,
          dtype: 'float32',
          op: 'multiply',
          constValue: constArg?.value ?? null,
          constShape: constArg?.shape ?? null,
          constFirst: false,
        },
      };
    }
    if (fnName.includes('cast')) {
      return {
        class_name: 'K3UnaryOp',
        name: layerName,
        config: { name: layerName, trainable: false, dtype: 'float32', op: 'cast' },
      };
    }
  }

  // Keras 3 Rescaling layer -> K3Rescaling (exact y = x * scale + offset, zero dummy weights)
  if (origClassName === 'Rescaling') {
    ctx.hasInternalPreprocessing = true;
    return {
      class_name: 'K3Rescaling',
      name: layerName,
      config: {
        name: layerName,
        trainable: false,
        dtype: 'float32',
        scale: Number(origConfig.scale ?? 1.0),
        offset: Number(origConfig.offset ?? 0.0),
      },
    };
  }

  // Keras 3 Normalization layer (EfficientNet!) -> K3Normalization (reads config OR HDF5 mean/variance)
  if (origClassName === 'Normalization') {
    ctx.hasInternalPreprocessing = true;
    let meanVals = flattenNumbers(origConfig.mean);
    let varVals = flattenNumbers(origConfig.variance);

    if (meanVals.length === 0 || varVals.length === 0) {
      const snakePrefix =
        parentSnakePath.length > 0 ? `/layers/${parentSnakePath.join('/layers/')}/vars/` : '';
      const normPaths = Array.from(ctx.allDatasets.keys())
        .filter(
          (p) =>
            !ctx.usedH5Paths.has(p) &&
            ((snakePrefix && p.startsWith(snakePrefix)) ||
              p.includes(`/${layerName}/vars/`) ||
              p.includes('/normalization/vars/'))
        )
        .sort();
      if (normPaths.length >= 2) {
        meanVals = Array.from(ctx.allDatasets.get(normPaths[0])!.getFloat32());
        varVals = Array.from(ctx.allDatasets.get(normPaths[1])!.getFloat32());
        normPaths.forEach((p) => ctx.usedH5Paths.add(p));
      }
    }

    return {
      class_name: 'K3Normalization',
      name: layerName,
      config: {
        name: layerName,
        trainable: false,
        dtype: 'float32',
        meanVals: meanVals.length > 0 ? meanVals : [0],
        varVals: varVals.length > 0 ? varVals : [1],
        epsilon: 1e-7,
      },
    };
  }

  // Keras 3 binary arithmetic ops: Add, BiasAdd, Subtract, Multiply, TrueDivide, FloorDivide, Maximum, Minimum, Power
  if (BINARY_OP_CLASS_MAP[origClassName]) {
    const mappedOp = BINARY_OP_CLASS_MAP[origClassName];
    const { args, kwargs } = getFirstInboundCall(node);
    const tensorRefs = [
      ...extractKerasTensorHistory(args),
      ...extractKerasTensorHistory(Object.values(kwargs)),
    ];

    // Check if there is a constant operand (scalar or numpy/array, e.g. x - [103.939, 116.779, 123.68], x / 127.5)
    let constOperand: { value: number | number[]; shape: number[] | null } | null = null;
    let constFirst = false;

    if (args.length >= 2) {
      if (!isKerasTensorObj(args[0]) && isKerasTensorObj(args[1])) {
        constOperand = extractNumericConstant(args[0]);
        constFirst = true;
      } else if (isKerasTensorObj(args[0]) && !isKerasTensorObj(args[1])) {
        constOperand = extractNumericConstant(args[1]);
      }
    }
    if (!constOperand && kwargs.y !== undefined && !isKerasTensorObj(kwargs.y)) {
      constOperand = extractNumericConstant(kwargs.y);
    }
    if (!constOperand && kwargs.x !== undefined && !isKerasTensorObj(kwargs.x)) {
      constOperand = extractNumericConstant(kwargs.x);
      constFirst = true;
    }

    const needsCustomBinary =
      constOperand !== null ||
      tensorRefs.length < 2 ||
      origClassName === 'TrueDivide' ||
      origClassName === 'FloorDivide' ||
      origClassName === 'Power' ||
      origClassName === 'BiasAdd';

    if (needsCustomBinary) {
      if (constOperand !== null) ctx.hasInternalPreprocessing = true;
      return {
        class_name: 'K3ElementwiseOp',
        name: layerName,
        config: {
          name: layerName,
          trainable: false,
          dtype: 'float32',
          op: mappedOp,
          constValue: constOperand?.value ?? null,
          constShape: constOperand?.shape ?? null,
          constFirst,
        },
      };
    }
  }

  // Keras 3 unary ops (Cast, Clip, HardSwish, HardSigmoid, SiLU, GELU, etc.)
  if (UNARY_OP_CLASS_MAP[origClassName]) {
    const { args, kwargs } = getFirstInboundCall(node);
    const clipMin = Number(kwargs.x_min ?? args[1] ?? origConfig.min_value ?? 0);
    const clipMax = Number(kwargs.x_max ?? args[2] ?? origConfig.max_value ?? 6);
    return {
      class_name: 'K3UnaryOp',
      name: layerName,
      config: {
        name: layerName,
        trainable: false,
        dtype: 'float32',
        op: UNARY_OP_CLASS_MAP[origClassName],
        clipMin,
        clipMax,
      },
    };
  }

  // GlobalAveragePooling2D / GlobalMaxPooling2D with keepdims: true (MobileNetV3 / EfficientNet SE!)
  if (
    (origClassName === 'GlobalAveragePooling2D' || origClassName === 'GlobalMaxPooling2D') &&
    origConfig.keepdims === true
  ) {
    const isChannelsFirst = origConfig.data_format === 'channels_first';
    return {
      class_name: 'K3ReduceOp',
      name: layerName,
      config: {
        name: layerName,
        trainable: false,
        dtype: 'float32',
        op: origClassName === 'GlobalMaxPooling2D' ? 'max' : 'mean',
        axes: isChannelsFirst ? [2, 3] : [1, 2],
        keepDims: true,
      },
    };
  }

  // Keras 3 reduction ops (Mean, ReduceMean, Sum, Max, Min)
  if (REDUCE_OP_CLASS_MAP[origClassName]) {
    const { args, kwargs } = getFirstInboundCall(node);
    const rawAxis = kwargs.axis ?? origConfig.axis ?? args[1] ?? -1;
    const axes = Array.isArray(rawAxis) ? rawAxis.map(Number) : [Number(rawAxis)];
    const keepDims = Boolean(kwargs.keepdims ?? origConfig.keepdims ?? false);
    return {
      class_name: 'K3ReduceOp',
      name: layerName,
      config: {
        name: layerName,
        trainable: false,
        dtype: 'float32',
        op: REDUCE_OP_CLASS_MAP[origClassName],
        axes,
        keepDims,
      },
    };
  }

  // Keras 3 shape ops (ExpandDims, Squeeze, Transpose, Pad, Stack)
  if (
    origClassName === 'ExpandDims' ||
    origClassName === 'Squeeze' ||
    origClassName === 'Transpose' ||
    origClassName === 'Pad' ||
    origClassName === 'Stack'
  ) {
    const { args, kwargs } = getFirstInboundCall(node);
    const opName =
      origClassName === 'ExpandDims'
        ? 'expand_dims'
        : origClassName === 'Squeeze'
        ? 'squeeze'
        : origClassName === 'Transpose'
        ? 'transpose'
        : origClassName === 'Pad'
        ? 'pad'
        : 'stack';

    const rawAxis = kwargs.axis ?? origConfig.axis ?? (typeof args[1] === 'number' ? args[1] : -1);
    const axes = Array.isArray(rawAxis) ? rawAxis.map(Number) : typeof rawAxis === 'number' ? [rawAxis] : [];
    const perm = Array.isArray(kwargs.axes ?? origConfig.axes ?? args[1])
      ? (kwargs.axes ?? origConfig.axes ?? args[1]).map(Number)
      : [];
    const paddings = Array.isArray(kwargs.pad_width ?? origConfig.pad_width ?? args[1])
      ? kwargs.pad_width ?? origConfig.pad_width ?? args[1]
      : [];

    return {
      class_name: 'K3ShapeOp',
      name: layerName,
      config: {
        name: layerName,
        trainable: false,
        dtype: 'float32',
        op: opName,
        axis: typeof rawAxis === 'number' ? rawAxis : -1,
        axes,
        perm,
        paddings,
        constantValue: Number(kwargs.constant_values ?? origConfig.constant_values ?? 0),
      },
    };
  }

  // ConvNeXt LayerScale
  if (origClassName === 'LayerScale') {
    return {
      class_name: 'LayerScale',
      name: layerName,
      config: {
        name: layerName,
        trainable: Boolean(origConfig.trainable ?? true),
        dtype: 'float32',
        init_values: Number(origConfig.init_values ?? 1e-6),
        projection_dim: Number(origConfig.projection_dim ?? 0),
      },
    };
  }

  // ConvNeXt / EfficientNetV2 StochasticDepth / DropPath (identity at inference)
  if (origClassName === 'StochasticDepth' || origClassName === 'DropPath') {
    return {
      class_name: 'K3StochasticDepth',
      name: layerName,
      config: {
        name: layerName,
        trainable: false,
        dtype: 'float32',
      },
    };
  }

  // Standard layer conversion
  const newConfig: Record<string, any> = {};
  const stripKeys = new Set([
    'module',
    'registered_name',
    'build_config',
    'compile_config',
    'quantization_config',
    'lora_rank',
    'synchronized',
    'optional',
    'ragged',
    'sparse',
    'batch_shape',
  ]);

  for (const [k, v] of Object.entries(origConfig)) {
    if (stripKeys.has(k)) continue;
    if (k === 'dtype') {
      newConfig[k] = simplifyDtype(v);
      continue;
    }
    if (k === 'activation') {
      newConfig[k] = normalizeActivation(v);
      continue;
    }
    if (k === 'keepdims' && v === false) {
      continue;
    }
    if (k === 'groups' && origClassName === 'DepthwiseConv2D') {
      continue;
    }
    newConfig[k] = cleanSerializerObj(v);
  }

  if (!newConfig.name) newConfig.name = layerName;
  if (!newConfig.dtype) newConfig.dtype = 'float32';

  if (origClassName === 'BatchNormalization' && Array.isArray(newConfig.axis) && newConfig.axis.length === 1) {
    newConfig.axis = newConfig.axis[0];
  }

  if (origClassName === 'Activation' && newConfig.activation) {
    newConfig.activation = normalizeActivation(newConfig.activation);
  }

  return {
    class_name: origClassName,
    name: layerName,
    config: newConfig,
  };
}

function collectH5Datasets(h5File: any): Map<string, H5DatasetEntry> {
  const datasets = new Map<string, H5DatasetEntry>();

  const walk = (groupPath: string) => {
    const obj = h5File.get(groupPath);
    if (!obj) return;
    if (typeof obj.keys === 'function') {
      const keys: string[] = obj.keys();
      for (const k of keys) {
        const childPath = groupPath === '/' ? `/${k}` : `${groupPath}/${k}`;
        walk(childPath);
      }
    } else if (obj.shape && obj.value !== undefined) {
      const shape = Array.isArray(obj.shape) ? obj.shape.map(Number) : [];
      datasets.set(groupPath, {
        fullPath: groupPath,
        shape,
        getFloat32: () => {
          const val = obj.value;
          if (val instanceof Float32Array) return val;
          if (ArrayBuffer.isView(val)) {
            const arr = val as unknown as ArrayLike<number>;
            const out = new Float32Array(arr.length);
            for (let i = 0; i < arr.length; i++) out[i] = Number(arr[i]);
            return out;
          }
          if (Array.isArray(val)) {
            const flat = flattenNumbers(val);
            return Float32Array.from(flat);
          }
          if (typeof val === 'number') {
            return Float32Array.from([val]);
          }
          return new Float32Array(0);
        },
      });
    }
  };

  walk('/');
  return datasets;
}

function shapesEqual(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function product(shape: number[]): number {
  return shape.reduce((acc, n) => acc * n, 1);
}

function buildH5VarsIndex(
  allDatasets: Map<string, H5DatasetEntry>
): Map<string, Array<{ idx: number; entry: H5DatasetEntry }>> {
  const varsByPrefix = new Map<string, Array<{ idx: number; entry: H5DatasetEntry }>>();
  for (const [fullPath, entry] of allDatasets.entries()) {
    const m = fullPath.match(/^(.+\/vars\/)(\d+)$/);
    if (!m) continue;
    const prefix = m[1];
    const idx = Number(m[2]);
    let list = varsByPrefix.get(prefix);
    if (!list) {
      list = [];
      varsByPrefix.set(prefix, list);
    }
    list.push({ idx, entry });
  }
  for (const list of varsByPrefix.values()) {
    list.sort((a, b) => a.idx - b.idx);
  }
  return varsByPrefix;
}

function getH5ParentContainerPrefix(varsPrefix: string): string | null {
  // e.g. "/layers/functional/layers/conv2d/vars/" -> "/layers/functional/layers/"
  const m = varsPrefix.match(/^(.+\/)[^/]+\/vars\/$/);
  return m ? m[1] : null;
}

function getVarsPrefixDepth(varsPrefix: string): number {
  const matches = varsPrefix.match(/\/layers\//g);
  return matches ? matches.length : 0;
}

function extractNumericSuffix(groupName: string, snakeClass: string): number {
  if (groupName === snakeClass) return 0;
  const rest = groupName.slice(snakeClass.length + 1);
  const num = Number(rest);
  return Number.isFinite(num) ? num : Number.MAX_SAFE_INTEGER;
}

/**
 * Matches a TF.js layer's expected weights against datasets in a Keras 3 (.keras model.weights.h5)
 * or Keras 2 (.h5 model_weights) HDF5 archive.
 * Supports Keras 3.3+ snake_case group names (e.g. /layers/functional/layers/conv2d_1/vars/0),
 * Keras 3.0-3.2 layer.name group names, mixed nested paths, and Keras 2 /model_weights/.
 */
function findLayerWeightsInH5(
  layerPath: string[],
  layerName: string,
  snakeInfo: Keras3SnakePathInfo | undefined,
  expectedWeights: Array<{ originalName: string; name: string; shape: number[] }>,
  allDatasets: Map<string, H5DatasetEntry>,
  varsByPrefix: Map<string, Array<{ idx: number; entry: H5DatasetEntry }>>,
  usedPaths: Set<string>,
  submodelH5ParentMap: Map<string, string>
): Float32Array[] | null {
  const parentKey = layerPath.length > 1 ? layerPath.slice(0, -1).join('/') : '';
  const snakePath = snakeInfo?.snakePath || [];
  const snakeClass = snakeInfo?.snakeClass || '';
  const snakeLeaf = snakePath.length > 0 ? snakePath[snakePath.length - 1] : '';
  const snakeZeroIdx =
    snakeClass && snakeInfo && snakeInfo.classOrderIdx === 0 ? `${snakeClass}_0` : '';

  const recordMatchContainer = (prefix: string) => {
    if (!parentKey || submodelH5ParentMap.has(parentKey)) return;
    const containerPref = getH5ParentContainerPrefix(prefix);
    if (containerPref) {
      submodelH5ParentMap.set(parentKey, containerPref);
    }
  };

  const matchVarsUnderPrefix = (prefix: string): Float32Array[] | null => {
    const entries = varsByPrefix.get(prefix);
    if (!entries || entries.length < expectedWeights.length) return null;

    const available = entries.filter((e) => !usedPaths.has(e.entry.fullPath));
    if (available.length < expectedWeights.length) return null;

    const chosen = available.slice(0, expectedWeights.length);
    for (let i = 0; i < expectedWeights.length; i++) {
      if (!shapesEqual(chosen[i].entry.shape, expectedWeights[i].shape)) {
        if (product(chosen[i].entry.shape) !== product(expectedWeights[i].shape)) {
          return null;
        }
      }
    }
    chosen.forEach((c) => usedPaths.add(c.entry.fullPath));
    recordMatchContainer(prefix);
    return chosen.map((c) => c.entry.getFloat32());
  };

  // Build ordered exact candidate prefixes (most specific first)
  const exactPrefixes: string[] = [];
  const pushUnique = (pref: string) => {
    if (pref && !exactPrefixes.includes(pref)) exactPrefixes.push(pref);
  };

  // 1. Discovered H5 parent container prefix for this nested submodel (fast O(1) path)
  const discoveredParent = parentKey ? submodelH5ParentMap.get(parentKey) : undefined;
  if (discoveredParent) {
    if (snakeLeaf) pushUnique(`${discoveredParent}${snakeLeaf}/vars/`);
    if (snakeZeroIdx) pushUnique(`${discoveredParent}${snakeZeroIdx}/vars/`);
    pushUnique(`${discoveredParent}${layerName}/vars/`);
  }

  // 2. Exact Keras 3.3+ snake_case path (e.g. /layers/functional/layers/conv2d_1/vars/)
  if (snakePath.length > 0) {
    pushUnique(`/layers/${snakePath.join('/layers/')}/vars/`);
    if (snakeZeroIdx) {
      pushUnique(`/layers/${[...snakePath.slice(0, -1), snakeZeroIdx].join('/layers/')}/vars/`);
    }
  }

  // 3. Mixed parent layer.name + leaf snake_case (e.g. /layers/resnet50/layers/conv2d_1/vars/)
  if (snakeLeaf && layerPath.length > 1) {
    pushUnique(`/layers/${[...layerPath.slice(0, -1), snakeLeaf].join('/layers/')}/vars/`);
  }

  // 4. Mixed parent snake_case + leaf layer.name (e.g. /layers/functional/layers/conv1_conv/vars/)
  if (snakePath.length > 1) {
    pushUnique(`/layers/${[...snakePath.slice(0, -1), layerName].join('/layers/')}/vars/`);
  }

  // 5. Exact Keras 3.0-3.2 layer.name path (e.g. /layers/resnet50/layers/conv1_conv/vars/)
  pushUnique(`/layers/${layerPath.join('/layers/')}/vars/`);

  // For top-level layers only, also check direct /layers/<name>/vars/ right away
  if (layerPath.length === 1) {
    if (snakeLeaf) pushUnique(`/layers/${snakeLeaf}/vars/`);
    if (snakeZeroIdx) pushUnique(`/layers/${snakeZeroIdx}/vars/`);
    pushUnique(`/layers/${layerName}/vars/`);
  }

  for (const pref of exactPrefixes) {
    const found = matchVarsUnderPrefix(pref);
    if (found) return found;
  }

  // 6. Wildcard parent container + exact snakeLeaf or layerName (prefer matching /layers/ depth first)
  const allVarPrefixes = Array.from(varsByPrefix.keys());
  const targetDepth = layerPath.length;
  const leafSuffixes: string[] = [];
  if (snakeLeaf) leafSuffixes.push(`/${snakeLeaf}/vars/`);
  if (snakeZeroIdx) leafSuffixes.push(`/${snakeZeroIdx}/vars/`);
  if (!leafSuffixes.includes(`/${layerName}/vars/`)) leafSuffixes.push(`/${layerName}/vars/`);

  for (const suffix of leafSuffixes) {
    const matching = allVarPrefixes.filter((p) => p.endsWith(suffix));
    matching.sort((a, b) => {
      const aMatch = getVarsPrefixDepth(a) === targetDepth ? 0 : 1;
      const bMatch = getVarsPrefixDepth(b) === targetDepth ? 0 : 1;
      return aMatch - bMatch;
    });
    for (const pref of matching) {
      const found = matchVarsUnderPrefix(pref);
      if (found) return found;
    }
  }

  // 7. Numerically-sorted sequential snakeClass fallback within the container's H5 group
  // Handles any ±1 counter offset (e.g., stripped or unbuilt sibling layers) while strictly preserving layer order & shapes.
  if (snakeClass) {
    const containerCandidates: string[] = [];
    if (discoveredParent) {
      containerCandidates.push(discoveredParent);
    } else if (layerPath.length === 1) {
      containerCandidates.push('/layers/');
    } else {
      if (snakePath.length > 1) {
        containerCandidates.push(`/layers/${snakePath.slice(0, -1).join('/layers/')}/layers/`);
      }
      containerCandidates.push(`/layers/${layerPath.slice(0, -1).join('/layers/')}/layers/`);
      // Also include any container prefix discovered in varsByPrefix (matching depth first)
      const extraContainers: Array<{ cp: string; depthDiff: number }> = [];
      for (const vp of allVarPrefixes) {
        const cp = getH5ParentContainerPrefix(vp);
        if (cp && !containerCandidates.includes(cp) && !extraContainers.some((e) => e.cp === cp)) {
          extraContainers.push({ cp, depthDiff: Math.abs(getVarsPrefixDepth(vp) - targetDepth) });
        }
      }
      extraContainers.sort((a, b) => a.depthDiff - b.depthDiff);
      for (const e of extraContainers) containerCandidates.push(e.cp);
    }

    const leafRegex = new RegExp(`^${snakeClass.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?:_\\d+)?$`);
    for (const containerPref of containerCandidates) {
      const siblingGroups: Array<{ prefix: string; order: number }> = [];
      for (const vp of allVarPrefixes) {
        if (!vp.startsWith(containerPref)) continue;
        const rest = vp.slice(containerPref.length);
        const m = rest.match(/^([^/]+)\/vars\/$/);
        if (!m) continue;
        const groupName = m[1];
        if (!leafRegex.test(groupName)) continue;
        siblingGroups.push({ prefix: vp, order: extractNumericSuffix(groupName, snakeClass) });
      }
      siblingGroups.sort((a, b) => a.order - b.order);
      for (const cand of siblingGroups) {
        const found = matchVarsUnderPrefix(cand.prefix);
        if (found) return found;
      }
    }
  }

  // 8. Legacy Keras 2 (.h5) `/model_weights/` named weight match
  const allPaths = Array.from(allDatasets.keys());
  const k2NestedPrefix = `/model_weights/${layerPath.join('/')}/`;
  const k2DirectPrefix = `/model_weights/${layerName}/`;

  const matchNamedUnderPrefix = (prefix: string): Float32Array[] | null => {
    const subPaths = allPaths.filter((p) => p.startsWith(prefix) && !usedPaths.has(p));
    if (subPaths.length < expectedWeights.length) return null;

    const chosenEntries: H5DatasetEntry[] = [];
    const localUsed = new Set<string>();

    for (const ew of expectedWeights) {
      const shortWeightName = ew.originalName.split('/').pop() || ew.name.split('/').pop() || '';
      const baseShort = shortWeightName.replace(/:\d+$/, '');

      const matchPath = subPaths.find((p) => {
        if (localUsed.has(p)) return false;
        const leaf = path.basename(p).replace(/:\d+$/, '');
        if (leaf !== baseShort) return false;
        const entry = allDatasets.get(p)!;
        return shapesEqual(entry.shape, ew.shape) || product(entry.shape) === product(ew.shape);
      });

      if (!matchPath) return null;
      localUsed.add(matchPath);
      chosenEntries.push(allDatasets.get(matchPath)!);
    }

    chosenEntries.forEach((e) => usedPaths.add(e.fullPath));
    return chosenEntries.map((e) => e.getFloat32());
  };

  let found = matchNamedUnderPrefix(k2NestedPrefix) || matchNamedUnderPrefix(k2DirectPrefix);
  if (found) return found;

  for (const p of allPaths) {
    if (p.includes(`/${layerName}/`) && !usedPaths.has(p)) {
      const idx = p.indexOf(`/${layerName}/`);
      const pref = p.slice(0, idx + `/${layerName}/`.length);
      found = matchNamedUnderPrefix(pref);
      if (found) return found;
    }
  }

  return null;
}

/**
 * Converts a Keras 3 `.keras` archive (or legacy Keras 2 `.h5` model) into
 * an official TensorFlow.js `model.json` + `.bin` weight shard(s), validating
 * topology and every single layer weight shape through `@tensorflow/tfjs`.
 */
export async function convertKerasModelToTfjs(
  fileBuffer: Buffer,
  originalFilename: string
): Promise<ConvertedKerasModel> {
  registerKeras3CustomLayers();
  const h5 = await import('h5wasm/node');
  await h5.ready;

  let kerasConfig: any = null;
  let kerasVersion = '3.x';
  let h5Buffer: Buffer | null = null;

  if (isZipBuffer(fileBuffer)) {
    const zip = await JSZip.loadAsync(fileBuffer);
    const configEntry = zip.file('config.json');
    if (!configEntry) {
      throw new Error(
        `Invalid .keras archive "${originalFilename}": missing config.json inside archive.`
      );
    }
    kerasConfig = JSON.parse(await configEntry.async('string'));

    const metaEntry = zip.file('metadata.json');
    if (metaEntry) {
      try {
        const metaJson = JSON.parse(await metaEntry.async('string'));
        if (metaJson.keras_version) kerasVersion = String(metaJson.keras_version);
      } catch {
        // Ignore optional metadata parse errors
      }
    }

    const weightsEntry = zip.file('model.weights.h5') || zip.file(/\.weights\.h5$/i)[0];
    if (!weightsEntry) {
      throw new Error(
        `Invalid .keras archive "${originalFilename}": missing model.weights.h5 inside archive.`
      );
    }
    h5Buffer = Buffer.from(await weightsEntry.async('uint8array'));
  } else if (isHdf5Buffer(fileBuffer)) {
    h5Buffer = fileBuffer;
    kerasVersion = '2.x (.h5)';
  } else {
    throw new Error(
      `Unsupported binary format in "${originalFilename}". Expected a Keras 3 (.keras) or Keras 2 (.h5) model file.`
    );
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fruitvision-keras-'));
  const tmpH5Path = path.join(tmpDir, 'weights.h5');
  fs.writeFileSync(tmpH5Path, h5Buffer);

  let h5File: any = null;
  try {
    h5File = new h5.File(tmpH5Path, 'r');

    if (!kerasConfig) {
      const rootAttrs = h5File.attrs || {};
      const rawCfg = rootAttrs.model_config?.value;
      if (!rawCfg) {
        throw new Error(
          `The .h5 file "${originalFilename}" contains weights only (no model_config). Please save the full model using model.save("fruit_model.keras") or export to TensorFlow.js.`
        );
      }
      kerasConfig =
        typeof rawCfg === 'string'
          ? JSON.parse(rawCfg)
          : JSON.parse(Buffer.from(rawCfg).toString('utf-8'));
      if (rootAttrs.keras_version?.value) {
        kerasVersion = String(rootAttrs.keras_version.value);
      }
    }

    const allDatasets = collectH5Datasets(h5File);
    const varsByPrefix = buildH5VarsIndex(allDatasets);
    const usedPaths = new Set<string>();
    const submodelH5ParentMap = new Map<string, string>();

    const ctx: ConversionContext = {
      allDatasets,
      usedH5Paths: usedPaths,
      strippedLayers: [],
      detectedInputResolution: null,
      channelsFirst: false,
      hasInternalPreprocessing: false,
      architectureParts: [],
      k3SnakePathMap: new Map(),
    };

    const convertedTopology = convertLayerOrModel(kerasConfig, ctx, true, [], []);

    await tf.ready();
    registerKeras3CustomLayers();

    let tfModel: tf.LayersModel;
    try {
      tfModel = await tf.models.modelFromJSON({ modelTopology: convertedTopology });
    } catch (topoErr: any) {
      // Log unique layer classes to server console to aid rapid debugging if any exotic op appears
      const layerClasses = new Set<string>();
      const collectClasses = (n: any) => {
        if (!n || typeof n !== 'object') return;
        if (n.class_name) layerClasses.add(String(n.class_name));
        if (Array.isArray(n.config?.layers)) n.config.layers.forEach(collectClasses);
      };
      collectClasses(kerasConfig);
      console.error('[KerasConverter] Topology build failed. Original layer classes:', Array.from(layerClasses));
      throw new Error(
        `Could not build TensorFlow.js graph from "${originalFilename}": ${topoErr.message}`
      );
    }

    const unmatchedLayers: string[] = [];
    let matchedWeightCount = 0;

    const assignWeightsRecursive = (layers: any[], parentPath: string[]) => {
      for (const layer of layers) {
        const currentPath = [...parentPath, layer.name];
        if (Array.isArray(layer.layers) && layer.layers.length > 0) {
          assignWeightsRecursive(layer.layers, currentPath);
          continue;
        }

        const expected = (layer.weights || []).map((w: any) => ({
          originalName: String(w.originalName || w.name),
          name: String(w.name),
          shape: Array.isArray(w.shape) ? w.shape.map(Number) : [],
        }));

        if (expected.length === 0) continue;

        const pathKey = currentPath.join('/');
        const snakeInfo = ctx.k3SnakePathMap.get(pathKey);

        const matchedArrays = findLayerWeightsInH5(
          currentPath,
          layer.name,
          snakeInfo,
          expected,
          allDatasets,
          varsByPrefix,
          usedPaths,
          submodelH5ParentMap
        );

        if (!matchedArrays) {
          unmatchedLayers.push(pathKey);
          continue;
        }

        const tensors = matchedArrays.map((arr, idx) =>
          tf.tensor(arr, expected[idx].shape, 'float32')
        );
        layer.setWeights(tensors);
        tensors.forEach((t) => t.dispose());
        matchedWeightCount += matchedArrays.length;
      }
    };

    try {
      assignWeightsRecursive(tfModel.layers, []);

      if (unmatchedLayers.length > 0) {
        console.error('[KerasConverter] Unmatched layers:', unmatchedLayers.slice(0, 15));
        console.error('[KerasConverter] Sample H5 dataset paths:', Array.from(allDatasets.keys()).slice(0, 20));
        const preview = unmatchedLayers.slice(0, 6).join(', ');
        throw new Error(
          `Failed to match trained HDF5 weights for ${unmatchedLayers.length} layer(s) (${preview}${unmatchedLayers.length > 6 ? '...' : ''}). ` +
            `Please convert this model with "tensorflowjs_converter" and upload model.json + .bin shards.`
        );
      }

      const savedHolder: { artifacts: tf.io.ModelArtifacts | null } = { artifacts: null };
      await tfModel.save(
        tf.io.withSaveHandler(async (artifacts) => {
          savedHolder.artifacts = artifacts;
          return {
            modelArtifactsInfo: {
              dateSaved: new Date(),
              modelTopologyType: 'JSON',
            },
          };
        })
      );

      const savedArtifacts = savedHolder.artifacts;
      if (!savedArtifacts || !savedArtifacts.weightData || !savedArtifacts.weightSpecs) {
        throw new Error('TensorFlow.js failed to serialize converted model weights.');
      }

      const rawWeightBuf = Buffer.from(
        savedArtifacts.weightData instanceof ArrayBuffer
          ? new Uint8Array(savedArtifacts.weightData)
          : Buffer.concat(
              (savedArtifacts.weightData as ArrayBuffer[]).map((ab) => Buffer.from(new Uint8Array(ab)))
            )
      );

      const SHARD_SIZE = 4 * 1024 * 1024;
      const weightShards: Array<{ filename: string; buffer: Buffer }> = [];
      const totalShards = Math.max(1, Math.ceil(rawWeightBuf.length / SHARD_SIZE));
      for (let i = 0; i < totalShards; i++) {
        const slice = rawWeightBuf.subarray(i * SHARD_SIZE, (i + 1) * SHARD_SIZE);
        weightShards.push({
          filename: `group1-shard${i + 1}of${totalShards}.bin`,
          buffer: Buffer.from(slice),
        });
      }

      const modelJson = {
        format: 'layers-model',
        generatedBy: `FruitVision Keras Converter (Keras ${kerasVersion})`,
        convertedBy: 'FruitVision AI Native Keras-to-TFJS Converter',
        modelTopology: savedArtifacts.modelTopology,
        weightsManifest: [
          {
            paths: weightShards.map((s) => s.filename),
            weights: savedArtifacts.weightSpecs,
          },
        ],
      };

      let inputResolution: [number, number, number] = ctx.detectedInputResolution || [224, 224, 3];
      let channelsFirst = ctx.channelsFirst;
      try {
        const inShape = tfModel.inputs?.[0]?.shape;
        if (Array.isArray(inShape) && inShape.length === 4) {
          const d1 = Number(inShape[1]);
          const d2 = Number(inShape[2]);
          const d3 = Number(inShape[3]);
          if (d1 > 0 && d2 > 0 && d3 > 0) {
            if ((d1 === 1 || d1 === 3) && d2 > 3 && d3 > 3) {
              channelsFirst = true;
              inputResolution = [d2, d3, d1];
            } else {
              channelsFirst = false;
              inputResolution = [d1, d2, d3];
            }
          }
        }
      } catch {
        // Keep detected resolution
      }

      const archLabel =
        ctx.architectureParts.length > 0
          ? `${kerasConfig.config?.name || kerasConfig.class_name} (${ctx.architectureParts.join(' + ')})`
          : `${kerasConfig.config?.name || kerasConfig.class_name} (Keras ${kerasVersion})`;

      let suggestedNormalization: NormalizationMode = '0_1';
      if (ctx.hasInternalPreprocessing) {
        suggestedNormalization = '0_255';
      } else if (archLabel.toLowerCase().includes('efficientnet')) {
        suggestedNormalization = '0_255';
      } else if (archLabel.toLowerCase().includes('mobilenet')) {
        suggestedNormalization = '-1_1';
      }

      return {
        modelJson,
        weightShards,
        architecture: archLabel,
        inputResolution,
        channelsFirst,
        suggestedNormalization,
        kerasVersion,
        matchedWeightCount,
        strippedLayers: ctx.strippedLayers,
      };
    } finally {
      tfModel.dispose();
    }
  } finally {
    if (h5File) {
      try {
        h5File.close();
      } catch {
        // Ignore close errors
      }
    }
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // Ignore temp cleanup errors
    }
  }
}
