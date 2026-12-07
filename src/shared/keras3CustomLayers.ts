import * as tf from '@tensorflow/tfjs';

let registered = false;

export interface ParsedSlice {
  kind: 'slice';
  start: number | null;
  stop: number | null;
  step: number | null;
}

export interface ParsedEllipsis {
  kind: 'ellipsis';
}

export interface ParsedNewAxis {
  kind: 'newaxis';
}

export interface ParsedIndex {
  kind: 'index';
  value: number;
}

export type KeyItem = ParsedSlice | ParsedEllipsis | ParsedNewAxis | ParsedIndex;

/**
 * Normalizes Keras 3 serialized GetItem indexing args (slices, tuples, ellipsis, ints, null)
 * into a clean JSON-serializable KeyItem[] representation.
 */
export function normalizeKeySpec(rawKey: any): KeyItem[] {
  const unwrapTuple = (x: any): any[] => {
    if (Array.isArray(x)) return x;
    if (x && typeof x === 'object') {
      if (
        (x.class_name === '__tuple__' || x.class_name === 'tuple') &&
        Array.isArray(x.config?.items)
      ) {
        return x.config.items;
      }
      if (Array.isArray(x.items)) return x.items;
    }
    return [x];
  };

  const rawItems = unwrapTuple(rawKey);
  return rawItems.map((item): KeyItem => {
    if (item === null || item === undefined) {
      return { kind: 'newaxis' };
    }
    if (typeof item === 'number') {
      return { kind: 'index', value: item };
    }
    if (item === '...' || item === 'Ellipsis') {
      return { kind: 'ellipsis' };
    }
    if (typeof item === 'object') {
      if (
        item.kind === 'slice' ||
        item.class_name === '__slice__' ||
        item.class_name === 'slice'
      ) {
        const cfg = item.config || item;
        return {
          kind: 'slice',
          start: cfg.start !== null && cfg.start !== undefined ? Number(cfg.start) : null,
          stop: cfg.stop !== null && cfg.stop !== undefined ? Number(cfg.stop) : null,
          step: cfg.step !== null && cfg.step !== undefined ? Number(cfg.step) : null,
        };
      }
      if (
        item.kind === 'ellipsis' ||
        item.class_name === '__ellipsis__' ||
        item.class_name === 'ellipsis'
      ) {
        return { kind: 'ellipsis' };
      }
      if (item.kind === 'newaxis') {
        return { kind: 'newaxis' };
      }
      if (item.kind === 'index' && typeof item.value === 'number') {
        return { kind: 'index', value: item.value };
      }
    }
    // Default full slice
    return { kind: 'slice', start: null, stop: null, step: null };
  });
}

function expandEllipsis(items: KeyItem[], rank: number): KeyItem[] {
  const nonNewAxisCount = items.filter((it) => it.kind !== 'newaxis' && it.kind !== 'ellipsis').length;
  const ellipsisIdx = items.findIndex((it) => it.kind === 'ellipsis');

  let expanded: KeyItem[];
  if (ellipsisIdx !== -1) {
    const missing = Math.max(0, rank - nonNewAxisCount);
    const fill: KeyItem[] = Array.from({ length: missing }, () => ({
      kind: 'slice' as const,
      start: null,
      stop: null,
      step: null,
    }));
    expanded = [
      ...items.slice(0, ellipsisIdx),
      ...fill,
      ...items.slice(ellipsisIdx + 1).filter((it) => it.kind !== 'ellipsis'),
    ];
  } else {
    expanded = [...items];
  }

  // Pad trailing axes with full slices if fewer items than rank
  const usedAxes = expanded.filter((it) => it.kind !== 'newaxis').length;
  for (let i = usedAxes; i < rank; i++) {
    expanded.push({ kind: 'slice', start: null, stop: null, step: null });
  }
  return expanded;
}

function computeSliceLength(dim: number | null, start: number | null, stop: number | null, step: number | null): number | null {
  if (dim === null || dim === undefined) return null;
  const st = step ?? 1;
  if (st === 0) return dim;
  if (st > 0) {
    let s = start === null ? 0 : start < 0 ? Math.max(0, dim + start) : Math.min(dim, start);
    let e = stop === null ? dim : stop < 0 ? Math.max(0, dim + stop) : Math.min(dim, stop);
    if (e <= s) return 0;
    return Math.ceil((e - s) / st);
  } else {
    let s = start === null ? dim - 1 : start < 0 ? Math.max(-1, dim + start) : Math.min(dim - 1, start);
    let e = stop === null ? -1 : stop < 0 ? Math.max(-1, dim + stop) : Math.min(dim - 1, stop);
    if (s <= e) return 0;
    return Math.ceil((s - e) / Math.abs(st));
  }
}

/**
 * Keras 3 GetItem layer: handles x[..., ::-1] (RGB->BGR in ResNet50/VGG16),
 * slicing x[:, :, :, :c], integer indexing x[:, 0], and newaxis expansion.
 */
export class GetItemLayer extends tf.layers.Layer {
  static className = 'GetItem';
  private keySpec: KeyItem[];

  constructor(config: any) {
    super(config);
    this.keySpec = normalizeKeySpec(config?.keySpec ?? config?.key ?? []);
  }

  computeOutputShape(inputShape: tf.Shape | tf.Shape[]): tf.Shape {
    const shape = (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape;
    const expanded = expandEllipsis(this.keySpec, shape.length);
    const outShape: Array<number | null> = [];
    let axis = 0;

    for (const item of expanded) {
      if (item.kind === 'newaxis') {
        outShape.push(1);
      } else if (item.kind === 'index') {
        axis++;
      } else if (item.kind === 'slice') {
        const dim = shape[axis] ?? null;
        outShape.push(computeSliceLength(dim, item.start, item.stop, item.step));
        axis++;
      }
    }
    return outShape;
  }

  call(inputs: tf.Tensor | tf.Tensor[]): tf.Tensor {
    return tf.tidy(() => {
      let x = Array.isArray(inputs) ? inputs[0] : inputs;
      const expanded = expandEllipsis(this.keySpec, x.rank);

      // Fast-path: pure channel reversal x[..., ::-1] (ResNet50 / VGG16 / Caffe preprocess_input)
      const isPureLastAxisReverse =
        expanded.length === x.rank &&
        expanded.slice(0, -1).every(
          (it) => it.kind === 'slice' && it.start === null && it.stop === null && (it.step === null || it.step === 1)
        ) &&
        expanded[expanded.length - 1].kind === 'slice' &&
        (expanded[expanded.length - 1] as ParsedSlice).start === null &&
        (expanded[expanded.length - 1] as ParsedSlice).stop === null &&
        (expanded[expanded.length - 1] as ParsedSlice).step === -1;

      if (isPureLastAxisReverse) {
        return tf.reverse(x, -1);
      }

      // General axis-by-axis execution
      let currentAxis = 0;
      const squeezeAxes: number[] = [];
      const reverseAxes: number[] = [];
      const newAxisPositions: number[] = [];

      const begin: number[] = [];
      const end: number[] = [];
      const strides: number[] = [];
      let beginMask = 0;
      let endMask = 0;
      let needsStrided = false;

      let outAxisCounter = 0;
      for (const item of expanded) {
        if (item.kind === 'newaxis') {
          newAxisPositions.push(outAxisCounter);
          outAxisCounter++;
          continue;
        }

        const dim = x.shape[currentAxis];
        if (item.kind === 'index') {
          const idx = item.value < 0 ? dim + item.value : item.value;
          begin.push(idx);
          end.push(idx + 1);
          strides.push(1);
          squeezeAxes.push(currentAxis);
          needsStrided = true;
          currentAxis++;
          continue;
        }

        if (item.kind === 'slice') {
          const step = item.step ?? 1;
          if (item.start === null && item.stop === null && step === 1) {
            begin.push(0);
            end.push(dim);
            strides.push(1);
            beginMask |= 1 << currentAxis;
            endMask |= 1 << currentAxis;
          } else if (item.start === null && item.stop === null && step === -1) {
            begin.push(0);
            end.push(dim);
            strides.push(1);
            beginMask |= 1 << currentAxis;
            endMask |= 1 << currentAxis;
            reverseAxes.push(currentAxis);
          } else {
            needsStrided = true;
            if (item.start === null) {
              begin.push(0);
              beginMask |= 1 << currentAxis;
            } else {
              begin.push(item.start);
            }
            if (item.stop === null) {
              end.push(0);
              endMask |= 1 << currentAxis;
            } else {
              end.push(item.stop);
            }
            strides.push(step);
          }
          currentAxis++;
          outAxisCounter++;
        }
      }

      if (needsStrided) {
        x = tf.stridedSlice(x, begin, end, strides, beginMask, endMask);
      }

      if (reverseAxes.length > 0) {
        x = tf.reverse(x, reverseAxes);
      }

      if (squeezeAxes.length > 0) {
        x = tf.squeeze(x, squeezeAxes);
      }

      for (const pos of newAxisPositions) {
        x = tf.expandDims(x, pos);
      }

      return x;
    });
  }

  getConfig(): tf.serialization.ConfigDict {
    const base = super.getConfig();
    return { ...base, keySpec: this.keySpec as any };
  }
}

/**
 * Keras 3 elementwise binary op with constant scalar/array operand (e.g., x - [103.939, 116.779, 123.68],
 * x / 127.5, x - 1.0, x * scale) or 2 input tensors.
 */
export class K3ElementwiseOpLayer extends tf.layers.Layer {
  static className = 'K3ElementwiseOp';
  private op: string;
  private constValue: number | number[] | null;
  private constShape: number[] | null;
  private constFirst: boolean;

  constructor(config: any) {
    super(config);
    this.op = String(config?.op || 'add');
    this.constValue = config?.constValue ?? null;
    this.constShape = Array.isArray(config?.constShape) ? config.constShape : null;
    this.constFirst = Boolean(config?.constFirst);
  }

  computeOutputShape(inputShape: tf.Shape | tf.Shape[]): tf.Shape {
    return (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape;
  }

  call(inputs: tf.Tensor | tf.Tensor[]): tf.Tensor {
    return tf.tidy(() => {
      const list = Array.isArray(inputs) ? inputs : [inputs];
      let a: tf.Tensor;
      let b: tf.Tensor;

      if (list.length >= 2) {
        a = list[0];
        b = list[1];
      } else {
        const x = list[0];
        const c =
          this.constValue === null
            ? tf.scalar(0, 'float32')
            : typeof this.constValue === 'number'
            ? tf.scalar(this.constValue, 'float32')
            : this.constShape && this.constShape.length > 0
            ? tf.tensor(this.constValue, this.constShape, 'float32')
            : tf.tensor1d(this.constValue, 'float32');
        a = this.constFirst ? c : x;
        b = this.constFirst ? x : c;
      }

      switch (this.op) {
        case 'add':
          return tf.add(a, b);
        case 'subtract':
          return tf.sub(a, b);
        case 'multiply':
          return tf.mul(a, b);
        case 'true_divide':
          return tf.div(a, b);
        case 'floor_divide':
          return tf.floorDiv(a, b);
        case 'maximum':
          return tf.maximum(a, b);
        case 'minimum':
          return tf.minimum(a, b);
        case 'power':
          return tf.pow(a, b);
        default:
          return tf.add(a, b);
      }
    });
  }

  getConfig(): tf.serialization.ConfigDict {
    const base = super.getConfig();
    return {
      ...base,
      op: this.op,
      constValue: this.constValue,
      constShape: this.constShape,
      constFirst: this.constFirst,
    };
  }
}

/**
 * Keras 3 unary op layer: Cast, Clip, HardSigmoid, HardSiLU, SiLU, GELU, ReLU6, Sqrt, Rsqrt, Abs, Neg, etc.
 */
export class K3UnaryOpLayer extends tf.layers.Layer {
  static className = 'K3UnaryOp';
  private op: string;
  private clipMin: number;
  private clipMax: number;

  constructor(config: any) {
    super(config);
    this.op = String(config?.op || 'identity');
    this.clipMin = Number(config?.clipMin ?? 0);
    this.clipMax = Number(config?.clipMax ?? 6);
  }

  computeOutputShape(inputShape: tf.Shape | tf.Shape[]): tf.Shape {
    return (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape;
  }

  call(inputs: tf.Tensor | tf.Tensor[]): tf.Tensor {
    return tf.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      switch (this.op) {
        case 'cast':
          return tf.cast(x, 'float32');
        case 'abs':
          return tf.abs(x);
        case 'neg':
          return tf.neg(x);
        case 'exp':
          return tf.exp(x);
        case 'log':
          return tf.log(x);
        case 'sqrt':
          return tf.sqrt(x);
        case 'rsqrt':
          return tf.rsqrt(x);
        case 'square':
          return tf.square(x);
        case 'reciprocal':
          return tf.reciprocal(x);
        case 'clip':
          return tf.clipByValue(x, this.clipMin, this.clipMax);
        case 'relu':
          return tf.relu(x);
        case 'relu6':
          return tf.clipByValue(x, 0, 6);
        case 'sigmoid':
          return tf.sigmoid(x);
        case 'tanh':
          return tf.tanh(x);
        case 'softmax':
          return tf.softmax(x, -1);
        case 'silu':
        case 'swish':
          return tf.mul(x, tf.sigmoid(x));
        case 'hard_sigmoid':
          return tf.clipByValue(tf.div(tf.add(x, 3), 6), 0, 1);
        case 'hard_silu':
        case 'hard_swish':
          return tf.mul(x, tf.clipByValue(tf.div(tf.add(x, 3), 6), 0, 1));
        case 'gelu': {
          // Exact GELU via erf approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
          return tf.mul(tf.mul(0.5, x), tf.add(1, tf.erf(tf.div(x, Math.SQRT2))));
        }
        default:
          return x.clone();
      }
    });
  }

  getConfig(): tf.serialization.ConfigDict {
    const base = super.getConfig();
    return { ...base, op: this.op, clipMin: this.clipMin, clipMax: this.clipMax };
  }
}

/**
 * Keras 3 reduction op layer (Mean, Sum, Max, Min, GlobalAveragePooling2D with keepdims=true).
 */
export class K3ReduceOpLayer extends tf.layers.Layer {
  static className = 'K3ReduceOp';
  private op: string;
  private axes: number[];
  private keepDims: boolean;

  constructor(config: any) {
    super(config);
    this.op = String(config?.op || 'mean');
    const rawAxes = config?.axes;
    this.axes = Array.isArray(rawAxes)
      ? rawAxes.map(Number)
      : typeof rawAxes === 'number'
      ? [rawAxes]
      : [1, 2];
    this.keepDims = Boolean(config?.keepDims);
  }

  computeOutputShape(inputShape: tf.Shape | tf.Shape[]): tf.Shape {
    const shape = (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape;
    const rank = shape.length;
    const normAxes = new Set(this.axes.map((a) => (a < 0 ? rank + a : a)));
    const out: Array<number | null> = [];
    for (let i = 0; i < rank; i++) {
      if (normAxes.has(i)) {
        if (this.keepDims) out.push(1);
      } else {
        out.push(shape[i]);
      }
    }
    return out;
  }

  call(inputs: tf.Tensor | tf.Tensor[]): tf.Tensor {
    return tf.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      switch (this.op) {
        case 'sum':
          return tf.sum(x, this.axes, this.keepDims);
        case 'max':
          return tf.max(x, this.axes, this.keepDims);
        case 'min':
          return tf.min(x, this.axes, this.keepDims);
        case 'mean':
        default:
          return tf.mean(x, this.axes, this.keepDims);
      }
    });
  }

  getConfig(): tf.serialization.ConfigDict {
    const base = super.getConfig();
    return { ...base, op: this.op, axes: this.axes, keepDims: this.keepDims };
  }
}

/**
 * Keras 3 shape manipulation ops: ExpandDims, Squeeze, Transpose, Pad, Stack.
 */
export class K3ShapeOpLayer extends tf.layers.Layer {
  static className = 'K3ShapeOp';
  private op: string;
  private axis: number;
  private axes: number[];
  private perm: number[];
  private paddings: [number, number][];
  private constantValue: number;

  constructor(config: any) {
    super(config);
    this.op = String(config?.op || 'identity');
    this.axis = Number(config?.axis ?? -1);
    this.axes = Array.isArray(config?.axes) ? config.axes.map(Number) : [];
    this.perm = Array.isArray(config?.perm) ? config.perm.map(Number) : [];
    this.paddings = Array.isArray(config?.paddings) ? config.paddings : [];
    this.constantValue = Number(config?.constantValue ?? 0);
  }

  computeOutputShape(inputShape: tf.Shape | tf.Shape[]): tf.Shape {
    const isMulti = Array.isArray(inputShape[0]);
    const shape = (isMulti ? inputShape[0] : inputShape) as tf.Shape;

    if (this.op === 'expand_dims') {
      const out = [...shape];
      const pos = this.axis < 0 ? out.length + 1 + this.axis : this.axis;
      out.splice(pos, 0, 1);
      return out;
    }
    if (this.op === 'squeeze') {
      const squeezeSet = new Set(
        this.axes.length > 0
          ? this.axes.map((a) => (a < 0 ? shape.length + a : a))
          : shape.map((d, i) => (d === 1 ? i : -1)).filter((i) => i >= 0)
      );
      return shape.filter((_, i) => !squeezeSet.has(i));
    }
    if (this.op === 'transpose' && this.perm.length === shape.length) {
      return this.perm.map((p) => shape[p]);
    }
    if (this.op === 'pad' && this.paddings.length === shape.length) {
      return shape.map((d, i) => (d === null ? null : d + this.paddings[i][0] + this.paddings[i][1]));
    }
    if (this.op === 'stack' && isMulti) {
      const count = (inputShape as tf.Shape[]).length;
      const out = [...shape];
      const pos = this.axis < 0 ? out.length + 1 + this.axis : this.axis;
      out.splice(pos, 0, count);
      return out;
    }
    return shape;
  }

  call(inputs: tf.Tensor | tf.Tensor[]): tf.Tensor {
    return tf.tidy(() => {
      const list = Array.isArray(inputs) ? inputs : [inputs];
      const x = list[0];
      if (this.op === 'expand_dims') return tf.expandDims(x, this.axis);
      if (this.op === 'squeeze') return tf.squeeze(x, this.axes.length > 0 ? this.axes : undefined);
      if (this.op === 'transpose') return tf.transpose(x, this.perm.length > 0 ? this.perm : undefined);
      if (this.op === 'pad') return tf.pad(x, this.paddings, this.constantValue);
      if (this.op === 'stack') return tf.stack(list, this.axis);
      return x.clone();
    });
  }

  getConfig(): tf.serialization.ConfigDict {
    const base = super.getConfig();
    return {
      ...base,
      op: this.op,
      axis: this.axis,
      axes: this.axes,
      perm: this.perm,
      paddings: this.paddings,
      constantValue: this.constantValue,
    };
  }
}

/**
 * Keras 3 Rescaling layer: exact y = x * scale + offset with zero extra weights.
 */
export class K3RescalingLayer extends tf.layers.Layer {
  static className = 'K3Rescaling';
  private scale: number;
  private offset: number;

  constructor(config: any) {
    super(config);
    this.scale = Number(config?.scale ?? 1.0);
    this.offset = Number(config?.offset ?? 0.0);
  }

  computeOutputShape(inputShape: tf.Shape | tf.Shape[]): tf.Shape {
    return (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape;
  }

  call(inputs: tf.Tensor | tf.Tensor[]): tf.Tensor {
    return tf.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      let res = tf.mul(x, this.scale);
      if (this.offset !== 0) {
        res = tf.add(res, this.offset);
      }
      return res;
    });
  }

  getConfig(): tf.serialization.ConfigDict {
    const base = super.getConfig();
    return { ...base, scale: this.scale, offset: this.offset };
  }
}

/**
 * Keras 3 Normalization layer (used in EfficientNet): exact y = (x - mean) / sqrt(variance + eps).
 */
export class K3NormalizationLayer extends tf.layers.Layer {
  static className = 'K3Normalization';
  private meanVals: number[];
  private varVals: number[];
  private epsilon: number;

  constructor(config: any) {
    super(config);
    this.meanVals = Array.isArray(config?.meanVals) ? config.meanVals.map(Number) : [0];
    this.varVals = Array.isArray(config?.varVals) ? config.varVals.map(Number) : [1];
    this.epsilon = Number(config?.epsilon ?? 1e-7);
  }

  computeOutputShape(inputShape: tf.Shape | tf.Shape[]): tf.Shape {
    return (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape;
  }

  call(inputs: tf.Tensor | tf.Tensor[]): tf.Tensor {
    return tf.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      const mean = tf.tensor1d(this.meanVals, 'float32');
      const variance = tf.tensor1d(this.varVals, 'float32');
      return tf.div(tf.sub(x, mean), tf.sqrt(tf.add(variance, this.epsilon)));
    });
  }

  getConfig(): tf.serialization.ConfigDict {
    const base = super.getConfig();
    return { ...base, meanVals: this.meanVals, varVals: this.varVals, epsilon: this.epsilon };
  }
}

/**
 * ConvNeXt LayerScale layer: elementwise multiplication by trainable gamma vector [C].
 */
export class LayerScaleLayer extends tf.layers.Layer {
  static className = 'LayerScale';
  private initValues: number;
  private projectionDim: number;
  private gamma: tf.LayerVariable | null = null;

  constructor(config: any) {
    super(config);
    this.initValues = Number(config?.init_values ?? config?.initValues ?? 1e-6);
    this.projectionDim = Number(config?.projection_dim ?? config?.projectionDim ?? 0);
  }

  build(inputShape: tf.Shape | tf.Shape[]): void {
    const shape = (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape;
    const dim = this.projectionDim || Number(shape[shape.length - 1] || 1);
    this.gamma = this.addWeight(
      'gamma',
      [dim],
      'float32',
      tf.initializers.constant({ value: this.initValues }),
      undefined,
      true
    );
    this.built = true;
  }

  computeOutputShape(inputShape: tf.Shape | tf.Shape[]): tf.Shape {
    return (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape;
  }

  call(inputs: tf.Tensor | tf.Tensor[]): tf.Tensor {
    return tf.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      if (!this.gamma) return x.clone();
      return tf.mul(x, this.gamma.read());
    });
  }

  getConfig(): tf.serialization.ConfigDict {
    const base = super.getConfig();
    return { ...base, init_values: this.initValues, projection_dim: this.projectionDim };
  }
}

/**
 * StochasticDepth / DropPath layer (used in ConvNeXt / EfficientNetV2) — identity at inference.
 */
export class K3StochasticDepthLayer extends tf.layers.Layer {
  static className = 'K3StochasticDepth';

  constructor(config: any) {
    super(config);
  }

  computeOutputShape(inputShape: tf.Shape | tf.Shape[]): tf.Shape {
    return (Array.isArray(inputShape[0]) ? inputShape[0] : inputShape) as tf.Shape;
  }

  call(inputs: tf.Tensor | tf.Tensor[]): tf.Tensor {
    const x = Array.isArray(inputs) ? inputs[0] : inputs;
    return x.clone();
  }
}

export function registerKeras3CustomLayers(): void {
  if (registered) return;
  registered = true;
  tf.serialization.registerClass(GetItemLayer);
  tf.serialization.registerClass(K3ElementwiseOpLayer);
  tf.serialization.registerClass(K3UnaryOpLayer);
  tf.serialization.registerClass(K3ReduceOpLayer);
  tf.serialization.registerClass(K3ShapeOpLayer);
  tf.serialization.registerClass(K3RescalingLayer);
  tf.serialization.registerClass(K3NormalizationLayer);
  tf.serialization.registerClass(LayerScaleLayer);
  tf.serialization.registerClass(K3StochasticDepthLayer);
}
