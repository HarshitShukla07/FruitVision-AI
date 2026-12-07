import React, { useState, useEffect } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  AlertTriangle,
  RefreshCw,
  Plus,
  Trash2,
  ArrowUp,
  ArrowDown,
  Play,
  ArrowRight,
  RotateCcw,
  ChevronDown,
  ChevronUp,
  BookOpen
} from 'lucide-react';
import { ImageComparator } from '../components/common/ImageComparator';
import { HistogramChart } from '../components/common/HistogramChart';
import { DIPParameterControls } from '../components/common/DIPParameterControls';
import {
  processDIPImage,
  processDIPPipeline,
  FRUIT_LIBRARY,
  fetchSampleImageAsBlob
} from '../services/api';
import { DIPOperationParams, DIPPipelineStep, DIPProcessResponse } from '../types/fruitvision';
import { DIP_ALGORITHMS, DIP_CATEGORIES, getAlgorithmInfo } from '../data/dipAlgorithms';

const LAB_CATEGORIES = ['All', ...DIP_CATEGORIES] as const;

const PIPELINE_PRESETS: Array<{
  id: string;
  label: string;
  sampleId: string;
  noiseType?: 'none' | 'gaussian' | 'salt_pepper';
  noiseAmount?: number;
  steps: Array<{ operation: string; parameters: DIPOperationParams }>;
}> = [
  {
    id: 'denoise_edges',
    label: 'Gaussian Blur → Canny Edges',
    sampleId: 'apple_edge',
    steps: [
      { operation: 'gaussian_blur', parameters: { gaussian_kernel_size: 5, gaussian_sigma: 1.5 } },
      { operation: 'canny_edge', parameters: { canny_thresh1: 70, canny_thresh2: 150 } },
    ],
  },
  {
    id: 'enhance_segment',
    label: 'CLAHE → Otsu Thresholding',
    sampleId: 'pear_low_contrast',
    steps: [
      { operation: 'histogram_equalization', parameters: { hist_method: 'clahe', clahe_clip_limit: 3.0 } },
      { operation: 'thresholding', parameters: { threshold_type: 'otsu' } },
    ],
  },
  {
    id: 'sp_denoise_seg',
    label: 'Salt-Pepper Noise → Median → Morphology',
    sampleId: 'pomegranate_morphology',
    noiseType: 'salt_pepper',
    noiseAmount: 8,
    steps: [
      { operation: 'median_filter', parameters: { median_kernel_size: 5 } },
      { operation: 'segmentation', parameters: { seg_method: 'otsu_morphology', morph_mode: 'closing' } },
    ],
  },
  {
    id: 'surface_sobel',
    label: 'CLAHE → Sobel Surface Gradients',
    sampleId: 'spotted_pear_surface',
    steps: [
      { operation: 'histogram_equalization', parameters: { hist_method: 'clahe', clahe_clip_limit: 2.5 } },
      { operation: 'sobel_edge', parameters: { sobel_direction: 'magnitude', sobel_ksize: 3, sobel_threshold: 0 } },
    ],
  },
];

export const DIPLabPage: React.FC = () => {
  const [searchParams] = useSearchParams();
  const initialOpParam = searchParams.get('op');
  const initialOp =
    (initialOpParam && getAlgorithmInfo(initialOpParam)?.id) || 'canny_edge';
  const initialOpMeta = getAlgorithmInfo(initialOp);
  const initialSample =
    FRUIT_LIBRARY.find((f) => f.id === searchParams.get('sample')) ||
    FRUIT_LIBRARY.find((f) => f.id === initialOpMeta?.recommendedSampleId) ||
    FRUIT_LIBRARY[0];

  const [labMode, setLabMode] = useState<'single' | 'pipeline'>('single');
  const [selectedSample, setSelectedSample] = useState(initialSample);
  const [activeCategory, setActiveCategory] = useState<string>('All');
  const [activeOp, setActiveOp] = useState<string>(initialOp);
  const [params, setParams] = useState<DIPOperationParams>({});
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [result, setResult] = useState<DIPProcessResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [showTheory, setShowTheory] = useState<boolean>(false);

  // Sequential Pipeline State
  const [pipelineSteps, setPipelineSteps] = useState<DIPPipelineStep[]>([
    { id: 's1', operation: 'gaussian_blur', parameters: { gaussian_kernel_size: 5, gaussian_sigma: 1.5 } },
    { id: 's2', operation: 'canny_edge', parameters: { canny_thresh1: 70, canny_thresh2: 150 } },
  ]);
  const [newStepOp, setNewStepOp] = useState<string>('thresholding');
  const [pipelineNoise, setPipelineNoise] = useState<'none' | 'gaussian' | 'salt_pepper'>('none');
  const [pipelineNoiseAmt, setPipelineNoiseAmt] = useState<number>(8);

  const filteredOps =
    activeCategory === 'All'
      ? DIP_ALGORITHMS
      : DIP_ALGORITHMS.filter((o) => o.category === activeCategory);

  const selectAlgorithm = (opId: string) => {
    const meta = getAlgorithmInfo(opId);
    setActiveOp(opId);
    setParams({});
    if (meta?.recommendedSampleId) {
      const matched = FRUIT_LIBRARY.find((f) => f.id === meta.recommendedSampleId);
      if (matched) setSelectedSample(matched);
    }
  };

  const handleCategoryChange = (cat: string) => {
    setActiveCategory(cat);
    if (cat !== 'All') {
      const firstInCategory = DIP_ALGORITHMS.find((o) => o.category === cat);
      if (firstInCategory && firstInCategory.id !== activeOp) {
        selectAlgorithm(firstInCategory.id);
      }
    }
  };

  const runOperation = async (opId = activeOp, opParams = params, sample = selectedSample) => {
    try {
      setIsProcessing(true);
      setErrorMsg(null);
      const blob = await fetchSampleImageAsBlob(sample.sampleImageUrl, sample.id);
      const meta = getAlgorithmInfo(opId);
      const res = await processDIPImage(
        blob,
        `${sample.id}.jpg`,
        opId,
        opParams,
        sample.commonName,
        `DIP Lab: ${meta?.shortName || opId}`
      );
      setResult(res);
    } catch (err: any) {
      console.error('DIP Lab execution error:', err);
      setErrorMsg(err.message || 'Could not process the selected image.');
    } finally {
      setIsProcessing(false);
    }
  };

  const runPipeline = async (
    stepsToRun = pipelineSteps,
    sample = selectedSample,
    noiseType = pipelineNoise,
    noiseAmt = pipelineNoiseAmt
  ) => {
    if (stepsToRun.length === 0) {
      setErrorMsg('Add at least one algorithm step to run the pipeline.');
      return;
    }
    try {
      setIsProcessing(true);
      setErrorMsg(null);
      const blob = await fetchSampleImageAsBlob(sample.sampleImageUrl, sample.id);
      const res = await processDIPPipeline(
        blob,
        `${sample.id}.jpg`,
        stepsToRun.map((s) => ({ operation: s.operation, parameters: s.parameters })),
        {
          fruitName: sample.commonName,
          notes: `Pipeline: ${stepsToRun.map((s) => getAlgorithmInfo(s.operation)?.shortName || s.operation).join(' → ')}`,
          noise_type: noiseType,
          noise_amount: noiseType === 'none' ? undefined : noiseAmt,
        }
      );
      setResult(res);
    } catch (err: any) {
      console.error('DIP Pipeline execution error:', err);
      setErrorMsg(err.message || 'Could not execute the processing pipeline.');
    } finally {
      setIsProcessing(false);
    }
  };

  useEffect(() => {
    if (labMode === 'single') {
      runOperation(activeOp, params, selectedSample);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedSample, activeOp, labMode]);

  const handleAddPipelineStep = () => {
    if (pipelineSteps.length >= 6) return;
    setPipelineSteps((prev) => [
      ...prev,
      { id: `step_${Date.now()}`, operation: newStepOp, parameters: {} },
    ]);
  };

  const handleRemovePipelineStep = (id: string) => {
    setPipelineSteps((prev) => prev.filter((s) => s.id !== id));
  };

  const handleMovePipelineStep = (idx: number, dir: -1 | 1) => {
    setPipelineSteps((prev) => {
      const next = [...prev];
      const target = idx + dir;
      if (target < 0 || target >= next.length) return prev;
      [next[idx], next[target]] = [next[target], next[idx]];
      return next;
    });
  };

  const handleApplyPreset = (preset: (typeof PIPELINE_PRESETS)[number]) => {
    const matchedSample = FRUIT_LIBRARY.find((f) => f.id === preset.sampleId) || selectedSample;
    const nextSteps: DIPPipelineStep[] = preset.steps.map((s, idx) => ({
      id: `preset_${preset.id}_${idx}`,
      operation: s.operation,
      parameters: s.parameters,
    }));
    const nextNoise = preset.noiseType || 'none';
    const nextAmt = preset.noiseAmount ?? 8;
    setSelectedSample(matchedSample);
    setPipelineSteps(nextSteps);
    setPipelineNoise(nextNoise);
    setPipelineNoiseAmt(nextAmt);
    runPipeline(nextSteps, matchedSample, nextNoise, nextAmt);
  };

  const currentOpMeta = getAlgorithmInfo(activeOp);

  const formatChannels = (channels?: number, colorSpace?: string) => {
    if (colorSpace) return colorSpace;
    if (channels === 1) return '1-ch (Grayscale)';
    return `${channels || 3}-ch (RGB)`;
  };

  const buildObservation = (res: DIPProcessResponse): string => {
    const inCh = formatChannels(res.original_stats.channels, res.original_stats.color_space);
    const outCh = formatChannels(res.processed_stats.channels, res.processed_stats.color_space);
    const parts: string[] = [
      `Resolution ${res.processed_stats.width} × ${res.processed_stats.height} px`,
      `Channels ${inCh} → ${outCh}`,
      `Contrast ${res.original_stats.contrast_michelson} → ${res.processed_stats.contrast_michelson}`,
    ];
    if (res.processed_stats.edge_pixel_density !== undefined) {
      parts.push(`Edge Density ${res.processed_stats.edge_pixel_density}%`);
    } else if (res.processed_stats.segmented_coverage_percent !== undefined) {
      parts.push(`Segmented Area ${res.processed_stats.segmented_coverage_percent}%`);
    } else {
      parts.push(`Brightness ${res.processed_stats.brightness_perceived}/255`);
    }
    parts.push(`${res.execution_time_ms} ms`);
    return parts.join(' · ');
  };

  const originalLabelText =
    result?.parameters_applied?.input_noise ||
    (labMode === 'pipeline' && pipelineNoise !== 'none')
      ? `${selectedSample.commonName} (Noisy Input)`
      : selectedSample.commonName;

  return (
    <div className="space-y-5">
      {/* Mode Switch, Category Filter & Sample Dropdown */}
      <div className="bg-white p-3.5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div
            role="tablist"
            aria-label="Laboratory mode"
            className="flex items-center gap-0.5 bg-slate-100 p-0.5 rounded-lg text-xs font-medium text-slate-600"
          >
            <button
              type="button"
              role="tab"
              aria-selected={labMode === 'single'}
              onClick={() => setLabMode('single')}
              className={`px-3 py-1.5 rounded-md transition-all duration-150 whitespace-nowrap cursor-pointer ${
                labMode === 'single'
                  ? 'bg-[#166534] text-white font-semibold shadow-2xs'
                  : 'hover:text-slate-900'
              }`}
            >
              Single Algorithm
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={labMode === 'pipeline'}
              onClick={() => {
                setLabMode('pipeline');
                runPipeline(pipelineSteps, selectedSample, pipelineNoise, pipelineNoiseAmt);
              }}
              className={`px-3 py-1.5 rounded-md transition-all duration-150 whitespace-nowrap cursor-pointer ${
                labMode === 'pipeline'
                  ? 'bg-[#166534] text-white font-semibold shadow-2xs'
                  : 'hover:text-slate-900'
              }`}
            >
              Processing Pipeline
            </button>
          </div>

          {labMode === 'single' && (
            <div className="flex flex-wrap items-center gap-1">
              {LAB_CATEGORIES.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => handleCategoryChange(cat)}
                  className={`px-2.5 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-colors duration-150 cursor-pointer ${
                    activeCategory === cat
                      ? 'bg-[#166534]/10 text-[#14532d] font-semibold'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                  }`}
                >
                  {cat}
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="flex items-center gap-2 text-xs">
          <label htmlFor="lab-sample-select" className="font-medium text-slate-500 whitespace-nowrap">
            Sample:
          </label>
          <select
            id="lab-sample-select"
            value={selectedSample.id}
            onChange={(e) => {
              const item = FRUIT_LIBRARY.find((f) => f.id === e.target.value);
              if (item) {
                setSelectedSample(item);
                if (labMode === 'pipeline') {
                  runPipeline(pipelineSteps, item, pipelineNoise, pipelineNoiseAmt);
                }
              }
            }}
            className="text-xs font-semibold text-slate-900 bg-white border border-slate-300 rounded-lg px-3 py-1.5 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
          >
            {FRUIT_LIBRARY.map((f) => (
              <option key={f.id} value={f.id}>
                {f.commonName}
              </option>
            ))}
          </select>
        </div>
      </div>

      {errorMsg && (
        <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-xl flex items-center justify-between gap-3 text-rose-800 text-xs">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 text-rose-600" />
            <span>{errorMsg}</span>
          </div>
          <button
            type="button"
            onClick={() =>
              labMode === 'single'
                ? runOperation(activeOp, params, selectedSample)
                : runPipeline(pipelineSteps, selectedSample, pipelineNoise, pipelineNoiseAmt)
            }
            className="inline-flex items-center gap-1 font-semibold hover:underline shrink-0 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Retry</span>
          </button>
        </div>
      )}

      {/* Two-Column Lab Workbench */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Algorithm Controls OR Sequential Pipeline Builder */}
        <div className="lg:col-span-4 space-y-5">
          {labMode === 'single' ? (
            <>
              <div className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-3">
                <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                  <h2 className="text-sm font-display font-bold text-slate-900">Algorithms</h2>
                  <span className="text-[11px] font-mono text-slate-400 tabular-nums">
                    {filteredOps.length}
                  </span>
                </div>

                <div className="space-y-1.5 max-h-[300px] overflow-y-auto pr-1">
                  {filteredOps.map((op) => (
                    <button
                      key={op.id}
                      type="button"
                      onClick={() => selectAlgorithm(op.id)}
                      className={`w-full text-left px-3 py-2.5 rounded-lg border transition-colors duration-150 cursor-pointer ${
                        activeOp === op.id
                          ? 'bg-[#166534]/8 border-[#166534]'
                          : 'border-slate-200/80 hover:border-slate-300 hover:bg-slate-50'
                      }`}
                    >
                      <span
                        className={`text-xs font-semibold block ${
                          activeOp === op.id ? 'text-[#14532d]' : 'text-slate-900'
                        }`}
                      >
                        {op.name}
                      </span>
                      <span className="text-[11px] text-slate-500 block mt-0.5">{op.category}</span>
                    </button>
                  ))}
                </div>
              </div>

              <DIPParameterControls
                operation={activeOp}
                params={params}
                onChange={setParams}
                onApply={() => runOperation(activeOp, params, selectedSample)}
                onReset={() => {
                  setParams({});
                  runOperation(activeOp, {}, selectedSample);
                }}
                isLoading={isProcessing}
              />
            </>
          ) : (
            <div className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
              <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                <h2 className="text-sm font-display font-bold text-slate-900">Sequential Pipeline</h2>
                <button
                  type="button"
                  onClick={() => {
                    setPipelineNoise('none');
                    setPipelineSteps([
                      { id: 's1', operation: 'gaussian_blur', parameters: { gaussian_kernel_size: 5, gaussian_sigma: 1.5 } },
                      { id: 's2', operation: 'canny_edge', parameters: { canny_thresh1: 70, canny_thresh2: 150 } },
                    ]);
                  }}
                  className="inline-flex items-center gap-1 text-xs font-medium text-slate-500 hover:text-slate-900 transition-colors cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>Reset</span>
                </button>
              </div>

              {/* Quick Presets */}
              <div className="space-y-1.5">
                <span className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  Quick Lab Chains
                </span>
                <div className="space-y-1.5">
                  {PIPELINE_PRESETS.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => handleApplyPreset(preset)}
                      className="w-full text-left px-3 py-2 rounded-lg border border-slate-200/90 hover:border-[#166534] hover:bg-[#166534]/[0.04] text-xs font-medium text-slate-700 transition-colors duration-150 cursor-pointer"
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Optional Input Noise */}
              <div className="space-y-2.5 pt-3 border-t border-slate-100">
                <label htmlFor="pipeline-noise-select" className="block text-xs font-medium text-slate-700">
                  Input Noise (Optional)
                </label>
                <select
                  id="pipeline-noise-select"
                  value={pipelineNoise}
                  onChange={(e) => {
                    const val = e.target.value as 'none' | 'gaussian' | 'salt_pepper';
                    setPipelineNoise(val);
                    if (val === 'gaussian') setPipelineNoiseAmt(25);
                    if (val === 'salt_pepper') setPipelineNoiseAmt(8);
                  }}
                  className="w-full text-xs rounded-lg border border-slate-300 px-3 py-2 bg-white text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
                >
                  <option value="none">None (Clean Input)</option>
                  <option value="gaussian">Gaussian Noise</option>
                  <option value="salt_pepper">Salt-and-Pepper Noise</option>
                </select>
                {pipelineNoise !== 'none' && (
                  <div>
                    <div className="flex justify-between text-xs text-slate-600 mb-1">
                      <span>{pipelineNoise === 'gaussian' ? 'Noise σ' : 'Impulse Density'}</span>
                      <span className="font-mono font-semibold text-[#166534] tabular-nums">
                        {pipelineNoise === 'gaussian' ? pipelineNoiseAmt : `${pipelineNoiseAmt}%`}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={pipelineNoise === 'gaussian' ? 5 : 1}
                      max={pipelineNoise === 'gaussian' ? 60 : 25}
                      step={pipelineNoise === 'gaussian' ? 5 : 1}
                      value={pipelineNoiseAmt}
                      onChange={(e) => setPipelineNoiseAmt(parseInt(e.target.value, 10))}
                      className="w-full accent-[#166534] cursor-pointer"
                    />
                  </div>
                )}
              </div>

              {/* Active Steps List */}
              <div className="space-y-2.5 pt-3 border-t border-slate-100">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-700">Pipeline Steps</span>
                  <span className="text-slate-400 font-mono tabular-nums">{pipelineSteps.length}/6</span>
                </div>

                {pipelineSteps.length === 0 ? (
                  <p className="text-xs text-slate-500 py-3 text-center border border-dashed border-slate-200 rounded-lg">
                    Add at least one algorithm below.
                  </p>
                ) : (
                  <div className="space-y-1.5">
                    {pipelineSteps.map((step, idx) => {
                      const meta = getAlgorithmInfo(step.operation);
                      return (
                        <div
                          key={step.id}
                          className="flex items-center justify-between gap-2 px-3 py-2 rounded-lg bg-slate-50 border border-slate-200/90 text-xs"
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            <span className="w-5 h-5 rounded-full bg-[#166534] text-white text-[11px] font-bold flex items-center justify-center shrink-0 tabular-nums">
                              {idx + 1}
                            </span>
                            <span className="font-semibold text-slate-900 truncate">
                              {meta?.shortName || step.operation}
                            </span>
                          </div>
                          <div className="flex items-center gap-0.5 shrink-0">
                            <button
                              type="button"
                              onClick={() => handleMovePipelineStep(idx, -1)}
                              disabled={idx === 0}
                              className="p-1 text-slate-400 hover:text-slate-800 disabled:opacity-30 cursor-pointer"
                              aria-label="Move step up"
                            >
                              <ArrowUp className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => handleMovePipelineStep(idx, 1)}
                              disabled={idx === pipelineSteps.length - 1}
                              className="p-1 text-slate-400 hover:text-slate-800 disabled:opacity-30 cursor-pointer"
                              aria-label="Move step down"
                            >
                              <ArrowDown className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => handleRemovePipelineStep(step.id)}
                              className="p-1 text-slate-400 hover:text-rose-600 cursor-pointer"
                              aria-label="Remove step"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}

                {/* Add Step Controls */}
                <div className="flex items-center gap-2 pt-1">
                  <select
                    aria-label="Choose algorithm to add to pipeline"
                    value={newStepOp}
                    onChange={(e) => setNewStepOp(e.target.value)}
                    className="flex-1 min-w-0 text-xs rounded-lg border border-slate-300 px-2.5 py-2 bg-white text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
                  >
                    {DIP_ALGORITHMS.map((op) => (
                      <option key={op.id} value={op.id}>
                        {op.shortName}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={handleAddPipelineStep}
                    disabled={pipelineSteps.length >= 6}
                    className="inline-flex items-center gap-1 px-3 py-2 rounded-lg border border-slate-300 hover:border-[#166534] hover:text-[#14532d] text-xs font-semibold text-slate-700 disabled:opacity-40 transition-colors cursor-pointer shrink-0"
                  >
                    <Plus className="w-3.5 h-3.5" />
                    <span>Add</span>
                  </button>
                </div>
              </div>

              <button
                type="button"
                onClick={() => runPipeline(pipelineSteps, selectedSample, pipelineNoise, pipelineNoiseAmt)}
                disabled={isProcessing || pipelineSteps.length === 0}
                className="w-full py-2.5 px-4 rounded-lg text-xs font-semibold text-white bg-[#166534] hover:bg-[#14532d] disabled:bg-slate-300 shadow-2xs flex items-center justify-center gap-2 transition-colors cursor-pointer"
              >
                {isProcessing ? (
                  <>
                    <span className="w-3.5 h-3.5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                    <span>Running Pipeline...</span>
                  </>
                ) : (
                  <>
                    <Play className="w-3.5 h-3.5 fill-current" />
                    <span>Run Pipeline</span>
                  </>
                )}
              </button>
            </div>
          )}
        </div>

        {/* Right Column: Header, Images + Pixel Inspector, Observation Bar, Histogram Comparison */}
        <div className="lg:col-span-8 space-y-4">
          {labMode === 'single' && currentOpMeta ? (
            <div className="bg-white px-5 py-4 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-3">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-base font-display font-bold text-slate-900">
                      {currentOpMeta.name}
                    </h2>
                    <span className="text-[11px] font-medium text-[#166534]">
                      · {currentOpMeta.category}
                    </span>
                  </div>
                  <p className="text-xs text-slate-600 mt-0.5 leading-relaxed">
                    {currentOpMeta.shortPurpose}
                  </p>
                </div>

                <div className="flex items-center gap-3 shrink-0">
                  {result && (
                    <span className="text-sm font-mono font-bold text-[#166534] tabular-nums">
                      {result.execution_time_ms} ms
                    </span>
                  )}
                  <button
                    type="button"
                    onClick={() => setShowTheory((v) => !v)}
                    aria-expanded={showTheory}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-slate-200 hover:bg-slate-50 text-xs font-medium text-slate-700 transition-colors whitespace-nowrap cursor-pointer"
                  >
                    <BookOpen className="w-3.5 h-3.5 text-[#166534]" />
                    <span>Viva Notes</span>
                    {showTheory ? (
                      <ChevronUp className="w-3.5 h-3.5 text-slate-400" />
                    ) : (
                      <ChevronDown className="w-3.5 h-3.5 text-slate-400" />
                    )}
                  </button>
                </div>
              </div>

              {showTheory && (
                <div className="pt-3 border-t border-slate-100 grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                  <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/80 space-y-1">
                    <span className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider block">
                      Definition & Principle
                    </span>
                    <p className="text-slate-700 leading-relaxed">{currentOpMeta.definition}</p>
                    <p className="text-slate-600 leading-relaxed">{currentOpMeta.workingPrinciple}</p>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 border border-slate-200/80 space-y-1.5">
                    <span className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider block">
                      Fruit Application & Formula
                    </span>
                    <p className="text-slate-700 leading-relaxed">{currentOpMeta.fruitApplication}</p>
                    <p className="font-mono text-[11px] text-[#14532d] bg-white px-2.5 py-1.5 rounded border border-slate-200 overflow-x-auto">
                      {currentOpMeta.formula}
                    </p>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="bg-white px-5 py-4 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-base font-display font-bold text-slate-900">
                    Sequential DIP Pipeline
                  </h2>
                  <p className="text-xs text-slate-600 mt-0.5">
                    Applies each selected image processing stage in sequence and compares input to final output.
                  </p>
                </div>
                {result && (
                  <span className="text-sm font-mono font-bold text-[#166534] tabular-nums shrink-0">
                    {result.execution_time_ms} ms
                  </span>
                )}
              </div>

              {result?.steps_executed && result.steps_executed.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 pt-2.5 border-t border-slate-100 text-xs">
                  <span className="font-medium text-slate-600">Input</span>
                  {result.steps_executed.map((st) => (
                    <React.Fragment key={st.step}>
                      <ArrowRight className="w-3.5 h-3.5 text-slate-400" />
                      <span className="font-semibold text-slate-900">
                        {getAlgorithmInfo(st.operation)?.shortName || st.operation}
                      </span>
                      <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                        ({st.execution_time_ms} ms)
                      </span>
                    </React.Fragment>
                  ))}
                </div>
              )}
            </div>
          )}

          {result ? (
            <>
              <ImageComparator
                originalUrl={result.original_url}
                processedUrl={result.processed_url}
                downloadUrl={result.download_url}
                originalLabel={originalLabelText}
                processedLabel={
                  labMode === 'pipeline'
                    ? 'Pipeline Output'
                    : currentOpMeta?.shortName || result.operation.replace(/_/g, ' ')
                }
                operationName={result.operation}
              />

              {/* Measured Result Bar */}
              <div className="px-4 py-3 bg-white rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.03)] flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-slate-800">Measured Output</span>
                <span className="font-mono text-slate-700 tabular-nums">
                  {buildObservation(result)}
                </span>
              </div>

              <HistogramChart
                data={result.histogram}
                originalData={result.original_histogram}
              />
            </>
          ) : (
            <div className="h-96 flex flex-col items-center justify-center bg-white rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] text-slate-500">
              <span className="w-6 h-6 border-2 border-[#166534] border-t-transparent rounded-full animate-spin mb-2.5" />
              <p className="text-xs font-medium">Processing image...</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
