import React, { useState, useRef, useEffect } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import {
  Upload,
  Image as ImageIcon,
  Sliders,
  Trash2,
  RefreshCw,
  Cpu,
  AlertTriangle,
  CheckCircle2,
  Wand2,
  Download,
  FileText
} from 'lucide-react';
import { ImageComparator } from '../components/common/ImageComparator';
import { HistogramChart } from '../components/common/HistogramChart';
import { DIPParameterControls } from '../components/common/DIPParameterControls';
import {
  processDIPImage,
  FRUIT_LIBRARY,
  fetchSampleImageAsBlob,
  getModelStatus
} from '../services/api';
import { predictFruitImage } from '../services/tfModelService';
import { DIP_ALGORITHMS, DIP_CATEGORIES, getAlgorithmInfo } from '../data/dipAlgorithms';
import {
  DIPOperationParams,
  DIPProcessResponse,
  ModelPredictionResult,
  ModelStatusResponse
} from '../types/fruitvision';

export const AnalysisPage: React.FC = () => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [searchParams] = useSearchParams();

  const initialSample =
    FRUIT_LIBRARY.find((f) => f.id === searchParams.get('sample')) || FRUIT_LIBRARY[0];

  const [selectedSampleId, setSelectedSampleId] = useState<string>(initialSample.id);
  const [currentFile, setCurrentFile] = useState<File | Blob | null>(null);
  const [currentFilename, setCurrentFilename] = useState<string>(`${initialSample.id}.jpg`);
  const [previewUrl, setPreviewUrl] = useState<string>(initialSample.sampleImageUrl);
  const [fruitName, setFruitName] = useState<string>(initialSample.commonName);
  const [notes, setNotes] = useState<string>('DIP lab analysis');

  const [selectedCategory, setSelectedCategory] = useState<string>('All');
  const [selectedOp, setSelectedOp] = useState<string>(
    initialSample.recommendedOperations[0] || 'canny_edge'
  );
  const [params, setParams] = useState<DIPOperationParams>({});
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [result, setResult] = useState<DIPProcessResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [validationWarning, setValidationWarning] = useState<string | null>(null);

  // Optional Trained Classifier (only active if user explicitly loaded a model)
  const [modelStatus, setModelStatus] = useState<ModelStatusResponse | null>(null);
  const [autoPredict, setAutoPredict] = useState<boolean>(true);
  const [isPredicting, setIsPredicting] = useState<boolean>(false);
  const [prediction, setPrediction] = useState<ModelPredictionResult | null>(null);
  const [predictError, setPredictError] = useState<string | null>(null);

  useEffect(() => {
    const fetchStatus = () => {
      getModelStatus()
        .then(setModelStatus)
        .catch(() => setModelStatus(null));
    };

    fetchStatus();
    window.addEventListener('fruitvision-model-updated', fetchStatus);
    return () => window.removeEventListener('fruitvision-model-updated', fetchStatus);
  }, []);

  const executePrediction = async (
    sourceOverride?: File | Blob | string,
    filenameOverride?: string,
    applyNameAutomatically = false
  ) => {
    if (!modelStatus?.is_trained) return;
    const source = sourceOverride ?? currentFile ?? previewUrl;
    if (!source) return;

    try {
      setIsPredicting(true);
      setPredictError(null);
      const res = await predictFruitImage(source, modelStatus, filenameOverride || currentFilename);
      setPrediction(res);
      if (applyNameAutomatically && res.predicted_class) {
        setFruitName(res.predicted_class);
      }
    } catch (err: any) {
      setPrediction(null);
      setPredictError(err.message || 'Classification failed.');
    } finally {
      setIsPredicting(false);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (file.size > 15 * 1024 * 1024) {
      setValidationWarning('File exceeds the 15 MB limit.');
      return;
    }

    const validTypes = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/tiff'];
    if (!validTypes.includes(file.type)) {
      setValidationWarning('Upload a JPG, PNG, WebP, or BMP image.');
      return;
    }

    setValidationWarning(null);
    setErrorMsg(null);
    setPredictError(null);
    setPrediction(null);
    setSelectedSampleId('');
    setCurrentFile(file);
    setCurrentFilename(file.name);
    setFruitName(file.name.replace(/\.[^/.]+$/, '').replace(/[_-]/g, ' '));
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);

    if (modelStatus?.is_trained && autoPredict) {
      void executePrediction(file, file.name, true);
    }
  };

  const handleSelectSampleById = async (sampleId: string) => {
    const sample = FRUIT_LIBRARY.find((f) => f.id === sampleId);
    if (!sample) return;

    try {
      setValidationWarning(null);
      setErrorMsg(null);
      setPredictError(null);
      setPrediction(null);
      setSelectedSampleId(sample.id);
      const blob = await fetchSampleImageAsBlob(sample.sampleImageUrl, sample.id);
      setCurrentFile(blob);
      setCurrentFilename(`${sample.id}.jpg`);
      setPreviewUrl(sample.sampleImageUrl);
      setFruitName(sample.commonName);
      setResult(null);

      if (modelStatus?.is_trained && autoPredict) {
        void executePrediction(blob, `${sample.id}.jpg`, false);
      }
    } catch {
      setErrorMsg('Failed to load sample image.');
    }
  };

  const handleClearImage = () => {
    setSelectedSampleId('');
    setCurrentFile(null);
    setPreviewUrl('');
    setResult(null);
    setPrediction(null);
    setPredictError(null);
    setErrorMsg(null);
    setValidationWarning(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleExecuteDIP = async () => {
    if (!previewUrl) {
      setErrorMsg('Select a fruit image first.');
      return;
    }

    try {
      setIsProcessing(true);
      setErrorMsg(null);

      let fileToSend = currentFile;
      if (!fileToSend) {
        fileToSend = await fetchSampleImageAsBlob(previewUrl, currentFilename);
        setCurrentFile(fileToSend);
      }

      const res = await processDIPImage(
        fileToSend,
        currentFilename,
        selectedOp,
        params,
        fruitName,
        notes
      );
      setResult(res);
    } catch (err: any) {
      setErrorMsg(err.message || 'Image processing failed.');
    } finally {
      setIsProcessing(false);
    }
  };

  const filteredAlgorithms =
    selectedCategory === 'All'
      ? DIP_ALGORITHMS
      : DIP_ALGORITHMS.filter((a) => a.category === selectedCategory);

  const activeAlgMeta = getAlgorithmInfo(selectedOp);
  const resultAlgMeta = result ? getAlgorithmInfo(result.operation) : undefined;
  const isModelTrained = Boolean(modelStatus?.is_trained);

  const workflowSteps = [
    { num: 1, title: 'Select Image', done: Boolean(previewUrl), active: !previewUrl },
    { num: 2, title: 'Select Algorithm', done: Boolean(previewUrl && result), active: Boolean(previewUrl && !result) },
    { num: 3, title: 'Adjust & Process', done: Boolean(result), active: Boolean(previewUrl && !result) },
    { num: 4, title: 'View Results', done: false, active: Boolean(result) }
  ];

  return (
    <div className="space-y-5">
      {/* Compact 4-Step Workflow Indicator */}
      <div className="bg-white px-5 py-3.5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] grid grid-cols-2 lg:grid-cols-4 gap-3">
        {workflowSteps.map((step) => (
          <div key={step.num} className="flex items-center gap-2.5 text-xs">
            <span
              className={`w-6 h-6 rounded-full flex items-center justify-center text-[11px] font-bold shrink-0 tabular-nums transition-colors ${
                step.done
                  ? 'bg-[#166534] text-white'
                  : step.active
                  ? 'bg-[#166534]/12 text-[#14532d] border border-[#166534]/40'
                  : 'bg-slate-100 text-slate-500'
              }`}
            >
              {step.done ? <CheckCircle2 className="w-3.5 h-3.5" /> : step.num}
            </span>
            <span className={step.active || step.done ? 'font-semibold text-slate-900' : 'text-slate-500'}>
              {step.title}
            </span>
          </div>
        ))}
      </div>

      {validationWarning && (
        <div className="p-3.5 bg-amber-50 border border-amber-200 rounded-xl flex items-center gap-2.5 text-amber-900 text-xs">
          <AlertTriangle className="w-4 h-4 shrink-0 text-amber-600" />
          <span>{validationWarning}</span>
        </div>
      )}

      {errorMsg && (
        <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-xl flex items-center gap-2.5 text-rose-800 text-xs">
          <AlertTriangle className="w-4 h-4 shrink-0 text-rose-600" />
          <span>{errorMsg}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column (4 cols): Upload, Sample Select, Algorithm & Parameters */}
        <div className="lg:col-span-4 space-y-5">
          <div className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <h2 className="text-sm font-display font-bold text-slate-900">1. Input Image</h2>
              {previewUrl && (
                <button
                  type="button"
                  onClick={handleClearImage}
                  className="text-xs font-medium text-rose-600 hover:text-rose-700 inline-flex items-center gap-1 transition-colors cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>Clear</span>
                </button>
              )}
            </div>

            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileChange}
              accept="image/jpeg,image/png,image/webp,image/bmp,image/tiff"
              className="hidden"
            />

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="w-full p-4 border-2 border-dashed border-slate-300 hover:border-[#166534] bg-slate-50/70 hover:bg-[#166534]/[0.04] rounded-xl text-center cursor-pointer transition-colors duration-150"
            >
              <Upload className="w-5 h-5 text-[#166534] mx-auto mb-1.5" />
              <span className="block text-xs font-semibold text-slate-800">Upload Fruit Image</span>
              <span className="block text-[11px] text-slate-500 mt-0.5">JPG, PNG, WebP, or BMP (max 15 MB)</span>
            </button>

            <div className="space-y-3 text-xs">
              <div>
                <label htmlFor="analysis-sample" className="block font-medium text-slate-700 mb-1.5">
                  Or choose sample fruit
                </label>
                <select
                  id="analysis-sample"
                  value={selectedSampleId}
                  onChange={(e) => handleSelectSampleById(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 bg-white text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
                >
                  <option value="">Custom uploaded image</option>
                  {FRUIT_LIBRARY.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.commonName} ({s.category})
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid grid-cols-2 gap-2.5 pt-0.5">
                <div>
                  <label htmlFor="analysis-fruit-name" className="block font-medium text-slate-700 mb-1">
                    Fruit Name
                  </label>
                  <input
                    id="analysis-fruit-name"
                    type="text"
                    value={fruitName}
                    onChange={(e) => setFruitName(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
                    placeholder="Red Apple"
                  />
                </div>
                <div>
                  <label htmlFor="analysis-notes" className="block font-medium text-slate-700 mb-1">
                    Notes
                  </label>
                  <input
                    id="analysis-notes"
                    type="text"
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 bg-white text-slate-900 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
                    placeholder="Lab experiment"
                  />
                </div>
              </div>
            </div>
          </div>

          {/* 2. Algorithm Selection */}
          <div className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-3">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <h3 className="text-sm font-display font-bold text-slate-900">2. Algorithm</h3>
              <span className="text-[11px] font-mono text-slate-400 tabular-nums">
                {filteredAlgorithms.length}
              </span>
            </div>

            <select
              aria-label="Filter algorithms by category"
              value={selectedCategory}
              onChange={(e) => {
                const cat = e.target.value;
                setSelectedCategory(cat);
                if (cat !== 'All') {
                  const first = DIP_ALGORITHMS.find((a) => a.category === cat);
                  if (first) {
                    setSelectedOp(first.id);
                    setParams({});
                  }
                }
              }}
              className="w-full text-xs rounded-lg border border-slate-300 px-3 py-2 bg-white text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
            >
              <option value="All">All Categories</option>
              {DIP_CATEGORIES.map((cat) => (
                <option key={cat} value={cat}>
                  {cat}
                </option>
              ))}
            </select>

            <div className="space-y-1.5 max-h-60 overflow-y-auto pr-1">
              {filteredAlgorithms.map((op) => (
                <button
                  key={op.id}
                  type="button"
                  onClick={() => {
                    setSelectedOp(op.id);
                    setParams({});
                  }}
                  className={`w-full text-left px-3 py-2.5 rounded-lg border transition-colors duration-150 cursor-pointer ${
                    selectedOp === op.id
                      ? 'bg-[#166534]/8 border-[#166534] text-[#14532d]'
                      : 'border-slate-200/80 hover:border-slate-300 hover:bg-slate-50 text-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <span className="text-xs font-semibold block truncate">{op.name}</span>
                      <span className="text-[11px] text-slate-500 block">{op.category}</span>
                    </div>
                    {selectedOp === op.id && (
                      <CheckCircle2 className="w-3.5 h-3.5 text-[#166534] shrink-0" />
                    )}
                  </div>
                </button>
              ))}
            </div>
          </div>

          <DIPParameterControls
            operation={selectedOp}
            params={params}
            onChange={setParams}
            onApply={handleExecuteDIP}
            onReset={() => setParams({})}
            isLoading={isProcessing}
          />
        </div>

        {/* Right Column (8 cols): Visual Result & Calculated Properties */}
        <div className="lg:col-span-8 space-y-5">
          {isModelTrained ? (
            <div className="p-4 rounded-xl border border-[#166534]/30 bg-white shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2 min-w-0">
                  <Cpu className="w-4 h-4 text-[#166534] shrink-0" />
                  <h3 className="text-sm font-display font-bold text-slate-900">Fruit Classification</h3>
                  {modelStatus?.architecture && (
                    <span className="text-[11px] font-mono text-slate-500 truncate hidden sm:inline">
                      · {modelStatus.architecture}
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-3">
                  <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={autoPredict}
                      onChange={(e) => setAutoPredict(e.target.checked)}
                      className="rounded accent-[#166534]"
                    />
                    <span>Auto-predict</span>
                  </label>
                  <button
                    type="button"
                    onClick={() => executePrediction(undefined, undefined, true)}
                    disabled={isPredicting || !previewUrl}
                    className="px-3.5 py-1.5 bg-[#166534] hover:bg-[#14532d] disabled:bg-slate-300 text-white font-semibold text-xs rounded-lg shadow-2xs transition-colors duration-150 inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    {isPredicting ? (
                      <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Wand2 className="w-3.5 h-3.5" />
                    )}
                    <span>{isPredicting ? 'Classifying...' : 'Predict'}</span>
                  </button>
                </div>
              </div>

              {predictError && (
                <div className="p-2.5 rounded-lg bg-rose-50 border border-rose-200 text-rose-800 text-xs">
                  {predictError}
                </div>
              )}

              {prediction && (
                <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200/90 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <span className="text-[11px] font-medium text-slate-500 block">Predicted Fruit</span>
                      <span className="text-base font-display font-bold text-slate-900 capitalize">
                        {prediction.predicted_class}
                      </span>
                    </div>
                    <div className="flex items-center gap-4 text-right">
                      <div>
                        <span className="text-[11px] font-medium text-slate-500 block">Confidence</span>
                        <span className="text-sm font-mono font-bold text-[#166534] tabular-nums">
                          {(prediction.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div>
                        <span className="text-[11px] font-medium text-slate-500 block">Inference Time</span>
                        <span className="text-sm font-mono font-semibold text-slate-800 tabular-nums">
                          {prediction.inference_time_ms} ms
                        </span>
                      </div>
                    </div>
                  </div>

                  {prediction.top_predictions && prediction.top_predictions.length > 0 && (
                    <div className="pt-2.5 border-t border-slate-200/80 space-y-2">
                      <span className="text-[11px] font-semibold text-slate-600 block">
                        Top 3 Predictions
                      </span>
                      {prediction.top_predictions.slice(0, 3).map((item, idx) => {
                        const pct = Math.max(0, Math.min(100, item.confidence * 100));
                        return (
                          <div key={`${item.index}-${idx}`} className="space-y-1">
                            <div className="flex items-center justify-between text-xs gap-2">
                              <span
                                className={`capitalize truncate ${
                                  idx === 0 ? 'font-semibold text-slate-900' : 'text-slate-600'
                                }`}
                              >
                                <span className="font-mono text-[11px] text-slate-400 mr-1.5 tabular-nums">
                                  {idx + 1}.
                                </span>
                                {item.label}
                              </span>
                              <span className="font-mono text-slate-800 tabular-nums shrink-0">
                                {pct.toFixed(1)}%
                              </span>
                            </div>
                            <div className="w-full h-1.5 bg-slate-200 rounded-full overflow-hidden">
                              <div
                                className={`h-full rounded-full ${
                                  idx === 0 ? 'bg-[#166534]' : 'bg-emerald-400'
                                }`}
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : modelStatus?.class_count_mismatch ? (
            <div className="px-4 py-3 rounded-xl border border-amber-200 bg-amber-50 flex flex-wrap items-center justify-between gap-2 text-xs text-amber-950">
              <div className="flex items-start gap-2 min-w-0">
                <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                <span>
                  {modelStatus.validation_message ||
                    'Model class label count does not match model output neurons. DIP processing remains active.'}
                </span>
              </div>
              <Link
                to="/model-info"
                className="font-semibold text-amber-900 hover:text-amber-950 whitespace-nowrap underline underline-offset-2"
              >
                Review in Model Info →
              </Link>
            </div>
          ) : (
            <div className="px-4 py-3 rounded-xl border border-slate-200/90 bg-white shadow-[0_1px_2px_rgba(15,23,42,0.03)] flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2 text-slate-600">
                <Cpu className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                <span>
                  <strong className="font-semibold text-slate-800">Model not loaded</strong> — DIP processing remains active.
                </span>
              </div>
              <Link
                to="/model-info"
                className="font-semibold text-[#166534] hover:text-[#14532d] whitespace-nowrap transition-colors"
              >
                Model Info →
              </Link>
            </div>
          )}

          {result ? (
            <div className="space-y-4">
              <div className="bg-white px-5 py-3.5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0">
                  <h3 className="text-sm font-display font-bold text-slate-900">
                    {resultAlgMeta?.name || result.operation.replace(/_/g, ' ')}
                  </h3>
                  {resultAlgMeta && (
                    <p className="text-xs text-slate-600 mt-0.5">{resultAlgMeta.shortPurpose}</p>
                  )}
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <a
                    href={result.download_url}
                    download
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#166534] hover:bg-[#14532d] text-white text-xs font-semibold rounded-lg shadow-2xs transition-colors whitespace-nowrap"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>Download</span>
                  </a>
                  <Link
                    to="/reports"
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-white border border-slate-300 hover:bg-slate-50 text-slate-800 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap"
                  >
                    <FileText className="w-3.5 h-3.5" />
                    <span>Lab Report</span>
                  </Link>
                </div>
              </div>

              <ImageComparator
                originalUrl={result.original_url}
                processedUrl={result.processed_url}
                downloadUrl={result.download_url}
                originalLabel={fruitName || 'Original'}
                processedLabel={resultAlgMeta?.shortName || result.operation.replace(/_/g, ' ')}
                operationName={result.operation}
              />

              {/* Calculated Image Properties */}
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
                <div className="p-3.5 bg-white rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
                  <span className="text-[11px] font-medium text-slate-500 block">Resolution</span>
                  <span className="text-sm font-mono font-bold text-slate-900 tabular-nums mt-1 block">
                    {result.original_stats.width} × {result.original_stats.height} px
                  </span>
                </div>

                <div className="p-3.5 bg-white rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
                  <span className="text-[11px] font-medium text-slate-500 block">Colour Channels</span>
                  <span className="text-sm font-mono font-bold text-slate-900 tabular-nums mt-1 block">
                    {result.original_stats.channels} ch → {result.processed_stats.color_space || `${result.processed_stats.channels}-ch`}
                  </span>
                </div>

                <div className="p-3.5 bg-white rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
                  <span className="text-[11px] font-medium text-slate-500 block">Processing Time</span>
                  <span className="text-sm font-mono font-bold text-[#166534] tabular-nums mt-1 block">
                    {result.execution_time_ms} ms
                  </span>
                </div>

                <div className="p-3.5 bg-white rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
                  <span className="text-[11px] font-medium text-slate-500 block">Dominant Colour</span>
                  <div className="flex items-center gap-1.5 mt-1">
                    <span
                      className="w-3.5 h-3.5 rounded border border-slate-300 shrink-0"
                      style={{ backgroundColor: result.original_stats.dominant_color_hex }}
                    />
                    <span className="text-sm font-mono font-bold text-slate-900 uppercase">
                      {result.original_stats.dominant_color_hex}
                    </span>
                  </div>
                </div>

                <div className="p-3.5 bg-white rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
                  <span className="text-[11px] font-medium text-slate-500 block">Contrast</span>
                  <span className="text-sm font-mono font-bold text-slate-900 tabular-nums mt-1 block">
                    {result.original_stats.contrast_michelson} → {result.processed_stats.contrast_michelson}
                  </span>
                </div>

                <div className="p-3.5 bg-white rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
                  {result.processed_stats.segmented_coverage_percent !== undefined ? (
                    <>
                      <span className="text-[11px] font-medium text-slate-500 block">Segmented Area</span>
                      <span className="text-sm font-mono font-bold text-[#166534] tabular-nums mt-1 block">
                        {result.processed_stats.segmented_coverage_percent}%
                      </span>
                    </>
                  ) : result.processed_stats.edge_pixel_density !== undefined ? (
                    <>
                      <span className="text-[11px] font-medium text-slate-500 block">Edge Density</span>
                      <span className="text-sm font-mono font-bold text-[#166534] tabular-nums mt-1 block">
                        {result.processed_stats.edge_pixel_density}%
                      </span>
                    </>
                  ) : (
                    <>
                      <span className="text-[11px] font-medium text-slate-500 block">Brightness</span>
                      <span className="text-sm font-mono font-bold text-slate-900 tabular-nums mt-1 block">
                        {result.processed_stats.brightness_perceived} / 255
                      </span>
                    </>
                  )}
                </div>
              </div>

              <HistogramChart
                data={result.histogram}
                originalData={result.original_histogram}
              />
            </div>
          ) : (
            <div className="bg-white p-8 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] flex flex-col items-center justify-center text-center min-h-[420px]">
              {previewUrl ? (
                <div className="space-y-4 max-w-md w-full">
                  <div className="w-full max-w-xs mx-auto aspect-[4/3] rounded-xl overflow-hidden border border-slate-200/90 bg-white p-2">
                    <img
                      src={previewUrl}
                      alt={fruitName || 'Selected fruit'}
                      referrerPolicy="no-referrer"
                      className="w-full h-full object-contain"
                    />
                  </div>
                  <div>
                    <h4 className="text-base font-display font-bold text-slate-900">
                      {fruitName || 'Fruit Image'}
                    </h4>
                    <p className="text-xs text-slate-500 mt-1">
                      Selected technique: <span className="font-medium text-slate-700">{activeAlgMeta?.name || selectedOp}</span>
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={handleExecuteDIP}
                    disabled={isProcessing}
                    className="px-5 py-2.5 bg-[#166534] hover:bg-[#14532d] disabled:bg-slate-300 text-white font-semibold text-xs rounded-lg shadow-2xs transition-colors inline-flex items-center gap-2 cursor-pointer"
                  >
                    <Sliders className="w-4 h-4" />
                    <span>{isProcessing ? 'Processing...' : 'Process Image'}</span>
                  </button>
                </div>
              ) : (
                <div className="space-y-2 text-slate-500">
                  <ImageIcon className="w-10 h-10 mx-auto stroke-1 text-slate-300" />
                  <h4 className="text-sm font-semibold text-slate-800">Select a Fruit Image</h4>
                  <p className="text-xs text-slate-500">
                    Upload a fruit image or choose a sample on the left to begin analysis.
                  </p>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
