import React, { useState, useEffect, useRef } from 'react';
import { Link } from 'react-router-dom';
import {
  Cpu,
  CheckCircle2,
  Upload,
  Trash2,
  FileJson,
  FileText,
  HardDrive,
  Image as ImageIcon,
  RefreshCw,
  ArrowRight,
  Sliders,
  AlertTriangle,
  Info
} from 'lucide-react';
import {
  getModelStatus,
  reloadLocalModel,
  uploadTrainedModel,
  uploadModelShards,
  uploadClassLabels,
  updateModelConfig,
  deleteTrainedModel,
  notifyModelUpdated
} from '../services/api';
import { clearCachedModel, predictFruitImage } from '../services/tfModelService';
import { ModelPredictionResult, ModelStatusResponse } from '../types/fruitvision';

type NormalizationOption = '0_1' | '-1_1' | '0_255' | 'resnet50_caffe';

const NORMALIZATION_OPTIONS: Array<{
  value: '' | NormalizationOption;
  label: string;
  desc: string;
}> = [
  { value: '', label: 'Auto-detect from model', desc: 'Uses [0, 255] when preprocessing is embedded' },
  { value: '0_255', label: '[0, 255] (raw RGB float32)', desc: 'Embedded ResNet50 preprocess_input (Fruit-262 default)' },
  { value: '0_1', label: '[0, 1] (pixel / 255)', desc: 'Standard Keras rescale = 1/255' },
  { value: '-1_1', label: '[-1, 1] (pixel / 127.5 - 1)', desc: 'MobileNetV2 preprocessing' },
  { value: 'resnet50_caffe', label: 'ResNet50 Caffe (external RGB→BGR)', desc: 'Only if preprocess_input is NOT inside the model' },
];

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatNormalizationLabel(norm?: string): string {
  if (norm === '0_255') return '[0, 255] float32 (embedded ResNet50 preprocess_input)';
  if (norm === 'resnet50_caffe') return 'External ResNet50 Caffe (RGB→BGR, ImageNet mean)';
  if (norm === '-1_1') return '[-1.0, +1.0] (MobileNetV2)';
  return '[0.0, 1.0] (pixel / 255)';
}

export const ModelInfoPage: React.FC = () => {
  const [status, setStatus] = useState<ModelStatusResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [showAllClasses, setShowAllClasses] = useState<boolean>(false);
  const [classSearch, setClassSearch] = useState<string>('');

  const modelInputRef = useRef<HTMLInputElement>(null);
  const classInputRef = useRef<HTMLInputElement>(null);
  const weightsInputRef = useRef<HTMLInputElement>(null);
  const missingShardsInputRef = useRef<HTMLInputElement>(null);

  const [modelFile, setModelFile] = useState<File | null>(null);
  const [classFile, setClassFile] = useState<File | null>(null);
  const [weightFiles, setWeightFiles] = useState<File[]>([]);
  const [normOverride, setNormOverride] = useState<'' | NormalizationOption>('');

  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [isReloading, setIsReloading] = useState<boolean>(false);
  const [isUpdatingClasses, setIsUpdatingClasses] = useState<boolean>(false);
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const [uploadStage, setUploadStage] = useState<string>('');
  const [isUpdatingConfig, setIsUpdatingConfig] = useState<boolean>(false);
  const [isDeleting, setIsDeleting] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadSuccess, setUploadSuccess] = useState<string | null>(null);

  const testPhotoInputRef = useRef<HTMLInputElement>(null);
  const [testFile, setTestFile] = useState<File | null>(null);
  const [testPreviewUrl, setTestPreviewUrl] = useState<string>('');
  const [isPredicting, setIsPredicting] = useState<boolean>(false);
  const [prediction, setPrediction] = useState<ModelPredictionResult | null>(null);
  const [predictError, setPredictError] = useState<string | null>(null);

  const refreshStatus = async () => {
    try {
      const data = await getModelStatus();
      setStatus(data);
    } catch (err) {
      console.error('Failed to load model status:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleReloadLocal = async () => {
    try {
      setIsReloading(true);
      setUploadError(null);
      setUploadSuccess(null);
      clearCachedModel();
      const updated = await reloadLocalModel();
      setStatus(updated);
      notifyModelUpdated();
      if (updated.is_trained) {
        setUploadSuccess(`Loaded local model (${updated.architecture}) with ${updated.num_classes} classes.`);
      } else if (updated.class_count_mismatch && updated.validation_message) {
        setUploadError(updated.validation_message);
      } else {
        setUploadSuccess('Checked local model directory — Model not loaded.');
      }
    } catch (err: any) {
      setUploadError(err.message || 'Failed to reload local model.');
    } finally {
      setIsReloading(false);
    }
  };

  useEffect(() => {
    refreshStatus();
  }, []);

  useEffect(() => {
    return () => {
      if (testPreviewUrl.startsWith('blob:')) {
        URL.revokeObjectURL(testPreviewUrl);
      }
    };
  }, [testPreviewUrl]);

  const handleDeployModel = async (e: React.FormEvent) => {
    e.preventDefault();
    setUploadError(null);
    setUploadSuccess(null);

    if (!modelFile) {
      setUploadError('Select a trained model file (.keras, .h5, or TensorFlow.js model.json).');
      return;
    }
    if (!classFile && !status?.classes_loaded) {
      setUploadError('Select a class labels file (.json, .txt, or .csv).');
      return;
    }

    try {
      setIsUploading(true);
      setUploadProgress(2);
      setUploadStage('Starting upload...');
      clearCachedModel();
      const updated = await uploadTrainedModel(
        modelFile,
        classFile,
        weightFiles,
        normOverride || undefined,
        (pct, stage) => {
          setUploadProgress(pct);
          setUploadStage(stage);
        }
      );
      setStatus(updated);
      setPrediction(null);
      setPredictError(null);
      notifyModelUpdated();

      if (updated.is_trained) {
        setUploadSuccess(
          `Model activated (${updated.architecture}) with ${updated.num_classes} fruit classes.`
        );
      } else if (updated.missing_weight_files && updated.missing_weight_files.length > 0) {
        setUploadSuccess(
          `Model topology saved. Upload remaining weight shard(s): ${updated.missing_weight_files.join(', ')}`
        );
      }

      setModelFile(null);
      setClassFile(null);
      setWeightFiles([]);
      if (modelInputRef.current) modelInputRef.current.value = '';
      if (classInputRef.current) classInputRef.current.value = '';
      if (weightsInputRef.current) weightsInputRef.current.value = '';
    } catch (err: any) {
      setUploadError(err.message || 'Failed to upload and activate model.');
    } finally {
      setIsUploading(false);
      setUploadProgress(0);
      setUploadStage('');
    }
  };

  const handleReplaceClassesOnly = async () => {
    if (!classFile) return;
    setUploadError(null);
    setUploadSuccess(null);

    try {
      setIsUpdatingClasses(true);
      clearCachedModel();
      const updated = await uploadClassLabels(classFile);
      setStatus(updated);
      setPrediction(null);
      setPredictError(null);
      notifyModelUpdated();
      setUploadSuccess(`Updated class labels (${updated.num_classes} fruit classes loaded).`);
      setClassFile(null);
      if (classInputRef.current) classInputRef.current.value = '';
    } catch (err: any) {
      setUploadError(err.message || 'Failed to update class labels.');
    } finally {
      setIsUpdatingClasses(false);
    }
  };

  const handleUploadMissingShards = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    if (files.length === 0) return;

    setUploadError(null);
    setUploadSuccess(null);

    try {
      setIsUploading(true);
      clearCachedModel();
      const updated = await uploadModelShards(files);
      setStatus(updated);
      notifyModelUpdated();

      if (updated.is_trained) {
        setUploadSuccess('All weight shards uploaded. Model is activated and ready for inference.');
      } else {
        setUploadSuccess(
          `Uploaded ${files.length} shard file(s). Remaining: ${updated.missing_weight_files?.join(', ')}`
        );
      }
    } catch (err: any) {
      setUploadError(err.message || 'Failed to upload weight shard files.');
    } finally {
      setIsUploading(false);
      if (missingShardsInputRef.current) missingShardsInputRef.current.value = '';
    }
  };

  const handleNormalizationChange = async (newNorm: NormalizationOption) => {
    if (!status) return;
    try {
      setIsUpdatingConfig(true);
      setPredictError(null);
      const updated = await updateModelConfig({ normalization: newNorm });
      setStatus(updated);
      notifyModelUpdated();

      if (testFile && updated.is_trained) {
        await runPrediction(testFile, updated);
      }
    } catch (err: any) {
      setUploadError(err.message || 'Failed to update input pixel normalization.');
    } finally {
      setIsUpdatingConfig(false);
    }
  };

  const handleRemoveModel = async () => {
    try {
      setIsDeleting(true);
      setUploadError(null);
      setUploadSuccess(null);
      clearCachedModel();
      const updated = await deleteTrainedModel();
      setStatus(updated);
      setPrediction(null);
      setPredictError(null);
      notifyModelUpdated();
      setUploadSuccess(
        `Model weights removed. Existing ${updated.num_classes} fruit class labels were preserved.`
      );
    } catch (err: any) {
      setUploadError(err.message || 'Failed to remove model.');
    } finally {
      setIsDeleting(false);
    }
  };

  const runPrediction = async (file: File, activeStatus: ModelStatusResponse | null = status) => {
    if (!activeStatus?.is_trained) {
      setPredictError('Model is not trained yet. Upload and activate trained model weights first.');
      return;
    }

    try {
      setIsPredicting(true);
      setPredictError(null);
      const res = await predictFruitImage(file, activeStatus, file.name);
      setPrediction(res);
    } catch (err: any) {
      console.error('Prediction failed:', err);
      setPrediction(null);
      setPredictError(err.message || 'Failed to run model inference.');
    } finally {
      setIsPredicting(false);
    }
  };

  const handleTestPhotoSelect = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (testPreviewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(testPreviewUrl);
    }
    const url = URL.createObjectURL(file);
    setTestFile(file);
    setTestPreviewUrl(url);
    await runPrediction(file);
  };

  const isTrained = Boolean(status?.is_trained);
  const hasLoadedClasses = Boolean(status?.classes_loaded);
  const hasMissingShards = Boolean(status?.missing_weight_files && status.missing_weight_files.length > 0);
  const hasClassMismatch = Boolean(status?.class_count_mismatch);
  const hasAnyUploadedModel = Boolean(status?.model_format);

  const trainingStatusText = loading
    ? 'Checking...'
    : isTrained
    ? 'Trained and Ready'
    : hasClassMismatch
    ? 'Class Label Mismatch'
    : hasMissingShards
    ? `Missing Weight Shards (${status?.missing_weight_files?.length})`
    : 'Model not loaded';

  const accuracyText =
    status?.validation_accuracy !== null && status?.validation_accuracy !== undefined
      ? `Accuracy: ${(status.validation_accuracy * 100).toFixed(2)}%`
      : 'Accuracy: Not Evaluated';

  const inputDimsText = status?.input_resolution
    ? `${status.input_resolution[0]} × ${status.input_resolution[1]} × ${status.input_resolution[2]} (${status.input_resolution[2] === 1 ? 'Grayscale' : 'RGB'})`
    : '100 × 100 × 3 (RGB)';

  const outputDimsText = status?.model_output_classes
    ? `(${status.model_output_classes},) logits · ${status.num_classes} labels`
    : `(${status?.num_classes || 0},) · ${status?.num_classes || 0} fruit classes`;

  const targetClasses = status?.target_classes || [];
  const filteredClasses = classSearch.trim()
    ? targetClasses.filter((c) => c.toLowerCase().includes(classSearch.trim().toLowerCase()))
    : targetClasses;
  const visibleClasses = showAllClasses ? filteredClasses : filteredClasses.slice(0, 18);

  const normStageText =
    status?.normalization === '0_255'
      ? 'Raw [0, 255] float32'
      : status?.normalization === 'resnet50_caffe'
      ? 'External ResNet50'
      : status?.normalization === '-1_1'
      ? '[-1, 1]'
      : '[0, 1]';

  const architectureStages = [
    { step: '1. Input', detail: `${inputDimsText} (bilinear)` },
    { step: '2. Scale', detail: normStageText },
    { step: '3. Backbone', detail: 'Embedded preprocess_input + ResNet50' },
    { step: '4. Head', detail: 'GAP + Dropout + Dense(262)' },
    { step: '5. Output', detail: `Softmax (once) → ${status?.model_output_classes || status?.num_classes || 262} classes` },
  ];

  return (
    <div className="space-y-6">
      {/* Header & Summary Status Strip */}
      <section className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h2 className="text-base font-display font-bold text-slate-900 tracking-tight">
              Fruit Classification Model
            </h2>
            <p className="text-xs text-slate-600 mt-1 leading-relaxed max-w-3xl">
              Supports local Keras ResNet50 loading (<code className="font-mono text-[11px]">backend/ml_models/fruit_classification_model.keras</code>) as well as uploading .keras, .h5, or TensorFlow.js models. DIP operations remain independent.
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={handleReloadLocal}
              disabled={isReloading}
              className="px-3 py-1.5 text-xs font-medium text-[#14532d] bg-[#166534]/8 border border-[#166534]/25 hover:bg-[#166534]/12 rounded-lg inline-flex items-center gap-1.5 transition-colors whitespace-nowrap cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isReloading ? 'animate-spin' : ''}`} />
              <span>{isReloading ? 'Reloading...' : 'Reload Local'}</span>
            </button>
            <button
              type="button"
              onClick={refreshStatus}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg inline-flex items-center gap-1.5 transition-colors whitespace-nowrap cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              <span>Refresh</span>
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200/90">
            <span className="text-[11px] font-medium text-slate-500 block">Model Status</span>
            <span
              className={`font-semibold mt-1 inline-flex items-center gap-1.5 ${
                isTrained ? 'text-[#166534]' : hasMissingShards || hasClassMismatch ? 'text-amber-800' : 'text-slate-700'
              }`}
            >
              {isTrained ? (
                <CheckCircle2 className="w-3.5 h-3.5 text-[#166534] shrink-0" />
              ) : hasMissingShards || hasClassMismatch ? (
                <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0" />
              ) : (
                <Info className="w-3.5 h-3.5 text-slate-400 shrink-0" />
              )}
              <span>{trainingStatusText}</span>
            </span>
          </div>

          <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200/90">
            <span className="text-[11px] font-medium text-slate-500 block">Input Dimensions</span>
            <span className="font-mono font-semibold text-slate-900 tabular-nums mt-1 block">
              {status?.input_resolution ? status.input_resolution.join(' × ') : '100 × 100 × 3'}
            </span>
          </div>

          <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200/90">
            <span className="text-[11px] font-medium text-slate-500 block">Configured Labels</span>
            <span className="font-mono font-semibold text-[#166534] tabular-nums mt-1 block">
              {status?.num_classes ?? 0} fruit classes
            </span>
          </div>

          <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200/90">
            <span className="text-[11px] font-medium text-slate-500 block">Evaluation</span>
            <span className="font-mono font-semibold text-slate-900 tabular-nums mt-1 block">
              {accuracyText}
            </span>
          </div>
        </div>
      </section>

      {/* Class Count Mismatch Warning */}
      {hasClassMismatch && (
        <section className="p-4 bg-amber-50 border border-amber-200 rounded-xl flex items-start gap-3 text-xs text-amber-950">
          <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <div className="font-semibold">Class Labels Do Not Match Model Output Dimensions</div>
            <p className="text-amber-900 leading-relaxed">
              {status?.validation_message ||
                `Loaded model outputs ${status?.model_output_classes} neurons, while ${status?.num_classes} class labels are configured. Labels are never truncated or reordered arbitrarily—upload or replace the exact class list matching the training order.`}
            </p>
          </div>
        </section>
      )}

      {/* Missing Shards Warning */}
      {hasMissingShards && (
        <section className="p-4 bg-amber-50 border border-amber-200 rounded-xl flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="space-y-1 text-xs">
            <div className="flex items-center gap-2 text-amber-950 font-semibold">
              <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0" />
              <span>Missing TensorFlow.js Weight Shard Files</span>
            </div>
            <p className="text-amber-900 leading-relaxed">
              Upload the binary shard file(s) referenced by <code className="font-mono">model.json</code>:{' '}
              <span className="font-mono font-semibold">{status?.missing_weight_files?.join(', ')}</span>
            </p>
          </div>
          <div className="shrink-0">
            <input
              ref={missingShardsInputRef}
              type="file"
              multiple
              accept=".bin,.weights"
              onChange={handleUploadMissingShards}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => missingShardsInputRef.current?.click()}
              disabled={isUploading}
              className="px-4 py-2 bg-amber-700 hover:bg-amber-800 text-white font-semibold text-xs rounded-lg shadow-2xs inline-flex items-center gap-2 transition-colors whitespace-nowrap cursor-pointer"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>{isUploading ? 'Uploading...' : 'Upload Weight Shards'}</span>
            </button>
          </div>
        </section>
      )}

      {uploadError && (
        <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-xl flex items-start gap-2.5 text-rose-800 text-xs">
          <AlertTriangle className="w-4 h-4 shrink-0 text-rose-600 mt-0.5" />
          <span>{uploadError}</span>
        </div>
      )}

      {uploadSuccess && (
        <div className="p-3.5 bg-emerald-50 border border-emerald-200 rounded-xl flex items-start gap-2.5 text-[#14532d] text-xs">
          <CheckCircle2 className="w-4 h-4 shrink-0 text-[#166534] mt-0.5" />
          <span>{uploadSuccess}</span>
        </div>
      )}

      {/* Upload & Activate Trained Model Form */}
      <section className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-3.5">
          <div>
            <h3 className="text-sm font-display font-bold text-slate-900">
              {hasAnyUploadedModel ? 'Replace or Manage Trained Model' : 'Upload & Activate Trained Model'}
            </h3>
            <p className="text-xs text-slate-600 mt-0.5 leading-relaxed">
              Supports Keras 3 (.keras), Keras 2 (.h5) with automatic conversion, and TensorFlow.js (model.json + .bin shards).
            </p>
          </div>
          {hasAnyUploadedModel && (
            <button
              type="button"
              onClick={handleRemoveModel}
              disabled={isDeleting}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-rose-50 hover:bg-rose-100 text-rose-700 border border-rose-200 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer shrink-0"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>{isDeleting ? 'Removing...' : 'Remove Model'}</span>
            </button>
          )}
        </div>

        <form onSubmit={handleDeployModel} className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-stretch">
            {/* 01. Model File */}
            <div className="flex flex-col space-y-1.5">
              <label className="block text-xs font-medium text-slate-700">
                <span className="font-mono text-[#166534] mr-1">01</span>
                Trained Model File <span className="text-rose-600">*</span>
              </label>
              <input
                ref={modelInputRef}
                type="file"
                accept=".keras,.h5,.hdf5,.json,application/json"
                onChange={(e) => setModelFile(e.target.files?.[0] || null)}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => modelInputRef.current?.click()}
                className={`flex-1 w-full p-4 rounded-xl border border-dashed text-left cursor-pointer transition-colors duration-150 ${
                  modelFile
                    ? 'border-[#166534] bg-[#166534]/[0.04]'
                    : 'border-slate-300 hover:border-[#166534] bg-slate-50/70 hover:bg-[#166534]/[0.02]'
                }`}
              >
                <div className="flex items-start gap-2.5">
                  <FileJson className={`w-4 h-4 shrink-0 mt-0.5 ${modelFile ? 'text-[#166534]' : 'text-slate-400'}`} />
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-slate-800 truncate">
                      {modelFile ? modelFile.name : 'Choose .keras, .h5, or model.json'}
                    </div>
                    <div className="text-[11px] text-slate-500 mt-1">
                      {modelFile ? formatBytes(modelFile.size) : 'Auto-converts Keras .keras / .h5 files'}
                    </div>
                  </div>
                </div>
              </button>
            </div>

            {/* 02. Class Labels File */}
            <div className="flex flex-col space-y-1.5">
              <label className="block text-xs font-medium text-slate-700">
                <span className="font-mono text-[#166534] mr-1">02</span>
                Class Labels File {!hasLoadedClasses && <span className="text-rose-600">*</span>}
              </label>
              <input
                ref={classInputRef}
                type="file"
                accept=".json,.txt,.csv,application/json,text/plain,text/csv"
                onChange={(e) => setClassFile(e.target.files?.[0] || null)}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => classInputRef.current?.click()}
                className={`flex-1 w-full p-4 rounded-xl border border-dashed text-left cursor-pointer transition-colors duration-150 ${
                  classFile || hasLoadedClasses
                    ? 'border-[#166534] bg-[#166534]/[0.04]'
                    : 'border-slate-300 hover:border-[#166534] bg-slate-50/70 hover:bg-[#166534]/[0.02]'
                }`}
              >
                <div className="flex items-start gap-2.5">
                  <FileText
                    className={`w-4 h-4 shrink-0 mt-0.5 ${
                      classFile || hasLoadedClasses ? 'text-[#166534]' : 'text-slate-400'
                    }`}
                  />
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-slate-800 truncate">
                      {classFile
                        ? classFile.name
                        : hasLoadedClasses
                        ? `${status?.num_classes} fruit classes loaded`
                        : 'Choose class labels file'}
                    </div>
                    <div className="text-[11px] text-slate-500 mt-1">
                      {classFile
                        ? `${formatBytes(classFile.size)} (will replace labels)`
                        : hasLoadedClasses
                        ? 'Preserved automatically · click to replace'
                        : 'Supports .json, .txt, or .csv'}
                    </div>
                  </div>
                </div>
              </button>
            </div>

            {/* 03. TF.js Weight Shards */}
            <div className="flex flex-col space-y-1.5">
              <label className="block text-xs font-medium text-slate-700">
                <span className="font-mono text-[#166534] mr-1">03</span>
                Weight Shards <span className="text-slate-400 font-normal">(TF.js .bin)</span>
              </label>
              <input
                ref={weightsInputRef}
                type="file"
                multiple
                accept=".bin,.weights"
                onChange={(e) => setWeightFiles(e.target.files ? Array.from(e.target.files) : [])}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => weightsInputRef.current?.click()}
                className={`flex-1 w-full p-4 rounded-xl border border-dashed text-left cursor-pointer transition-colors duration-150 ${
                  weightFiles.length > 0
                    ? 'border-[#166534] bg-[#166534]/[0.04]'
                    : 'border-slate-300 hover:border-[#166534] bg-slate-50/70 hover:bg-[#166534]/[0.02]'
                }`}
              >
                <div className="flex items-start gap-2.5">
                  <HardDrive
                    className={`w-4 h-4 shrink-0 mt-0.5 ${
                      weightFiles.length > 0 ? 'text-[#166534]' : 'text-slate-400'
                    }`}
                  />
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-slate-800 truncate">
                      {weightFiles.length > 0 ? `${weightFiles.length} shard file(s) selected` : 'Select .bin weight shards'}
                    </div>
                    <div className="text-[11px] text-slate-500 mt-1 truncate">
                      {weightFiles.length > 0
                        ? weightFiles.map((f) => f.name).join(', ')
                        : 'Optional for .keras / .h5 uploads'}
                    </div>
                  </div>
                </div>
              </button>
            </div>
          </div>

          {isUploading && (
            <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200/90 space-y-2">
              <div className="flex items-center justify-between text-xs font-medium text-slate-800">
                <span>{uploadStage || 'Uploading and converting model...'}</span>
                <span className="font-mono font-semibold text-[#166534] tabular-nums">{uploadProgress}%</span>
              </div>
              <div className="w-full h-1.5 bg-slate-200 rounded-full overflow-hidden">
                <div
                  className="h-full bg-[#166534] rounded-full transition-all duration-300"
                  style={{ width: `${Math.max(4, uploadProgress)}%` }}
                />
              </div>
            </div>
          )}

          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pt-3.5 border-t border-slate-100">
            <div className="w-full sm:max-w-md space-y-1.5">
              <label htmlFor="model-norm-select" className="block text-xs font-medium text-slate-700">
                Input Pixel Normalization
              </label>
              <select
                id="model-norm-select"
                value={normOverride}
                onChange={(e) => setNormOverride(e.target.value as '' | NormalizationOption)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs bg-white text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
              >
                {NORMALIZATION_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label} — {opt.desc}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex flex-wrap items-center gap-2.5 shrink-0">
              {classFile && !modelFile && (
                <button
                  type="button"
                  onClick={handleReplaceClassesOnly}
                  disabled={isUpdatingClasses || isUploading}
                  className="px-4 py-2.5 bg-white hover:bg-slate-50 text-slate-800 border border-slate-300 font-semibold text-xs rounded-lg inline-flex items-center justify-center gap-1.5 transition-colors whitespace-nowrap cursor-pointer"
                >
                  <FileText className="w-3.5 h-3.5 text-[#166534]" />
                  <span>{isUpdatingClasses ? 'Updating Labels...' : 'Update Class Labels'}</span>
                </button>
              )}

              <button
                type="submit"
                disabled={isUploading || !modelFile || (!classFile && !hasLoadedClasses)}
                className="px-5 py-2.5 bg-[#166534] hover:bg-[#14532d] disabled:bg-slate-300 disabled:cursor-not-allowed text-white font-semibold text-xs rounded-lg shadow-2xs inline-flex items-center justify-center gap-2 transition-colors whitespace-nowrap cursor-pointer"
              >
                <Upload className="w-4 h-4" />
                <span>{isUploading ? 'Activating...' : 'Upload & Activate Model'}</span>
              </button>
            </div>
          </div>
        </form>
      </section>

      {/* Live Fruit Classification Test Panel (Directly visible when model is trained) */}
      {isTrained && status && (
        <section className="bg-white p-5 rounded-xl border border-[#166534]/35 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3.5">
            <div>
              <h3 className="text-sm font-display font-bold text-slate-900">Live Model Inference Test</h3>
              <p className="text-xs text-slate-600 mt-0.5">
                Test fruit classification directly using the active {status.architecture} weights.
              </p>
            </div>
            <Link
              to="/analysis"
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#166534] hover:text-[#14532d] transition-colors whitespace-nowrap"
            >
              <span>Open Upload & Analyse</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            <div className="lg:col-span-5 space-y-3">
              <input
                ref={testPhotoInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp,image/bmp"
                onChange={handleTestPhotoSelect}
                className="hidden"
              />
              {testPreviewUrl ? (
                <div className="relative rounded-xl overflow-hidden border border-slate-200/90 bg-white aspect-[4/3] p-2">
                  <img src={testPreviewUrl} alt="Test fruit" className="w-full h-full object-contain" />
                  <button
                    type="button"
                    onClick={() => testPhotoInputRef.current?.click()}
                    className="absolute bottom-2.5 right-2.5 px-3 py-1.5 bg-slate-900/85 hover:bg-slate-900 text-white text-xs font-medium rounded-lg inline-flex items-center gap-1.5 transition-colors cursor-pointer"
                  >
                    <Upload className="w-3.5 h-3.5" />
                    <span>Change Image</span>
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => testPhotoInputRef.current?.click()}
                  className="w-full p-7 border-2 border-dashed border-slate-300 hover:border-[#166534] bg-slate-50/60 hover:bg-[#166534]/[0.03] rounded-xl text-center cursor-pointer transition-colors"
                >
                  <ImageIcon className="w-7 h-7 text-[#166534] mx-auto mb-1.5 stroke-[1.5]" />
                  <span className="block text-xs font-semibold text-slate-800">Select a fruit image to classify</span>
                  <span className="block text-[11px] text-slate-500 mt-0.5">JPG, PNG, WebP, or BMP</span>
                </button>
              )}

              <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200/90 space-y-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-slate-700 inline-flex items-center gap-1.5">
                    <Sliders className="w-3.5 h-3.5 text-[#166534]" />
                    <span>Active Pixel Normalization</span>
                  </span>
                  <span className="font-mono text-slate-500 tabular-nums">
                    {status.input_resolution?.join(' × ')}
                  </span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                  {(['0_255', '0_1', '-1_1', 'resnet50_caffe'] as const).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      disabled={isUpdatingConfig}
                      onClick={() => handleNormalizationChange(mode)}
                      className={`px-2 py-1.5 rounded-md text-[11px] font-mono font-medium border transition-colors cursor-pointer ${
                        status.normalization === mode
                          ? 'bg-[#166534] text-white border-[#166534] shadow-2xs'
                          : 'bg-white text-slate-700 border-slate-200 hover:border-slate-300'
                      }`}
                    >
                      {mode === '0_255'
                        ? '[0, 255]'
                        : mode === '0_1'
                        ? '[0, 1]'
                        : mode === '-1_1'
                        ? '[-1, 1]'
                        : 'Caffe'}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="lg:col-span-7">
              {isPredicting ? (
                <div className="p-8 rounded-xl bg-slate-50 border border-slate-200/90 flex flex-col items-center justify-center gap-2 min-h-[210px]">
                  <RefreshCw className="w-5 h-5 text-[#166534] animate-spin" />
                  <p className="text-xs font-medium text-slate-700">Running model inference...</p>
                </div>
              ) : predictError ? (
                <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs">
                  {predictError}
                </div>
              ) : prediction ? (
                <div className="p-4 rounded-xl bg-slate-50/80 border border-slate-200/90 space-y-3.5">
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <span className="text-[11px] font-medium text-slate-500 block">Predicted Fruit Class</span>
                      <div className="text-xl font-display font-bold text-slate-900 capitalize mt-0.5">
                        {prediction.predicted_class}
                      </div>
                      <span className="block text-[11px] font-mono text-slate-500 mt-1 tabular-nums">
                        Input: {prediction.input_shape_used.join(' × ')} · Norm: {prediction.normalization_used}
                      </span>
                    </div>
                    <div className="text-right">
                      <span className="text-[11px] font-medium text-slate-500 block">Confidence</span>
                      <span className="text-lg font-mono font-bold text-[#166534] tabular-nums">
                        {(prediction.confidence * 100).toFixed(1)}%
                      </span>
                      <span className="block text-[11px] font-mono text-slate-500 tabular-nums">
                        {prediction.inference_time_ms} ms
                      </span>
                    </div>
                  </div>

                  <div className="space-y-2 pt-3 border-t border-slate-200/80">
                    {prediction.top_predictions.map((item, idx) => {
                      const pct = Math.max(0, Math.min(100, item.confidence * 100));
                      return (
                        <div key={item.index} className="space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className={`capitalize ${idx === 0 ? 'font-semibold text-slate-900' : 'text-slate-600'}`}>
                              {item.label}
                            </span>
                            <span className="font-mono text-slate-800 tabular-nums">{pct.toFixed(1)}%</span>
                          </div>
                          <div className="w-full h-1.5 bg-slate-200 rounded-full overflow-hidden">
                            <div
                              className={`h-full rounded-full ${idx === 0 ? 'bg-[#166534]' : 'bg-emerald-400'}`}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              ) : (
                <div className="p-8 rounded-xl bg-slate-50/70 border border-slate-200/90 flex flex-col items-center justify-center text-center min-h-[210px]">
                  <Cpu className="w-7 h-7 text-slate-300 mb-2" />
                  <p className="text-xs text-slate-500 max-w-xs">
                    Select a fruit image on the left to inspect top-5 predicted classes and inference time.
                  </p>
                </div>
              )}
            </div>
          </div>
        </section>
      )}

      {/* Automatic Model Interface Specifications */}
      <section className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <h3 className="text-sm font-display font-bold text-slate-900">
            Model Interface Specifications
          </h3>
          <span className="text-xs font-mono text-slate-500 tabular-nums">
            {isTrained ? 'Auto-detected from loaded model' : 'Verified Fruit-262 v7 ResNet50 spec'}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-2 text-xs">
          <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100">
            <span className="text-slate-500 shrink-0">Model Architecture</span>
            <span className="font-semibold text-slate-900 text-right">
              {status?.architecture || 'ResNet50 (Fruit-262 v7, 100 × 100 × 3 RGB)'}
            </span>
          </div>

          <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100">
            <span className="text-slate-500 shrink-0">Dataset & Version</span>
            <span className="font-mono text-slate-900 text-right">
              Fruit-262 (aelchimminut/fruits262 · v7)
            </span>
          </div>

          <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100">
            <span className="text-slate-500 shrink-0">Dataset Split</span>
            <span className="font-mono text-slate-900 tabular-nums text-right">
              225,639 total (180,512 train / 45,127 val)
            </span>
          </div>

          <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100">
            <span className="text-slate-500 shrink-0">Training Runtime</span>
            <span className="font-mono text-slate-900 text-right">
              TensorFlow 2.19.0 · Inference training=False
            </span>
          </div>

          <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100">
            <span className="text-slate-500 shrink-0">Input Dimensions</span>
            <span className="font-mono font-semibold text-[#166534] tabular-nums text-right">
              {inputDimsText} · Bilinear · {status?.channels_first ? 'NCHW' : 'NHWC'}
            </span>
          </div>

          <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100">
            <span className="text-slate-500 shrink-0">Output Dimensions</span>
            <span className="font-mono font-semibold text-slate-900 tabular-nums text-right">
              {outputDimsText}
            </span>
          </div>

          <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100">
            <span className="text-slate-500 shrink-0">Training Status</span>
            <span
              className={`font-semibold text-right inline-flex items-center gap-1 ${
                isTrained ? 'text-[#166534]' : hasMissingShards || hasClassMismatch ? 'text-amber-800' : 'text-slate-700'
              }`}
            >
              {isTrained ? (
                <CheckCircle2 className="w-3.5 h-3.5 text-[#166534] shrink-0" />
              ) : hasMissingShards || hasClassMismatch ? (
                <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0" />
              ) : (
                <Info className="w-3.5 h-3.5 text-slate-400 shrink-0" />
              )}
              <span>{trainingStatusText}</span>
            </span>
          </div>

          <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100">
            <span className="text-slate-500 shrink-0">Output & Loss</span>
            <span className="font-mono text-slate-900 text-right">
              Dense(262) linear logits · Softmax once · SparseCatCrossentropy(from_logits=True)
            </span>
          </div>

          <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100">
            <span className="text-slate-500 shrink-0">Input Pixel Range</span>
            <span className="font-mono text-slate-900 text-right">
              {formatNormalizationLabel(status?.normalization)}
            </span>
          </div>

          <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100">
            <span className="text-slate-500 shrink-0">Model Format</span>
            <span className="font-mono text-slate-900 text-right">
              {status?.model_format || 'Model not loaded'}
            </span>
          </div>

          {status?.detected_preprocessing && (
            <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100 md:col-span-2">
              <span className="text-slate-500 shrink-0">Preprocessing Pipeline</span>
              <span className="font-mono text-slate-800 text-right">
                {status.detected_preprocessing}
              </span>
            </div>
          )}

          <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100">
            <span className="text-slate-500 shrink-0">Model Weights Path</span>
            <span className="font-mono text-slate-700 text-right break-all">
              {status?.weights_path || './backend/ml_models/fruit_classification_model.keras'}
              {status?.stored_weight_files && status.stored_weight_files.length > 0
                ? ` (${status.stored_weight_files.length} shard${status.stored_weight_files.length === 1 ? '' : 's'})`
                : ''}
            </span>
          </div>

          <div className="flex items-start justify-between gap-4 py-2 border-b border-slate-100">
            <span className="text-slate-500 shrink-0">Class Labels Path</span>
            <span className="font-mono text-slate-700 text-right break-all">
              {status?.labels_path || './backend/ml_models/class_names.json'}
            </span>
          </div>
        </div>

        {/* Compact Inference Workflow */}
        <div className="pt-2">
          <div className="text-xs font-semibold text-slate-700 mb-2.5">Inference Pipeline</div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {architectureStages.map((stage, idx) => (
              <React.Fragment key={stage.step}>
                <div className="px-3.5 py-2.5 rounded-lg bg-slate-50 border border-slate-200/90 min-w-[120px] flex-1">
                  <div className="font-semibold text-slate-900">{stage.step}</div>
                  <div className="text-[11px] text-slate-500 font-mono mt-0.5 truncate">{stage.detail}</div>
                </div>
                {idx < architectureStages.length - 1 && (
                  <ArrowRight className="w-3.5 h-3.5 text-[#166534] shrink-0 hidden sm:block" />
                )}
              </React.Fragment>
            ))}
          </div>
        </div>
      </section>

      {/* Configured Fruit Classes (Preserving 262 Classes) & Module Separation */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 text-xs items-start">
        <section className="lg:col-span-7 bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <h3 className="text-sm font-display font-bold text-slate-900">
              Configured Fruit Classes ({targetClasses.length})
            </h3>
            {targetClasses.length > 18 && (
              <input
                type="text"
                aria-label="Search configured fruit classes"
                value={classSearch}
                onChange={(e) => setClassSearch(e.target.value)}
                placeholder="Search fruit classes..."
                className="text-xs rounded-lg border border-slate-300 px-3 py-1.5 bg-white text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
              />
            )}
          </div>

          {visibleClasses.length > 0 ? (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-x-4 gap-y-1.5 text-slate-700">
                {visibleClasses.map((cls, i) => (
                  <div key={`${cls}-${i}`} className="truncate py-0.5 capitalize">
                    <span className="font-mono text-[11px] text-slate-400 mr-1.5 tabular-nums">
                      {i + 1}.
                    </span>
                    {cls}
                  </div>
                ))}
              </div>
              {filteredClasses.length > 18 && (
                <button
                  type="button"
                  onClick={() => setShowAllClasses((prev) => !prev)}
                  className="text-xs font-semibold text-[#166534] hover:text-[#14532d] transition-colors cursor-pointer pt-1"
                >
                  {showAllClasses
                    ? 'Show fewer classes'
                    : `Show all ${filteredClasses.length} configured classes`}
                </button>
              )}
            </>
          ) : (
            <p className="text-slate-500 py-4 text-center">No matching fruit classes found.</p>
          )}
        </section>

        <section className="lg:col-span-5 bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-3.5">
          <h3 className="text-sm font-display font-bold text-slate-900 border-b border-slate-100 pb-3">
            DIP Engine vs ML Classifier
          </h3>
          <div className="space-y-3">
            <div className="p-3.5 rounded-lg bg-[#166534]/[0.05] border border-[#166534]/20">
              <div className="font-semibold text-[#14532d]">Active DIP Engine</div>
              <p className="text-slate-700 mt-1 leading-relaxed">
                Runs deterministic image processing (colour spaces, enhancement, spatial filters, edge detection, segmentation, morphology, histograms) without requiring ML weights.
              </p>
            </div>
            <ul className="space-y-1.5 text-slate-600 list-disc pl-4 leading-relaxed">
              <li>Produces classifications only when genuinely trained weights are uploaded and activated.</li>
              <li>Never generates simulated confidence scores or fabricated evaluation accuracy.</li>
              <li>Designed for fruit species recognition; does not predict ripeness, freshness, or disease.</li>
            </ul>
          </div>
        </section>
      </div>
    </div>
  );
};
