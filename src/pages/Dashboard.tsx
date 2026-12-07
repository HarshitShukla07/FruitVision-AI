import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Layers,
  Clock,
  Sliders,
  Upload,
  ArrowRight,
  History
} from 'lucide-react';
import { MetricCard } from '../components/common/MetricCard';
import { ImageComparator } from '../components/common/ImageComparator';
import {
  getAnalyticsSummary,
  getHistory,
  processDIPImage,
  fetchSampleImageAsBlob,
  FRUIT_LIBRARY
} from '../services/api';
import { DIP_ALGORITHMS, getAlgorithmInfo } from '../data/dipAlgorithms';
import {
  AnalyticsSummaryResponse,
  AnalysisRecordItem,
  DIPProcessResponse
} from '../types/fruitvision';

const DEMO_PRESETS = [
  { op: 'canny_edge', label: 'Canny Edges', sampleId: 'apple_edge' },
  { op: 'sobel_edge', label: 'Sobel Gradients', sampleId: 'spotted_pear_surface' },
  { op: 'segmentation', label: 'Morphology', sampleId: 'pomegranate_morphology' },
  { op: 'rgb_to_hsv', label: 'Colour Space', sampleId: 'mango_colour' },
  { op: 'histogram_equalization', label: 'CLAHE Contrast', sampleId: 'pear_low_contrast' },
  { op: 'median_filter', label: 'Median Filter', sampleId: 'banana_noisy' }
];

export const Dashboard: React.FC = () => {
  const navigate = useNavigate();

  const [analytics, setAnalytics] = useState<AnalyticsSummaryResponse | null>(null);
  const [recentRecords, setRecentRecords] = useState<AnalysisRecordItem[]>([]);
  const [loadingStats, setLoadingStats] = useState<boolean>(true);

  const [quickOp, setQuickOp] = useState<string>('canny_edge');
  const [selectedSample, setSelectedSample] = useState(
    FRUIT_LIBRARY.find((f) => f.id === 'apple_edge') || FRUIT_LIBRARY[0]
  );
  const [quickResult, setQuickResult] = useState<DIPProcessResponse | null>(null);
  const [processingQuick, setProcessingQuick] = useState<boolean>(false);
  const [demoError, setDemoError] = useState<string | null>(null);

  const loadDashboardData = async () => {
    try {
      setLoadingStats(true);
      const [analyticsData, historyData] = await Promise.allSettled([
        getAnalyticsSummary(),
        getHistory({ page: 1, pageSize: 5 })
      ]);

      if (analyticsData.status === 'fulfilled') setAnalytics(analyticsData.value);
      if (historyData.status === 'fulfilled') setRecentRecords(historyData.value.records);
    } catch (err) {
      console.error('Failed to load dashboard data:', err);
    } finally {
      setLoadingStats(false);
    }
  };

  useEffect(() => {
    loadDashboardData();
  }, []);

  const runDemo = async (op: string, sample = selectedSample) => {
    try {
      setProcessingQuick(true);
      setDemoError(null);
      const blob = await fetchSampleImageAsBlob(sample.sampleImageUrl, sample.id);
      const res = await processDIPImage(
        blob,
        `${sample.id}.jpg`,
        op,
        {},
        sample.commonName,
        'Dashboard demonstration'
      );
      setQuickResult(res);
      getAnalyticsSummary().then(setAnalytics).catch(() => {});
      getHistory({ page: 1, pageSize: 5 }).then((h) => setRecentRecords(h.records)).catch(() => {});
    } catch (err: any) {
      setDemoError(err?.message || 'Unable to process sample image.');
    } finally {
      setProcessingQuick(false);
    }
  };

  useEffect(() => {
    runDemo(quickOp, selectedSample);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [quickOp, selectedSample]);

  const handleSelectPreset = (preset: typeof DEMO_PRESETS[number]) => {
    const matched = FRUIT_LIBRARY.find((f) => f.id === preset.sampleId) || FRUIT_LIBRARY[0];
    setQuickOp(preset.op);
    setSelectedSample(matched);
  };

  const algMeta = getAlgorithmInfo(quickOp);

  const buildObservation = (res: DIPProcessResponse): string => {
    const parts = [
      `${res.processed_stats.width} × ${res.processed_stats.height} px`,
      `Contrast: ${res.processed_stats.contrast_michelson}`,
      `Time: ${res.execution_time_ms} ms`
    ];
    if (res.processed_stats.edge_pixel_density !== undefined) {
      parts.push(`Edge Density: ${res.processed_stats.edge_pixel_density}%`);
    } else if (res.processed_stats.segmented_coverage_percent !== undefined) {
      parts.push(`Segmented Area: ${res.processed_stats.segmented_coverage_percent}%`);
    }
    return parts.join(' · ');
  };

  return (
    <div className="space-y-6">
      {/* Compact Project Introduction */}
      <section className="bg-white px-6 py-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="min-w-0">
          <p className="text-[11px] font-semibold uppercase tracking-wider text-[#166534]">
            B.Tech Digital Image Processing Lab
          </p>
          <h2 className="text-xl sm:text-2xl font-display font-bold tracking-tight text-slate-900 mt-1">
            Fruit Analysis Using Digital Image Processing
          </h2>
          <p className="text-xs sm:text-sm text-slate-600 mt-1 leading-relaxed">
            Apply colour, enhancement, filtering, edge detection, segmentation, and morphological techniques to fruit images.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={() => navigate('/analysis')}
            className="inline-flex items-center gap-2 px-4 py-2.5 bg-[#166534] hover:bg-[#14532d] text-white font-semibold text-xs rounded-lg shadow-2xs transition-colors duration-150 whitespace-nowrap cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Upload Image</span>
          </button>

          <button
            type="button"
            onClick={() => navigate('/dip-lab')}
            className="inline-flex items-center gap-2 px-4 py-2.5 bg-white hover:bg-slate-50 text-slate-800 font-semibold text-xs rounded-lg border border-slate-300 transition-colors duration-150 whitespace-nowrap cursor-pointer"
          >
            <Sliders className="w-3.5 h-3.5 text-[#166534]" />
            <span>Open DIP Lab</span>
          </button>
        </div>
      </section>

      {/* Interactive Image Processing Demo */}
      <section className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3 pb-3.5 border-b border-slate-100">
          <div className="min-w-0">
            <h3 className="text-base font-display font-bold text-slate-900 tracking-tight">
              {algMeta?.name || 'Image Processing Demo'}
            </h3>
            {algMeta && (
              <p className="text-xs text-slate-600 mt-0.5 leading-relaxed">{algMeta.shortPurpose}</p>
            )}
          </div>

          <button
            type="button"
            onClick={() => navigate(`/dip-lab?sample=${selectedSample.id}&op=${quickOp}`)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold text-[#166534] hover:text-[#14532d] hover:bg-[#166534]/5 transition-colors duration-150 whitespace-nowrap cursor-pointer shrink-0"
          >
            <span>Adjust Parameters</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Algorithm Presets & Sample Picker */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div
            role="tablist"
            aria-label="Quick DIP demonstrations"
            className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg text-xs"
          >
            {DEMO_PRESETS.map((preset) => (
              <button
                key={preset.op}
                type="button"
                role="tab"
                aria-selected={quickOp === preset.op}
                onClick={() => handleSelectPreset(preset)}
                disabled={processingQuick}
                className={`px-3 py-1.5 rounded-md transition-all duration-150 whitespace-nowrap cursor-pointer ${
                  quickOp === preset.op
                    ? 'bg-[#166534] text-white font-semibold shadow-2xs'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-white/70 font-medium'
                }`}
              >
                {preset.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2 text-xs">
            <label htmlFor="dash-sample" className="text-slate-500 font-medium whitespace-nowrap">
              Sample:
            </label>
            <select
              id="dash-sample"
              value={selectedSample.id}
              onChange={(e) => {
                const found = FRUIT_LIBRARY.find((f) => f.id === e.target.value);
                if (found) setSelectedSample(found);
              }}
              className="text-xs font-semibold text-slate-800 bg-white border border-slate-300 rounded-lg px-3 py-1.5 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
            >
              {FRUIT_LIBRARY.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.commonName}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Original vs Processed Images */}
        {quickResult ? (
          <div className="space-y-3">
            <ImageComparator
              originalUrl={quickResult.original_url}
              processedUrl={quickResult.processed_url}
              downloadUrl={quickResult.download_url}
              operationName={quickResult.operation}
              originalLabel={selectedSample.commonName}
              processedLabel={algMeta?.shortName || quickResult.operation.replace(/_/g, ' ')}
            />

            <div className="px-4 py-2.5 rounded-lg bg-slate-50 border border-slate-200/90 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-slate-700">Measured Output</span>
              <span className="font-mono text-slate-800 tabular-nums">
                {buildObservation(quickResult)}
              </span>
            </div>
          </div>
        ) : demoError ? (
          <div className="h-72 flex flex-col items-center justify-center gap-3 bg-slate-50 rounded-xl border border-dashed border-slate-300 text-slate-600 px-4 text-center">
            <p className="text-xs font-medium text-slate-700">{demoError}</p>
            <button
              type="button"
              onClick={() => runDemo(quickOp, selectedSample)}
              className="px-3.5 py-1.5 bg-[#166534] hover:bg-[#14532d] text-white text-xs font-semibold rounded-lg transition-colors cursor-pointer"
            >
              Retry Processing
            </button>
          </div>
        ) : (
          <div className="h-72 flex flex-col items-center justify-center bg-slate-50 rounded-xl border border-dashed border-slate-300 text-slate-500">
            <span className="w-6 h-6 border-2 border-[#166534] border-t-transparent rounded-full animate-spin mb-2.5" />
            <p className="text-xs font-medium">Processing sample image...</p>
          </div>
        )}
      </section>

      {/* Key Metrics & Recent Analyses */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-4 grid grid-cols-1 sm:grid-cols-3 lg:grid-cols-1 gap-4">
          <MetricCard
            title="Saved Analyses"
            value={analytics?.total_analyses ?? (loadingStats ? '—' : 0)}
            icon={Layers}
            onClick={() => navigate('/history')}
          />
          <MetricCard
            title="Avg Processing Time"
            value={loadingStats ? '—' : `${analytics?.avg_execution_time_ms ?? 0} ms`}
            icon={Clock}
            onClick={() => navigate('/analytics')}
          />
          <MetricCard
            title="DIP Algorithms"
            value={DIP_ALGORITHMS.length}
            icon={Sliders}
            onClick={() => navigate('/dip-lab')}
          />
        </div>

        <div className="lg:col-span-8 bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-3">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <h3 className="text-sm font-display font-bold text-slate-900">Recent Analyses</h3>
            <button
              type="button"
              onClick={() => navigate('/history')}
              className="inline-flex items-center gap-1 text-xs font-semibold text-[#166534] hover:text-[#14532d] transition-colors cursor-pointer"
            >
              <span>View all</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          {recentRecords.length > 0 ? (
            <div className="divide-y divide-slate-100">
              {recentRecords.map((rec) => (
                <button
                  key={rec.id}
                  type="button"
                  onClick={() => navigate('/history')}
                  className="w-full text-left flex items-center justify-between py-2.5 px-2.5 -mx-2.5 rounded-lg hover:bg-slate-50/90 transition-colors duration-150 cursor-pointer text-xs gap-3 group"
                >
                  <div className="min-w-0">
                    <span className="font-semibold text-slate-900 block truncate group-hover:text-[#14532d] transition-colors">
                      {rec.fruit_name || 'Fruit Sample'}
                    </span>
                    <span className="text-[11px] text-slate-500 capitalize">
                      {getAlgorithmInfo(rec.operation_type)?.shortName || rec.operation_type.replace(/_/g, ' ')} ·{' '}
                      <span className="font-mono tabular-nums">
                        {rec.image_width} × {rec.image_height}
                      </span>
                    </span>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    <span className="font-mono font-semibold text-[#166534] tabular-nums">
                      {rec.execution_time_ms} ms
                    </span>
                    <ArrowRight className="w-3.5 h-3.5 text-slate-300 group-hover:text-[#166534] transition-colors" />
                  </div>
                </button>
              ))}
            </div>
          ) : (
            <div className="py-10 text-center text-xs text-slate-500">
              <History className="w-6 h-6 mx-auto mb-2 text-slate-300" />
              <p className="font-medium text-slate-600">No saved analyses yet.</p>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Process a fruit image to record results here.
              </p>
            </div>
          )}
        </div>
      </section>
    </div>
  );
};
