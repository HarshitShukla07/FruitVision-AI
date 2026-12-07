import React, { useState, useMemo } from 'react';
import {
  AreaChart,
  Area,
  Line,
  ComposedChart,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer
} from 'recharts';
import { HistogramData } from '../../types/fruitvision';

interface HistogramChartProps {
  data: HistogramData;
  originalData?: HistogramData;
  className?: string;
}

type ChannelView = 'all' | 'red' | 'green' | 'blue' | 'gray';
type CompareMode = 'compare' | 'overlay' | 'processed';

function buildSeries(hist: HistogramData) {
  const len = hist.gray?.length || hist.red?.length || 0;
  if (len === 0) return [];
  const step = len >= 256 ? 1 : 256 / len;
  return Array.from({ length: len }, (_, idx) => ({
    intensity: len >= 256 ? idx : Math.min(255, Math.round(idx * step)),
    Red: hist.red?.[idx] || 0,
    Green: hist.green?.[idx] || 0,
    Blue: hist.blue?.[idx] || 0,
    Gray: hist.gray?.[idx] || 0,
  }));
}

export const HistogramChart: React.FC<HistogramChartProps> = ({
  data,
  originalData,
  className = '',
}) => {
  const [activeChannel, setActiveChannel] = useState<ChannelView>('all');
  const [viewMode, setViewMode] = useState<CompareMode>(originalData ? 'compare' : 'processed');

  const hasComparison = Boolean(originalData && (originalData.gray?.length || 0) > 0);
  const effectiveMode: CompareMode = hasComparison ? viewMode : 'processed';

  const processedSeries = useMemo(() => buildSeries(data), [data]);
  const originalSeries = useMemo(
    () => (originalData ? buildSeries(originalData) : []),
    [originalData]
  );

  const overlaySeries = useMemo(() => {
    if (!hasComparison || originalSeries.length === 0) return [];
    const chKey =
      activeChannel === 'red'
        ? 'Red'
        : activeChannel === 'green'
        ? 'Green'
        : activeChannel === 'blue'
        ? 'Blue'
        : 'Gray';

    const len = Math.min(originalSeries.length, processedSeries.length);
    return Array.from({ length: len }, (_, idx) => ({
      intensity: processedSeries[idx].intensity,
      Original: originalSeries[idx][chKey],
      Processed: processedSeries[idx][chKey],
    }));
  }, [hasComparison, originalSeries, processedSeries, activeChannel]);

  const renderSingleChart = (series: ReturnType<typeof buildSeries>, label?: string) => (
    <div className="space-y-1.5">
      {label && (
        <div className="flex items-center justify-between text-xs font-medium text-slate-600 px-1">
          <span>{label}</span>
          <span className="text-[11px] text-slate-400 font-mono tabular-nums">Intensity 0–255</span>
        </div>
      )}
      <div className="h-44 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={series} margin={{ top: 6, right: 8, left: -22, bottom: 2 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
            <XAxis
              dataKey="intensity"
              type="number"
              domain={[0, 255]}
              ticks={[0, 64, 128, 192, 255]}
              tick={{ fontSize: 10, fill: '#64748b' }}
              stroke="#cbd5e1"
            />
            <YAxis tick={{ fontSize: 10, fill: '#64748b' }} stroke="#cbd5e1" />
            <Tooltip
              labelFormatter={(val) => `Intensity: ${val}`}
              contentStyle={{
                backgroundColor: '#0f172a',
                borderColor: '#1e293b',
                borderRadius: '8px',
                color: '#fff',
                fontSize: '11px',
              }}
            />
            {(activeChannel === 'all' || activeChannel === 'red') && (
              <Area
                type="monotone"
                dataKey="Red"
                stroke="#dc2626"
                strokeWidth={1.35}
                fill="#dc2626"
                fillOpacity={0.16}
                isAnimationActive={false}
              />
            )}
            {(activeChannel === 'all' || activeChannel === 'green') && (
              <Area
                type="monotone"
                dataKey="Green"
                stroke="#166534"
                strokeWidth={1.35}
                fill="#166534"
                fillOpacity={0.16}
                isAnimationActive={false}
              />
            )}
            {(activeChannel === 'all' || activeChannel === 'blue') && (
              <Area
                type="monotone"
                dataKey="Blue"
                stroke="#2563eb"
                strokeWidth={1.35}
                fill="#2563eb"
                fillOpacity={0.16}
                isAnimationActive={false}
              />
            )}
            {activeChannel === 'gray' && (
              <Area
                type="monotone"
                dataKey="Gray"
                stroke="#334155"
                strokeWidth={1.45}
                fill="#475569"
                fillOpacity={0.24}
                isAnimationActive={false}
              />
            )}
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );

  const overlayStroke =
    activeChannel === 'red'
      ? '#dc2626'
      : activeChannel === 'green'
      ? '#166534'
      : activeChannel === 'blue'
      ? '#2563eb'
      : '#166534';

  const overlayLabel =
    activeChannel === 'red'
      ? 'Red Channel'
      : activeChannel === 'green'
      ? 'Green Channel'
      : activeChannel === 'blue'
      ? 'Blue Channel'
      : 'Grayscale Luminance';

  return (
    <div
      className={`p-5 bg-white border border-slate-200/90 rounded-xl shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-3.5 ${className}`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-slate-100 pb-3">
        <h4 className="text-sm font-semibold text-slate-900">
          Intensity Histogram (0–255)
        </h4>

        <div className="flex flex-wrap items-center gap-2">
          {hasComparison && (
            <div className="flex items-center gap-0.5 bg-slate-100 p-0.5 rounded-lg text-[11px] font-medium text-slate-600">
              {([
                { id: 'compare', label: 'Side-by-Side' },
                { id: 'overlay', label: 'Overlay' },
                { id: 'processed', label: 'Processed' },
              ] as const).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setViewMode(m.id)}
                  className={`px-2.5 py-1 rounded-md transition-colors duration-150 whitespace-nowrap cursor-pointer ${
                    effectiveMode === m.id
                      ? 'bg-[#166534] text-white font-semibold'
                      : 'hover:text-slate-900'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          )}

          <div className="flex items-center gap-0.5 bg-slate-100 p-0.5 rounded-lg text-[11px] font-medium text-slate-600">
            {([
              { id: 'all', label: 'RGB' },
              { id: 'red', label: 'R' },
              { id: 'green', label: 'G' },
              { id: 'blue', label: 'B' },
              { id: 'gray', label: 'Gray' },
            ] as const).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveChannel(tab.id)}
                className={`px-2.5 py-1 rounded-md transition-colors duration-150 whitespace-nowrap cursor-pointer ${
                  activeChannel === tab.id
                    ? 'bg-white text-slate-900 font-semibold shadow-2xs'
                    : 'hover:text-slate-900'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {effectiveMode === 'compare' && hasComparison ? (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {renderSingleChart(originalSeries, 'Original Image')}
          {renderSingleChart(processedSeries, 'Processed Output')}
        </div>
      ) : effectiveMode === 'overlay' && hasComparison ? (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs text-slate-600 px-1">
            <span>{overlayLabel}: Original (dashed) vs Processed (shaded)</span>
            <span className="font-mono text-[11px] text-slate-400 tabular-nums">Intensity 0–255</span>
          </div>
          <div className="h-48 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={overlaySeries} margin={{ top: 6, right: 8, left: -22, bottom: 2 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis
                  dataKey="intensity"
                  type="number"
                  domain={[0, 255]}
                  ticks={[0, 64, 128, 192, 255]}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  stroke="#cbd5e1"
                />
                <YAxis tick={{ fontSize: 10, fill: '#64748b' }} stroke="#cbd5e1" />
                <Tooltip
                  labelFormatter={(val) => `Intensity: ${val}`}
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#1e293b',
                    borderRadius: '8px',
                    color: '#fff',
                    fontSize: '11px',
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="Processed"
                  stroke={overlayStroke}
                  strokeWidth={1.5}
                  fill={overlayStroke}
                  fillOpacity={0.2}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="Original"
                  stroke="#64748b"
                  strokeWidth={1.5}
                  strokeDasharray="4 3"
                  dot={false}
                  isAnimationActive={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      ) : (
        renderSingleChart(processedSeries)
      )}
    </div>
  );
};
