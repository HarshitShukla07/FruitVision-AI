import React, { useState, useEffect } from 'react';
import {
  TrendingUp,
  Clock,
  Apple,
  Layers,
  RefreshCw,
  AlertTriangle
} from 'lucide-react';
import { MetricCard } from '../components/common/MetricCard';
import { getAnalyticsSummary } from '../services/api';
import { AnalyticsSummaryResponse } from '../types/fruitvision';
import { getAlgorithmInfo } from '../data/dipAlgorithms';
import {
  BarChart,
  Bar,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell
} from 'recharts';

export const AnalyticsPage: React.FC = () => {
  const [data, setData] = useState<AnalyticsSummaryResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    loadAnalytics();
  }, []);

  const loadAnalytics = async () => {
    try {
      setLoading(true);
      setErrorMsg(null);
      const res = await getAnalyticsSummary();
      setData(res);
    } catch (err: any) {
      setErrorMsg(err.message || 'Could not load statistics.');
    } finally {
      setLoading(false);
    }
  };

  const COLORS = ['#166534', '#15803d', '#0d9488', '#0284c7', '#475569', '#d97706', '#b91c1c', '#334155'];

  const colorChannelData = data
    ? [
        { channel: 'Red', value: data.color_channel_averages.mean_r, fill: '#dc2626' },
        { channel: 'Green', value: data.color_channel_averages.mean_g, fill: '#166534' },
        { channel: 'Blue', value: data.color_channel_averages.mean_b, fill: '#2563eb' },
        { channel: 'Luminance', value: data.color_channel_averages.mean_luminance, fill: '#475569' }
      ]
    : [];

  const formattedOpBreakdown = (data?.operation_breakdown || []).map((item) => ({
    ...item,
    label: getAlgorithmInfo(item.name)?.shortName || item.name.replace(/_/g, ' ')
  }));

  const fruitDistribution = (data?.fruit_distribution || []).slice(0, 8);
  const dailyTrend = data?.daily_trend || [];

  const mostUsedLabel = data?.most_used_operation
    ? getAlgorithmInfo(data.most_used_operation)?.shortName ||
      data.most_used_operation.replace(/_/g, ' ')
    : 'None';

  return (
    <div className="space-y-5">
      <div className="bg-white px-5 py-4 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-display font-bold text-slate-900">
            Laboratory Processing Statistics
          </h2>
          <p className="text-xs text-slate-600 mt-0.5">
            Aggregated measurements calculated from all saved fruit image analyses.
          </p>
        </div>
        <button
          type="button"
          onClick={loadAnalytics}
          className="px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>Refresh</span>
        </button>
      </div>

      {errorMsg && (
        <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-xl flex items-center gap-2.5 text-rose-800 text-xs">
          <AlertTriangle className="w-4 h-4 shrink-0 text-rose-600" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Calculated Summary Metrics */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          title="Saved Analyses"
          value={data?.total_analyses ?? (loading ? '—' : 0)}
          icon={Layers}
        />

        <MetricCard
          title="Avg Processing Time"
          value={loading ? '—' : `${data?.avg_execution_time_ms ?? 0} ms`}
          icon={Clock}
        />

        <MetricCard
          title="Most Used Algorithm"
          value={mostUsedLabel}
          icon={TrendingUp}
        />

        <MetricCard
          title="Fruits Analysed"
          value={data?.unique_fruits_processed ?? 0}
          icon={Apple}
        />
      </div>

      {/* 2x2 Calculated Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
          <h3 className="text-sm font-display font-bold text-slate-900 border-b border-slate-100 pb-3">
            Algorithm Usage
          </h3>
          <div className="h-60 w-full">
            {formattedOpBreakdown.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={formattedOpBreakdown} margin={{ top: 10, right: 12, left: -12, bottom: 28 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                  <XAxis
                    dataKey="label"
                    tick={{ fontSize: 10, fill: '#64748b' }}
                    angle={-25}
                    textAnchor="end"
                  />
                  <YAxis tick={{ fontSize: 10, fill: '#64748b' }} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      border: 'none',
                      borderRadius: '8px',
                      color: '#fff',
                      fontSize: '11px'
                    }}
                  />
                  <Bar dataKey="count" name="Runs" radius={[4, 4, 0, 0]}>
                    {formattedOpBreakdown.map((_, i) => (
                      <Cell key={`cell-${i}`} fill={COLORS[i % COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400">
                No saved analyses yet.
              </div>
            )}
          </div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
          <h3 className="text-sm font-display font-bold text-slate-900 border-b border-slate-100 pb-3">
            Mean Colour Intensities
          </h3>
          <div className="h-60 w-full">
            {data && data.total_analyses > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={colorChannelData} margin={{ top: 10, right: 16, left: -12, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                  <XAxis dataKey="channel" tick={{ fontSize: 11, fill: '#475569' }} />
                  <YAxis domain={[0, 255]} tick={{ fontSize: 10, fill: '#64748b' }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      border: 'none',
                      borderRadius: '8px',
                      color: '#fff',
                      fontSize: '11px'
                    }}
                  />
                  <Bar dataKey="value" name="Mean" radius={[4, 4, 0, 0]}>
                    {colorChannelData.map((entry, idx) => (
                      <Cell key={`cell-${idx}`} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400">
                No colour measurements yet.
              </div>
            )}
          </div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
          <h3 className="text-sm font-display font-bold text-slate-900 border-b border-slate-100 pb-3">
            Fruit Distribution
          </h3>
          <div className="h-60 w-full">
            {fruitDistribution.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={fruitDistribution} margin={{ top: 10, right: 12, left: -12, bottom: 28 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                  <XAxis
                    dataKey="name"
                    tick={{ fontSize: 10, fill: '#64748b' }}
                    angle={-25}
                    textAnchor="end"
                  />
                  <YAxis tick={{ fontSize: 10, fill: '#64748b' }} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      border: 'none',
                      borderRadius: '8px',
                      color: '#fff',
                      fontSize: '11px'
                    }}
                  />
                  <Bar dataKey="count" name="Analyses" radius={[4, 4, 0, 0]}>
                    {fruitDistribution.map((_, i) => (
                      <Cell key={`fruit-${i}`} fill={COLORS[i % COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400">
                No fruit records yet.
              </div>
            )}
          </div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
          <h3 className="text-sm font-display font-bold text-slate-900 border-b border-slate-100 pb-3">
            Processing Time Trend (ms)
          </h3>
          <div className="h-60 w-full">
            {dailyTrend.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={dailyTrend} margin={{ top: 10, right: 16, left: -12, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                  <XAxis dataKey="date" tick={{ fontSize: 10, fill: '#64748b' }} />
                  <YAxis tick={{ fontSize: 10, fill: '#64748b' }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      border: 'none',
                      borderRadius: '8px',
                      color: '#fff',
                      fontSize: '11px'
                    }}
                  />
                  <Area
                    type="monotone"
                    dataKey="avg_ms"
                    name="Avg Time (ms)"
                    stroke="#166534"
                    fill="#166534"
                    fillOpacity={0.14}
                    strokeWidth={2}
                  />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-slate-400">
                No timing trend data yet.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
