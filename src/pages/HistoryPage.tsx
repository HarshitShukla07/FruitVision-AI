import React, { useState, useEffect } from 'react';
import {
  History as HistoryIcon,
  Search,
  Trash2,
  Eye,
  Download,
  FileSpreadsheet,
  X,
  ChevronLeft,
  ChevronRight
} from 'lucide-react';
import { getHistory, deleteRecord, clearAllHistory, getRecordDetails } from '../services/api';
import { AnalysisRecordItem } from '../types/fruitvision';
import { HistogramChart } from '../components/common/HistogramChart';
import { ImageComparator } from '../components/common/ImageComparator';

const OPERATIONS = [
  'all',
  'segmentation',
  'canny_edge',
  'sobel_edge',
  'rgb_to_hsv',
  'histogram_equalization',
  'contrast_enhancement',
  'thresholding',
  'rgb_channels',
  'gaussian_blur',
  'median_filter',
  'grayscale'
];

const FRUITS = ['all', 'Apple', 'Orange', 'Mango', 'Pear', 'Banana', 'Pomegranate'];

export const HistoryPage: React.FC = () => {
  const [records, setRecords] = useState<AnalysisRecordItem[]>([]);
  const [totalCount, setTotalCount] = useState<number>(0);
  const [page, setPage] = useState<number>(1);
  const [pageSize] = useState<number>(10);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedOperation, setSelectedOperation] = useState<string>('all');
  const [selectedFruit, setSelectedFruit] = useState<string>('all');
  const [loading, setLoading] = useState<boolean>(true);
  const [confirmClearAll, setConfirmClearAll] = useState<boolean>(false);

  // Modal Detail State
  const [selectedDetail, setSelectedDetail] = useState<any | null>(null);
  const [loadingDetail, setLoadingDetail] = useState<boolean>(false);

  useEffect(() => {
    loadRecords();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page, selectedOperation, selectedFruit]);

  const loadRecords = async (query = searchQuery) => {
    try {
      setLoading(true);
      const res = await getHistory({
        q: query || undefined,
        operation: selectedOperation,
        fruit: selectedFruit,
        page,
        pageSize
      });
      setRecords(res.records);
      setTotalCount(res.total_count);
    } catch (err) {
      console.error('Failed to load saved analyses:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setPage(1);
    loadRecords();
  };

  const handleDelete = async (id: string) => {
    try {
      await deleteRecord(id);
      loadRecords();
      if (selectedDetail?.id === id) setSelectedDetail(null);
    } catch (err) {
      console.error('Failed to delete record:', err);
    }
  };

  const handleClearAll = async () => {
    try {
      await clearAllHistory();
      setConfirmClearAll(false);
      loadRecords();
      setSelectedDetail(null);
    } catch (err) {
      console.error('Failed to clear saved analyses:', err);
    }
  };

  const handleOpenDetail = async (id: string) => {
    try {
      setLoadingDetail(true);
      const data = await getRecordDetails(id);
      setSelectedDetail(data);
    } catch (err) {
      console.error('Failed to load record details:', err);
    } finally {
      setLoadingDetail(false);
    }
  };

  const handleExportCSV = () => {
    if (records.length === 0) return;
    const headers = [
      'ID',
      'Filename',
      'Fruit',
      'Operation',
      'Width',
      'Height',
      'Processing_Time_ms',
      'Contrast',
      'Mean_R',
      'Mean_G',
      'Mean_B',
      'Timestamp'
    ];
    const rows = records.map((r) => [
      r.id,
      r.original_filename,
      r.fruit_name || '',
      r.operation_type,
      r.image_width,
      r.image_height,
      r.execution_time_ms,
      r.contrast_score ?? '',
      r.mean_r ?? '',
      r.mean_g ?? '',
      r.mean_b ?? '',
      r.created_at
    ]);

    const csvContent =
      'data:text/csv;charset=utf-8,' +
      [headers.join(','), ...rows.map((e) => e.join(','))].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `fruitvision_analyses_${new Date().toISOString().slice(0, 10)}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const totalPages = Math.ceil(totalCount / pageSize) || 1;

  return (
    <div className="space-y-5">
      {/* Filter, Search, and Actions Bar */}
      <div className="bg-white p-4 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <form onSubmit={handleSearchSubmit} className="flex flex-wrap items-center gap-2.5 flex-1">
            <div className="relative flex-1 min-w-[200px] max-w-sm">
              <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                aria-label="Search saved analyses"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search fruit, filename, or algorithm..."
                className="w-full text-xs rounded-lg pl-9 pr-3 py-2 border border-slate-300 bg-white text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
              />
            </div>

            <select
              aria-label="Filter by operation"
              value={selectedOperation}
              onChange={(e) => {
                setSelectedOperation(e.target.value);
                setPage(1);
              }}
              className="text-xs font-medium rounded-lg border border-slate-300 px-3 py-2 bg-white text-slate-700 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
            >
              {OPERATIONS.map((op) => (
                <option key={op} value={op}>
                  {op === 'all' ? 'All Operations' : op.replace(/_/g, ' ')}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by fruit"
              value={selectedFruit}
              onChange={(e) => {
                setSelectedFruit(e.target.value);
                setPage(1);
              }}
              className="text-xs font-medium rounded-lg border border-slate-300 px-3 py-2 bg-white text-slate-700 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
            >
              {FRUITS.map((fr) => (
                <option key={fr} value={fr}>
                  {fr === 'all' ? 'All Fruits' : fr}
                </option>
              ))}
            </select>

            <button
              type="submit"
              className="px-3.5 py-2 text-xs font-semibold text-white bg-[#166534] hover:bg-[#14532d] rounded-lg shadow-2xs transition-colors whitespace-nowrap cursor-pointer"
            >
              Filter
            </button>
          </form>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={handleExportCSV}
              disabled={records.length === 0}
              className="px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-50 rounded-lg transition-colors inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
            >
              <FileSpreadsheet className="w-3.5 h-3.5 text-[#166534]" />
              <span>Export CSV</span>
            </button>

            {confirmClearAll ? (
              <div className="inline-flex items-center gap-1.5 bg-rose-50 border border-rose-200 px-2.5 py-1.5 rounded-lg text-xs">
                <span className="text-rose-800 font-medium">Clear all?</span>
                <button
                  type="button"
                  onClick={handleClearAll}
                  className="px-2 py-0.5 rounded bg-rose-600 text-white font-semibold hover:bg-rose-700 cursor-pointer"
                >
                  Confirm
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmClearAll(false)}
                  className="px-2 py-0.5 rounded bg-white text-slate-700 border border-slate-200 hover:bg-slate-50 cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmClearAll(true)}
                disabled={totalCount === 0}
                className="px-3 py-2 text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 disabled:opacity-50 rounded-lg border border-rose-200 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Clear All</span>
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Saved Analyses Table */}
      <div className="bg-white rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 border-b border-slate-200/90 text-slate-600 font-semibold">
              <tr>
                <th className="px-4 py-3">Fruit Sample</th>
                <th className="px-4 py-3">Operation</th>
                <th className="px-4 py-3">Resolution</th>
                <th className="px-4 py-3">Processing Time</th>
                <th className="px-4 py-3">Contrast</th>
                <th className="px-4 py-3">Date & Time</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-slate-700">
              {loading ? (
                <tr>
                  <td colSpan={7} className="px-4 py-12 text-center text-slate-500">
                    <span className="w-5 h-5 border-2 border-[#166534] border-t-transparent rounded-full animate-spin inline-block mb-2" />
                    <p>Loading saved analyses...</p>
                  </td>
                </tr>
              ) : records.length > 0 ? (
                records.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50/80 transition-colors">
                    <td className="px-4 py-3">
                      <div className="min-w-0">
                        <span className="font-semibold text-slate-900 block truncate">
                          {r.fruit_name || 'Fruit Sample'}
                        </span>
                        <span className="text-[11px] text-slate-400 truncate max-w-[180px] block font-mono">
                          {r.original_filename}
                        </span>
                      </div>
                    </td>

                    <td className="px-4 py-3 capitalize font-medium text-slate-800">
                      {r.operation_type.replace(/_/g, ' ')}
                    </td>

                    <td className="px-4 py-3 font-mono text-slate-600 tabular-nums">
                      {r.image_width} × {r.image_height}
                    </td>

                    <td className="px-4 py-3 font-mono font-semibold text-[#166534] tabular-nums">
                      {r.execution_time_ms} ms
                    </td>

                    <td className="px-4 py-3 font-mono text-slate-600 tabular-nums">
                      {r.contrast_score ?? '—'}
                    </td>

                    <td className="px-4 py-3 text-slate-500 tabular-nums">
                      {r.created_at
                        ? new Date(r.created_at).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' })
                        : '—'}
                    </td>

                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => handleOpenDetail(r.id)}
                          disabled={loadingDetail}
                          className="p-1.5 rounded-lg text-slate-600 hover:text-[#166534] hover:bg-slate-100 transition-colors cursor-pointer"
                          title="Inspect Analysis"
                          aria-label={`Inspect ${r.fruit_name || 'analysis'}`}
                        >
                          <Eye className="w-4 h-4" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDelete(r.id)}
                          className="p-1.5 rounded-lg text-slate-400 hover:text-rose-600 hover:bg-rose-50 transition-colors cursor-pointer"
                          title="Delete Analysis"
                          aria-label={`Delete ${r.fruit_name || 'analysis'}`}
                        >
                          <Trash2 className="w-4 h-4" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={7} className="px-4 py-14 text-center text-slate-500">
                    <HistoryIcon className="w-7 h-7 mx-auto mb-2 text-slate-300" />
                    <p className="font-medium text-slate-700">No saved analyses match your filter.</p>
                    <p className="text-[11px] text-slate-400 mt-1">
                      Process a fruit image in the Dashboard, Upload & Analyse, or DIP Laboratory to save a record.
                    </p>
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination Footer */}
        <div className="flex items-center justify-between px-4 py-3 bg-slate-50 border-t border-slate-200/90 text-xs text-slate-600">
          <span className="tabular-nums">
            Showing {records.length} of {totalCount} saved analyses (Page {page} of {totalPages})
          </span>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page <= 1}
              className="p-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-100 disabled:opacity-40 transition-colors cursor-pointer"
              aria-label="Previous page"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
            <span className="font-mono font-semibold px-2 text-slate-800 tabular-nums">{page}</span>
            <button
              type="button"
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              disabled={page >= totalPages}
              className="p-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-100 disabled:opacity-40 transition-colors cursor-pointer"
              aria-label="Next page"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>

      {/* Analysis Detail Modal */}
      {selectedDetail && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/45 backdrop-blur-[1px]">
          <div className="relative w-full max-w-4xl bg-white rounded-xl shadow-xl border border-slate-200 overflow-hidden max-h-[90vh] flex flex-col">
            <div className="flex items-center justify-between px-5 py-3.5 border-b border-slate-200 bg-slate-50">
              <div>
                <h3 className="text-sm font-display font-bold text-slate-900 capitalize">
                  {selectedDetail.fruit_name} · {selectedDetail.operation_type.replace(/_/g, ' ')}
                </h3>
                <p className="text-[11px] text-slate-500 font-mono">{selectedDetail.original_filename}</p>
              </div>
              <button
                type="button"
                onClick={() => setSelectedDetail(null)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-200/70 transition-colors cursor-pointer"
                aria-label="Close modal"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="p-5 overflow-y-auto space-y-5 text-xs">
              <ImageComparator
                originalUrl={selectedDetail.original_url}
                processedUrl={selectedDetail.processed_url}
                downloadUrl={selectedDetail.download_url}
                originalLabel={selectedDetail.fruit_name || 'Original Image'}
                processedLabel={selectedDetail.operation_type.replace(/_/g, ' ')}
                operationName={selectedDetail.operation_type}
              />

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="p-3 bg-slate-50 rounded-lg border border-slate-200/90">
                  <span className="text-[11px] text-slate-500 block">Processing Time</span>
                  <span className="text-sm font-mono font-bold text-[#166534] tabular-nums mt-0.5 block">
                    {selectedDetail.execution_time_ms} ms
                  </span>
                </div>
                <div className="p-3 bg-slate-50 rounded-lg border border-slate-200/90">
                  <span className="text-[11px] text-slate-500 block">Resolution</span>
                  <span className="text-sm font-mono font-bold text-slate-900 tabular-nums mt-0.5 block">
                    {selectedDetail.image_width} × {selectedDetail.image_height}
                  </span>
                </div>
                <div className="p-3 bg-slate-50 rounded-lg border border-slate-200/90">
                  <span className="text-[11px] text-slate-500 block">Michelson Contrast</span>
                  <span className="text-sm font-mono font-bold text-slate-900 tabular-nums mt-0.5 block">
                    {selectedDetail.contrast_score ?? '—'}
                  </span>
                </div>
                <div className="p-3 bg-slate-50 rounded-lg border border-slate-200/90">
                  <span className="text-[11px] text-slate-500 block">File Size</span>
                  <span className="text-sm font-mono font-bold text-slate-900 tabular-nums mt-0.5 block">
                    {selectedDetail.file_size_kb} KB
                  </span>
                </div>
              </div>

              <div>
                <span className="font-semibold text-slate-700 block mb-1.5">Applied Parameters</span>
                <pre className="p-3 bg-slate-50 text-slate-800 border border-slate-200/90 font-mono text-[11px] rounded-lg overflow-x-auto">
                  {JSON.stringify(selectedDetail.parameters, null, 2)}
                </pre>
              </div>

              {selectedDetail.histogram_data && (
                <HistogramChart
                  data={selectedDetail.histogram_data}
                  originalData={selectedDetail.original_histogram}
                />
              )}
            </div>

            <div className="px-5 py-3 border-t border-slate-200 bg-slate-50 flex items-center justify-between text-xs">
              <span className="text-slate-400 font-mono text-[11px]">Record ID: {selectedDetail.id}</span>
              <a
                href={selectedDetail.download_url}
                download
                className="px-4 py-2 bg-[#166534] hover:bg-[#14532d] text-white font-semibold rounded-lg shadow-2xs transition-colors inline-flex items-center gap-1.5"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Download Processed Image</span>
              </a>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
