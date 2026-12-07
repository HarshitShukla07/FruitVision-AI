import React, { useState, useEffect } from 'react';
import { FileText, Printer, Apple, AlertTriangle, RefreshCw } from 'lucide-react';
import { getHistory, getRecordDetails } from '../services/api';
import { AnalysisRecordItem } from '../types/fruitvision';
import { getAlgorithmInfo } from '../data/dipAlgorithms';

function formatParamKey(key: string): string {
  return key
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export const ReportsPage: React.FC = () => {
  const [records, setRecords] = useState<AnalysisRecordItem[]>([]);
  const [selectedRecord, setSelectedRecord] = useState<AnalysisRecordItem | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [studentName, setStudentName] = useState<string>('B.Tech Student');
  const [rollNumber, setRollNumber] = useState<string>('DIP-01');
  const [courseName, setCourseName] = useState<string>('Digital Image Processing Lab');

  useEffect(() => {
    loadRecentRecords();
  }, []);

  const loadRecentRecords = async () => {
    try {
      setLoading(true);
      setErrorMsg(null);
      const res = await getHistory({ page: 1, pageSize: 20 });
      setRecords(res.records);
      if (res.records.length > 0) {
        const full = await getRecordDetails(res.records[0].id);
        setSelectedRecord(full);
      } else {
        setSelectedRecord(null);
      }
    } catch (err: any) {
      console.error('Failed to load records for report:', err);
      setErrorMsg(err.message || 'Unable to load saved analyses.');
    } finally {
      setLoading(false);
    }
  };

  const handleSelectRecord = async (id: string) => {
    try {
      setErrorMsg(null);
      const full = await getRecordDetails(id);
      setSelectedRecord(full);
    } catch (err: any) {
      console.error('Failed to load selected record:', err);
      setErrorMsg(err.message || 'Could not load the selected record.');
    }
  };

  const algInfo = selectedRecord ? getAlgorithmInfo(selectedRecord.operation_type) : undefined;
  const paramEntries = selectedRecord?.parameters
    ? Object.entries(selectedRecord.parameters).filter(([, v]) => v !== undefined && v !== null && v !== '')
    : [];

  const buildConclusion = (rec: AnalysisRecordItem): string => {
    const algName = algInfo?.name || rec.operation_type.replace(/_/g, ' ');
    const metrics: string[] = [];
    if (rec.contrast_score != null) metrics.push(`contrast ${rec.contrast_score}`);
    if (rec.mean_luminance != null) metrics.push(`mean luminance ${rec.mean_luminance}`);
    if (rec.segmented_area_ratio != null) metrics.push(`segmented area ${rec.segmented_area_ratio}%`);
    if (rec.edge_pixel_density != null) metrics.push(`edge density ${rec.edge_pixel_density}%`);

    return `${algName} was applied to ${rec.fruit_name} (${rec.image_width} × ${rec.image_height} px) in ${rec.execution_time_ms} ms${
      metrics.length ? `, yielding ${metrics.join(', ')}` : ''
    }.`;
  };

  return (
    <div className="space-y-6">
      {/* Controls Bar (hidden when printing) */}
      <div className="bg-white p-4 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] flex flex-wrap items-end justify-between gap-4 print:hidden">
        <div className="flex flex-wrap items-end gap-3 text-xs">
          <div>
            <label htmlFor="report-record-select" className="block font-medium text-slate-700 mb-1">
              Analysis Record
            </label>
            <select
              id="report-record-select"
              value={selectedRecord?.id || ''}
              onChange={(e) => handleSelectRecord(e.target.value)}
              disabled={records.length === 0}
              className="text-xs font-medium rounded-lg border border-slate-300 px-3 py-2 bg-white text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534] max-w-xs"
            >
              {records.length === 0 ? (
                <option value="">No saved analyses</option>
              ) : (
                records.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.fruit_name} — {getAlgorithmInfo(r.operation_type)?.shortName || r.operation_type.replace(/_/g, ' ')}
                  </option>
                ))
              )}
            </select>
          </div>

          <div>
            <label htmlFor="report-student" className="block font-medium text-slate-700 mb-1">
              Student
            </label>
            <input
              id="report-student"
              type="text"
              value={studentName}
              onChange={(e) => setStudentName(e.target.value)}
              className="rounded-lg border border-slate-300 px-3 py-2 bg-white text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534] w-36"
            />
          </div>

          <div>
            <label htmlFor="report-roll" className="block font-medium text-slate-700 mb-1">
              Roll No.
            </label>
            <input
              id="report-roll"
              type="text"
              value={rollNumber}
              onChange={(e) => setRollNumber(e.target.value)}
              className="rounded-lg border border-slate-300 px-3 py-2 bg-white text-slate-800 font-mono focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534] w-24"
            />
          </div>

          <div>
            <label htmlFor="report-course" className="block font-medium text-slate-700 mb-1">
              Course
            </label>
            <input
              id="report-course"
              type="text"
              value={courseName}
              onChange={(e) => setCourseName(e.target.value)}
              className="rounded-lg border border-slate-300 px-3 py-2 bg-white text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534] w-48"
            />
          </div>
        </div>

        <button
          type="button"
          onClick={() => window.print()}
          disabled={!selectedRecord}
          className="px-4 py-2 bg-[#166534] hover:bg-[#14532d] disabled:bg-slate-300 text-white font-semibold text-xs rounded-lg shadow-2xs transition-colors inline-flex items-center gap-2 whitespace-nowrap cursor-pointer"
        >
          <Printer className="w-4 h-4" />
          <span>Print Report</span>
        </button>
      </div>

      {errorMsg && (
        <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-xl flex items-center justify-between gap-3 text-rose-800 text-xs print:hidden">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 text-rose-600" />
            <span>{errorMsg}</span>
          </div>
          <button
            type="button"
            onClick={loadRecentRecords}
            className="inline-flex items-center gap-1 font-semibold hover:underline cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Retry</span>
          </button>
        </div>
      )}

      {/* Printable Academic Lab Report */}
      {loading ? (
        <div className="bg-white p-12 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] flex flex-col items-center justify-center text-slate-500">
          <span className="w-6 h-6 border-2 border-[#166534] border-t-transparent rounded-full animate-spin mb-2" />
          <p className="text-xs font-medium">Loading records...</p>
        </div>
      ) : selectedRecord ? (
        <article className="bg-white rounded-xl border border-slate-200/90 shadow-[0_1px_3px_rgba(15,23,42,0.05)] p-6 sm:p-10 max-w-4xl mx-auto space-y-6 text-slate-900 print:shadow-none print:border-none print:p-0 print:max-w-none">
          {/* Header */}
          <div className="flex flex-wrap items-start justify-between gap-4 border-b-2 border-[#166534] pb-4">
            <div className="flex items-center gap-3">
              <div className="w-9 h-9 rounded-lg bg-[#166534] text-white flex items-center justify-center shrink-0">
                <Apple className="w-5 h-5" />
              </div>
              <div>
                <h2 className="text-lg font-display font-bold text-slate-900">FruitVision — Lab Report</h2>
                <p className="text-xs text-slate-600">{courseName}</p>
              </div>
            </div>

            <div className="text-right text-xs text-slate-600">
              <div className="font-semibold text-slate-900">
                {studentName} <span className="font-mono text-slate-500">({rollNumber})</span>
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5 tabular-nums">
                {selectedRecord.created_at ? new Date(selectedRecord.created_at).toLocaleString() : '—'}
              </div>
            </div>
          </div>

          {/* 1. Experiment Name & 2. Aim */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <section className="space-y-1">
              <h3 className="font-bold text-[#14532d]">1. Experiment Name</h3>
              <p className="font-semibold text-slate-900">
                {algInfo?.name || selectedRecord.operation_type.replace(/_/g, ' ')} — {selectedRecord.fruit_name}
              </p>
            </section>

            <section className="space-y-1">
              <h3 className="font-bold text-[#14532d]">2. Aim</h3>
              <p className="text-slate-700 leading-relaxed">
                {algInfo?.aim || `Apply ${selectedRecord.operation_type.replace(/_/g, ' ')} to ${selectedRecord.fruit_name}.`}
              </p>
            </section>
          </div>

          {/* 3. Algorithm */}
          <section className="space-y-2 text-xs">
            <h3 className="font-bold text-[#14532d]">3. Algorithm</h3>
            {algInfo?.steps && (
              <ol className="list-decimal pl-5 space-y-1 text-slate-700 leading-relaxed">
                {algInfo.steps.map((step, i) => (
                  <li key={i}>{step}</li>
                ))}
              </ol>
            )}
            {algInfo?.formula && (
              <code className="block p-3 bg-slate-50 border border-slate-200/90 rounded-lg font-mono text-[11px] text-slate-800 overflow-x-auto">
                {algInfo.formula}
              </code>
            )}
          </section>

          {/* 4. Input & Output Images */}
          <section className="space-y-2.5">
            <h3 className="text-xs font-bold text-[#14532d]">4. Input &amp; Output Images</h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="rounded-xl border border-slate-200/90 overflow-hidden bg-white">
                <div className="px-3.5 py-2 bg-slate-50 border-b border-slate-200/80 text-xs font-semibold text-slate-800">
                  Input Image ({selectedRecord.fruit_name})
                </div>
                <div className="aspect-[4/3] w-full flex items-center justify-center bg-white p-2.5">
                  <img
                    src={selectedRecord.original_url}
                    alt="Input Fruit"
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-contain"
                  />
                </div>
              </div>

              <div className="rounded-xl border border-slate-200/90 overflow-hidden bg-white">
                <div className="px-3.5 py-2 bg-[#166534]/[0.04] border-b border-slate-200/80 text-xs font-semibold text-[#14532d]">
                  Output Image ({algInfo?.shortName || selectedRecord.operation_type.replace(/_/g, ' ')})
                </div>
                <div className="aspect-[4/3] w-full flex items-center justify-center bg-white p-2.5">
                  <img
                    src={selectedRecord.processed_url}
                    alt="Processed Output"
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-contain"
                  />
                </div>
              </div>
            </div>
          </section>

          {/* 5. Parameters */}
          <section className="space-y-2 text-xs">
            <h3 className="font-bold text-[#14532d]">5. Parameters</h3>
            {paramEntries.length > 0 ? (
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                {paramEntries.map(([key, val]) => (
                  <div key={key} className="p-2.5 rounded-lg bg-slate-50 border border-slate-200/90">
                    <span className="text-[11px] text-slate-500 block">{formatParamKey(key)}</span>
                    <span className="font-mono font-semibold text-slate-900">{String(val)}</span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-slate-600 bg-slate-50 border border-slate-200/90 rounded-lg p-3">
                Default parameters applied.
              </p>
            )}
          </section>

          {/* 6. Observations */}
          <section className="space-y-2 text-xs">
            <h3 className="font-bold text-[#14532d]">6. Observations</h3>
            <div className="border border-slate-200/90 rounded-lg overflow-hidden">
              <table className="w-full text-left">
                <thead className="bg-slate-50 text-slate-600 font-semibold border-b border-slate-200/90">
                  <tr>
                    <th className="p-2.5">Property</th>
                    <th className="p-2.5">Value</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  <tr>
                    <td className="p-2.5 font-medium text-slate-800">Resolution</td>
                    <td className="p-2.5 font-mono text-slate-900 tabular-nums">
                      {selectedRecord.image_width} × {selectedRecord.image_height} px
                    </td>
                  </tr>
                  <tr>
                    <td className="p-2.5 font-medium text-slate-800">Processing Time</td>
                    <td className="p-2.5 font-mono font-semibold text-[#166534] tabular-nums">
                      {selectedRecord.execution_time_ms} ms
                    </td>
                  </tr>
                  <tr>
                    <td className="p-2.5 font-medium text-slate-800">Contrast</td>
                    <td className="p-2.5 font-mono text-slate-900 tabular-nums">
                      {selectedRecord.contrast_score ?? '—'}
                    </td>
                  </tr>
                  <tr>
                    <td className="p-2.5 font-medium text-slate-800">Mean Luminance</td>
                    <td className="p-2.5 font-mono text-slate-900 tabular-nums">
                      {selectedRecord.mean_luminance ?? '—'} / 255
                    </td>
                  </tr>
                  <tr>
                    <td className="p-2.5 font-medium text-slate-800">Mean RGB</td>
                    <td className="p-2.5 font-mono text-slate-900 tabular-nums">
                      ({selectedRecord.mean_r ?? 0}, {selectedRecord.mean_g ?? 0}, {selectedRecord.mean_b ?? 0})
                    </td>
                  </tr>
                  {selectedRecord.segmented_area_ratio != null && (
                    <tr>
                      <td className="p-2.5 font-medium text-slate-800">Segmented Area</td>
                      <td className="p-2.5 font-mono font-semibold text-[#166534] tabular-nums">
                        {selectedRecord.segmented_area_ratio}%
                      </td>
                    </tr>
                  )}
                  {selectedRecord.edge_pixel_density != null && (
                    <tr>
                      <td className="p-2.5 font-medium text-slate-800">Edge Density</td>
                      <td className="p-2.5 font-mono font-semibold text-[#166534] tabular-nums">
                        {selectedRecord.edge_pixel_density}%
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          {/* 7. Result & Conclusion */}
          <section className="space-y-1.5 pt-3 border-t border-slate-200 text-xs">
            <h3 className="font-bold text-[#14532d]">7. Result &amp; Conclusion</h3>
            <p className="text-slate-700 leading-relaxed">{buildConclusion(selectedRecord)}</p>
          </section>
        </article>
      ) : (
        <div className="bg-white p-12 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] text-center text-slate-500">
          <FileText className="w-10 h-10 mx-auto stroke-1 text-slate-300 mb-2" />
          <p className="text-sm font-medium text-slate-700">No saved analyses yet.</p>
          <p className="text-xs text-slate-500 mt-1">Process a fruit image to generate a lab report.</p>
        </div>
      )}
    </div>
  );
};
