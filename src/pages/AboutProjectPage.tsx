import React from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import { DIP_ALGORITHMS, DIP_CATEGORIES } from '../data/dipAlgorithms';

const WORKFLOW_STAGES = [
  { step: '1', title: 'Input Image', detail: 'Upload or select fruit photo' },
  { step: '2', title: 'Preprocessing', detail: 'Decode & normalize pixels' },
  { step: '3', title: 'DIP Algorithm', detail: 'Apply selected operation' },
  { step: '4', title: 'Feature Analysis', detail: 'Compute colour, contrast & histogram' },
  { step: '5', title: 'Output Image', detail: 'Compare, download & print report' }
];

const TECH_STACK = [
  { component: 'Frontend', stack: 'React, TypeScript, Tailwind CSS, Recharts', role: 'Interactive workbench, image comparison, histograms, and lab reports.' },
  { component: 'Web Server', stack: 'Node.js, Express, Multer', role: 'Handles image uploads, API routes, and saved analysis records.' },
  { component: 'Image Processing', stack: 'Sharp (libvips) & Pixel Buffers', role: 'Executes colour, filtering, enhancement, edge, segmentation, and morphological algorithms.' },
  { component: 'Storage', stack: 'Local Uploads & JSON Store', role: 'Persists uploaded images, processed outputs, and measurements.' },
  { component: 'Python Reference', stack: 'FastAPI, OpenCV, NumPy, SQLite (/backend)', role: 'Standalone Python/OpenCV mirror implementation for local lab environments.' }
];

export const AboutProjectPage: React.FC = () => {
  return (
    <div className="space-y-6">
      {/* Header Summary */}
      <section className="bg-white p-6 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-2">
        <p className="text-[11px] font-semibold uppercase tracking-wider text-[#166534]">
          B.Tech Digital Image Processing Project
        </p>
        <h2 className="text-xl sm:text-2xl font-display font-bold text-slate-900 tracking-tight">
          FruitVision — Fruit Analysis Using Digital Image Processing
        </h2>
        <p className="text-xs sm:text-sm text-slate-600 max-w-2xl leading-relaxed">
          An academic web laboratory for applying and evaluating Digital Image Processing techniques on fruit images.
        </p>
      </section>

      {/* Introduction, Problem Statement & Objectives */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4 text-xs">
          <div className="space-y-1.5">
            <h3 className="text-sm font-display font-bold text-slate-900">Introduction</h3>
            <p className="text-slate-600 leading-relaxed">
              FruitVision demonstrates core image processing operations on fruit photographs, including colour spaces, filtering, contrast enhancement, edge detection, and segmentation.
            </p>
          </div>
          <div className="space-y-1.5 pt-3.5 border-t border-slate-100">
            <h3 className="text-sm font-display font-bold text-slate-900">Problem Statement</h3>
            <p className="text-slate-600 leading-relaxed">
              Static lab scripts make it difficult to tune DIP parameters interactively and compare input and output images side by side. FruitVision provides an interactive workbench with printable lab records.
            </p>
          </div>
        </section>

        <section className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-3 text-xs">
          <h3 className="text-sm font-display font-bold text-slate-900 border-b border-slate-100 pb-2.5">
            Objectives
          </h3>
          <ul className="space-y-2 text-slate-600 list-disc pl-4 leading-relaxed">
            <li>Implement {DIP_ALGORITHMS.length} core DIP algorithms across {DIP_CATEGORIES.length} standard categories.</li>
            <li>Allow live parameter tuning with side-by-side and slider comparison.</li>
            <li>Measure resolution, dominant colour, contrast, histograms, and processing time.</li>
            <li>Save completed experiments and generate printable academic lab reports.</li>
          </ul>
        </section>
      </div>

      {/* Processing Workflow */}
      <section className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
        <h3 className="text-sm font-display font-bold text-slate-900 border-b border-slate-100 pb-3">
          Processing Workflow
        </h3>
        <div className="flex flex-col lg:flex-row items-stretch lg:items-center gap-2.5">
          {WORKFLOW_STAGES.map((stage, idx) => (
            <React.Fragment key={stage.step}>
              <div className="flex-1 p-3.5 rounded-lg bg-slate-50 border border-slate-200/90">
                <span className="font-mono text-[11px] font-bold text-[#166534] tabular-nums">
                  0{stage.step}
                </span>
                <h4 className="text-xs font-bold text-slate-900 mt-0.5">{stage.title}</h4>
                <p className="text-[11px] text-slate-600 mt-1 leading-relaxed">{stage.detail}</p>
              </div>
              {idx < WORKFLOW_STAGES.length - 1 && (
                <div className="flex items-center justify-center text-[#166534] shrink-0">
                  <ArrowRight className="w-4 h-4 rotate-90 lg:rotate-0" />
                </div>
              )}
            </React.Fragment>
          ))}
        </div>
      </section>

      {/* DIP Concepts Used */}
      <section className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
        <h3 className="text-sm font-display font-bold text-slate-900 border-b border-slate-100 pb-3">
          DIP Concepts Used
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3.5 text-xs">
          {DIP_CATEGORIES.map((category) => {
            const items = DIP_ALGORITHMS.filter((a) => a.category === category);
            return (
              <div key={category} className="p-4 rounded-lg bg-slate-50 border border-slate-200/90 space-y-2">
                <h4 className="font-bold text-[#14532d]">{category}</h4>
                <ul className="space-y-1 text-slate-600">
                  {items.map((alg) => (
                    <li key={alg.id} className="font-medium text-slate-800">
                      • {alg.name}
                    </li>
                  ))}
                </ul>
              </div>
            );
          })}
        </div>
      </section>

      {/* Architecture & Technology Stack */}
      <section className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <h3 className="text-sm font-display font-bold text-slate-900">Architecture & Technology Stack</h3>
          <span className="text-xs text-slate-500">Client · Processing API · Local Storage</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2.5 pr-4 font-semibold">Layer</th>
                <th className="py-2.5 pr-4 font-semibold">Technology</th>
                <th className="py-2.5 font-semibold">Role</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {TECH_STACK.map((row) => (
                <tr key={row.component} className="align-top">
                  <td className="py-2.5 pr-4 font-semibold text-slate-900 whitespace-nowrap">{row.component}</td>
                  <td className="py-2.5 pr-4 font-mono text-[11px] text-[#14532d] whitespace-nowrap">{row.stack}</td>
                  <td className="py-2.5 text-slate-600 leading-relaxed">{row.role}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Applications, Limitations & Future Scope */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 text-xs">
        <section className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-2.5">
          <h3 className="text-sm font-display font-bold text-slate-900 border-b border-slate-100 pb-2.5">
            Applications
          </h3>
          <ul className="space-y-1.5 text-slate-600 list-disc pl-4 leading-relaxed">
            <li>B.Tech DIP lab experiments and viva demonstrations.</li>
            <li>Preprocessing for agricultural vision pipelines.</li>
            <li>Fruit colour, contrast, and contour inspection.</li>
          </ul>
        </section>

        <section className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-2.5">
          <h3 className="text-sm font-display font-bold text-slate-900 border-b border-slate-100 pb-2.5">
            Limitations
          </h3>
          <ul className="space-y-1.5 text-slate-600 list-disc pl-4 leading-relaxed">
            <li>Extracts visual properties only; does not predict ripeness or disease.</li>
            <li>Global thresholding is sensitive to cluttered backgrounds and shadows.</li>
            <li>Physical fruit dimensions require a calibrated scale marker.</li>
          </ul>
        </section>

        <section className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-2.5">
          <h3 className="text-sm font-display font-bold text-slate-900 border-b border-slate-100 pb-2.5">
            Future Scope
          </h3>
          <ul className="space-y-1.5 text-slate-600 list-disc pl-4 leading-relaxed">
            <li>Trained CNN models for automated fruit classification.</li>
            <li>Reference-marker calibration for size estimation in mm.</li>
            <li>Watershed separation for overlapping fruit clusters.</li>
          </ul>
          <div className="pt-2 flex flex-wrap items-center gap-4">
            <Link
              to="/model-info"
              className="inline-flex items-center gap-1 font-semibold text-[#166534] hover:text-[#14532d] transition-colors"
            >
              <span>Model Info</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
            <Link
              to="/help"
              className="inline-flex items-center gap-1 font-semibold text-[#166534] hover:text-[#14532d] transition-colors"
            >
              <span>DIP Documentation</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>
        </section>
      </div>
    </div>
  );
};
