import React from 'react';
import { useNavigate } from 'react-router-dom';
import { Sliders, Upload } from 'lucide-react';
import { FRUIT_LIBRARY } from '../services/api';
import { getAlgorithmInfo } from '../data/dipAlgorithms';

export const FruitLibraryPage: React.FC = () => {
  const navigate = useNavigate();

  return (
    <div className="space-y-5">
      <div className="bg-white px-5 py-4 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-display font-bold text-slate-900">
            Curated Laboratory Fruit Samples
          </h2>
          <p className="text-xs text-slate-600 mt-0.5">
            {FRUIT_LIBRARY.length} curated fruit photographs selected to demonstrate specific Digital Image Processing techniques.
          </p>
        </div>
        <span className="text-xs font-mono text-slate-500 tabular-nums">
          {FRUIT_LIBRARY.length} samples
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
        {FRUIT_LIBRARY.map((item) => {
          const defaultOp = item.recommendedOperations[0] || 'canny_edge';
          const opMeta = getAlgorithmInfo(defaultOp);
          return (
            <div
              key={item.id}
              className="flex flex-col bg-white border border-slate-200/90 rounded-xl shadow-[0_1px_2px_rgba(15,23,42,0.04)] overflow-hidden hover:border-slate-300 hover:shadow-[0_2px_8px_rgba(15,23,42,0.06)] transition-all duration-150"
            >
              <div className="aspect-[4/3] w-full overflow-hidden bg-white p-3 border-b border-slate-100 flex items-center justify-center">
                <img
                  src={item.sampleImageUrl}
                  alt={item.commonName}
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-contain"
                />
              </div>

              <div className="flex-1 p-5 flex flex-col justify-between gap-4">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-[#166534]">
                      {item.category}
                    </p>
                    {opMeta && (
                      <span className="text-[11px] font-medium text-slate-500">
                        {opMeta.shortName}
                      </span>
                    )}
                  </div>
                  <h3 className="text-base font-display font-bold text-slate-900">
                    {item.commonName}
                  </h3>
                  <p className="text-xs text-slate-600 leading-relaxed">
                    {item.typicalSkinColor}
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-2.5 pt-3 border-t border-slate-100">
                  <button
                    type="button"
                    onClick={() => navigate(`/analysis?sample=${item.id}`)}
                    className="py-2 px-3 rounded-lg text-xs font-semibold text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 inline-flex items-center justify-center gap-1.5 transition-colors duration-150 whitespace-nowrap cursor-pointer"
                  >
                    <Upload className="w-3.5 h-3.5" />
                    <span>Analyse</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => navigate(`/dip-lab?sample=${item.id}&op=${defaultOp}`)}
                    className="py-2 px-3 rounded-lg text-xs font-semibold text-white bg-[#166534] hover:bg-[#14532d] shadow-2xs inline-flex items-center justify-center gap-1.5 transition-colors duration-150 whitespace-nowrap cursor-pointer"
                  >
                    <Sliders className="w-3.5 h-3.5" />
                    <span>Test in Lab</span>
                  </button>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
