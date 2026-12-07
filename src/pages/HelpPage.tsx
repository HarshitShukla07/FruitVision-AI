import React, { useState } from 'react';
import { ChevronDown, Search } from 'lucide-react';
import { DIP_ALGORITHMS, DIP_CATEGORIES } from '../data/dipAlgorithms';

export const HelpPage: React.FC = () => {
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedCategory, setSelectedCategory] = useState<string>('All');
  const [openSection, setOpenSection] = useState<string | null>('grayscale');

  const filteredGuides = DIP_ALGORITHMS.filter((g) => {
    const matchesCat = selectedCategory === 'All' || g.category === selectedCategory;
    const q = searchQuery.toLowerCase().trim();
    const matchesQuery =
      !q ||
      g.name.toLowerCase().includes(q) ||
      g.category.toLowerCase().includes(q) ||
      g.definition.toLowerCase().includes(q) ||
      g.workingPrinciple.toLowerCase().includes(q) ||
      g.fruitApplication.toLowerCase().includes(q);
    return matchesCat && matchesQuery;
  });

  return (
    <div className="space-y-5 max-w-4xl">
      {/* Search & Category Filter */}
      <div className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-3.5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-display font-bold text-slate-900">
              DIP Algorithm Reference
            </h2>
            <p className="text-xs text-slate-600 mt-0.5">
              Concise definitions, working principles, fruit applications, and formulas for all {DIP_ALGORITHMS.length} DIP techniques.
            </p>
          </div>

          <div className="relative w-full sm:w-64">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              aria-label="Search algorithms or formulas"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search algorithms or formulas..."
              className="w-full text-xs rounded-lg pl-9 pr-3 py-2 border border-slate-300 bg-white text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 pt-3 border-t border-slate-100">
          {(['All', ...DIP_CATEGORIES] as const).map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setSelectedCategory(cat)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                selectedCategory === cat
                  ? 'bg-[#166534] text-white font-semibold shadow-2xs'
                  : 'bg-slate-100 text-slate-600 hover:bg-slate-200/70 hover:text-slate-900'
              }`}
            >
              {cat}
            </button>
          ))}
        </div>
      </div>

      {/* Reference Accordion */}
      {filteredGuides.length > 0 ? (
        <div className="space-y-2.5">
          {filteredGuides.map((guide, index) => {
            const isOpen = openSection === guide.id;
            return (
              <div
                key={guide.id}
                className="bg-white rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.03)] overflow-hidden"
              >
                <button
                  type="button"
                  aria-expanded={isOpen}
                  onClick={() => setOpenSection(isOpen ? null : guide.id)}
                  className="w-full flex items-center justify-between p-4 text-left hover:bg-slate-50/80 transition-colors cursor-pointer"
                >
                  <div>
                    <h3 className="text-sm font-display font-bold text-slate-900">
                      <span className="font-mono text-[#166534] mr-1.5 tabular-nums">
                        {String(index + 1).padStart(2, '0')}
                      </span>
                      {guide.name}
                    </h3>
                    <span className="text-xs text-slate-500 mt-0.5 block">{guide.category}</span>
                  </div>

                  <ChevronDown
                    className={`w-4 h-4 text-slate-400 transition-transform duration-150 shrink-0 ${
                      isOpen ? 'rotate-180 text-[#166534]' : ''
                    }`}
                  />
                </button>

                {isOpen && (
                  <div className="px-5 pb-5 pt-4 border-t border-slate-100 space-y-4 text-xs text-slate-700">
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div>
                        <span className="text-[11px] font-semibold text-slate-900 block mb-1">
                          Definition
                        </span>
                        <p className="text-slate-600 leading-relaxed">{guide.definition}</p>
                      </div>
                      <div>
                        <span className="text-[11px] font-semibold text-slate-900 block mb-1">
                          Working Principle
                        </span>
                        <p className="text-slate-600 leading-relaxed">{guide.workingPrinciple}</p>
                      </div>
                      <div>
                        <span className="text-[11px] font-semibold text-slate-900 block mb-1">
                          Purpose
                        </span>
                        <p className="text-slate-600 leading-relaxed">{guide.purpose}</p>
                      </div>
                      <div>
                        <span className="text-[11px] font-semibold text-[#14532d] block mb-1">
                          Application in Fruit Analysis
                        </span>
                        <p className="text-slate-600 leading-relaxed">{guide.fruitApplication}</p>
                      </div>
                    </div>

                    <div className="p-3.5 bg-slate-50 border border-slate-200/90 rounded-lg">
                      <span className="text-[11px] font-semibold text-slate-500 block mb-1">
                        Mathematical Formulation
                      </span>
                      <code className="font-mono text-slate-900 text-[11px]">{guide.formula}</code>
                    </div>

                    <div>
                      <span className="text-[11px] font-semibold text-slate-500 block mb-1">
                        OpenCV Reference Equivalent (Python /backend)
                      </span>
                      <code className="block p-3 bg-slate-50 border border-slate-200/90 text-slate-800 rounded-lg font-mono text-[11px] overflow-x-auto">
                        {guide.openCvEquivalent}
                      </code>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      ) : (
        <div className="bg-white p-10 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] text-center text-xs text-slate-500">
          No matching DIP algorithms found for “{searchQuery}”.
        </div>
      )}
    </div>
  );
};
