import React from 'react';
import { Menu, Upload } from 'lucide-react';
import { useNavigate, useLocation } from 'react-router-dom';

interface NavbarProps {
  onToggleMobileSidebar: () => void;
  backendHealthy?: boolean;
}

const PAGE_META: Record<string, { title: string; section: string }> = {
  '/': { title: 'Dashboard', section: 'Laboratory' },
  '/analysis': { title: 'Upload & Analyse', section: 'Laboratory' },
  '/dip-lab': { title: 'DIP Laboratory', section: 'Laboratory' },
  '/library': { title: 'Fruit Samples', section: 'Laboratory' },
  '/history': { title: 'Saved Analyses', section: 'Records' },
  '/analytics': { title: 'Statistics', section: 'Records' },
  '/reports': { title: 'Lab Reports', section: 'Records' },
  '/model-info': { title: 'Model Info', section: 'Project' },
  '/about': { title: 'About Project', section: 'Project' },
  '/help': { title: 'DIP Documentation', section: 'Project' },
  '/settings': { title: 'Settings', section: 'Project' },
};

export const Navbar: React.FC<NavbarProps> = ({ onToggleMobileSidebar }) => {
  const navigate = useNavigate();
  const location = useLocation();

  const meta = PAGE_META[location.pathname] || { title: 'FruitVision', section: 'Laboratory' };

  return (
    <header className="sticky top-0 z-30 flex items-center justify-between gap-4 h-16 px-4 sm:px-7 lg:px-8 bg-white/95 backdrop-blur-xs border-b border-slate-200/90 print:hidden">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onToggleMobileSidebar}
          aria-label="Open navigation menu"
          className="p-2 -ml-2 rounded-lg text-slate-600 hover:text-slate-900 hover:bg-slate-100 lg:hidden shrink-0 cursor-pointer"
        >
          <Menu className="w-5 h-5" />
        </button>

        <div className="flex items-center gap-2 min-w-0">
          <span className="hidden sm:inline text-xs font-medium text-slate-400 whitespace-nowrap">
            {meta.section}
          </span>
          <span className="hidden sm:inline text-slate-300 text-xs" aria-hidden="true">
            /
          </span>
          <h1 className="text-base font-display font-bold text-slate-900 tracking-tight truncate">
            {meta.title}
          </h1>
        </div>
      </div>

      <div className="flex items-center gap-3 shrink-0">
        {location.pathname !== '/analysis' && (
          <button
            type="button"
            onClick={() => navigate('/analysis')}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-[#166534] hover:bg-[#14532d] rounded-lg shadow-xs transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Upload Image</span>
          </button>
        )}
      </div>
    </header>
  );
};
