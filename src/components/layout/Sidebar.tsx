import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  Upload,
  Sliders,
  Apple,
  History,
  BarChart3,
  FileText,
  Info,
  Cpu,
  BookOpen,
  Settings,
  X
} from 'lucide-react';

interface SidebarProps {
  isOpen: boolean;
  onCloseMobile?: () => void;
  backendHealthy?: boolean;
  modelTrained?: boolean;
}

export const Sidebar: React.FC<SidebarProps> = ({
  isOpen,
  onCloseMobile,
}) => {
  const labNavItems = [
    { to: '/', label: 'Dashboard', icon: LayoutDashboard },
    { to: '/analysis', label: 'Upload & Analyse', icon: Upload },
    { to: '/dip-lab', label: 'DIP Laboratory', icon: Sliders },
    { to: '/library', label: 'Fruit Samples', icon: Apple },
  ];

  const recordsNavItems = [
    { to: '/history', label: 'Saved Analyses', icon: History },
    { to: '/analytics', label: 'Statistics', icon: BarChart3 },
    { to: '/reports', label: 'Lab Reports', icon: FileText },
  ];

  const projectNavItems = [
    { to: '/model-info', label: 'Model Info', icon: Cpu },
    { to: '/about', label: 'About Project', icon: Info },
    { to: '/help', label: 'DIP Documentation', icon: BookOpen },
    { to: '/settings', label: 'Settings', icon: Settings },
  ];

  const renderNavItem = (item: { to: string; label: string; icon: React.ComponentType<{ className?: string }> }) => {
    const Icon = item.icon;
    return (
      <NavLink
        key={item.to}
        to={item.to}
        end={item.to === '/'}
        onClick={onCloseMobile}
        className={({ isActive }) =>
          `group flex items-center gap-2.5 px-3 py-2 rounded-lg text-[13px] transition-colors duration-150 whitespace-nowrap ${
            isActive
              ? 'bg-[#166534]/10 text-[#14532d] font-semibold'
              : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100/80 font-medium'
          }`
        }
      >
        {({ isActive }) => (
          <>
            <Icon
              className={`w-4 h-4 shrink-0 transition-colors ${
                isActive ? 'text-[#166534]' : 'text-slate-400 group-hover:text-slate-600'
              }`}
            />
            <span className="truncate">{item.label}</span>
          </>
        )}
      </NavLink>
    );
  };

  return (
    <>
      {isOpen && (
        <div
          className="fixed inset-0 z-40 bg-slate-900/30 backdrop-blur-[1px] lg:hidden"
          onClick={onCloseMobile}
        />
      )}

      <aside
        aria-label="Primary navigation"
        className={`fixed top-0 bottom-0 left-0 z-50 flex flex-col w-60 bg-white border-r border-slate-200/90 transition-transform duration-200 ease-out lg:translate-x-0 print:hidden ${
          isOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        {/* Brand Header */}
        <div className="flex items-center justify-between px-4 h-16 border-b border-slate-200/80 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="flex items-center justify-center w-8 h-8 rounded-lg bg-[#166534] text-white shrink-0 shadow-xs">
              <Apple className="w-4 h-4 stroke-[2]" />
            </div>
            <div className="min-w-0">
              <span className="font-display font-bold text-[15px] tracking-tight text-slate-900 block leading-tight">
                FruitVision
              </span>
              <span className="text-[11px] text-slate-500 block leading-tight truncate mt-0.5">
                Digital Image Processing
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 lg:hidden cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Navigation Sections */}
        <div className="flex-1 overflow-y-auto px-3 py-4 space-y-5">
          <div>
            <div className="px-3 mb-1.5 text-[11px] font-semibold text-slate-400">
              Laboratory
            </div>
            <nav className="space-y-0.5">{labNavItems.map(renderNavItem)}</nav>
          </div>

          <div>
            <div className="px-3 mb-1.5 text-[11px] font-semibold text-slate-400">
              Records
            </div>
            <nav className="space-y-0.5">{recordsNavItems.map(renderNavItem)}</nav>
          </div>

          <div>
            <div className="px-3 mb-1.5 text-[11px] font-semibold text-slate-400">
              Project
            </div>
            <nav className="space-y-0.5">{projectNavItems.map(renderNavItem)}</nav>
          </div>
        </div>

        {/* Quiet Academic Footer */}
        <div className="px-4 py-3 border-t border-slate-100 text-[11px] text-slate-400 shrink-0">
          B.Tech DIP Practical Lab
        </div>
      </aside>
    </>
  );
};
