import React from 'react';
import { LucideIcon } from 'lucide-react';

interface MetricCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  icon: LucideIcon;
  onClick?: () => void;
}

export const MetricCard: React.FC<MetricCardProps> = ({
  title,
  value,
  subtitle,
  icon: Icon,
  onClick
}) => {
  const baseClass =
    'w-full text-left p-4 bg-white border border-slate-200/90 rounded-xl shadow-[0_1px_2px_rgba(15,23,42,0.03)] transition-colors duration-150';

  const content = (
    <>
      <div className="flex items-center justify-between gap-3 mb-2.5">
        <span className="text-xs font-medium text-slate-500 truncate">{title}</span>
        <div className="w-8 h-8 rounded-lg bg-[#166534]/8 text-[#166534] flex items-center justify-center shrink-0">
          <Icon className="w-4 h-4 stroke-[1.9]" />
        </div>
      </div>

      <div className="text-2xl font-display font-bold text-slate-900 tracking-tight tabular-nums truncate">
        {value}
      </div>

      {subtitle && (
        <p className="mt-1 text-xs text-slate-500 truncate">{subtitle}</p>
      )}
    </>
  );

  if (onClick) {
    return (
      <button
        type="button"
        onClick={onClick}
        className={`${baseClass} cursor-pointer hover:border-[#166534]/45 hover:bg-[#166534]/[0.02]`}
      >
        {content}
      </button>
    );
  }

  return <div className={baseClass}>{content}</div>;
};
