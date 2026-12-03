import React from 'react';

interface MetricCardProps {
  label: string;
  value: string | number;
  sublabel?: string;
  accent?: 'neutral' | 'bull' | 'bear' | 'warn' | 'cyan';
  icon?: React.ReactNode;
}

const ACCENT_MAP: Record<string, string> = {
  neutral: 'text-slate-100',
  bull: 'text-emerald-400',
  bear: 'text-rose-400',
  warn: 'text-amber-400',
  cyan: 'text-cyan-400',
};

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  sublabel,
  accent = 'neutral',
  icon,
}) => (
  <div className="terminal-card p-4 flex flex-col justify-between gap-1.5 hover:border-slate-700 transition-colors">
    <div className="flex items-center justify-between text-xs uppercase tracking-wider text-slate-400 font-medium">
      <span>{label}</span>
      {icon && <span className="text-slate-500">{icon}</span>}
    </div>
    <div className={`text-xl font-semibold mono-num ${ACCENT_MAP[accent]}`}>{value}</div>
    {sublabel && <div className="text-xs text-slate-400 truncate">{sublabel}</div>}
  </div>
);
