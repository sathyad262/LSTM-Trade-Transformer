import React from 'react';

interface StatusBadgeProps {
  text: string;
  variant?: 'bull' | 'bear' | 'warn' | 'info' | 'neutral';
}

const STYLES: Record<string, string> = {
  bull: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
  bear: 'bg-rose-500/15 text-rose-300 border-rose-500/40',
  warn: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
  info: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40',
  neutral: 'bg-slate-800/80 text-slate-300 border-slate-700',
};

export const StatusBadge: React.FC<StatusBadgeProps> = ({ text, variant = 'neutral' }) => (
  <span
    className={`inline-flex items-center px-2.5 py-0.5 rounded-md text-xs font-semibold border ${STYLES[variant]}`}
  >
    {text}
  </span>
);
