import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { Server, CheckCircle2, Save, ArrowRight, AlertTriangle } from 'lucide-react';
import { getApiBaseUrl, setApiBaseUrl, checkHealth, DEFAULT_API_BASE } from '../services/api';

export const SettingsPage: React.FC = () => {
  const [apiUrl, setApiUrl] = useState<string>(getApiBaseUrl());
  const [healthStatus, setHealthStatus] = useState<any | null>(null);
  const [testingHealth, setTestingHealth] = useState<boolean>(false);
  const [saveSuccess, setSaveSuccess] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    testConnection();
  }, []);

  const testConnection = async () => {
    try {
      setTestingHealth(true);
      setErrorMsg(null);
      const res = await checkHealth();
      setHealthStatus(res);
    } catch (err: any) {
      console.error('Connection test failed:', err);
      setErrorMsg(err.message || 'Unable to reach the backend.');
      setHealthStatus(null);
    } finally {
      setTestingHealth(false);
    }
  };

  const handleSaveApiUrl = () => {
    setApiBaseUrl(apiUrl);
    setSaveSuccess(true);
    setTimeout(() => setSaveSuccess(false), 3000);
    testConnection();
  };

  const handleResetApiUrl = () => {
    setApiUrl(DEFAULT_API_BASE);
    setApiBaseUrl(DEFAULT_API_BASE);
    testConnection();
  };

  return (
    <div className="space-y-5 max-w-2xl">
      <div className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4 text-xs">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <Server className="w-4 h-4 text-[#166534]" />
            <h2 className="text-sm font-display font-bold text-slate-900">API Endpoint</h2>
          </div>
          <button
            type="button"
            onClick={handleResetApiUrl}
            className="text-xs font-medium text-slate-500 hover:text-slate-900 transition-colors cursor-pointer"
          >
            Reset Default
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            aria-label="API Base URL"
            value={apiUrl}
            onChange={(e) => setApiUrl(e.target.value)}
            className="flex-1 min-w-[200px] rounded-lg border border-slate-300 px-3 py-2 bg-white text-slate-900 font-mono focus:outline-none focus:ring-2 focus:ring-[#166534]/25 focus:border-[#166534]"
            placeholder="/api/v1"
          />
          <button
            type="button"
            onClick={handleSaveApiUrl}
            className="px-4 py-2 bg-[#166534] hover:bg-[#14532d] text-white font-semibold rounded-lg shadow-2xs transition-colors inline-flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
          >
            <Save className="w-3.5 h-3.5" />
            <span>Save</span>
          </button>
          <button
            type="button"
            onClick={testConnection}
            disabled={testingHealth}
            className="px-3.5 py-2 bg-white border border-slate-300 hover:bg-slate-50 text-slate-700 font-medium rounded-lg transition-colors whitespace-nowrap cursor-pointer"
          >
            {testingHealth ? 'Checking...' : 'Test'}
          </button>
        </div>

        {saveSuccess && (
          <div className="p-2.5 bg-emerald-50 border border-emerald-200 text-[#14532d] rounded-lg flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-[#166534]" />
            <span>API endpoint saved.</span>
          </div>
        )}

        <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200/90 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-medium text-slate-700">Server Connection</span>
            <span
              className={`font-semibold inline-flex items-center gap-1.5 ${
                healthStatus ? 'text-[#166534]' : 'text-rose-700'
              }`}
            >
              {healthStatus ? (
                <CheckCircle2 className="w-3.5 h-3.5 text-[#166534]" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5 text-rose-600" />
              )}
              <span>{healthStatus ? 'Connected' : errorMsg || 'Unavailable'}</span>
            </span>
          </div>

          {healthStatus && (
            <div className="pt-2.5 border-t border-slate-200/80 grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] text-slate-600">
              {healthStatus.engine && (
                <div>
                  <span className="text-slate-500">Engine: </span>
                  <span className="font-mono text-slate-800">{healthStatus.engine}</span>
                </div>
              )}
              {healthStatus.version && (
                <div>
                  <span className="text-slate-500">Version: </span>
                  <span className="font-mono text-slate-800">{healthStatus.version}</span>
                </div>
              )}
              {healthStatus.node_version && (
                <div>
                  <span className="text-slate-500">Runtime: </span>
                  <span className="font-mono text-slate-800">Node {healthStatus.node_version}</span>
                </div>
              )}
              {healthStatus.libvips_version && (
                <div>
                  <span className="text-slate-500">Image Library: </span>
                  <span className="font-mono text-slate-800">libvips {healthStatus.libvips_version}</span>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      <div className="bg-white p-5 rounded-xl border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] flex flex-wrap items-center justify-between gap-3 text-xs">
        <span className="text-slate-600">
          Manage trained fruit classification weights or inspect DIP reference formulas.
        </span>
        <div className="flex items-center gap-4">
          <Link
            to="/model-info"
            className="inline-flex items-center gap-1 font-semibold text-[#166534] hover:text-[#14532d] transition-colors whitespace-nowrap"
          >
            <span>Model Info</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </Link>
          <Link
            to="/help"
            className="inline-flex items-center gap-1 font-semibold text-[#166534] hover:text-[#14532d] transition-colors whitespace-nowrap"
          >
            <span>DIP Documentation</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>
      </div>
    </div>
  );
};
