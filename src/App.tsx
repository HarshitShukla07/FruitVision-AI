import React, { useState, useEffect } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { Sidebar } from './components/layout/Sidebar';
import { Navbar } from './components/layout/Navbar';
import { Dashboard } from './pages/Dashboard';
import { AnalysisPage } from './pages/AnalysisPage';
import { DIPLabPage } from './pages/DIPLabPage';
import { FruitLibraryPage } from './pages/FruitLibraryPage';
import { HistoryPage } from './pages/HistoryPage';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { ReportsPage } from './pages/ReportsPage';
import { ModelInfoPage } from './pages/ModelInfoPage';
import { SettingsPage } from './pages/SettingsPage';
import { HelpPage } from './pages/HelpPage';
import { AboutProjectPage } from './pages/AboutProjectPage';
import { checkHealth, getModelStatus } from './services/api';

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [backendHealthy, setBackendHealthy] = useState(false);
  const [modelTrained, setModelTrained] = useState(false);

  useEffect(() => {
    // Initial health & status check
    const verifySystem = async () => {
      try {
        await checkHealth();
        setBackendHealthy(true);
      } catch {
        setBackendHealthy(false);
      }

      try {
        const ms = await getModelStatus();
        setModelTrained(ms.is_trained);
      } catch {
        setModelTrained(false);
      }
    };

    verifySystem();
    const handleModelUpdated = () => {
      verifySystem();
    };
    window.addEventListener('fruitvision-model-updated', handleModelUpdated);
    const interval = setInterval(verifySystem, 15000);
    return () => {
      clearInterval(interval);
      window.removeEventListener('fruitvision-model-updated', handleModelUpdated);
    };
  }, []);

  return (
    <BrowserRouter>
      <div className="min-h-screen bg-[#f8faf9] print:bg-white text-slate-900 flex font-sans antialiased selection:bg-[#166534] selection:text-white">
        {/* Sidebar */}
        <Sidebar
          isOpen={sidebarOpen}
          onCloseMobile={() => setSidebarOpen(false)}
          backendHealthy={backendHealthy}
          modelTrained={modelTrained}
        />

        {/* Main Content Area */}
        <div className="flex-1 flex flex-col min-w-0 lg:pl-60 print:pl-0 transition-[padding] duration-200">
          <Navbar
            onToggleMobileSidebar={() => setSidebarOpen((prev) => !prev)}
            backendHealthy={backendHealthy}
          />

          <main className="flex-1 px-4 py-6 sm:px-7 sm:py-6 lg:px-8 print:p-0 max-w-[1280px] w-full mx-auto">
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/analysis" element={<AnalysisPage />} />
              <Route path="/dip-lab" element={<DIPLabPage />} />
              <Route path="/library" element={<FruitLibraryPage />} />
              <Route path="/history" element={<HistoryPage />} />
              <Route path="/analytics" element={<AnalyticsPage />} />
              <Route path="/reports" element={<ReportsPage />} />
              <Route path="/about" element={<AboutProjectPage />} />
              <Route path="/model-info" element={<ModelInfoPage />} />
              <Route path="/settings" element={<SettingsPage />} />
              <Route path="/help" element={<HelpPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </main>
        </div>
      </div>
    </BrowserRouter>
  );
}
