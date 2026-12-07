import React, { useState, useRef, useEffect, useCallback } from 'react';
import {
  Columns,
  SplitSquareVertical,
  Download,
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Image as ImageIcon,
  Crosshair,
  X
} from 'lucide-react';

interface ImageComparatorProps {
  originalUrl: string;
  processedUrl: string;
  downloadUrl?: string;
  originalLabel?: string;
  processedLabel?: string;
  operationName?: string;
  className?: string;
}

interface PixelSample {
  x: number;
  y: number;
  width: number;
  height: number;
  origRgb: [number, number, number] | null;
  origGray: number | null;
  procRgb: [number, number, number] | null;
  procGray: number | null;
}

function readCanvasPixel(
  imgEl: HTMLImageElement | null,
  canvasRef: React.MutableRefObject<HTMLCanvasElement | null>,
  x: number,
  y: number
): { rgb: [number, number, number]; gray: number } | null {
  if (!imgEl || !imgEl.complete || imgEl.naturalWidth === 0 || imgEl.naturalHeight === 0) {
    return null;
  }
  try {
    let canvas = canvasRef.current;
    if (!canvas) {
      canvas = document.createElement('canvas');
      canvasRef.current = canvas;
    }
    if (
      canvas.width !== imgEl.naturalWidth ||
      canvas.height !== imgEl.naturalHeight ||
      canvas.dataset.src !== imgEl.src
    ) {
      canvas.width = imgEl.naturalWidth;
      canvas.height = imgEl.naturalHeight;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return null;
      ctx.drawImage(imgEl, 0, 0);
      canvas.dataset.src = imgEl.src;
    }
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    const clampedX = Math.max(0, Math.min(imgEl.naturalWidth - 1, x));
    const clampedY = Math.max(0, Math.min(imgEl.naturalHeight - 1, y));
    const pixel = ctx.getImageData(clampedX, clampedY, 1, 1).data;
    const r = pixel[0];
    const g = pixel[1];
    const b = pixel[2];
    const gray = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
    return { rgb: [r, g, b], gray };
  } catch {
    return null;
  }
}

export const ImageComparator: React.FC<ImageComparatorProps> = ({
  originalUrl,
  processedUrl,
  downloadUrl,
  originalLabel = 'Original Image',
  processedLabel = 'Processed Output',
  operationName,
  className = ''
}) => {
  const [mode, setMode] = useState<'side-by-side' | 'slider' | 'processed-only'>('side-by-side');
  const [sliderPos, setSliderPos] = useState<number>(50);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [zoom, setZoom] = useState<number>(1);
  const [naturalSize, setNaturalSize] = useState<{ width: number; height: number } | null>(null);
  const [origError, setOrigError] = useState<boolean>(false);
  const [procError, setProcError] = useState<boolean>(false);
  const [inspectMode, setInspectMode] = useState<boolean>(false);
  const [pixelSample, setPixelSample] = useState<PixelSample | null>(null);

  const stageRef = useRef<HTMLDivElement>(null);
  const origImgRef = useRef<HTMLImageElement>(null);
  const procImgRef = useRef<HTMLImageElement>(null);
  const origCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const procCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    setZoom(1);
    setPixelSample(null);
    setOrigError(false);
  }, [originalUrl]);

  useEffect(() => {
    setProcError(false);
  }, [processedUrl]);

  // Re-sample pixel at existing (X, Y) whenever the processed image updates
  useEffect(() => {
    if (!pixelSample) return;
    const timer = window.setTimeout(() => {
      const origRead = readCanvasPixel(origImgRef.current, origCanvasRef, pixelSample.x, pixelSample.y);
      const procRead = readCanvasPixel(procImgRef.current, procCanvasRef, pixelSample.x, pixelSample.y);
      if (origRead || procRead) {
        setPixelSample((prev) =>
          prev
            ? {
                ...prev,
                origRgb: origRead?.rgb ?? prev.origRgb,
                origGray: origRead?.gray ?? prev.origGray,
                procRgb: procRead?.rgb ?? prev.procRgb,
                procGray: procRead?.gray ?? prev.procGray,
              }
            : null
        );
      }
    }, 120);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [processedUrl]);

  const handleImageLoad = (e: React.SyntheticEvent<HTMLImageElement>) => {
    const img = e.currentTarget;
    if (img.naturalWidth > 0 && img.naturalHeight > 0) {
      setNaturalSize({ width: img.naturalWidth, height: img.naturalHeight });
    }
  };

  const handlePixelClick = (e: React.MouseEvent<HTMLImageElement>) => {
    const imgEl = e.currentTarget;
    if (!imgEl.naturalWidth || !imgEl.naturalHeight) return;

    const rect = imgEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const relX = (e.clientX - rect.left) / rect.width;
    const relY = (e.clientY - rect.top) / rect.height;

    if (relX < 0 || relX > 1 || relY < 0 || relY > 1) return;

    const x = Math.min(imgEl.naturalWidth - 1, Math.max(0, Math.floor(relX * imgEl.naturalWidth)));
    const y = Math.min(imgEl.naturalHeight - 1, Math.max(0, Math.floor(relY * imgEl.naturalHeight)));

    const origRead = readCanvasPixel(origImgRef.current, origCanvasRef, x, y);
    const procRead = readCanvasPixel(procImgRef.current, procCanvasRef, x, y);

    setPixelSample({
      x,
      y,
      width: imgEl.naturalWidth,
      height: imgEl.naturalHeight,
      origRgb: origRead?.rgb ?? null,
      origGray: origRead?.gray ?? null,
      procRgb: procRead?.rgb ?? null,
      procGray: procRead?.gray ?? null,
    });
  };

  const updateSliderFromClientX = useCallback((clientX: number) => {
    if (!stageRef.current) return;
    const rect = stageRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;
    const nextPos = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    setSliderPos(nextPos);
  }, []);

  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(true);
    updateSliderFromClientX(e.clientX);
  };

  useEffect(() => {
    if (!isDragging) return;

    const handlePointerMove = (e: PointerEvent) => {
      updateSliderFromClientX(e.clientX);
    };

    const handlePointerUp = () => {
      setIsDragging(false);
    };

    window.addEventListener('pointermove', handlePointerMove);
    window.addEventListener('pointerup', handlePointerUp);
    return () => {
      window.removeEventListener('pointermove', handlePointerMove);
      window.removeEventListener('pointerup', handlePointerUp);
    };
  }, [isDragging, updateSliderFromClientX]);

  const handleDownload = () => {
    const targetUrl = downloadUrl || processedUrl;
    const a = document.createElement('a');
    a.href = targetUrl;
    a.download = `fruitvision_${operationName || 'processed'}.jpg`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  const aspectRatio = naturalSize ? naturalSize.width / naturalSize.height : 4 / 3;
  const aspectCss = naturalSize ? `${naturalSize.width} / ${naturalSize.height}` : '4 / 3';
  const sliderMaxHeight = 420;
  const sliderBoxMaxWidth = Math.round(sliderMaxHeight * aspectRatio);

  const formattedOpName = operationName ? operationName.replace(/_/g, ' ') : 'Image Processing';

  // Exact marker coordinates inside the aspect-locked image wrapper (zero letterbox drift)
  const markerStyle =
    pixelSample && pixelSample.width > 0 && pixelSample.height > 0
      ? {
          left: `${((pixelSample.x + 0.5) / pixelSample.width) * 100}%`,
          top: `${((pixelSample.y + 0.5) / pixelSample.height) * 100}%`,
        }
      : null;

  return (
    <div
      className={`flex flex-col bg-white rounded-xl overflow-hidden border border-slate-200/90 shadow-[0_1px_2px_rgba(15,23,42,0.04)] ${className}`}
    >
      {/* Hidden preload ref when in processed-only mode so original pixel lookup still works */}
      {mode === 'processed-only' && (
        <img
          ref={origImgRef}
          src={originalUrl}
          alt=""
          crossOrigin="anonymous"
          referrerPolicy="no-referrer"
          className="hidden"
          onLoad={handleImageLoad}
        />
      )}

      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 px-4 py-2.5 bg-slate-50/80 border-b border-slate-200/90 text-xs">
        <div className="flex items-center gap-2 min-w-0">
          <span className="font-semibold text-slate-900 capitalize truncate">
            {formattedOpName}
          </span>
          {naturalSize && (
            <span className="hidden sm:inline font-mono text-[11px] text-slate-500 tabular-nums shrink-0">
              {naturalSize.width} × {naturalSize.height} px
            </span>
          )}
        </div>

        {/* View Mode Segmented Control */}
        <div
          role="tablist"
          aria-label="Image comparison view mode"
          className="flex items-center gap-0.5 bg-slate-200/60 p-0.5 rounded-lg"
        >
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'side-by-side'}
            onClick={() => setMode('side-by-side')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md transition-colors duration-150 whitespace-nowrap cursor-pointer ${
              mode === 'side-by-side'
                ? 'bg-white text-[#14532d] font-semibold shadow-2xs'
                : 'text-slate-600 hover:text-slate-900 font-medium'
            }`}
          >
            <Columns className="w-3.5 h-3.5" />
            <span>Side-by-Side</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'slider'}
            onClick={() => {
              setMode('slider');
              setInspectMode(false);
            }}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md transition-colors duration-150 whitespace-nowrap cursor-pointer ${
              mode === 'slider'
                ? 'bg-white text-[#14532d] font-semibold shadow-2xs'
                : 'text-slate-600 hover:text-slate-900 font-medium'
            }`}
          >
            <SplitSquareVertical className="w-3.5 h-3.5" />
            <span>Slider</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'processed-only'}
            onClick={() => setMode('processed-only')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md transition-colors duration-150 whitespace-nowrap cursor-pointer ${
              mode === 'processed-only'
                ? 'bg-white text-[#14532d] font-semibold shadow-2xs'
                : 'text-slate-600 hover:text-slate-900 font-medium'
            }`}
          >
            <ImageIcon className="w-3.5 h-3.5" />
            <span>Processed</span>
          </button>
        </div>

        {/* Pixel Inspector, Zoom & Download Controls */}
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => {
              if (mode === 'slider') setMode('side-by-side');
              setInspectMode((prev) => !prev);
            }}
            aria-pressed={inspectMode || Boolean(pixelSample)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium transition-colors duration-150 whitespace-nowrap cursor-pointer mr-1 ${
              inspectMode || pixelSample
                ? 'bg-[#166534]/10 border-[#166534] text-[#14532d] font-semibold'
                : 'bg-white border-slate-200 text-slate-600 hover:text-slate-900 hover:bg-slate-100'
            }`}
            title="Click any pixel to inspect X, Y coordinates and RGB / grayscale values"
          >
            <Crosshair className="w-3.5 h-3.5" />
            <span>Pixel</span>
          </button>

          <div className="inline-flex items-center bg-white border border-slate-200 rounded-lg p-0.5">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.75, Number((z - 0.25).toFixed(2))))}
              disabled={zoom <= 0.75}
              className="p-1 rounded-md text-slate-600 hover:text-slate-900 hover:bg-slate-100 disabled:opacity-35 transition-colors cursor-pointer"
              title="Zoom out"
              aria-label="Zoom out"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <span className="font-mono text-[11px] text-slate-700 w-10 text-center tabular-nums">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))}
              disabled={zoom >= 2.5}
              className="p-1 rounded-md text-slate-600 hover:text-slate-900 hover:bg-slate-100 disabled:opacity-35 transition-colors cursor-pointer"
              title="Zoom in"
              aria-label="Zoom in"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            {zoom !== 1 && (
              <button
                type="button"
                onClick={() => setZoom(1)}
                className="p-1 rounded-md text-slate-500 hover:text-slate-900 hover:bg-slate-100 transition-colors cursor-pointer"
                title="Reset zoom"
                aria-label="Reset zoom"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          <button
            type="button"
            onClick={handleDownload}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#166534] hover:bg-[#14532d] text-white font-semibold text-xs shadow-2xs transition-colors duration-150 ml-1 whitespace-nowrap cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Download</span>
          </button>
        </div>
      </div>

      {/* Main Comparison Viewport */}
      <div className="p-4 bg-[#f8faf9] select-none">
        {mode === 'side-by-side' && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Original Frame */}
            <div className="flex flex-col rounded-lg overflow-hidden bg-white border border-slate-200/90">
              <div className="px-3.5 py-2 bg-slate-50/70 border-b border-slate-200/80 flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-800 truncate">{originalLabel}</span>
                <span className="text-[11px] font-medium text-slate-500 shrink-0 ml-2">Original</span>
              </div>
              <div className="w-full max-h-[380px] overflow-auto bg-white p-2.5 flex items-center justify-center">
                {origError ? (
                  <div className="w-full h-56 flex flex-col items-center justify-center text-slate-400 text-xs gap-1.5 bg-slate-50 rounded-md">
                    <ImageIcon className="w-6 h-6" />
                    <span>Original image could not be loaded.</span>
                  </div>
                ) : (
                  <div
                    className="relative shrink-0 mx-auto"
                    style={{
                      width: `${Math.round(zoom * 100)}%`,
                      maxWidth: zoom <= 1 ? '100%' : 'none',
                      aspectRatio: aspectCss,
                    }}
                  >
                    <img
                      ref={origImgRef}
                      src={originalUrl}
                      alt={originalLabel}
                      crossOrigin="anonymous"
                      onLoad={handleImageLoad}
                      onError={() => setOrigError(true)}
                      onClick={handlePixelClick}
                      referrerPolicy="no-referrer"
                      className="w-full h-full object-contain block rounded-sm cursor-crosshair"
                    />
                    {markerStyle && (
                      <span
                        className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 w-3.5 h-3.5 rounded-full border-2 border-white shadow-[0_0_0_1.5px_#166534]"
                        style={markerStyle}
                      />
                    )}
                  </div>
                )}
              </div>
            </div>

            {/* Processed Frame */}
            <div className="flex flex-col rounded-lg overflow-hidden bg-white border border-slate-200/90">
              <div className="px-3.5 py-2 bg-[#166534]/[0.04] border-b border-slate-200/80 flex items-center justify-between text-xs">
                <span className="font-semibold text-[#14532d] truncate">{processedLabel}</span>
                <span className="text-[11px] font-medium text-[#166534] shrink-0 ml-2">Processed</span>
              </div>
              <div className="w-full max-h-[380px] overflow-auto bg-white p-2.5 flex items-center justify-center">
                {procError ? (
                  <div className="w-full h-56 flex flex-col items-center justify-center text-slate-400 text-xs gap-1.5 bg-slate-50 rounded-md">
                    <ImageIcon className="w-6 h-6" />
                    <span>Processed image could not be loaded.</span>
                  </div>
                ) : (
                  <div
                    className="relative shrink-0 mx-auto"
                    style={{
                      width: `${Math.round(zoom * 100)}%`,
                      maxWidth: zoom <= 1 ? '100%' : 'none',
                      aspectRatio: aspectCss,
                    }}
                  >
                    <img
                      ref={procImgRef}
                      src={processedUrl}
                      alt={processedLabel}
                      crossOrigin="anonymous"
                      onError={() => setProcError(true)}
                      onClick={handlePixelClick}
                      referrerPolicy="no-referrer"
                      className="w-full h-full object-contain block rounded-sm cursor-crosshair"
                    />
                    {markerStyle && (
                      <span
                        className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 w-3.5 h-3.5 rounded-full border-2 border-white shadow-[0_0_0_1.5px_#166534]"
                        style={markerStyle}
                      />
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {mode === 'slider' && (
          <div className="flex flex-col items-center">
            <div className="w-full max-h-[480px] overflow-auto flex justify-center rounded-lg border border-slate-200/90 bg-white p-3">
              <div
                ref={stageRef}
                onPointerDown={handleStagePointerDown}
                role="slider"
                aria-label="Original and processed image comparison slider"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(sliderPos)}
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowLeft') setSliderPos((p) => Math.max(0, p - 2));
                  if (e.key === 'ArrowRight') setSliderPos((p) => Math.min(100, p + 2));
                }}
                className="relative shrink-0 overflow-hidden rounded-md cursor-ew-resize bg-slate-100 touch-none"
                style={{
                  width: `${Math.round(sliderBoxMaxWidth * zoom)}px`,
                  maxWidth: zoom <= 1 ? '100%' : 'none',
                  aspectRatio: aspectCss,
                }}
              >
                <img
                  ref={procImgRef}
                  src={processedUrl}
                  alt={processedLabel}
                  crossOrigin="anonymous"
                  referrerPolicy="no-referrer"
                  draggable={false}
                  className="absolute inset-0 w-full h-full object-contain block pointer-events-none"
                />

                <img
                  ref={origImgRef}
                  src={originalUrl}
                  alt={originalLabel}
                  crossOrigin="anonymous"
                  onLoad={handleImageLoad}
                  referrerPolicy="no-referrer"
                  draggable={false}
                  className="absolute inset-0 w-full h-full object-contain block pointer-events-none"
                  style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
                />

                <div className="absolute top-2.5 left-2.5 px-2.5 py-0.5 rounded bg-slate-900/75 text-white text-[11px] font-medium pointer-events-none">
                  Original
                </div>
                <div className="absolute top-2.5 right-2.5 px-2.5 py-0.5 rounded bg-[#14532d]/85 text-white text-[11px] font-medium pointer-events-none">
                  Processed
                </div>

                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_0_1px_rgba(15,23,42,0.35)] pointer-events-none"
                  style={{ left: `${sliderPos}%` }}
                >
                  <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-8 h-8 rounded-full bg-[#166534] text-white shadow-md flex items-center justify-center border-2 border-white">
                    <SplitSquareVertical className="w-3.5 h-3.5" />
                  </div>
                </div>
              </div>
            </div>

            <div className="flex items-center justify-between w-full max-w-xl mt-2.5 text-[11px] text-slate-500">
              <span>Drag horizontally or use arrow keys to compare corresponding pixels.</span>
              <span className="font-mono font-medium text-slate-700 tabular-nums">
                Split: {Math.round(sliderPos)}%
              </span>
            </div>
          </div>
        )}

        {mode === 'processed-only' && (
          <div className="w-full max-h-[480px] overflow-auto flex justify-center rounded-lg border border-slate-200/90 bg-white p-3">
            {procError ? (
              <div className="w-full h-64 flex flex-col items-center justify-center text-slate-400 text-xs gap-1.5 bg-slate-50 rounded-md">
                <ImageIcon className="w-6 h-6" />
                <span>Processed image could not be loaded.</span>
              </div>
            ) : (
              <div
                className="relative shrink-0 rounded-md bg-white"
                style={{
                  width: `${Math.round(sliderBoxMaxWidth * zoom)}px`,
                  maxWidth: zoom <= 1 ? '100%' : 'none',
                  aspectRatio: aspectCss,
                }}
              >
                <img
                  ref={procImgRef}
                  src={processedUrl}
                  alt={processedLabel}
                  crossOrigin="anonymous"
                  onError={() => setProcError(true)}
                  onClick={handlePixelClick}
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-contain block cursor-crosshair"
                />
                {markerStyle && (
                  <span
                    className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 w-3.5 h-3.5 rounded-full border-2 border-white shadow-[0_0_0_1.5px_#166534]"
                    style={markerStyle}
                  />
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Pixel Inspector Readout Bar */}
      {(pixelSample || inspectMode) && (
        <div className="px-4 py-2.5 bg-white border-t border-slate-200/90 flex flex-wrap items-center justify-between gap-3 text-xs">
          {pixelSample ? (
            <>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 font-mono text-[11px] tabular-nums">
                <span className="font-sans font-semibold text-slate-900 inline-flex items-center gap-1.5">
                  <Crosshair className="w-3.5 h-3.5 text-[#166534]" />
                  <span>
                    Pixel ({pixelSample.x}, {pixelSample.y})
                  </span>
                </span>

                {pixelSample.origRgb && (
                  <span className="inline-flex items-center gap-1.5 text-slate-700">
                    <span
                      className="w-3 h-3 rounded-xs border border-slate-300 shrink-0"
                      style={{
                        backgroundColor: `rgb(${pixelSample.origRgb[0]}, ${pixelSample.origRgb[1]}, ${pixelSample.origRgb[2]})`,
                      }}
                    />
                    <span className="font-sans text-slate-500">Original:</span>
                    <span>
                      RGB({pixelSample.origRgb[0]}, {pixelSample.origRgb[1]}, {pixelSample.origRgb[2]})
                    </span>
                    <span className="text-slate-300">·</span>
                    <span>Gray {pixelSample.origGray}</span>
                  </span>
                )}

                {pixelSample.procRgb && (
                  <span className="inline-flex items-center gap-1.5 text-[#14532d]">
                    <span
                      className="w-3 h-3 rounded-xs border border-slate-300 shrink-0"
                      style={{
                        backgroundColor: `rgb(${pixelSample.procRgb[0]}, ${pixelSample.procRgb[1]}, ${pixelSample.procRgb[2]})`,
                      }}
                    />
                    <span className="font-sans text-slate-500">Processed:</span>
                    <span>
                      RGB({pixelSample.procRgb[0]}, {pixelSample.procRgb[1]}, {pixelSample.procRgb[2]})
                    </span>
                    <span className="text-slate-300">·</span>
                    <span>Gray {pixelSample.procGray}</span>
                  </span>
                )}
              </div>

              <button
                type="button"
                onClick={() => {
                  setPixelSample(null);
                  setInspectMode(false);
                }}
                className="text-slate-400 hover:text-slate-700 p-1 rounded-md hover:bg-slate-100 cursor-pointer"
                title="Clear pixel selection"
                aria-label="Clear pixel selection"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </>
          ) : (
            <div className="flex items-center gap-2 text-slate-600 text-xs">
              <Crosshair className="w-3.5 h-3.5 text-[#166534] shrink-0" />
              <span>Click any pixel on either image to read its exact (X, Y) coordinates, RGB channels, and grayscale value.</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
