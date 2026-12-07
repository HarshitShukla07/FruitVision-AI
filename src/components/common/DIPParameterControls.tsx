import React, { useState } from 'react';
import { RotateCcw, Play, ChevronDown, ChevronUp } from 'lucide-react';
import { DIPOperationParams } from '../../types/fruitvision';

interface DIPParameterControlsProps {
  operation: string;
  params: DIPOperationParams;
  onChange: (updated: DIPOperationParams) => void;
  onApply: () => void;
  onReset: () => void;
  isLoading?: boolean;
  showNoiseControls?: boolean;
}

export const DIPParameterControls: React.FC<DIPParameterControlsProps> = ({
  operation,
  params,
  onChange,
  onApply,
  onReset,
  isLoading = false,
  showNoiseControls = true,
}) => {
  const [advancedOpen, setAdvancedOpen] = useState<boolean>(false);

  const updateField = (field: keyof DIPOperationParams, value: any) => {
    onChange({ ...params, [field]: value });
  };

  const hasActiveNoise = Boolean(params.noise_type && params.noise_type !== 'none');

  const hasOperationAdvanced =
    operation === 'canny_edge' ||
    operation === 'sobel_edge' ||
    (operation === 'histogram_equalization' && params.hist_method !== 'global') ||
    operation === 'contrast_enhancement' ||
    (operation === 'thresholding' && Boolean(params.threshold_type?.startsWith('adaptive'))) ||
    operation === 'segmentation';

  return (
    <div className="p-5 bg-white border border-slate-200/90 rounded-xl shadow-[0_1px_2px_rgba(15,23,42,0.04)] space-y-4">
      <div className="flex items-center justify-between border-b border-slate-100 pb-3">
        <h3 className="text-sm font-semibold text-slate-900">Parameters</h3>
        <button
          type="button"
          onClick={onReset}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-[#14532d] transition-colors cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          <span>Reset Defaults</span>
        </button>
      </div>

      {/* Primary Parameters */}
      <div className="space-y-3.5">
        {/* Grayscale Mode */}
        {operation === 'grayscale' && (
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1.5">Conversion Formula</label>
            <select
              value={params.grayscale_mode || 'standard'}
              onChange={(e) => updateField('grayscale_mode', e.target.value)}
              className="w-full text-xs rounded-lg border border-slate-300 px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-[#166534]/30 focus:border-[#166534]"
            >
              <option value="standard">Standard NTSC (0.299R + 0.587G + 0.114B)</option>
              <option value="luminosity">ITU-R BT.709 (0.2126R + 0.7152G + 0.0722B)</option>
              <option value="desaturate">Desaturation ((max + min) / 2)</option>
            </select>
          </div>
        )}

        {/* RGB Channels */}
        {operation === 'rgb_channels' && (
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1.5">Colour Channel</label>
            <div className="grid grid-cols-2 gap-2">
              {(['red', 'green', 'blue', 'all_split'] as const).map((ch) => (
                <button
                  key={ch}
                  type="button"
                  onClick={() => updateField('isolated_channel', ch)}
                  className={`px-3 py-2 text-xs font-medium rounded-lg border capitalize transition-colors cursor-pointer ${
                    (params.isolated_channel || 'red') === ch
                      ? 'bg-[#166534]/10 border-[#166534] text-[#14532d] font-semibold'
                      : 'border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  {ch === 'all_split' ? '3-Channel Split' : `${ch} Channel`}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Gaussian Blur */}
        {operation === 'gaussian_blur' && (
          <>
            <div>
              <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                <span>Kernel Size (Odd)</span>
                <span className="font-mono text-[#166534] tabular-nums">
                  {params.gaussian_kernel_size || 5} × {params.gaussian_kernel_size || 5}
                </span>
              </div>
              <input
                type="range"
                min="3"
                max="31"
                step="2"
                value={params.gaussian_kernel_size || 5}
                onChange={(e) => updateField('gaussian_kernel_size', parseInt(e.target.value, 10))}
                className="w-full accent-[#166534] cursor-pointer"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                <span>Sigma (σ)</span>
                <span className="font-mono text-[#166534] tabular-nums">{params.gaussian_sigma || 1.5}</span>
              </div>
              <input
                type="range"
                min="0.2"
                max="8.0"
                step="0.1"
                value={params.gaussian_sigma || 1.5}
                onChange={(e) => updateField('gaussian_sigma', parseFloat(e.target.value))}
                className="w-full accent-[#166534] cursor-pointer"
              />
            </div>
          </>
        )}

        {/* Median Filter */}
        {operation === 'median_filter' && (
          <div>
            <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
              <span>Kernel Size</span>
              <span className="font-mono text-[#166534] tabular-nums">
                {params.median_kernel_size || 5} × {params.median_kernel_size || 5}
              </span>
            </div>
            <input
              type="range"
              min="3"
              max="25"
              step="2"
              value={params.median_kernel_size || 5}
              onChange={(e) => updateField('median_kernel_size', parseInt(e.target.value, 10))}
              className="w-full accent-[#166534] cursor-pointer"
            />
          </div>
        )}

        {/* Histogram Equalization / CLAHE */}
        {operation === 'histogram_equalization' && (
          <>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1.5">Method</label>
              <select
                value={params.hist_method || 'clahe'}
                onChange={(e) => updateField('hist_method', e.target.value)}
                className="w-full text-xs rounded-lg border border-slate-300 px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-[#166534]/30 focus:border-[#166534]"
              >
                <option value="clahe">CLAHE (Contrast Limited Adaptive)</option>
                <option value="global">Global Histogram Equalization</option>
              </select>
            </div>
            {params.hist_method !== 'global' && (
              <div>
                <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                  <span>Clip Limit</span>
                  <span className="font-mono text-[#166534] tabular-nums">{params.clahe_clip_limit || 2.5}</span>
                </div>
                <input
                  type="range"
                  min="1.0"
                  max="8.0"
                  step="0.5"
                  value={params.clahe_clip_limit || 2.5}
                  onChange={(e) => updateField('clahe_clip_limit', parseFloat(e.target.value))}
                  className="w-full accent-[#166534] cursor-pointer"
                />
              </div>
            )}
          </>
        )}

        {/* Contrast Enhancement */}
        {operation === 'contrast_enhancement' && (
          <>
            <div>
              <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                <span>Contrast Gain (α)</span>
                <span className="font-mono text-[#166534] tabular-nums">{params.contrast_alpha ?? 1.2}×</span>
              </div>
              <input
                type="range"
                min="0.5"
                max="2.5"
                step="0.1"
                value={params.contrast_alpha ?? 1.2}
                onChange={(e) => updateField('contrast_alpha', parseFloat(e.target.value))}
                className="w-full accent-[#166534] cursor-pointer"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                <span>Brightness Offset (β)</span>
                <span className="font-mono text-[#166534] tabular-nums">{params.brightness_beta ?? 10}</span>
              </div>
              <input
                type="range"
                min="-60"
                max="60"
                step="5"
                value={params.brightness_beta ?? 10}
                onChange={(e) => updateField('brightness_beta', parseInt(e.target.value, 10))}
                className="w-full accent-[#166534] cursor-pointer"
              />
            </div>
          </>
        )}

        {/* Thresholding */}
        {operation === 'thresholding' && (
          <>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1.5">Thresholding Method</label>
              <select
                value={params.threshold_type || 'otsu'}
                onChange={(e) => updateField('threshold_type', e.target.value)}
                className="w-full text-xs rounded-lg border border-slate-300 px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-[#166534]/30 focus:border-[#166534]"
              >
                <option value="otsu">Otsu Automatic Thresholding</option>
                <option value="binary">Binary Threshold (Manual)</option>
                <option value="binary_inv">Inverted Binary Threshold (Manual)</option>
                <option value="adaptive_gaussian">Adaptive Gaussian</option>
                <option value="adaptive_mean">Adaptive Mean</option>
              </select>
            </div>
            {(params.threshold_type === 'binary' || params.threshold_type === 'binary_inv') && (
              <div>
                <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                  <span>Threshold Value (T)</span>
                  <span className="font-mono text-[#166534] tabular-nums">{params.threshold_val ?? 127}</span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="255"
                  step="1"
                  value={params.threshold_val ?? 127}
                  onChange={(e) => updateField('threshold_val', parseInt(e.target.value, 10))}
                  className="w-full accent-[#166534] cursor-pointer"
                />
              </div>
            )}
          </>
        )}

        {/* Canny Edge */}
        {operation === 'canny_edge' && (
          <>
            <div>
              <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                <span>Lower Threshold (T1)</span>
                <span className="font-mono text-[#166534] tabular-nums">{params.canny_thresh1 ?? 80}</span>
              </div>
              <input
                type="range"
                min="10"
                max="200"
                step="5"
                value={params.canny_thresh1 ?? 80}
                onChange={(e) => updateField('canny_thresh1', parseInt(e.target.value, 10))}
                className="w-full accent-[#166534] cursor-pointer"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                <span>Upper Threshold (T2)</span>
                <span className="font-mono text-[#166534] tabular-nums">{params.canny_thresh2 ?? 160}</span>
              </div>
              <input
                type="range"
                min="20"
                max="250"
                step="5"
                value={params.canny_thresh2 ?? 160}
                onChange={(e) => updateField('canny_thresh2', parseInt(e.target.value, 10))}
                className="w-full accent-[#166534] cursor-pointer"
              />
            </div>
          </>
        )}

        {/* Sobel Edge Detection */}
        {operation === 'sobel_edge' && (
          <>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1.5">Gradient Direction</label>
              <select
                value={params.sobel_direction || 'magnitude'}
                onChange={(e) => updateField('sobel_direction', e.target.value)}
                className="w-full text-xs rounded-lg border border-slate-300 px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-[#166534]/30 focus:border-[#166534]"
              >
                <option value="magnitude">Combined Magnitude √(Gx² + Gy²)</option>
                <option value="x">Horizontal Gradient Gx (Vertical Edges)</option>
                <option value="y">Vertical Gradient Gy (Horizontal Edges)</option>
              </select>
            </div>
            <div>
              <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                <span>Edge Cutoff Threshold</span>
                <span className="font-mono text-[#166534] tabular-nums">
                  {(params.sobel_threshold ?? 0) === 0 ? 'Continuous (0)' : params.sobel_threshold}
                </span>
              </div>
              <input
                type="range"
                min="0"
                max="200"
                step="5"
                value={params.sobel_threshold ?? 0}
                onChange={(e) => updateField('sobel_threshold', parseInt(e.target.value, 10))}
                className="w-full accent-[#166534] cursor-pointer"
              />
            </div>
          </>
        )}

        {/* RGB to HSV */}
        {operation === 'rgb_to_hsv' && (
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1.5">HSV Component</label>
            <div className="grid grid-cols-2 gap-2">
              {[
                { id: 'full', label: 'Full HSV' },
                { id: 'hue', label: 'Hue (H)' },
                { id: 'saturation', label: 'Saturation (S)' },
                { id: 'value', label: 'Value (V)' }
              ].map((c) => (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => updateField('hsv_component', c.id)}
                  className={`px-3 py-2 text-xs font-medium rounded-lg border transition-colors cursor-pointer ${
                    (params.hsv_component || 'full') === c.id
                      ? 'bg-[#166534]/10 border-[#166534] text-[#14532d] font-semibold'
                      : 'border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  {c.label}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Morphological Processing & Segmentation */}
        {operation === 'segmentation' && (
          <>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1.5">Segmentation Method</label>
              <select
                value={params.seg_method || 'otsu_morphology'}
                onChange={(e) => updateField('seg_method', e.target.value)}
                className="w-full text-xs rounded-lg border border-slate-300 px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-[#166534]/30 focus:border-[#166534]"
              >
                <option value="otsu_morphology">Otsu Automatic Mask</option>
                <option value="manual_threshold">Manual Threshold (0–255)</option>
                <option value="color_range_hsv">HSV Saturation Mask</option>
              </select>
            </div>
            {params.seg_method === 'manual_threshold' && (
              <div>
                <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                  <span>Segmentation Threshold (T)</span>
                  <span className="font-mono text-[#166534] tabular-nums">{params.seg_threshold ?? 140}</span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="255"
                  step="1"
                  value={params.seg_threshold ?? 140}
                  onChange={(e) => updateField('seg_threshold', parseInt(e.target.value, 10))}
                  className="w-full accent-[#166534] cursor-pointer"
                />
              </div>
            )}
            {params.seg_method === 'color_range_hsv' && (
              <div>
                <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                  <span>Saturation Threshold</span>
                  <span className="font-mono text-[#166534] tabular-nums">{params.seg_sat_threshold ?? 16}%</span>
                </div>
                <input
                  type="range"
                  min="5"
                  max="80"
                  step="1"
                  value={params.seg_sat_threshold ?? 16}
                  onChange={(e) => updateField('seg_sat_threshold', parseInt(e.target.value, 10))}
                  className="w-full accent-[#166534] cursor-pointer"
                />
              </div>
            )}
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1.5">Morphological Operator</label>
              <select
                value={params.morph_mode || 'opening_closing'}
                onChange={(e) => updateField('morph_mode', e.target.value)}
                className="w-full text-xs rounded-lg border border-slate-300 px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-[#166534]/30 focus:border-[#166534]"
              >
                <option value="opening_closing">Opening + Closing (Clean Silhouette)</option>
                <option value="opening">Opening (Remove Small Specks)</option>
                <option value="closing">Closing (Fill Small Gaps)</option>
                <option value="erosion">Erosion (Shrink Foreground)</option>
                <option value="dilation">Dilation (Expand Foreground)</option>
                <option value="gradient">Morphological Gradient (Boundary)</option>
              </select>
            </div>
          </>
        )}
      </div>

      {/* Collapsible Advanced Parameters & Input Noise */}
      {(hasOperationAdvanced || showNoiseControls) && (
        <div className="border-t border-slate-100 pt-3">
          <button
            type="button"
            onClick={() => setAdvancedOpen((prev) => !prev)}
            className="w-full flex items-center justify-between text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
          >
            <span>
              Advanced Parameters{hasActiveNoise ? ' · Noise On' : ''}
            </span>
            {advancedOpen ? (
              <ChevronUp className="w-4 h-4 text-slate-400" />
            ) : (
              <ChevronDown className="w-4 h-4 text-slate-400" />
            )}
          </button>

          {advancedOpen && (
            <div className="mt-3 space-y-3 pt-2 border-t border-slate-100">
              {/* Operation-specific advanced settings */}
              {operation === 'canny_edge' && (
                <label className="flex items-center justify-between text-xs cursor-pointer">
                  <span className="font-medium text-slate-700">Use L2 Gradient Norm</span>
                  <input
                    type="checkbox"
                    checked={!!params.canny_l2_gradient}
                    onChange={(e) => updateField('canny_l2_gradient', e.target.checked)}
                    className="w-4 h-4 rounded accent-[#166534]"
                  />
                </label>
              )}

              {operation === 'sobel_edge' && (
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1.5">Sobel Kernel Size</label>
                  <select
                    value={params.sobel_ksize === 5 ? 5 : 3}
                    onChange={(e) => updateField('sobel_ksize', Number(e.target.value) === 5 ? 5 : 3)}
                    className="w-full text-xs rounded-lg border border-slate-300 px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-[#166534]/30 focus:border-[#166534]"
                  >
                    <option value={3}>3 × 3 (Standard Sobel)</option>
                    <option value={5}>5 × 5 (Extended Smoother Gradient)</option>
                  </select>
                </div>
              )}

              {operation === 'histogram_equalization' && params.hist_method !== 'global' && (
                <div>
                  <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                    <span>CLAHE Tile Grid Size</span>
                    <span className="font-mono text-[#166534] tabular-nums">
                      {params.clahe_grid_size || 8} × {params.clahe_grid_size || 8}
                    </span>
                  </div>
                  <input
                    type="range"
                    min="4"
                    max="16"
                    step="2"
                    value={params.clahe_grid_size || 8}
                    onChange={(e) => updateField('clahe_grid_size', parseInt(e.target.value, 10))}
                    className="w-full accent-[#166534] cursor-pointer"
                  />
                </div>
              )}

              {operation === 'contrast_enhancement' && (
                <div>
                  <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                    <span>Gamma Correction (γ)</span>
                    <span className="font-mono text-[#166534] tabular-nums">{params.gamma ?? 1.0}</span>
                  </div>
                  <input
                    type="range"
                    min="0.3"
                    max="2.5"
                    step="0.1"
                    value={params.gamma ?? 1.0}
                    onChange={(e) => updateField('gamma', parseFloat(e.target.value))}
                    className="w-full accent-[#166534] cursor-pointer"
                  />
                </div>
              )}

              {operation === 'thresholding' && params.threshold_type?.startsWith('adaptive') && (
                <>
                  <div>
                    <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                      <span>Adaptive Block Size</span>
                      <span className="font-mono text-[#166534] tabular-nums">{params.adaptive_block_size ?? 11} px</span>
                    </div>
                    <input
                      type="range"
                      min="3"
                      max="31"
                      step="2"
                      value={params.adaptive_block_size ?? 11}
                      onChange={(e) => updateField('adaptive_block_size', parseInt(e.target.value, 10))}
                      className="w-full accent-[#166534] cursor-pointer"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                      <span>Offset Constant (C)</span>
                      <span className="font-mono text-[#166534] tabular-nums">{params.adaptive_c ?? 2}</span>
                    </div>
                    <input
                      type="range"
                      min="-15"
                      max="20"
                      step="1"
                      value={params.adaptive_c ?? 2}
                      onChange={(e) => updateField('adaptive_c', parseInt(e.target.value, 10))}
                      className="w-full accent-[#166534] cursor-pointer"
                    />
                  </div>
                </>
              )}

              {operation === 'segmentation' && (
                <div>
                  <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                    <span>Structuring Element (k × k)</span>
                    <span className="font-mono text-[#166534] tabular-nums">
                      {params.morph_kernel_size || 5} × {params.morph_kernel_size || 5}
                    </span>
                  </div>
                  <input
                    type="range"
                    min="3"
                    max="15"
                    step="2"
                    value={params.morph_kernel_size || 5}
                    onChange={(e) => updateField('morph_kernel_size', parseInt(e.target.value, 10))}
                    className="w-full accent-[#166534] cursor-pointer"
                  />
                </div>
              )}

              {/* Optional Noise Addition for Noise Removal Demonstrations */}
              {showNoiseControls && (
                <div className="space-y-2 pt-1">
                  <label className="block text-xs font-medium text-slate-700">
                    Input Noise (Denoising Demo)
                  </label>
                  <select
                    value={params.noise_type || 'none'}
                    onChange={(e) => {
                      const nextType = e.target.value as 'none' | 'gaussian' | 'salt_pepper';
                      onChange({
                        ...params,
                        noise_type: nextType,
                        noise_amount:
                          nextType === 'gaussian' ? 25 : nextType === 'salt_pepper' ? 6 : undefined,
                      });
                    }}
                    className="w-full text-xs rounded-lg border border-slate-300 px-3 py-2 bg-white focus:outline-none focus:ring-2 focus:ring-[#166534]/30 focus:border-[#166534]"
                  >
                    <option value="none">None (Clean Input)</option>
                    <option value="gaussian">Add Gaussian Noise</option>
                    <option value="salt_pepper">Add Salt-and-Pepper Noise</option>
                  </select>

                  {params.noise_type === 'gaussian' && (
                    <div>
                      <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                        <span>Noise Std. Dev (σ)</span>
                        <span className="font-mono text-[#166534] tabular-nums">
                          {params.noise_amount ?? 25}
                        </span>
                      </div>
                      <input
                        type="range"
                        min="5"
                        max="60"
                        step="5"
                        value={params.noise_amount ?? 25}
                        onChange={(e) => updateField('noise_amount', parseInt(e.target.value, 10))}
                        className="w-full accent-[#166534] cursor-pointer"
                      />
                    </div>
                  )}

                  {params.noise_type === 'salt_pepper' && (
                    <div>
                      <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                        <span>Impulse Density</span>
                        <span className="font-mono text-[#166534] tabular-nums">
                          {params.noise_amount ?? 6}%
                        </span>
                      </div>
                      <input
                        type="range"
                        min="1"
                        max="25"
                        step="1"
                        value={params.noise_amount ?? 6}
                        onChange={(e) => updateField('noise_amount', parseInt(e.target.value, 10))}
                        className="w-full accent-[#166534] cursor-pointer"
                      />
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Apply Button */}
      <button
        type="button"
        onClick={onApply}
        disabled={isLoading}
        className="w-full py-2.5 px-4 rounded-lg text-xs font-semibold text-white bg-[#166534] hover:bg-[#14532d] disabled:bg-slate-300 flex items-center justify-center gap-2 transition-colors cursor-pointer"
      >
        {isLoading ? (
          <>
            <span className="w-3.5 h-3.5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
            <span>Processing Image...</span>
          </>
        ) : (
          <>
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>Apply Operation</span>
          </>
        )}
      </button>
    </div>
  );
};
