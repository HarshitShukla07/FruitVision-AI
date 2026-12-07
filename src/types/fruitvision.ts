export interface DIPOperationParams {
  grayscale_mode?: 'standard' | 'luminosity' | 'desaturate';
  isolated_channel?: 'red' | 'green' | 'blue' | 'all_split';
  gaussian_kernel_size?: number;
  gaussian_sigma?: number;
  median_kernel_size?: number;
  hist_method?: 'clahe' | 'global';
  clahe_clip_limit?: number;
  clahe_grid_size?: number;
  contrast_alpha?: number;
  brightness_beta?: number;
  gamma?: number;
  threshold_type?: 'otsu' | 'binary' | 'binary_inv' | 'adaptive_gaussian' | 'adaptive_mean';
  threshold_val?: number;
  threshold_max_val?: number;
  adaptive_block_size?: number;
  adaptive_c?: number;
  canny_thresh1?: number;
  canny_thresh2?: number;
  canny_aperture?: number;
  canny_l2_gradient?: boolean;
  sobel_direction?: 'magnitude' | 'x' | 'y';
  sobel_ksize?: 3 | 5;
  sobel_threshold?: number;
  hsv_component?: 'full' | 'hue' | 'saturation' | 'value';
  seg_method?: 'otsu_morphology' | 'manual_threshold' | 'color_range_hsv';
  seg_threshold?: number;
  seg_sat_threshold?: number;
  morph_mode?: 'opening_closing' | 'opening' | 'closing' | 'erosion' | 'dilation' | 'gradient';
  morph_kernel_size?: number;
  noise_type?: 'none' | 'gaussian' | 'salt_pepper';
  noise_amount?: number;
  hsv_lower_h?: number;
  hsv_upper_h?: number;
  hsv_lower_s?: number;
  hsv_upper_s?: number;
  hsv_lower_v?: number;
  hsv_upper_v?: number;
}

export interface DIPPipelineStep {
  id: string;
  operation: string;
  parameters: DIPOperationParams;
}

export interface PipelineStepExecution {
  step: number;
  operation: string;
  execution_time_ms: number;
  parameters_applied: Record<string, any>;
}

export interface ImageStatistics {
  width: number;
  height: number;
  aspect_ratio: number;
  channels: number;
  color_space?: string;
  mean_rgb: [number, number, number];
  std_rgb: [number, number, number];
  mean_hsv: [number, number, number];
  contrast_michelson: number;
  brightness_perceived: number;
  edge_pixel_density?: number;
  segmented_coverage_percent?: number;
  dominant_color_hex: string;
}

export interface HistogramData {
  red: number[];
  green: number[];
  blue: number[];
  gray: number[];
}

export interface DIPProcessResponse {
  record_id: string;
  operation: string;
  original_url: string;
  processed_url: string;
  download_url: string;
  execution_time_ms: number;
  original_stats: ImageStatistics;
  processed_stats: ImageStatistics;
  parameters_applied: Record<string, any>;
  original_histogram?: HistogramData;
  histogram: HistogramData;
  steps_executed?: PipelineStepExecution[];
  fruit_name?: string;
  notes?: string;
  timestamp: string;
}

export interface AnalysisRecordItem {
  id: string;
  original_filename: string;
  fruit_name?: string;
  fruit_variety?: string;
  operation_type: string;
  parameters: Record<string, any>;
  original_url: string;
  processed_url: string;
  download_url?: string;
  image_width: number;
  image_height: number;
  file_size_kb: number;
  execution_time_ms: number;
  mean_r?: number;
  mean_g?: number;
  mean_b?: number;
  mean_luminance?: number;
  contrast_score?: number;
  segmented_area_ratio?: number;
  edge_pixel_density?: number;
  notes?: string;
  status: string;
  created_at: string;
}

export interface HistoryListResponse {
  total_count: number;
  page: number;
  page_size: number;
  records: AnalysisRecordItem[];
}

export interface AnalyticsSummaryResponse {
  total_analyses: number;
  unique_fruits_processed: number;
  avg_execution_time_ms: number;
  most_used_operation: string;
  operation_breakdown: Array<{ name: string; count: number }>;
  fruit_distribution: Array<{ name: string; count: number }>;
  daily_trend: Array<{ timestamp: string; date: string; execution_ms: number; operation: string }>;
  color_channel_averages: {
    mean_r: number;
    mean_g: number;
    mean_b: number;
    mean_luminance: number;
  };
  segmentation_coverage_avg: number;
}

export interface ModelStatusResponse {
  is_trained: boolean;
  classes_loaded?: boolean;
  status: string;
  model_format?: string | null;
  model_url?: string | null;
  architecture: string;
  input_resolution: number[];
  channels_first?: boolean;
  normalization?: '0_1' | '-1_1' | '0_255' | 'resnet50_caffe';
  detected_preprocessing?: string | null;
  output_activation?: string | null;
  num_classes: number;
  model_output_classes?: number | null;
  class_count_mismatch?: boolean;
  validation_message?: string | null;
  target_classes: string[];
  weights_path: string;
  labels_path?: string | null;
  weights_found: boolean;
  required_weight_files?: string[];
  stored_weight_files?: string[];
  missing_weight_files?: string[];
  validation_accuracy?: number | null;
  validation_loss?: number | null;
  last_checkpoint_timestamp?: string | null;
  instructions: string;
}

export interface ModelPredictionItem {
  index: number;
  label: string;
  confidence: number;
}

export interface ModelPredictionResult {
  predicted_class: string;
  confidence: number;
  top_predictions: ModelPredictionItem[];
  inference_time_ms: number;
  input_shape_used: number[];
  normalization_used: string;
  model_format: string;
  output_activation?: string;
}

export interface DIPOperationMeta {
  id: string;
  name: string;
  description: string;
  category: 'Color Space' | 'Spatial Filtering' | 'Enhancement' | 'Segmentation' | 'Feature Extraction';
  icon?: string;
  params: any[];
}

export interface FruitLibraryItem {
  id: string;
  commonName: string;
  scientificName: string;
  category: string;
  sampleImageUrl: string;
  typicalSkinColor: string;
  keyCharacteristics: string;
  recommendedOperations: string[];
}
