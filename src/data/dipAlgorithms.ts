export type DIPCategory =
  | 'Colour Processing'
  | 'Image Enhancement'
  | 'Spatial Filtering'
  | 'Edge Detection'
  | 'Image Segmentation'
  | 'Morphological Processing';

export interface DIPAlgorithmAcademicInfo {
  id: string;
  name: string;
  shortName: string;
  category: DIPCategory;
  recommendedSampleId: string;
  shortPurpose: string;
  definition: string;
  workingPrinciple: string;
  purpose: string;
  fruitApplication: string;
  formula: string;
  aim: string;
  steps: string[];
  openCvEquivalent: string;
}

export const DIP_CATEGORIES: DIPCategory[] = [
  'Colour Processing',
  'Image Enhancement',
  'Spatial Filtering',
  'Edge Detection',
  'Image Segmentation',
  'Morphological Processing',
];

export const DIP_ALGORITHMS: DIPAlgorithmAcademicInfo[] = [
  {
    id: 'grayscale',
    name: 'Grayscale Conversion',
    shortName: 'Grayscale',
    category: 'Colour Processing',
    recommendedSampleId: 'mango_colour',
    shortPurpose: 'Converts an RGB fruit image into an 8-bit grayscale intensity image.',
    definition: 'Maps 24-bit RGB colour pixels into a single 8-bit luminance channel (0–255).',
    workingPrinciple: 'Weights Red, Green, and Blue channels using ITU-R BT.601, BT.709, or desaturation.',
    purpose: 'Converts an RGB fruit image into an 8-bit grayscale intensity image.',
    fruitApplication: 'Simplifies intensity analysis before thresholding and edge detection.',
    formula: 'Y = 0.299R + 0.587G + 0.114B',
    aim: 'To convert a colour fruit image into grayscale and examine its luminance distribution.',
    steps: [
      'Read Red, Green, and Blue pixel intensities.',
      'Apply the selected luminance weighting formula.',
      'Compute output contrast and histogram.'
    ],
    openCvEquivalent: 'cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)',
  },
  {
    id: 'rgb_channels',
    name: 'RGB Channel Split',
    shortName: 'RGB Channels',
    category: 'Colour Processing',
    recommendedSampleId: 'mango_colour',
    shortPurpose: 'Separates Red, Green, and Blue colour planes to inspect pigment variations.',
    definition: 'Isolates individual R, G, or B spectral intensity planes from an RGB image.',
    workingPrinciple: 'Retains the chosen channel values while setting the other two channels to zero.',
    purpose: 'Separates Red, Green, and Blue colour planes to inspect pigment variations.',
    fruitApplication: 'Highlights colour transitions across fruit skin regions.',
    formula: 'I_R = [R, 0, 0],  I_G = [0, G, 0],  I_B = [0, 0, B]',
    aim: 'To separate a fruit image into Red, Green, and Blue colour planes.',
    steps: [
      'Extract the R, G, and B matrices from the input image.',
      'Isolate the selected colour channel or display a 3-band split.',
      'Record per-channel mean intensity values.'
    ],
    openCvEquivalent: 'b, g, r = cv2.split(image)',
  },
  {
    id: 'rgb_to_hsv',
    name: 'RGB to HSV Conversion',
    shortName: 'HSV Transform',
    category: 'Colour Processing',
    recommendedSampleId: 'mango_colour',
    shortPurpose: 'Separates colour (Hue and Saturation) from brightness (Value).',
    definition: 'Transforms RGB pixels into cylindrical Hue, Saturation, and Value components.',
    workingPrinciple: 'Computes Hue angle, chroma Saturation, and intensity Value from pixel extrema.',
    purpose: 'Separates colour (Hue and Saturation) from brightness (Value).',
    fruitApplication: 'Examines peel colour variations independently of lighting shadows.',
    formula: 'V = max(R,G,B),  S = (max - min) / max',
    aim: 'To convert a fruit image from RGB to HSV colour space.',
    steps: [
      'Normalize RGB values to [0, 1].',
      'Compute Hue, Saturation, and Value for each pixel.',
      'Inspect the selected HSV component.'
    ],
    openCvEquivalent: 'cv2.cvtColor(image, cv2.COLOR_BGR2HSV)',
  },
  {
    id: 'histogram_equalization',
    name: 'Histogram Equalization / CLAHE',
    shortName: 'CLAHE / Hist. Eq.',
    category: 'Image Enhancement',
    recommendedSampleId: 'pear_low_contrast',
    shortPurpose: 'Improves local and global contrast in low-contrast fruit images.',
    definition: 'Redistributes pixel intensities across the 0–255 dynamic range.',
    workingPrinciple: 'Maps luminance using global CDF equalization or tile-based contrast-limited CLAHE.',
    purpose: 'Improves local and global contrast in low-contrast fruit images.',
    fruitApplication: 'Reveals surface shading and skin detail on flat, low-contrast fruit photos.',
    formula: 's_k = (L - 1) · Σ_{j=0}^{k} p_r(r_j)',
    aim: 'To enhance contrast of a low-contrast fruit image using Histogram Equalization or CLAHE.',
    steps: [
      'Compute global or tile-wise intensity histograms.',
      'Apply cumulative distribution mapping (with clip limit for CLAHE).',
      'Compare output contrast and histogram against the input.'
    ],
    openCvEquivalent: 'cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8)).apply(Y)',
  },
  {
    id: 'contrast_enhancement',
    name: 'Contrast & Gamma Scaling',
    shortName: 'Contrast & Gamma',
    category: 'Image Enhancement',
    recommendedSampleId: 'pear_low_contrast',
    shortPurpose: 'Adjusts image contrast, brightness, and gamma on dull or dim images.',
    definition: 'Applies linear gain (α), brightness offset (β), and power-law gamma (γ).',
    workingPrinciple: 'Scales each pixel intensity linearly and remaps tones through a gamma curve.',
    purpose: 'Adjusts image contrast, brightness, and gamma on dull or dim images.',
    fruitApplication: 'Expands tonal range in flatly lit fruit photographs.',
    formula: 'g(x,y) = α·f(x,y) + β,   I_γ = 255·(I/255)^(1/γ)',
    aim: 'To enhance a low-contrast fruit image using linear scaling and gamma correction.',
    steps: [
      'Apply linear contrast gain α and brightness offset β.',
      'Apply power-law gamma remapping when γ ≠ 1.',
      'Measure output Michelson contrast and mean brightness.'
    ],
    openCvEquivalent: 'cv2.convertScaleAbs(image, alpha=alpha, beta=beta)',
  },
  {
    id: 'gaussian_blur',
    name: 'Gaussian Filtering',
    shortName: 'Gaussian Filter',
    category: 'Spatial Filtering',
    recommendedSampleId: 'banana_noisy',
    shortPurpose: 'Smooths high-frequency camera noise using a weighted 2D Gaussian kernel.',
    definition: 'Linear low-pass spatial filter that convolves pixels with a bell-shaped kernel.',
    workingPrinciple: 'Averages neighboring pixels with weights decreasing radially by σ.',
    purpose: 'Smooths high-frequency camera noise using a weighted 2D Gaussian kernel.',
    fruitApplication: 'Reduces sensor grain before edge detection or segmentation.',
    formula: 'G(x,y) = (1 / 2πσ²) · exp(-(x² + y²) / 2σ²)',
    aim: 'To reduce sensor noise in a noisy fruit image using Gaussian spatial smoothing.',
    steps: [
      'Select odd kernel size k×k and standard deviation σ.',
      'Convolve the noisy image with the 2D Gaussian kernel.',
      'Compare noise suppression against boundary smoothness.'
    ],
    openCvEquivalent: 'cv2.GaussianBlur(image, (k, k), sigmaX=sigma)',
  },
  {
    id: 'median_filter',
    name: 'Median Filtering',
    shortName: 'Median Filter',
    category: 'Spatial Filtering',
    recommendedSampleId: 'banana_noisy',
    shortPurpose: 'Removes impulse grain noise while keeping fruit edges sharp.',
    definition: 'Non-linear filter replacing each pixel with the median of its k×k window.',
    workingPrinciple: 'Sorts local neighborhood intensities and selects the middle value.',
    purpose: 'Removes impulse grain noise while keeping fruit edges sharp.',
    fruitApplication: 'Cleans speckle noise on fruit peels without blurring the outer contour.',
    formula: 'y[m, n] = median{ x[i, j] : (i, j) ∈ W_{k×k} }',
    aim: 'To remove grain noise from a fruit image using a non-linear median filter.',
    steps: [
      'Choose an odd window size k×k.',
      'Replace every pixel with the median intensity in its local window.',
      'Inspect noise reduction and edge sharpness.'
    ],
    openCvEquivalent: 'cv2.medianBlur(image, ksize)',
  },
  {
    id: 'canny_edge',
    name: 'Canny Edge Detection',
    shortName: 'Canny Edges',
    category: 'Edge Detection',
    recommendedSampleId: 'apple_edge',
    shortPurpose: 'Detects thin, continuous fruit boundaries using gradient hysteresis.',
    definition: 'Multi-stage edge detector combining smoothing, Sobel gradients, NMS, and hysteresis.',
    workingPrinciple: 'Finds gradient ridges, thins them to 1 px width, and links edges between T1 and T2.',
    purpose: 'Detects thin, continuous fruit boundaries using gradient hysteresis.',
    fruitApplication: 'Extracts the outer silhouette, stem, and leaf contours of a fruit.',
    formula: '|G| = √(G_x² + G_y²),   T1 ≤ |G| ≤ T2',
    aim: 'To detect the boundary and contours of a fruit image using Canny edge detection.',
    steps: [
      'Smooth the image with a Gaussian filter.',
      'Compute Sobel gradient magnitude and direction.',
      'Apply non-maximum suppression and double-threshold hysteresis (T1, T2).'
    ],
    openCvEquivalent: 'cv2.Canny(blurred, thresh1, thresh2, L2gradient=l2)',
  },
  {
    id: 'sobel_edge',
    name: 'Sobel Edge Detection',
    shortName: 'Sobel Edges',
    category: 'Edge Detection',
    recommendedSampleId: 'spotted_pear_surface',
    shortPurpose: 'Computes first-order horizontal (Gx) and vertical (Gy) intensity gradients to highlight boundaries and peel texture.',
    definition: 'First-order spatial derivative operator using paired horizontal and vertical convolution masks.',
    workingPrinciple: 'Convolves grayscale luminance with weighted 3×3 or 5×5 Sobel kernels and computes directional or combined magnitude √(Gx² + Gy²).',
    purpose: 'Measure directional edge strength and highlight fruit contours and natural surface texture variations.',
    fruitApplication: 'Examines peel texture gradients, surface speckles, and directional boundaries on fruit specimens.',
    formula: 'G = √(G_x² + G_y²),   G_x = S_x * I,   G_y = S_y * I',
    aim: 'To compute directional intensity gradients and edge magnitude maps using Sobel convolution.',
    steps: [
      'Convert the fruit image to single-channel grayscale luminance.',
      'Convolve with horizontal (Gx) and vertical (Gy) Sobel kernels.',
      'Compute selected directional gradient or combined magnitude, with optional binary cutoff.'
    ],
    openCvEquivalent: 'cv2.Sobel(gray, cv2.CV_64F, dx, dy, ksize)',
  },
  {
    id: 'thresholding',
    name: 'Otsu & Adaptive Thresholding',
    shortName: 'Thresholding',
    category: 'Image Segmentation',
    recommendedSampleId: 'orange_segmentation',
    shortPurpose: 'Separates the fruit foreground from the background as a binary mask.',
    definition: 'Converts grayscale pixels into foreground (255) and background (0) classes.',
    workingPrinciple: 'Uses Otsu variance maximization, manual cutoff T, or local adaptive block means.',
    purpose: 'Separates the fruit foreground from the background as a binary mask.',
    fruitApplication: 'Isolates a single fruit cleanly from a uniform background.',
    formula: 'σ_b²(t) = ω_0(t) · ω_1(t) · [μ_0(t) - μ_1(t)]²',
    aim: 'To segment a fruit from its background into a binary mask using thresholding.',
    steps: [
      'Convert the input image to grayscale.',
      'Compute Otsu, manual, or adaptive local threshold values.',
      'Generate the binary mask and measure foreground coverage.'
    ],
    openCvEquivalent: 'cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)',
  },
  {
    id: 'segmentation',
    name: 'Morphological Segmentation',
    shortName: 'Morphology',
    category: 'Morphological Processing',
    recommendedSampleId: 'pomegranate_morphology',
    shortPurpose: 'Refines the segmented fruit mask using opening, closing, erosion, dilation, or gradient.',
    definition: 'Applies structuring-element shape operators on a binary segmented fruit region.',
    workingPrinciple: 'Removes small specks via Opening, fills dark cavities via Closing, shrinks/expands via Erosion/Dilation, or extracts outlines via Gradient.',
    purpose: 'Refines the segmented fruit mask using opening, closing, erosion, dilation, or gradient.',
    fruitApplication: 'Fills small internal gaps, removes isolated noise specks, and extracts a clean fruit silhouette.',
    formula: 'A ∘ B = (A ⊖ B) ⊕ B   |   A • B = (A ⊕ B) ⊖ B',
    aim: 'To refine a segmented fruit mask using morphological operations.',
    steps: [
      'Create an initial binary fruit mask (Otsu, manual threshold, or HSV saturation).',
      'Apply the selected morphological operator with a k×k structuring element.',
      'Overlay the extracted fruit boundary and record foreground area percentage.'
    ],
    openCvEquivalent: 'cv2.morphologyEx(mask, cv2.MORPH_OPEN / CLOSE, kernel)',
  },
];

export function getAlgorithmInfo(id: string): DIPAlgorithmAcademicInfo | undefined {
  return DIP_ALGORITHMS.find((a) => a.id === id);
}
