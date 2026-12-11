%% evaluate_sweep.m
% Scores each OV5642 sweep capture against a hand-made floe segmentation of a
% phone photo of the same print, to choose a resolution and JPEG QS.
%
%   1. Ground truth: BW1 from control-masks.mat (segmented from the phone
%      photo), cleaned and labelled once. Only floes whose centroid lies below
%      ROI_TOP_ROW (phone pixels) are scored.
%   2. Registration: phone photo -> OV5642 frame, a projective transform fitted
%      to control points picked once (cpselect) on REF_FILE and cached. Every
%      sweep size uses the same sensor window, so the transform is scaled to
%      the other resolutions; check the overlays, and list a width in
%      SEPARATE_REG_WIDTHS if its outlines do not sit on the floes.
%   3. Every capture is segmented by one fixed pipeline (segment_floes) whose
%      size parameters scale with image width, so no resolution is favoured.
%   4. Each ground-truth floe is matched to the detection that overlaps it
%      most. Metrics: recall (IoU >= IOU_MATCH), merge rate, precision, recall
%      by floe size tertile.
%
% The phone photo itself, downscaled to each sweep resolution, is scored the
% same way. That is the ceiling set by resolution and the algorithm alone,
% without the OV5642's optics or JPEG, so the gap to it is what the camera and
% compression cost.
%
% Tune SEG on the phone reference series, never on the OV5642 results, or the
% algorithm gets fitted to the answer.

clear; close all;

%% Configuration
BASE        = fileparts(mfilename('fullpath'));
SWEEP_DIR   = fullfile(BASE, '1_sweep');
PHONE_IMAGE = 'C:\Users\danro\Downloads\Control_MIZ_1.jpg';
MASK_FILE   = fullfile(BASE, 'control-masks.mat');
MANIFEST    = fullfile(SWEEP_DIR, 'manifest.csv');
REG_FILE    = fullfile(SWEEP_DIR, 'registration.mat');
OUT_DIR     = fullfile(SWEEP_DIR, 'eval');

% Capture used to pick control points: sharp, and low enough QS to see detail
REF_FILE = 'IMG00021.JPG';              % 1600x1200, QS 0x08
SEPARATE_REG_WIDTHS = [];               % e.g. [2048 2592] if scaling misaligns

ROI_TOP_ROW  = 1500;    % phone px; floes with centroid above this are not scored
BAND_MARGIN  = 200;     % phone px; also segmented, so floes straddling the ROI edge stay whole
GT_MIN_AREA  = 500;     % phone px; specks dropped from the ground truth
IOU_MATCH    = 0.5;     % a ground-truth floe counts as found at this IoU
MERGE_COVER  = 0.5;     % a detection covering this fraction of 2+ floes is a merge
SIZE_KB_LIMIT = 100;    % deployment limit drawn on the plots

% Segmentation parameters, stated for a REF_WIDTH-wide image and scaled
SEG.refWidth = 1280;
SEG.sigma    = 1.0;     % Gaussian smoothing, px
SEG.minArea  = 20;      % smallest detection kept, px (scaled by s^2)
SEG.maxHole  = 100;     % largest hole filled inside a floe, px (scaled by s^2)
SEG.erode    = 2;       % erosion radius that breaks bridges between floes, px

%% Ground truth
S = load(MASK_FILE, 'BW1');
gtMask = imclearborder(imfill(bwareaopen(S.BW1, GT_MIN_AREA), 'holes'));
gtCC = bwconncomp(gtMask, 8);
gtProps = regionprops(gtCC, 'Centroid', 'Area');
gtCentroids = vertcat(gtProps.Centroid);
keepIdx = find(gtCentroids(:, 2) >= ROI_TOP_ROW);

gtLabel = zeros(size(gtMask), 'uint16');
for k = 1:numel(keepIdx)
    gtLabel(gtCC.PixelIdxList{keepIdx(k)}) = k;
end
gtArea = [gtProps(keepIdx).Area]';
% Tertiles of floe size in phone px: fixed per floe, so comparable across resolutions
sizeEdges = [0, quantile(gtArea, [1/3 2/3]), inf];
sizeClass = discretize(gtArea, sizeEdges);
fprintf('Ground truth: %d floes in the ROI (size tertile edges %.0f / %.0f phone px)\n', ...
        numel(gtArea), sizeEdges(2), sizeEdges(3));

phoneImg = imread(PHONE_IMAGE);
[Hp, Wp, ~] = size(phoneImg);
assert(isequal([Hp Wp], size(gtMask)), 'Phone photo and mask sizes differ');

P.roiTop = ROI_TOP_ROW;
bandTop = ROI_TOP_ROW - BAND_MARGIN;
P.bandPolyPhone = [0.5 bandTop; Wp + 0.5 bandTop; Wp + 0.5 Hp + 0.5; 0.5 Hp + 0.5];
P.iouMatch = IOU_MATCH;
P.mergeCover = MERGE_COVER;
P.seg = SEG;

%% Captures
T = readtable(MANIFEST, 'TextType', 'string', 'Delimiter', ',');
T.note = fillmissing(T.note, 'constant', "");
nImg = height(T);
T.width = nan(nImg, 1);
T.height = nan(nImg, 1);
T.bytes = nan(nImg, 1);
for i = 1:nImg
    f = fullfile(SWEEP_DIR, T.file(i));
    T.bytes(i) = dir(f).bytes;
    if T.status(i) == "ok"
        info = imfinfo(f);
        T.width(i) = info.Width;
        T.height(i) = info.Height;
    end
end

%% Registration
R = get_registration(REG_FILE, SWEEP_DIR, REF_FILE, phoneImg);
resid = transformPointsForward(R.tformRef, R.movingPoints) - R.fixedPoints;
fprintf('Registration: %d points, RMS residual %.2f px at %dx%d\n', ...
        size(resid, 1), sqrt(mean(sum(resid.^2, 2))), R.refSize(2), R.refSize(1));

for w = SEPARATE_REG_WIDTHS
    key = sprintf('w%d', w);
    if ~isfield(R.extra, key)
        first = find(T.width == w & T.status == "ok", 1);
        R.extra.(key) = pick_points(phoneImg, imread(fullfile(SWEEP_DIR, T.file(first))));
        save(REG_FILE, '-struct', 'R');
    end
end

%% Score every capture
if ~isfolder(fullfile(OUT_DIR, 'overlays'))
    mkdir(fullfile(OUT_DIR, 'overlays'));
end

metricNames = {'nGT', 'recall', 'mergeRate', 'precision', 'meanIoU', ...
               'recallSmall', 'recallMedium', 'recallLarge'};
M = nan(nImg, numel(metricNames));
for i = 1:nImg
    if T.status(i) ~= "ok"
        fprintf('%s skipped: %s\n', T.file(i), T.note(i));
        continue;
    end
    img = imread(fullfile(SWEEP_DIR, T.file(i)));
    w = size(img, 2);
    key = sprintf('w%d', w);
    if isfield(R.extra, key)
        tform = R.extra.(key).tform;
    else
        tform = scale_tform(R.tformRef.A, R.refSize(2), w);
    end

    [r, G, D] = evaluate_capture(img, tform, gtLabel, sizeClass, P);
    M(i, :) = [r.nGT r.recall r.mergeRate r.precision r.meanIoU r.recallBySize];
    save_overlay(img, G, D, fullfile(OUT_DIR, 'overlays', replace(T.file(i), '.JPG', '.png')));
    fprintf('%s %4dx%-4d QS 0x%02X %7.1f kB  recall %.2f  merge %.2f  precision %.2f\n', ...
            T.file(i), T.width(i), T.height(i), T.qs(i), T.bytes(i) / 1e3, ...
            r.recall, r.mergeRate, r.precision);
end
results = [T, array2table(M, 'VariableNames', metricNames)];

%% Phone reference: resolution and algorithm only
widths = unique(T.width(T.status == "ok"))';
ref = nan(numel(widths), numel(metricNames));
for k = 1:numel(widths)
    w = widths(k);
    h = w * Hp / Wp;
    small = imresize(phoneImg, [h w]);              % antialiased downscale
    s = w / Wp;
    tform = projtform2d([s 0 0.5 * (1 - s); 0 s 0.5 * (1 - s); 0 0 1]);
    [r, G, D] = evaluate_capture(small, tform, gtLabel, sizeClass, P);
    ref(k, :) = [r.nGT r.recall r.mergeRate r.precision r.meanIoU r.recallBySize];
    save_overlay(small, G, D, fullfile(OUT_DIR, 'overlays', sprintf('phone_%dx%d.png', w, h)));
end
reference = [table(widths', widths' * Hp / Wp, 'VariableNames', {'width', 'height'}), ...
             array2table(ref, 'VariableNames', metricNames)];
disp(reference);

writetable(results, fullfile(OUT_DIR, 'results.csv'));
writetable(reference, fullfile(OUT_DIR, 'phone_reference.csv'));

%% Plots
ok = results.status == "ok";
colours = lines(numel(widths));

fig1 = figure('Name', 'Recall vs file size');
hold on;
for k = 1:numel(widths)
    sel = ok & results.width == widths(k);
    plot(results.bytes(sel) / 1e3, results.recall(sel), '-o', 'Color', colours(k, :), ...
         'MarkerFaceColor', colours(k, :), ...
         'DisplayName', sprintf('%dx%d', widths(k), widths(k) * Hp / Wp));
    text(results.bytes(sel) / 1e3, results.recall(sel), ...
         compose(' 0x%02X', results.qs(sel)), 'FontSize', 7, 'Color', colours(k, :));
end
xline(SIZE_KB_LIMIT, '--', sprintf('%d kB', SIZE_KB_LIMIT), 'HandleVisibility', 'off');
set(gca, 'XScale', 'log');
xlabel('JPEG size (kB)'); ylabel(sprintf('Floe recall (IoU \\geq %.1f)', IOU_MATCH));
ylim([0 1]); grid on; legend('Location', 'southeast');
title('Floes correctly separated vs file size');
exportgraphics(fig1, fullfile(OUT_DIR, 'recall_vs_size.png'), 'Resolution', 200);

fig2 = figure('Name', 'Recall vs resolution');
hold on;
qsValues = unique(results.qs(ok))';
qsColours = parula(numel(qsValues) + 1);
for k = 1:numel(qsValues)
    sel = ok & results.qs == qsValues(k);
    plot(results.width(sel), results.recall(sel), '-o', 'Color', qsColours(k, :), ...
         'MarkerFaceColor', qsColours(k, :), 'DisplayName', sprintf('QS 0x%02X', qsValues(k)));
end
plot(reference.width, reference.recall, 'k--s', 'LineWidth', 1.2, ...
     'DisplayName', 'Phone, downscaled');
set(gca, 'XTick', widths);
xlabel('Image width (px)'); ylabel('Floe recall');
ylim([0 1]); grid on; legend('Location', 'southeast');
title('Recall by resolution, against the phone reference');
exportgraphics(fig2, fullfile(OUT_DIR, 'recall_vs_resolution.png'), 'Resolution', 200);

fig3 = figure('Name', 'Merge rate vs file size');
hold on;
for k = 1:numel(widths)
    sel = ok & results.width == widths(k);
    plot(results.bytes(sel) / 1e3, results.mergeRate(sel), '-o', 'Color', colours(k, :), ...
         'MarkerFaceColor', colours(k, :), ...
         'DisplayName', sprintf('%dx%d', widths(k), widths(k) * Hp / Wp));
end
xline(SIZE_KB_LIMIT, '--', 'HandleVisibility', 'off');
set(gca, 'XScale', 'log');
xlabel('JPEG size (kB)'); ylabel('Fraction of floes merged with a neighbour');
grid on; legend('Location', 'northeast');
title('Merges (hidden collisions) vs file size');
exportgraphics(fig3, fullfile(OUT_DIR, 'merge_vs_size.png'), 'Resolution', 200);

fprintf('Results, plots and overlays written to %s\n', OUT_DIR);

%% Local functions

function L = segment_floes(img, band, width, seg)
% Fixed pipeline: smooth, threshold within the band, fill, then split floes
% joined by thin bridges. Returns a label matrix.
s = width / seg.refWidth;
g = im2double(im2gray(img));
g = imgaussfilt(g, max(0.5, seg.sigma * s));
% Three brightness classes: floes, grey slush/brash, dark water. A two-class
% Otsu threshold lands between water and slush and joins floes through the
% slush, so keep only the brightest class.
levels = multithresh(g(band), 2);
bw = g > levels(2) & band;
bw = bwareaopen(bw, max(2, round(seg.minArea * s^2)));
% Only small holes (dark specks on a floe): a chain of joined floes can
% enclose open water, and filling that swallows every floe inside it
holes = imfill(bw, 'holes') & ~bw;
bw = bw | (holes & ~bwareaopen(holes, max(1, round(seg.maxHole * s^2))));

% Erosion breaks the bridges, and each surviving core is grown back over its
% own floe. Not a distance watershed: seen obliquely, floes are flat
% ellipses whose distance ridges get cut into pieces.
comp = bwlabel(bw, 8);
cores = bwlabel(imerode(bw, strel('disk', max(1, round(seg.erode * s)))), 8);
[~, nearest] = bwdist(cores > 0);
L = cores(nearest);
L(~bw) = 0;
% A pixel takes the nearest core only if that core lies in its own blob;
% blobs too thin to keep a core stay whole under a label of their own
coreComp = zeros(max(cores(:)), 1);
coreComp(cores(cores > 0)) = comp(cores > 0);
own = bw & (L == 0 | coreComp(max(L, 1)) ~= comp);
L(own) = max(cores(:)) + comp(own);
L = bwlabel(L > 0 & ~boundarymask(L), 4);
end

function [r, G, D] = evaluate_capture(img, tform, gtLabel, sizeClass, P)
[h, w, ~] = size(img);
nG = double(max(gtLabel(:)));

G = imwarp(gtLabel, tform, 'nearest', 'OutputView', imref2d([h w]));

bandPoly = transformPointsForward(tform, P.bandPolyPhone);
band = poly2mask(bandPoly(:, 1), bandPoly(:, 2), h, w);
det = segment_floes(img, band, w, P.seg);

% Detections are scored only if their centroid, mapped back to the phone
% frame, is inside the ROI: the same rule as the ground truth
props = regionprops(det, 'Centroid', 'PixelIdxList');
c = reshape([props.Centroid], 2, [])';
if isempty(c)
    c = zeros(0, 2);
end
cPhone = transformPointsInverse(tform, c);
keep = find(cPhone(:, 2) >= P.roiTop);
D = zeros(h, w, 'uint32');
for k = 1:numel(keep)
    D(props(keep(k)).PixelIdxList) = k;
end
nD = numel(keep);

% A floe only partly inside this frame cannot be judged, so it is not scored
[rows, cols] = find(G);
gl = double(G(G > 0));
areaG = accumarray(gl, 1, [nG 1]);
cut = accumarray(gl, rows, [nG 1], @min, inf) <= 1 | ...
      accumarray(gl, rows, [nG 1], @max, 0) >= h | ...
      accumarray(gl, cols, [nG 1], @min, inf) <= 1 | ...
      accumarray(gl, cols, [nG 1], @max, 0) >= w;
valid = areaG > 0 & ~cut;

both = G > 0 & D > 0;
nCols = max(nD, 1);
inter = accumarray([double(G(both)) double(D(both))], 1, [nG nCols]);
areaD = accumarray(double(D(D > 0)), 1, [nCols 1]);
iou = inter ./ (areaG + areaD' - inter);
iou(~isfinite(iou)) = 0;
[bestIoU, bestDet] = max(iou, [], 2);
found = valid & bestIoU >= P.iouMatch;

cover = inter ./ max(areaG, 1);
coversMany = sum(cover(valid, :) >= P.mergeCover, 1) >= 2;
merged = valid & any(cover >= P.mergeCover & coversMany, 2);

% Detections lying mostly on an unscored floe are neither right nor wrong
[maxInter, owner] = max(inter, [], 1);
ignored = maxInter > 0 & ~valid(owner)';
nScoredDet = nD - nnz(ignored(1:nD));
truePos = numel(unique(bestDet(found)));

r.nGT = nnz(valid);
r.recall = nnz(found) / r.nGT;
r.mergeRate = nnz(merged) / r.nGT;
r.precision = truePos / max(nScoredDet, 1);
r.meanIoU = mean(bestIoU(found));
r.recallBySize = arrayfun(@(k) nnz(found & sizeClass == k) / nnz(valid & sizeClass == k), 1:3);

% Drop unscored floes so the overlay shows only what was scored
G(ismember(G, find(~valid))) = 0;
end

function tform = scale_tform(A, fromWidth, toWidth)
% Pixel edges map to pixel edges: x' = s*x + 0.5*(1 - s)
s = toWidth / fromWidth;
S = [s 0 0.5 * (1 - s); 0 s 0.5 * (1 - s); 0 0 1];
tform = projtform2d(S * A);
end

function R = get_registration(regFile, sweepDir, refFile, phoneImg)
if isfile(regFile)
    R = load(regFile);
    if ~isfield(R, 'extra')
        R.extra = struct();
    end
    return;
end
refImg = imread(fullfile(sweepDir, refFile));
fprintf(['Pick 8 or more matching points (floe corners, notches) spread across\n' ...
         'the lower half of the frame, then close cpselect.\n']);
p = pick_points(phoneImg, refImg);
R.tformRef = p.tform;
R.movingPoints = p.movingPoints;
R.fixedPoints = p.fixedPoints;
R.refSize = [size(refImg, 1) size(refImg, 2)];
R.extra = struct();
save(regFile, '-struct', 'R');
end

function p = pick_points(phoneImg, captureImg)
[mp, fp] = cpselect(phoneImg, captureImg, 'Wait', true);
assert(size(mp, 1) >= 4, 'A projective transform needs at least 4 point pairs');
p.tform = fitgeotform2d(mp, fp, 'projective');
p.movingPoints = mp;
p.fixedPoints = fp;
end

function save_overlay(img, G, D, file)
% Green: scored ground-truth floes. Red: detections. Small images are
% enlarged (nearest neighbour) so the outlines stay visible.
out = imoverlay(img, boundarymask(D), 'red');
out = imoverlay(out, boundarymask(G), 'green');
f = max(1, round(1280 / size(img, 2)));
imwrite(imresize(out, f, 'nearest'), file);
end
