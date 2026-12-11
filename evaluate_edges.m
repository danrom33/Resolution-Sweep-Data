%% evaluate_edges.m
% Scores how much floe-boundary detail each OV5642 sweep capture keeps,
% relative to the camera's own best frame (the control), to choose a
% resolution and JPEG QS under the Iridium size limit.
%
% For every capture:
%   1. grayscale, upscale to the control's size (bicubic), align to the
%      control with a per-resolution transform
%   2. Canny edges with thresholds fixed from the control
%   3. inside the near-field rows:
%        recall    = fraction of control edge pixels with a capture edge
%                    within TOL_PX  (detail kept)
%        precision = fraction of capture edge pixels with a control edge
%                    within TOL_PX  (detail that is real, not blocking/noise)
%        F         = 2PR / (P + R)
%      plus SSIM over the same region, for context.
%
% Canny's automatic thresholds adapt to each image's gradient histogram, which
% would rescale away a loss of contrast, so they are fixed from the control.
% Everything is measured on the control's pixel grid, so lost resolution shows
% up as missing edges alongside compression losses.
%
% The score is relative to this camera's best frame: it says nothing about
% how the OV5642 compares with a better camera.

% Choose the print with PRINT (1 or 2); set it before running to override,
% e.g. PRINT = 2; run('evaluate_edges.m')
clearvars -except PRINT; close all;
if ~exist('PRINT', 'var')
    PRINT = 1;
end

%% Configuration
BASE = fileparts(mfilename('fullpath'));

% Per print:
%   CONTROL_FILES  2592x1944 at QS 0x08 from the same Zephyr session. List
%                  several frames of that setting to average them (less sensor
%                  noise in the reference); they must come from an untouched rig.
%   NEAR_TOP_ROW   about 4 deg below the horizon, in control pixels, estimated
%                  by eye from the print's geometry; check roi.png and adjust.
%   NEAR_BOTTOM_ROW last row scored.
switch PRINT
    case 1   % easy: floes on dark water. Horizon at about row 650.
        SWEEP_DIR = fullfile(BASE, '1_sweep');
        CONTROL_FILES = {'IMG00030.JPG'};
        NEAR_TOP_ROW = 920;
        NEAR_BOTTOM_ROW = 1928;
    case 2   % hard: dense pancakes, low contrast. Horizon at about row 590.
        SWEEP_DIR = fullfile(BASE, '2_sweep');
        CONTROL_FILES = {'IMG00030.JPG'};
        NEAR_TOP_ROW = 850;
        % The frame catches the table past the print's bottom-left corner
        % from about row 1915; its edge would be kept at every setting
        NEAR_BOTTOM_ROW = 1900;
    otherwise
        error('PRINT must be 1 or 2');
end
MANIFEST = fullfile(SWEEP_DIR, 'manifest.csv');
OUT_DIR  = fullfile(SWEEP_DIR, 'eval_edges');

BORDER_PX = 16;        % ignored at the side edges: Canny and alignment edge effects

SIGMA  = 2.0;          % Canny smoothing, control px; suppresses sensor-noise edges
TOL_PX = 2;            % an edge within this distance counts as the same edge, control px

% Most Canny edges at the base thresholds are faint snow and slush texture,
% which dominates the plain score. The "strong" score keeps only edges above
% STRONG_FACTOR x the base thresholds as the thing to find (floe boundaries),
% and accepts any base-threshold edge as finding it, so a boundary that merely
% got weaker still counts as kept. Precision is the mirror image.
STRONG_FACTOR = 2.5;

ALIGN = true;          % estimate a shift/scale per resolution against the control
MAX_SHIFT_PX  = 40;    % larger estimates are treated as failed alignment
MAX_SCALE_ERR = 0.03;
MAX_ROT_DEG   = 0.5;

SIZE_KB_LIMIT = 100;   % deployment limit drawn on the plots

%% Captures
T = readtable(MANIFEST, 'TextType', 'string', 'Delimiter', ',');
T.note = fillmissing(T.note, 'constant', "");
nImg = height(T);
T.width = nan(nImg, 1);
T.height = nan(nImg, 1);
T.kB = nan(nImg, 1);
for i = 1:nImg
    f = fullfile(SWEEP_DIR, T.file(i));
    T.kB(i) = dir(f).bytes / 1e3;
    if T.status(i) == "ok"
        info = imfinfo(f);
        T.width(i) = info.Width;
        T.height(i) = info.Height;
    end
end
ok = T.status == "ok";

%% Control
ctrl = 0;
for k = 1:numel(CONTROL_FILES)
    ctrl = ctrl + to_gray(imread(fullfile(SWEEP_DIR, CONTROL_FILES{k})));
end
ctrl = ctrl / numel(CONTROL_FILES);
[H, W] = size(ctrl);
ref = imref2d([H W]);

[Ec, cannyThr] = edge(ctrl, 'canny', [], SIGMA);
strongThr = min(cannyThr * STRONG_FACTOR, [0.98 0.99]);
EcStrong = edge(ctrl, 'canny', strongThr, SIGMA);
dCtrl = bwdist(Ec);

roi = false(H, W);
roi(NEAR_TOP_ROW:NEAR_BOTTOM_ROW, BORDER_PX + 1:W - BORDER_PX) = true;
fprintf('Print %d: %s\n', PRINT, SWEEP_DIR);
fprintf(['Control: %s (%dx%d), Canny thresholds [%.3f %.3f], %d edge px in the near field, ' ...
         '%d of them strong\n'], strjoin(CONTROL_FILES, ', '), W, H, cannyThr(1), cannyThr(2), ...
        nnz(Ec & roi), nnz(EcStrong & roi));

if ~isfolder(fullfile(OUT_DIR, 'overlays'))
    mkdir(fullfile(OUT_DIR, 'overlays'));
end
% Show the scored region on the control so NEAR_TOP_ROW can be checked
% Show the scored region on the control so NEAR_TOP_ROW can be checked;
% cyan edges are the strong set
roiImg = imoverlay(repmat(ctrl, 1, 1, 3), bwperim(roi, 8), 'yellow');
roiImg = imoverlay(roiImg, Ec & roi, 'green');
imwrite(imoverlay(roiImg, EcStrong & roi, 'cyan'), fullfile(OUT_DIR, 'roi.png'));

%% Alignment, one transform per resolution
% Estimated on the best-quality frame at each width and reused for every QS
% at that width: the rig does not move, and low-QS frames align less reliably.
widths = unique(T.width(ok))';
tforms = containers.Map('KeyType', 'double', 'ValueType', 'any');
for w = widths
    tf = affinetform2d(eye(3));
    if ALIGN
        sel = find(ok & T.width == w);
        [~, best] = min(T.qs(sel));
        moving = upscale(to_gray(imread(fullfile(SWEEP_DIR, T.file(sel(best))))), H, W);
        est = imregcorr(moving, ctrl, 'similarity');
        A = tform_matrix(est);
        s = sqrt(abs(det(A(1:2, 1:2))));
        rot = atan2d(A(2, 1), A(1, 1));
        shift = A(1:2, 3)';
        if abs(s - 1) <= MAX_SCALE_ERR && abs(rot) <= MAX_ROT_DEG && all(abs(shift) <= MAX_SHIFT_PX)
            tf = affinetform2d(A);
            status = 'applied';
        else
            status = 'REJECTED, using identity';
        end
        fprintf('Align %4d px wide (from %s): scale %.4f, rot %.2f deg, shift [%.1f %.1f] px -> %s\n', ...
                w, T.file(sel(best)), s, rot, shift(1), shift(2), status);
    end
    tforms(w) = tf;
end

%% Score every capture
metricNames = {'recall', 'precision', 'F', 'recallStrong', 'precisionStrong', 'FStrong', 'ssimNear'};
M = nan(nImg, numel(metricNames));
for i = 1:nImg
    if ~ok(i)
        fprintf('%s skipped: %s\n', T.file(i), T.note(i));
        continue;
    end
    img = upscale(to_gray(imread(fullfile(SWEEP_DIR, T.file(i)))), H, W);
    tf = tforms(T.width(i));
    img = imwarp(img, tf, 'cubic', 'OutputView', ref);
    % Pixels the warped capture does not cover are excluded, with a margin
    covered = imerode(imwarp(true(H, W), tf, 'nearest', 'OutputView', ref), strel('square', 2 * TOL_PX + 3));
    valid = roi & covered;

    Es = edge(img, 'canny', cannyThr, SIGMA);
    dCap = bwdist(Es);
    ctrlEdges = Ec & valid;
    capEdges = Es & valid;
    recall = nnz(dCap(ctrlEdges) <= TOL_PX) / max(nnz(ctrlEdges), 1);
    precision = nnz(dCtrl(capEdges) <= TOL_PX) / max(nnz(capEdges), 1);
    F = 2 * precision * recall / max(precision + recall, eps);

    % Strong control boundaries found by any capture edge; strong capture
    % edges explained by any control edge
    EsStrong = edge(img, 'canny', strongThr, SIGMA);
    recallStrong = nnz(dCap(EcStrong & valid) <= TOL_PX) / max(nnz(EcStrong & valid), 1);
    precisionStrong = nnz(dCtrl(EsStrong & valid) <= TOL_PX) / max(nnz(EsStrong & valid), 1);
    FStrong = 2 * precisionStrong * recallStrong / max(precisionStrong + recallStrong, eps);

    rows = NEAR_TOP_ROW:NEAR_BOTTOM_ROW;
    cols = BORDER_PX + 1:W - BORDER_PX;
    ssimNear = ssim(img(rows, cols), ctrl(rows, cols));

    M(i, :) = [recall precision F recallStrong precisionStrong FStrong ssimNear];
    save_overlay(ctrl, EcStrong, EsStrong, dCtrl, dCap, valid, TOL_PX, rows, cols, ...
                 fullfile(OUT_DIR, 'overlays', replace(T.file(i), '.JPG', '.png')));
    fprintf('%s %4dx%-4d QS 0x%02X %7.1f kB  all: R %.3f P %.3f F %.3f | strong: R %.3f P %.3f F %.3f | SSIM %.3f\n', ...
            T.file(i), T.width(i), T.height(i), T.qs(i), T.kB(i), recall, precision, F, ...
            recallStrong, precisionStrong, FStrong, ssimNear);
end
results = [T, array2table(M, 'VariableNames', metricNames)];
results.isControl = ismember(results.file, string(CONTROL_FILES));
writetable(results, fullfile(OUT_DIR, 'results.csv'));

% Best setting that fits the deployment limit (controls excluded)
fits = ok & results.kB <= SIZE_KB_LIMIT & ~results.isControl;
if any(fits)
    cand = results(fits, :);
    for metric = ["FStrong" "F"]
        [~, b] = max(cand.(metric));
        fprintf('Best under %d kB by %s: %s, %dx%d, QS 0x%02X, %.1f kB, %s %.3f\n', ...
                SIZE_KB_LIMIT, metric, cand.file(b), cand.width(b), cand.height(b), cand.qs(b), ...
                cand.kB(b), metric, cand.(metric)(b));
    end
end

%% Plots
colours = lines(numel(widths));
plot_vs_size(results, ok, widths, colours, 'FStrong', 'Strong-edge F-score vs control', SIZE_KB_LIMIT, ...
             'Floe boundaries kept vs file size', fullfile(OUT_DIR, 'FStrong_vs_size.png'));
plot_vs_size(results, ok, widths, colours, 'F', 'Edge F-score vs control (all edges)', SIZE_KB_LIMIT, ...
             'All edge detail kept vs file size', fullfile(OUT_DIR, 'F_vs_size.png'));
plot_vs_size(results, ok, widths, colours, 'recall', 'Edge recall (detail kept)', SIZE_KB_LIMIT, ...
             'Control edges still present vs file size', fullfile(OUT_DIR, 'recall_vs_size.png'));
plot_vs_size(results, ok, widths, colours, 'precision', 'Edge precision (detail that is real)', SIZE_KB_LIMIT, ...
             'Capture edges that are real vs file size', fullfile(OUT_DIR, 'precision_vs_size.png'));
fprintf('Results, plots and overlays written to %s\n', OUT_DIR);

%% Local functions

function g = to_gray(img)
g = im2double(im2gray(img));
end

function g = upscale(g, H, W)
if ~isequal(size(g), [H W])
    g = imresize(g, [H W], 'bicubic');
    g = min(max(g, 0), 1);   % bicubic overshoot would add spurious gradient
end
end

function A = tform_matrix(tf)
% imregcorr returns a premultiply transform object in recent releases and an
% affine2d (postmultiply T) in older ones
if isprop(tf, 'A')
    A = tf.A;
else
    A = tf.T';
end
end

function save_overlay(ctrl, Ec, Es, dCtrl, dCap, valid, tol, rows, cols, file)
% Near field only, at the control's resolution, for the strong-edge score.
% Green: strong control edge kept. Red: strong control edge lost. Magenta:
% strong capture edge with no control edge nearby (blocking, noise).
kept = Ec & valid & dCap <= tol;
lost = Ec & valid & dCap > tol;
spurious = Es & valid & dCtrl > tol;
out = repmat(0.6 * ctrl, 1, 1, 3);
out = imoverlay(out, kept, 'green');
out = imoverlay(out, lost, 'red');
out = imoverlay(out, spurious, 'magenta');
imwrite(out(rows, cols, :), file);
end

function plot_vs_size(results, ok, widths, colours, metric, yLabel, limitKB, titleText, file)
fig = figure('Name', titleText);
hold on;
for k = 1:numel(widths)
    sel = ok & results.width == widths(k);
    h = results.height(find(sel, 1));
    plot(results.kB(sel), results.(metric)(sel), '-o', 'Color', colours(k, :), ...
         'MarkerFaceColor', colours(k, :), 'DisplayName', sprintf('%dx%d', widths(k), h));
    text(results.kB(sel), results.(metric)(sel), compose(' 0x%02X', results.qs(sel)), ...
         'FontSize', 7, 'Color', colours(k, :));
end
xline(limitKB, '--', sprintf('%d kB', limitKB), 'HandleVisibility', 'off');
set(gca, 'XScale', 'log');
xlabel('JPEG size (kB)');
ylabel(yLabel);
ylim([0 1]);
grid on;
legend('Location', 'southeast');
title(titleText);
exportgraphics(fig, file, 'Resolution', 200);
end
